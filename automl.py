"""MLDS Assignment 4: tune the mini-batch size and the hidden activation of a digit classifier
with a hand-written Genetic Algorithm and with Bayesian Optimization."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one core per process: reproducible, and fair on a shared host

import argparse
import contextlib
import csv
import io
import itertools
import json
import math
import re
import time
from multiprocessing import get_context
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

# patience is counted in SGD updates, not epochs: an epoch is 476 updates at B = 16 but only 8 at B = 1024,
# and at large B the validation loss often goes hundreds of epochs between two new lows.
# max_epochs is a safety cap, not a budget.
TRAIN = dict(lr=0.1, patience=10_000, max_epochs=30_000, seed=0)
GA = dict(N=12, n_children=6, generations=12, pc=0.9, pm=1 / 8, shift=True, seed=0)
BO = dict(init_points=6, n_iter=44, alpha=1e-6, seed=0)  # alpha: the package default; the objective is deterministic (fixed seed)

ACTS = ("relu", "sigmoid", "tanh")
# Search space: 128 log-spaced batch sizes, B_0 = 16 ... B_127 = 1024, times the three activations.
BATCH = [int(math.floor(16 * 64 ** (k / 127) + 0.5)) for k in range(128)]


# ---------------------------------------------------------------- data

def build_data(src):
    """Write the four handout-named files from the Assignment 3 LEAF subset: all clients pooled, labels 0-9 only."""
    DATA.mkdir(exist_ok=True)
    for part in ("train", "test"):
        raw = np.load(Path(src) / f"{part}_data.npy", allow_pickle=True)
        x = np.concatenate([np.asarray(c["images"], dtype=np.float32).reshape(-1, 784) for c in raw])
        y = np.concatenate([np.asarray(c["labels"], dtype=np.int64) for c in raw])
        keep = y < 10
        np.save(DATA / f"{part}_X.npy", x[keep])
        np.save(DATA / f"{part}_y.npy", y[keep])
        print(part, x[keep].shape, "class counts", np.bincount(y[keep], minlength=10).tolist())


def load(part):
    """Images as float32 [n, 784] in [0, 1] with ink high and background low, labels as int64 [n]."""
    x = np.load(DATA / f"{part}_X.npy").astype(np.float32)
    y = np.load(DATA / f"{part}_y.npy").astype(np.int64)
    x = x.reshape(len(x), -1)
    assert x.shape[1] == 784 and len(x) == len(y) and y.min() >= 0 and y.max() <= 9, (x.shape, y.shape)
    if x.max() > 1:  # 0-255 pixels
        x = x / 255
    if x.mean() > 0.5:  # white background: invert, because plain SGD is badly conditioned on it
        x = 1 - x
    return torch.from_numpy(x), torch.from_numpy(y)


def split(n, seed=0):
    """Seeded shuffle of n samples: (training indices, validation indices) with floor(0.2 n) for validation."""
    perm = torch.from_numpy(np.random.default_rng(seed).permutation(n))
    return perm[n // 5:], perm[:n // 5]


# ---------------------------------------------------------------- model, metric, training

def make_model(act, seed):
    """784 -> 128 -> 10 network. The initial weights depend only on the seed, not on the activation."""
    if act not in ACTS:
        raise ValueError(f"unknown activation {act!r}; expected one of {ACTS}")
    torch.manual_seed(seed)
    hidden = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}[act]()
    return nn.Sequential(nn.Linear(784, 128), hidden, nn.Linear(128, 10))


def macro_f1(y, p, n_classes=10):
    """Mean over the classes of 2TP / (2TP + FP + FN). A class with a zero denominator contributes 0."""
    cm = torch.bincount(n_classes * y + p, minlength=n_classes ** 2).reshape(n_classes, n_classes).double()
    denom = cm.sum(0) + cm.sum(1)  # (TP + FP) + (TP + FN)
    return float(torch.where(denom > 0, 2 * cm.diag() / denom.clamp(min=1), torch.zeros_like(denom)).mean())


def train(x, y, B, act, seed, lr, epochs, val=None, patience=None):
    """Mini-batch SGD without momentum.

    With `val`, training stops once `patience` updates have passed since the epoch with the lowest
    validation loss (or at `epochs`, the cap). Without `val`, it runs exactly `epochs` epochs.
    """
    wait = math.ceil(patience / math.ceil(len(x) / B)) if val is not None else None  # patience in whole epochs
    model = make_model(act, seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    hist, best_epoch, best_loss, diverged = [], 0, math.inf, False
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), B):  # the last batch may be partial; B > n gives one batch of everything
            idx = perm[i:i + B]
            opt.zero_grad()
            F.cross_entropy(model(x[idx]), y[idx]).backward()
            opt.step()
        with torch.no_grad():
            out = model(x)
            row = dict(epoch=epoch, train_loss=float(F.cross_entropy(out, y)), train_f1=macro_f1(y, out.argmax(1)))
            if val is not None:
                out = model(val[0])
                row.update(val_loss=float(F.cross_entropy(out, val[1])), val_f1=macro_f1(val[1], out.argmax(1)))
        hist.append(row)
        if not all(math.isfinite(v) for v in row.values()):
            diverged = True
            break
        if val is not None:
            if row["val_loss"] < best_loss:
                best_loss, best_epoch = row["val_loss"], epoch
            elif epoch - best_epoch >= wait:
                break
    converged = val is not None and not diverged and len(hist) - best_epoch >= wait
    return dict(model=model, hist=hist, best_epoch=best_epoch if val is not None else len(hist),
                converged=converged, diverged=diverged)


# ---------------------------------------------------------------- tuning objective and its store

KEY = ("B", "act", "seed", "lr", "patience", "max_epochs")
FIELDS = KEY + ("val_f1", "best_epoch", "epochs", "converged", "diverged", "seconds")


def evaluate(B, act, seed, cfg):
    """Train one configuration on the training part. The objective is the validation macro-F1 at the
    epoch with the lowest validation loss, or 0.0 if training diverged."""
    x, y = load("train")
    tr, va = split(len(x))
    t0 = time.time()
    r = train(x[tr], y[tr], B, act, seed, cfg["lr"], cfg["max_epochs"], val=(x[va], y[va]), patience=cfg["patience"])
    f1 = 0.0 if r["diverged"] else r["hist"][r["best_epoch"] - 1]["val_f1"]
    return dict(B=B, act=act, seed=seed, lr=cfg["lr"], patience=cfg["patience"], max_epochs=cfg["max_epochs"],
                val_f1=f1, best_epoch=r["best_epoch"], epochs=len(r["hist"]), converged=r["converged"],
                diverged=r["diverged"], seconds=round(time.time() - t0, 2))


def read_store():
    """Every stored evaluation as {key: row}. Floats were written with repr, so they come back bit-identical."""
    rows = {}
    path = RESULTS / "evals.csv"
    if path.exists():
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                try:
                    row = dict(B=int(r["B"]), act=r["act"], seed=int(r["seed"]), lr=float(r["lr"]),
                               patience=int(r["patience"]), max_epochs=int(r["max_epochs"]),
                               val_f1=float(r["val_f1"]), best_epoch=int(r["best_epoch"]), epochs=int(r["epochs"]),
                               converged=r["converged"] == "True", diverged=r["diverged"] == "True",
                               seconds=float(r["seconds"]))
                except (TypeError, ValueError):  # a line cut short by an interrupted run: train it again
                    continue
                rows[tuple(row[k] for k in KEY)] = row
    return rows


def append_store(row):
    """Append one evaluation. Only the parent process writes, one row at a time."""
    path = RESULTS / "evals.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    cut = not new and not path.read_bytes().endswith(b"\n")  # last line cut short by an interrupted run
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        if cut:
            f.write("\n")
        w.writerow(row)  # the csv module writes floats with repr


def make_objective(cfg=TRAIN):
    """f(k, act) -> validation macro-F1 at convergence for batch size BATCH[k].

    Each (batch size, activation) is trained at most once; later requests read the store.
    f.trained counts the trainings this objective ran.
    """
    store = read_store()

    def f(k, act):
        key = (BATCH[k], act, cfg["seed"], cfg["lr"], cfg["patience"], cfg["max_epochs"])
        if key not in store:
            store[key] = evaluate(BATCH[k], act, cfg["seed"], cfg)
            append_store(store[key])
            f.trained += 1
        return store[key]["val_f1"]

    f.trained = 0
    return f


def _job(args):
    return evaluate(*args)


def table(ks, seeds, cfg=TRAIN, procs=12):
    """Train every missing (batch size, activation, seed) in a process pool. Safe to interrupt and restart."""
    if not all(0 <= k < len(BATCH) for k in ks):
        raise ValueError(f"batch-size indices must be between 0 and {len(BATCH) - 1}")
    store = read_store()
    jobs = [(B, act, s, cfg) for s in seeds for B in sorted({BATCH[k] for k in ks}) for act in ACTS
            if (B, act, s, cfg["lr"], cfg["patience"], cfg["max_epochs"]) not in store]
    print(f"{len(jobs)} trainings to run", flush=True)
    t0 = time.time()
    # spawn, not fork: PyTorch cannot run autograd in a forked child once the parent has used it
    with get_context("spawn").Pool(procs) as pool:
        for i, row in enumerate(pool.imap_unordered(_job, jobs), 1):
            append_store(row)
            print(f"{i}/{len(jobs)}  B={row['B']:<5d}{row['act']:<8s}seed={row['seed']}  val_f1={row['val_f1']:.4f}  "
                  f"best_epoch={row['best_epoch']:<4d}converged={row['converged']}  {row['seconds']:.0f}s  "
                  f"(elapsed {time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------- Genetic Algorithm

def decode(chrom):
    """Chromosome = 7 bits of the index k (highest bit first) + one activation gene in {0, 1, 2} -> (k, activation)."""
    return int("".join(map(str, chrom[:7])), 2), ACTS[chrom[7]]


def roulette(w, rng, n):
    """Roulette wheel: n indices drawn with replacement, index i with probability w[i] / sum(w)."""
    w = np.asarray(w, dtype=float)
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError(f"selection weights must be finite and non-negative, got {w.tolist()}")
    if w.sum() == 0:  # every individual equally fit: the wheel has equal slices
        w = np.ones_like(w)
    cum = np.cumsum(w)
    if not np.isfinite(cum[-1]):
        raise ValueError("selection weights are too large to sum")
    # side="right": a zero-width slice is never hit. The minimum keeps the pointer on the last positive slice
    # in case r * cum[-1] rounds up to cum[-1] (it can for subnormal weights).
    return np.minimum(np.searchsorted(cum, rng.random(n) * cum[-1], side="right"), np.flatnonzero(w)[-1])


def crossover(a, b, rng):
    """One-point crossover: the children swap tails at a cut drawn uniformly from 1..7 (0 and 8 would only copy)."""
    cut = int(rng.integers(1, len(a)))
    return a[:cut] + b[cut:], b[:cut] + a[cut:]


def mutate(c, pm, rng):
    """Each bit flips with probability pm; the activation gene moves, with probability pm, to one of its two other values."""
    hit = rng.random(8) < pm
    bits = tuple(int(g) ^ int(h) for g, h in zip(c[:7], hit[:7]))
    act = (c[7] + int(rng.integers(1, 3))) % 3 if hit[7] else c[7]
    return bits + (act,)


def ga(f, N, n_children, generations, pc, pm, shift, seed):
    """Genetic Algorithm: roulette-wheel parents, one-point crossover, mutation, age-based replacement.

    f(k, act) is the fitness. Returns one row per individual per generation (generation 0 is the initial population).
    """
    whole = lambda v: isinstance(v, (int, np.integer))
    for name, ok in (("N", whole(N) and N >= 2), ("n_children", whole(n_children) and whole(N) and 1 <= n_children <= N),
                     ("generations", whole(generations) and generations >= 0), ("pc", 0 <= pc <= 1), ("pm", 0 <= pm <= 1)):
        if not ok:
            raise ValueError(f"invalid Genetic Algorithm parameter {name}")
    rng = np.random.default_rng(seed)
    ids = itertools.count()

    def individual(chrom, born, parents):
        k, act = decode(chrom)
        return dict(id=next(ids), born=born, parents=parents, bits="".join(map(str, chrom[:7])), chrom=chrom,
                    k=k, B=BATCH[k], act=act, fitness=f(k, act))

    pop = [individual(tuple(rng.integers(0, 2, 7).tolist()) + (int(rng.integers(0, 3)),), 0, "") for _ in range(N)]
    rows = [dict(ind, generation=0, age=0) for ind in pop]
    for g in range(1, generations + 1):
        fit = np.array([ind["fitness"] for ind in pop])
        w = fit - fit.min() if shift else fit  # shift: F1 values are too close for raw proportional selection
        kids = []
        while len(kids) < n_children:
            i, j = roulette(w, rng, 2)
            a, b = pop[i]["chrom"], pop[j]["chrom"]
            if rng.random() < pc:
                a, b = crossover(a, b, rng)
            kids += [(mutate(c, pm, rng), f"{pop[i]['id']}+{pop[j]['id']}") for c in (a, b)]
        children = [individual(c, g, parents) for c, parents in kids[:n_children]]  # an odd count drops one kid
        pop = pop[n_children:] + children  # the list is ordered by birth, so the oldest individuals leave
        rows += [dict(ind, generation=g, age=g - ind["born"]) for ind in pop]
    return rows


def ga_result(rows):
    """(best individual of the last generation, best individual of any generation). Ties go to the older one."""
    last = [r for r in rows if r["generation"] == rows[-1]["generation"]]
    return max(last, key=lambda r: r["fitness"]), max(rows, key=lambda r: r["fitness"])


def out_dir(name):
    """results/<name>/ for the outputs of one run. Never results/ itself: a run's evals.csv would overwrite the store."""
    out = RESULTS / name
    if out.resolve() == RESULTS.resolve():
        raise ValueError("--out must name a subfolder of results/")
    out.mkdir(parents=True, exist_ok=True)
    return out


def run_ga(out, cfg):
    """Run the Genetic Algorithm on the real objective and write population.csv, summary.json and fitness.png."""
    out = out_dir(out)
    f = make_objective()
    t0 = time.time()
    rows = ga(f, **cfg)
    chosen, best = ga_result(rows)
    cols = ("generation", "id", "born", "age", "parents", "bits", "k", "B", "act", "fitness")
    with open(out / "population.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    gens = []
    for g in range(cfg["generations"] + 1):
        fit = np.array([r["fitness"] for r in rows if r["generation"] == g])
        shifted = fit - fit.min()
        gens.append(dict(generation=g, mean=float(fit.mean()), max=float(fit.max()),
                         distinct=len({(r["k"], r["act"]) for r in rows if r["generation"] == g}),
                         # how many times likelier than 1/N the best individual is to be drawn as a parent
                         pressure_raw=float(len(fit) * fit.max() / fit.sum()) if fit.sum() > 0 else 1.0,
                         pressure_shift=float(len(fit) * shifted.max() / shifted.sum()) if shifted.sum() > 0 else 1.0))
    born = {r["id"]: r for r in rows}.values()  # one row per individual
    pick = lambda r: {k: r[k] for k in ("generation", "id", "born", "bits", "k", "B", "act", "fitness")}
    summary = dict(settings=cfg, train=TRAIN, chosen=pick(chosen), best_ever=pick(best), generations=gens,
                   evaluations=len(born), distinct_configurations=len({(r["B"], r["act"]) for r in rows}),
                   trainings=f.trained,
                   self_matings=sum(len(set(r["parents"].split("+"))) == 1 for r in born if r["parents"]),
                   seconds=round(time.time() - t0, 1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    plt.figure(figsize=(7, 2.3))
    plt.plot([g["generation"] for g in gens], [g["max"] for g in gens], "o-", label="highest fitness")
    plt.plot([g["generation"] for g in gens], [g["mean"] for g in gens], "s-", label="average fitness")
    plt.xlabel("generation")
    plt.ylabel("fitness (validation macro-F1)")
    plt.title(f"Genetic Algorithm: fitness of the population per generation (seed {cfg['seed']})", fontsize=10)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "fitness.png", dpi=150)
    plt.close()
    print(f"GA chose B={chosen['B']} act={chosen['act']} (fitness {chosen['fitness']:.4f}); best ever B={best['B']} "
          f"act={best['act']} ({best['fitness']:.4f}, generation {best['generation']}); {f.trained} trainings, "
          f"{summary['seconds']}s")
    return summary


# ---------------------------------------------------------------- Bayesian Optimization

def to_k(log2_B):
    """Nearest search-space index for a continuous log2(B) in [4, 10]."""
    return min(127, max(0, int(math.floor((log2_B - 4) * 127 / 6 + 0.5))))


def optimizer(f, alpha, seed):
    """The package's optimizer over log2(B) and the activation, with our two non-default settings."""
    from bayes_opt import BayesianOptimization

    # allow_duplicate_points: an exact repeat (likely at the boundary log2_B = 4) is registered,
    # instead of being skipped while the logger prints the previous row again.
    opt = BayesianOptimization(f, {"log2_B": (4.0, 10.0), "act": ACTS}, random_state=seed, verbose=2,
                               allow_duplicate_points=True)
    opt.set_gp_params(alpha=alpha)  # noise term of the Gaussian process, in units of the target variance
    return opt


def bo(f, init_points, n_iter, alpha, seed):
    """Bayesian Optimization with the bayesian-optimization package; f(k, act) is the objective.

    Returns (optimizer, progress output without color codes, one row per evaluation).
    """
    whole = lambda v: isinstance(v, (int, np.integer))
    if not (whole(init_points) and init_points >= 1 and whole(n_iter) and n_iter >= 0):
        # with 0 initial points the package adds a random one by itself, and the run would not match its settings
        raise ValueError("Bayesian Optimization needs init_points >= 1 and n_iter >= 0, both whole numbers")
    rows, seen = [], set()

    def black_box(log2_B, act):
        k = to_k(log2_B)
        rows.append(dict(iter=len(rows) + 1, log2_B=float(log2_B), k=k, B=BATCH[k], act=act, target=f(k, act),
                         repeat=(BATCH[k], act) in seen))  # repeat: this configuration was already evaluated
        seen.add((BATCH[k], act))
        return rows[-1]["target"]

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        opt = optimizer(black_box, alpha, seed)
        opt.maximize(init_points=init_points, n_iter=n_iter)
    return opt, re.sub(r"\x1b\[[0-9;]*m", "", buf.getvalue()), rows


def run_bo(out, cfg):
    """Run Bayesian Optimization on the real objective and write progress.txt, evals.csv and summary.json."""
    out = out_dir(out)
    f = make_objective()
    t0 = time.time()
    opt, progress, rows = bo(f, **cfg)
    (out / "progress.txt").write_text(progress)
    with open(out / "evals.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    k = to_k(opt.max["params"]["log2_B"])
    chosen = dict(k=k, B=BATCH[k], act=opt.max["params"]["act"], target=float(opt.max["target"]),
                  log2_B=float(opt.max["params"]["log2_B"]))
    summary = dict(settings=cfg, train=TRAIN, chosen=chosen, evaluations=len(rows),
                   distinct_configurations=len({(r["B"], r["act"]) for r in rows}),
                   repeats=sum(r["repeat"] for r in rows), trainings=f.trained, seconds=round(time.time() - t0, 1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(progress)
    print(f"BO chose B={chosen['B']} act={chosen['act']} (target {chosen['target']:.4f}); "
          f"{summary['repeats']} repeats, {f.trained} trainings, {summary['seconds']}s")
    return summary


# ---------------------------------------------------------------- final fit and test evaluation

def final(which, seeds=(0, 1, 2)):
    """Retrain a tuner's choice on training + validation data, plot the training F1, and score it once on the test data."""
    chosen = json.loads((RESULTS / which / "summary.json").read_text())["chosen"]
    B, act = chosen["B"], chosen["act"]
    stored = read_store()[(B, act, TRAIN["seed"], TRAIN["lr"], TRAIN["patience"], TRAIN["max_epochs"])]
    if stored["diverged"] or stored["best_epoch"] < 1:
        raise SystemExit(f"final {which}: the chosen configuration (B={B}, {act}) diverged during tuning; there is no model to fit")
    epochs = stored["best_epoch"]
    out = RESULTS / f"final_{which}"
    out.mkdir(parents=True, exist_ok=True)
    x, y = load("train")  # all of it: the training and the validation part together
    runs = [train(x, y, B, act, seed, TRAIN["lr"], epochs) for seed in seeds]
    try:
        xt, yt = load("test")  # the only place where the test files are read
        with torch.no_grad():
            preds = [r["model"](xt).argmax(1) for r in runs]
        test, n_test = [macro_f1(yt, p) for p in preds], len(yt)
        seen = {row.numpy().tobytes() for row in x}  # the data holds a few test images that are copies of training images
        fresh = torch.tensor([row.numpy().tobytes() not in seen for row in xt])
        extra = dict(n_test_copies_of_train=int((~fresh).sum()),
                     test_f1_without_copies=[macro_f1(yt[fresh], p[fresh]) for p in preds])
    except FileNotFoundError:
        test, n_test, extra = "test data missing", 0, {}
    with open(out / "history.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "epoch", "train_loss", "train_f1"])
        for seed, r in zip(seeds, runs):
            w.writerows([seed, h["epoch"], h["train_loss"], h["train_f1"]] for h in r["hist"])
    metrics = dict(tuner=which, B=B, act=act, epochs=epochs, n_train=len(y), n_test=n_test, seeds=list(seeds),
                   test_f1=test, final_train_f1=[r["hist"][-1]["train_f1"] for r in runs], **extra)
    if n_test:
        metrics.update(test_f1_seed0=test[0], test_f1_mean=float(np.mean(test)), test_f1_std=float(np.std(test, ddof=1)))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    plt.figure(figsize=(7, 2.3))
    for seed, r in zip(seeds, runs):
        plt.plot([h["epoch"] for h in r["hist"]], [h["train_f1"] for h in r["hist"]], "o-" if seed == seeds[0] else "-",
                 ms=3, lw=2 if seed == seeds[0] else 1, alpha=1 if seed == seeds[0] else 0.5, label=f"seed {seed}")
    plt.xlabel("training epoch")
    plt.ylabel("training macro-F1")
    plt.title(f"Final model of the {which.upper()} choice (B={B}, {act}): training F1 per epoch", fontsize=10)
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "train_f1.png", dpi=150)
    plt.close()
    print(json.dumps(metrics, indent=1))
    return metrics


# ---------------------------------------------------------------- command line

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("data", help="build the four data files from the Assignment 3 data")
    p.add_argument("--src", default="../HW3/Assignment3-data")
    p = sub.add_parser("table", help="train every configuration (or a subset) and store the objective")
    p.add_argument("--k", type=int, nargs="*", default=list(range(128)))
    p.add_argument("--seeds", type=int, nargs="*", default=[0])
    p.add_argument("--procs", type=int, default=12)
    p = sub.add_parser("ga", help="Genetic Algorithm on the real objective")
    for name, value in GA.items():
        if name != "shift":
            p.add_argument(f"--{name}", type=type(value), default=value)
    p.add_argument("--raw", action="store_true", help="roulette on the raw fitness instead of fitness minus the minimum")
    p.add_argument("--out", default="ga")
    p = sub.add_parser("bo", help="Bayesian Optimization on the real objective")
    for name, value in BO.items():
        p.add_argument(f"--{name}", type=type(value), default=value)
    p.add_argument("--out", default="bo")
    p = sub.add_parser("final", help="retrain a tuner's choice on train + validation and evaluate on the test data")
    p.add_argument("which", choices=("ga", "bo"))
    a = ap.parse_args()
    if a.cmd == "data":
        build_data(a.src)
    elif a.cmd == "table":
        table(a.k, a.seeds, procs=a.procs)
    elif a.cmd == "ga":
        run_ga(a.out, {**{name: getattr(a, name) for name in GA if name != "shift"}, "shift": not a.raw})
    elif a.cmd == "bo":
        run_bo(a.out, {name: getattr(a, name) for name in BO})
    elif a.cmd == "final":
        final(a.which)


if __name__ == "__main__":
    main()
