"""Edge-case checks and validation experiments for automl.py.

    python validate.py ops     # data, objective, GA operators, BO wrapper: synthetic inputs and tiny trainings
    python validate.py mutants # injects 15 bugs into automl.py, one at a time, and expects the ops checks to FAIL
    python validate.py runs    # reads the tuner runs and the exhaustive table (run the README commands first)

Every check prints PASS or FAIL with its observed value and is saved to results/validation_<group>.json.
The expected values were written down before the checks first ran (report/working_log.md).
"""
import collections
import contextlib
import csv
import hashlib
import inspect
import io
import itertools
import json
import math
import re
import shutil
import sys
import tempfile
import types
import warnings
from multiprocessing import get_context
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

import automl as A

warnings.filterwarnings("ignore", message="Non-float parameters are experimental")  # known notice of bayes_opt

RESULTS, DATA = A.RESULTS, A.DATA  # the real folders; some checks point automl at scratch folders
ROWS = []


def check(name, what, expected, observed, ok):
    ROWS.append(dict(name=name, what=what, expected=expected, observed=observed, result="PASS" if ok else "FAIL"))
    print(f"{ROWS[-1]['result']}  {name}: {observed}", flush=True)


def finish(group):
    (RESULTS / f"validation_{group}.json").write_text(json.dumps(ROWS, indent=1))
    fails = [r["name"] for r in ROWS if r["result"] == "FAIL"]
    print(f"\n{len(ROWS) - len(fails)}/{len(ROWS)} PASS" + (f"; FAIL: {', '.join(fails)}" if fails else ""))
    sys.exit(1 if fails else 0)


def scratch():
    """Point the store and every output at an empty temporary folder, so a check never touches results/."""
    A.RESULTS = Path(tempfile.mkdtemp(prefix="automl_results_"))
    return A.RESULTS


def sd4(n, p):
    """Four binomial standard deviations of a count."""
    return 4 * math.sqrt(n * p * (1 - p))


def synthetic(peak):
    """Objective with one known maximum: 1 at (k = peak, tanh)."""
    return lambda k, act: 1 - ((k - peak) / 127) ** 2 - 0.05 * (act != "tanh")


def counted(f):
    """Wrap an objective so that g.calls counts its evaluations."""
    def g(k, act):
        g.calls += 1
        return f(k, act)
    g.calls = 0
    return g


def batches(x, y, B):
    """Sample ids of every training batch of one epoch, read by a hook on the model's input (pixel 0 carries the id)."""
    seen, n = [], len(x)
    xi = x.clone()
    xi[:, 0] = torch.arange(n) / n
    make = A.make_model

    def probe(act, seed):
        model = make(act, seed)
        model.register_forward_pre_hook(
            lambda mod, inp: seen.append((inp[0][:, 0] * n).round().long()) if torch.is_grad_enabled() else None)
        return model

    A.make_model = probe
    try:
        A.train(xi, y, B, "relu", 0, 0.1, 1)
    finally:
        A.make_model = make
    return seen


# ---------------------------------------------------------------- ops: data and objective

def ops_data():
    x, y = A.load("train")
    tr, va = A.split(len(x))

    vals, counts = torch.unique(x, return_counts=True)
    ink, real = x.numpy(), A.DATA
    variants = dict(white_float=1 - ink, black_float=ink, white_uint8=np.rint((1 - ink) * 255).astype(np.uint8),
                    black_28x28=ink.reshape(-1, 28, 28))
    diffs = {}
    A.DATA = Path(tempfile.mkdtemp(prefix="automl_data_"))
    try:
        np.save(A.DATA / "train_y.npy", y.numpy())
        for name, arr in variants.items():
            np.save(A.DATA / "train_X.npy", arr)
            diffs[name] = float((A.load("train")[0] - x).abs().max())
    finally:
        shutil.rmtree(A.DATA)
        A.DATA = real
    mode, mean = float(vals[counts.argmax()]), float(x.mean())
    check("data_polarity", "loaded images have ink high; four source formats load to the same tensor",
          "most frequent pixel 0, mean < 0.5, max abs diff <= 1e-6 for every format",
          f"most frequent pixel {mode}, mean {mean:.4f}, max abs diff per format {diffs}",
          mode == 0 and mean < 0.5 and max(diffs.values()) <= 1e-6)

    tr2, va2 = A.split(len(x))
    classes = (len(set(y[tr].tolist())), len(set(y[va].tolist())))
    check("split", "80/20 split of the 9,517 training samples",
          "7614 / 1903, overlap 0, union = all, same on a second call, 10 classes in both parts",
          f"{len(tr)} / {len(va)}, overlap {len(set(tr.tolist()) & set(va.tolist()))}, "
          f"union = all: {sorted(tr.tolist() + va.tolist()) == list(range(len(x)))}, "
          f"same on a second call: {torch.equal(tr, tr2) and torch.equal(va, va2)}, classes {classes}",
          (len(tr), len(va)) == (7614, 1903) and not set(tr.tolist()) & set(va.tolist())
          and sorted(tr.tolist() + va.tolist()) == list(range(len(x))) and torch.equal(tr, tr2) and classes == (10, 10))

    xt, _ = A.load("test")  # used only to count copies; no model sees it here
    digest = lambda rows: [hashlib.sha1(r.numpy().tobytes()).hexdigest() for r in rows]
    train_part = set(digest(x[tr]))
    test_copies = sum(h in set(digest(x)) for h in digest(xt))
    val_copies = sum(h in train_part for h in digest(x[va]))
    check("data_duplicates", "exact copies of training images in the test file and in the validation part",
          "5 test images (0.48%) and 9 validation images (0.47%), as measured when the data was built",
          f"{test_copies} of {len(xt)} test images, {val_copies} of {len(va)} validation images",
          (test_copies, val_copies) == (5, 9))


def ops_objective():
    x, y = A.load("train")
    tr, va = A.split(len(x))
    xtr, ytr, xva, yva = x[tr], y[tr], x[va], y[va]
    sk = lambda t, p, labels: f1_score(t.numpy(), p.numpy(), average="macro", labels=labels, zero_division=0)

    model = A.train(xtr, ytr, 64, "relu", 0, 0.1, 3)["model"]
    with torch.no_grad():
        pred = model(xva).argmax(1)
    ours, ref = A.macro_f1(yva, pred), sk(yva, pred, list(range(10)))
    check("f1_reference", "macro-F1 of a 3-epoch model on the validation part against scikit-learn",
          "equal within 1e-12", f"ours {ours!r}, scikit-learn {ref!r}, diff {abs(ours - ref):.1e}", abs(ours - ref) <= 1e-12)

    p = int((yva == 1).sum()) / len(yva)  # exact share in float64 (a float32 mean is only good to 1e-8)
    const = A.macro_f1(yva, torch.ones_like(yva))
    check("f1_constant", "macro-F1 of a predictor that always answers class 1",
          "(2p/(1+p))/10 with p = 230/1903, i.e. 0.0215659, within 1e-12",
          f"p {p:.6f}, ours {const:.7f}, closed form {2 * p / (1 + p) / 10:.7f}, scikit-learn "
          f"{sk(yva, torch.ones_like(yva), list(range(10))):.7f}",
          abs(const - 2 * p / (1 + p) / 10) <= 1e-12 and abs(const - sk(yva, torch.ones_like(yva), list(range(10)))) <= 1e-12)

    t9 = torch.arange(9).repeat(5)
    absent = A.macro_f1(t9, t9)
    check("f1_absent_class", "class 9 is in neither the labels nor the (perfect) predictions",
          "0.9 exactly: the absent class contributes 0 to a mean over ten classes; equal to scikit-learn",
          f"ours {absent!r}, scikit-learn {sk(t9, t9, list(range(10)))!r}",
          abs(absent - 0.9) <= 1e-12 and abs(absent - sk(t9, t9, list(range(10)))) <= 1e-12)

    t2, p2 = torch.tensor([0] * 90 + [1] * 10), torch.zeros(100, dtype=torch.long)
    acc, f2 = float((t2 == p2).float().mean()), A.macro_f1(t2, p2, n_classes=2)
    check("f1_not_accuracy", "90 samples of class 0 and 10 of class 1, all predicted 0",
          "accuracy 0.9, two-class macro-F1 0.4737", f"accuracy {acc:.4f}, macro-F1 {f2:.4f}",
          abs(acc - 0.9) < 1e-6 and abs(f2 - (180 / 190) / 2) <= 1e-12)

    xs, ys = xtr[:50], ytr[:50]
    m0 = A.make_model("tanh", 0)
    for _ in range(2):  # two plain steps by hand; with momentum the second one would differ
        grads = torch.autograd.grad(F.cross_entropy(m0(xs), ys), list(m0.parameters()))
        with torch.no_grad():
            for w, g in zip(m0.parameters(), grads):
                w -= 0.1 * g
    got = A.train(xs, ys, 64, "tanh", 0, 0.1, 2)["model"]
    with torch.no_grad():
        diff = max(float((w - v).abs().max()) for w, v in zip(m0.parameters(), got.parameters()))
    check("sgd_step", "two epochs with B >= n against two hand-made steps w - lr * gradient of the mean cross-entropy",
          "max abs weight difference <= 1e-6", f"{diff:.2e}", diff <= 1e-6)

    seen = batches(xtr, ytr, 23)
    sizes = [len(b) for b in seen]
    once = sorted(torch.cat(seen).tolist()) == list(range(len(xtr)))
    check("batch_of_one", "batches of one epoch at B = 23 on the 7,614 training samples",
          "332 batches: 331 of size 23 and a last one of size 1; every sample exactly once",
          f"{len(sizes)} batches, sizes {dict(collections.Counter(sizes))}, last {sizes[-1]}, every sample once: {once}",
          len(sizes) == 332 and sizes[:-1] == [23] * 331 and sizes[-1] == 1 and once)

    seen = batches(xs, ys, 64)
    check("batch_larger_than_data", "batches of one epoch at B = 64 on 50 samples", "1 batch of 50",
          f"{len(seen)} batch(es) of size {[len(b) for b in seen]}", [len(b) for b in seen] == [50])

    models = {a: A.make_model(a, 0) for a in A.ACTS}
    with torch.no_grad():
        hid = {a: m[:2](xva) for a, m in models.items()}
    rng_ok = (float(hid["relu"].min()) == 0 and float(hid["relu"].max()) > 0
              and 0 < float(hid["sigmoid"].min()) and float(hid["sigmoid"].max()) < 1
              and -1 < float(hid["tanh"].min()) and float(hid["tanh"].max()) < 1)
    same = all(torch.equal(p, q) for a in A.ACTS[1:] for p, q in zip(models["relu"].parameters(), models[a].parameters()))
    try:
        A.make_model("gelu", 0)
        named = "no error"
    except ValueError as e:
        named = str(e)
    check("activations", "hidden outputs per activation, equal initial weights, and an unknown activation",
          "relu in [0, inf) with min exactly 0, sigmoid inside (0, 1), tanh inside (-1, 1); weights bit-equal; "
          "ValueError naming 'gelu'",
          f"ranges {({a: (round(float(h.min()), 4), round(float(h.max()), 4)) for a, h in hid.items()})}, "
          f"weights bit-equal: {same}, error: {named}", rng_ok and same and "gelu" in named)

    cfg3 = dict(A.TRAIN, max_epochs=3)
    h1, h2 = (A.train(xtr, ytr, 130, "tanh", 0, 0.1, 3, val=(xva, yva), patience=10)["hist"] for _ in range(2))
    main = A.evaluate(130, "tanh", 0, cfg3)["val_f1"]
    with get_context("spawn").Pool(1) as pool:  # spawn: autograd does not survive a fork
        worker = pool.apply(A.evaluate, (130, "tanh", 0, cfg3))["val_f1"]
    other = A.evaluate(130, "tanh", 1, cfg3)["val_f1"]
    check("determinism", "the same configuration trained twice, and once more in a worker process",
          "identical histories; bit-identical objective in the worker; a different value for seed 1",
          f"histories identical: {h1 == h2}, main {main!r}, worker {worker!r}, seed 1 {other!r}",
          h1 == h2 and main == worker and main != other)

    scratch()
    f = A.make_objective(cfg3)
    v1, v2 = f(64, "relu"), f(64, "relu")
    g = A.make_objective(cfg3)
    v3 = g(64, "relu")
    h = A.make_objective(dict(cfg3, max_epochs=2))
    h(64, "relu")
    with open(A.RESULTS / "evals.csv", "a") as fh:
        fh.write("16,relu,0,0.1,10")  # a line cut short, as an interrupted run would leave it
    cut_rows = len(A.read_store())
    A.append_store(A.evaluate(16, "relu", 0, cfg3))
    check("store", "repeated configuration, re-read store, changed epoch cap, and a line cut short",
          "trainings 1 / 0 / 1; the three values bit-identical; 2 rows readable with the cut line, 3 after the next append",
          f"trainings {f.trained} / {g.trained} / {h.trained}; identical: {v1 == v2 == v3}; rows {cut_rows} then "
          f"{len(A.read_store())}",
          (f.trained, g.trained, h.trained) == (1, 0, 1) and v1 == v2 == v3 and cut_rows == 2 and len(A.read_store()) == 3)
    shutil.rmtree(A.RESULTS)
    A.RESULTS = RESULTS

    r = A.evaluate(1024, "sigmoid", 0, dict(A.TRAIN, max_epochs=2))
    check("cap_flag", "a run stopped by an epoch cap of 2", "2 epochs, converged False, a finite objective",
          f"epochs {r['epochs']}, converged {r['converged']}, objective {r['val_f1']:.4f}",
          r["epochs"] == 2 and r["converged"] is False and math.isfinite(r["val_f1"]))

    r = A.evaluate(64, "relu", 0, dict(A.TRAIN, lr=1e30))
    check("diverged", "relu trained with lr = 1e30", "objective exactly 0.0, diverged True",
          f"objective {r['val_f1']!r}, diverged {r['diverged']}, epochs {r['epochs']}",
          r["val_f1"] == 0.0 and r["diverged"] is True)

    scratch()
    A.append_store(dict(r, lr=A.TRAIN["lr"]))  # a store in which the tuner's choice is that diverged run
    (A.RESULTS / "ga").mkdir()
    (A.RESULTS / "ga" / "summary.json").write_text(json.dumps(dict(chosen=dict(B=64, act="relu"))))
    try:
        A.final("ga")
        stopped = "no error"
    except SystemExit as e:
        stopped = str(e)
    except Exception as e:
        stopped = type(e).__name__
    wrote = (A.RESULTS / "final_ga").exists()
    shutil.rmtree(A.RESULTS)
    A.RESULTS = RESULTS
    check("final_diverged", "the final fit when the tuner's choice is a configuration that diverged during tuning",
          "it stops with a message that names the diverged choice; no traceback and no output folder",
          f"{stopped!r}; output folder written: {wrote}", "diverged" in stopped and "B=64" in stopped and not wrote)

    cfg = dict(A.TRAIN, max_epochs=600)
    hist = A.train(xtr, ytr, 64, "relu", 0, cfg["lr"], cfg["max_epochs"], val=(xva, yva), patience=cfg["patience"])["hist"]
    lowest = min(range(len(hist)), key=lambda i: hist[i]["val_loss"]) + 1  # epoch of the lowest validation loss
    wait = math.ceil(cfg["patience"] / math.ceil(len(xtr) / 64))  # 10,000 updates at 119 updates per epoch = 85 epochs
    r = A.evaluate(64, "relu", 0, cfg)
    check("convergence_rule", "where training stops and where the objective is read (B = 64, relu, trained to convergence)",
          "training ends exactly 85 epochs (the first whole number of epochs that holds 10,000 updates) after the epoch of "
          "the lowest validation loss, and the objective is the validation macro-F1 of that epoch",
          f"lowest validation loss at epoch {lowest} of {len(hist)} (wait {wait} epochs); evaluate: best epoch "
          f"{r['best_epoch']}, epochs {r['epochs']}, objective {r['val_f1']:.4f}; F1 at the lowest-loss epoch "
          f"{hist[lowest - 1]['val_f1']:.4f}, at the last epoch {hist[-1]['val_f1']:.4f}",
          wait == 85 and len(hist) == lowest + wait and (r["best_epoch"], r["epochs"]) == (lowest, len(hist))
          and r["val_f1"] == hist[lowest - 1]["val_f1"] and r["converged"])


# ---------------------------------------------------------------- ops: Genetic Algorithm

def ops_ga():
    rng = np.random.default_rng(0)
    within = lambda counts, n, ps: all(abs(c - n * p) <= sd4(n, p) for c, p in zip(counts, ps))

    chroms = [bits + (a,) for bits in itertools.product((0, 1), repeat=7) for a in range(3)]
    dec = [A.decode(c) for c in chroms]
    two = sorted(b for b, c in collections.Counter(A.BATCH).items() if c > 1)
    example = A.decode((0, 0, 1, 0, 1, 0, 1, 2))
    check("chromosomes", "all 384 chromosomes decoded; ends of the batch-size range; one worked example",
          "all in the search space; 128 indices and 3 activations occur; 0000000 -> 16, 1111111 -> 1024; "
          "BATCH never decreases; two codes for [17, 18, 19, 21, 24]; 0010101-tanh -> k 21, B 32, tanh",
          f"{len(dec)} chromosomes, {len({k for k, _ in dec})} indices, {len({a for _, a in dec})} activations, "
          f"ends {A.BATCH[A.decode((0,) * 8)[0]]} and {A.BATCH[A.decode((1,) * 7 + (0,))[0]]}, "
          f"distinct batch sizes {len(set(A.BATCH))}, two codes for {two}, example -> k {example[0]}, "
          f"B {A.BATCH[example[0]]}, {example[1]}",
          {k for k, _ in dec} == set(range(128)) and {a for _, a in dec} == set(A.ACTS) and example == (21, "tanh")
          and A.BATCH[21] == 32
          and A.BATCH[A.decode((0,) * 8)[0]] == 16 and A.BATCH[A.decode((1,) * 7 + (0,))[0]] == 1024
          and A.BATCH == sorted(A.BATCH) and min(A.BATCH) == 16 and max(A.BATCH) == 1024 and two == [17, 18, 19, 21, 24])

    n = 200_000
    c = np.bincount(A.roulette([1, 2, 3, 4], rng, n), minlength=4)
    check("roulette_frequencies", "200,000 parents drawn with weights 1, 2, 3, 4",
          "counts within 4 SD of 20000 / 40000 / 60000 / 80000", f"counts {c.tolist()}", within(c, n, (.1, .2, .3, .4)))

    n = 100_000
    c = np.bincount(A.roulette([0, 1, 0, 3, 0], rng, n), minlength=5)
    check("roulette_zero_weight", "100,000 parents drawn with weights 0, 1, 0, 3, 0",
          "indices 0, 2, 4 drawn exactly 0 times; index 1 within 4 SD of 25000", f"counts {c.tolist()}",
          c[0] == c[2] == c[4] == 0 and abs(c[1] - 25000) <= sd4(n, .25))

    c1 = np.bincount(A.roulette([0.7] * 5, rng, n), minlength=5)
    c2 = np.bincount(A.roulette([0.0] * 5, rng, n), minlength=5)
    check("roulette_equal", "100,000 parents drawn with five equal weights, and with five zero weights",
          "every count within 4 SD of 20000 (506)", f"equal {c1.tolist()}, all zero {c2.tolist()}",
          within(c1, n, [.2] * 5) and within(c2, n, [.2] * 5))

    class Top:  # a generator whose random() returns the largest value below 1
        def random(self, n):
            return np.full(n, 1 - 2.0 ** -53)

    bad = 0
    for _ in range(10_000):
        w = np.concatenate([rng.random(rng.integers(1, 12)) + 1e-9, np.zeros(rng.integers(1, 4))])
        bad += int(A.roulette(w, Top(), 1)[0]) != np.flatnonzero(w)[-1]
    tiny = set(A.roulette([5e-324, 0.0], rng, 1000).tolist())  # r * total rounds up to the total for r > 0.5
    check("roulette_wheel_end", "10,000 weight vectors with trailing zeros, drawn at the largest random number 1 - 2^-53; "
          "and 1,000 draws with the weights [5e-324, 0]",
          "the last positive-weight individual every time", f"{bad} wrong draws of 10000; indices drawn for the tiny weight: "
          f"{sorted(tiny)}", bad == 0 and tiny == {0})

    raised = []
    for w in ([1, float("nan")], [1, -1], [1, float("inf")], [1e308, 1e308]):
        try:
            with np.errstate(over="ignore"):
                A.roulette(w, rng, 1)
        except ValueError:
            raised.append(True)
    check("roulette_invalid", "weights containing NaN, a negative value or infinity, and weights whose sum overflows",
          "ValueError four times", f"{len(raised)} of 4 raised ValueError", len(raised) == 4)

    fit, n = np.array([0.95, 0.96, 0.97, 0.98]), 200_000
    cs = np.bincount(A.roulette(fit - fit.min(), rng, n), minlength=4)
    cr = np.bincount(A.roulette(fit, rng, n), minlength=4)
    check("roulette_close_fitness", "fitness 0.95, 0.96, 0.97, 0.98 with shifted and with raw weights",
          "shifted: shares 0, 1/6, 1/3, 1/2 (first exactly 0); raw: every share within [0.246, 0.254]",
          f"shifted {np.round(cs / n, 4).tolist()}, raw {np.round(cr / n, 4).tolist()}",
          cs[0] == 0 and within(cs[1:], n, (1 / 6, 1 / 3, 1 / 2)) and within(cr, n, fit / fit.sum()))

    a, b = (0,) * 8, (1,) * 7 + (2,)
    cuts, form = collections.Counter(), True
    for _ in range(70_000):
        k1, k2 = A.crossover(a, b, rng)
        cut = next(i for i in range(9) if i == 8 or k1[i] != a[i])  # number of leading genes taken from a
        form &= k1 == a[:cut] + b[cut:] and k2 == b[:cut] + a[cut:]
        cuts[cut] += 1
    check("crossover_form", "70,000 crossovers of 0000000-relu with 1111111-tanh",
          "child 1 = a[:cut] + b[cut:], child 2 the complement; cut in 1..7, each count within 4 SD of 10000 (370)",
          f"form correct: {form}; cut counts {dict(sorted(cuts.items()))}",
          form and sorted(cuts) == list(range(1, 8)) and within(cuts.values(), 70_000, [1 / 7] * 7))

    rand = lambda: tuple(rng.integers(0, 2, 7).tolist()) + (int(rng.integers(0, 3)),)
    conserved = True
    for _ in range(10_000):
        p, q = rand(), rand()
        k1, k2 = A.crossover(p, q, rng)
        conserved &= all(sorted((k1[i], k2[i])) == sorted((p[i], q[i])) for i in range(8))
    check("crossover_conserves", "10,000 random parent pairs", "at every position the children hold the parents' genes",
          f"conserved: {conserved}", conserved)

    ident = all(A.crossover(p, p, rng) == (p, p) for p in (rand() for _ in range(1000)))
    check("crossover_identical", "1,000 chromosomes crossed with themselves", "both children equal the parent",
          f"all equal: {ident}", ident)

    c0, m = (0, 1, 0, 1, 0, 1, 0, 1), 300_000
    flips, acts = 0, collections.Counter()
    for _ in range(m):
        k1 = A.mutate(c0, 1 / 8, rng)
        flips += sum(x != y for x, y in zip(k1[:7], c0[:7]))
        acts[k1[7]] += 1
    changed = m - acts[1]
    none = all(A.mutate(c0, 0, rng) == c0 for _ in range(1000))
    every = all(all(x != y for x, y in zip(A.mutate(c0, 1, rng), c0)) for _ in range(1000))
    check("mutation_rate", "300,000 chromosomes mutated with pm = 1/8; pm = 0; pm = 1",
          "bit flips within 4 SD of 262500 (1917); changed activation genes within 4 SD of 37500 (725), each other "
          "value half of them; pm = 0 changes nothing; pm = 1 changes every gene",
          f"bit flips {flips}, changed activation genes {changed} (to relu {acts[0]}, to tanh {acts[2]}), "
          f"pm=0 unchanged: {none}, pm=1 all changed: {every}",
          abs(flips - 7 * m / 8) <= sd4(7 * m, 1 / 8) and abs(changed - m / 8) <= sd4(m, 1 / 8)
          and abs(acts[0] - changed / 2) <= sd4(changed, .5) and none and every)

    order = itertools.count()
    rows = A.ga(lambda k, act: 1 - 0.01 * next(order), 12, 6, 1, 0.9, 1 / 8, True, 0)
    gen1 = sorted(r["id"] for r in rows if r["generation"] == 1)
    best0 = max(r["fitness"] for r in rows if r["generation"] == 0)
    best1 = max(r["fitness"] for r in rows if r["generation"] == 1)
    check("age_oldest_best", "the 6 oldest of 12 individuals are the 6 fittest; one generation with 6 children",
          "generation 1 = ids 6..17: none of ids 0-5 remains, although they were the best",
          f"generation 1 ids {gen1}; highest fitness fell from {best0:.2f} to {best1:.2f}",
          gen1 == list(range(6, 18)) and best1 < best0)

    rows = A.ga(synthetic(40), **A.GA)
    life = collections.Counter(r["id"] for r in rows)
    born = {r["id"]: r["born"] for r in rows}
    sizes = collections.Counter(r["generation"] for r in rows)
    want = lambda i: 1 if i < 6 or born[i] == 12 else 2
    check("age_lifespan", "N = 12, 6 children per generation, 12 generations",
          "population 12 in all 13 generations; ids 0-5 live 1 generation, ids 6-11 and children of generations "
          "1-11 live 2, children of generation 12 live 1; ages never above 1",
          f"population sizes {sorted(set(sizes.values()))} over {len(sizes)} generations; lifespans "
          f"{dict(sorted(collections.Counter(life.values()).items()))}; max age {max(r['age'] for r in rows)}",
          set(sizes.values()) == {12} and len(sizes) == 13 and all(life[i] == want(i) for i in life)
          and max(r["age"] for r in rows) == 1)

    f, named = counted(synthetic(40)), []
    for name, bad_value in (("N", 1), ("n_children", 0), ("n_children", 13), ("generations", -1), ("pc", 1.5), ("pm", -0.1),
                            ("N", 12.0), ("n_children", 6.0), ("generations", 12.0)):
        try:
            A.ga(f, **dict(A.GA, **{name: bad_value}))
        except ValueError as e:
            named.append(name in str(e))
    zero = A.ga(synthetic(40), **dict(A.GA, generations=0))
    odd = counted(synthetic(40))
    odd_rows = A.ga(odd, **dict(A.GA, n_children=5))
    odd_new = {sum(r["age"] == 0 for r in odd_rows if r["generation"] == g) for g in range(1, 13)}
    check("ga_parameters", "nine invalid parameter values (three of them not whole numbers); zero generations; an odd "
          "number of children",
          "nine ValueErrors naming the parameter with 0 objective calls; 12 rows and the best of the initial population; "
          "5 new individuals per generation and exactly 72 objective calls",
          f"{sum(named)} of 9 named errors, {f.calls} objective calls; zero generations: {len(zero)} rows, result is "
          f"the initial best: {A.ga_result(zero)[0]['fitness'] == max(r['fitness'] for r in zero)}; odd: new per "
          f"generation {sorted(odd_new)}, {odd.calls} calls",
          len(named) == 9 and all(named) and f.calls == 0 and len(zero) == 12
          and A.ga_result(zero)[0]["fitness"] == max(r["fitness"] for r in zero) and odd_new == {5} and odd.calls == 72)

    rows = A.ga(synthetic(40), **dict(A.GA, pc=0.0, pm=0.0, generations=30))
    gens = [{r["chrom"] for r in rows if r["generation"] == g} for g in range(31)]
    check("ga_selection_only", "crossover and mutation off, 30 generations",
          "every chromosome is in the initial population; the number of distinct chromosomes never rises",
          f"new chromosomes: {sum(len(g - gens[0]) for g in gens)}; distinct per generation {[len(g) for g in gens]}",
          all(g <= gens[0] for g in gens) and all(len(q) <= len(p) for p, q in zip(gens, gens[1:])))

    broken = fixed_seen = 0
    for seed in range(20):
        rows = A.ga(synthetic(40), **dict(A.GA, pc=1.0, pm=0.0, generations=30, seed=seed))
        for pos in range(8):
            vals = [{r["chrom"][pos] for r in rows if r["generation"] == g} for g in range(31)]
            first = next((g for g, v in enumerate(vals) if len(v) == 1), None)
            if first is not None:
                fixed_seen += 1
                broken += any(v != vals[first] for v in vals[first:])
    check("ga_no_mutation", "mutation off, crossover always, 30 generations, 20 seeds",
          "a gene on which the whole population agrees keeps that value in every later generation",
          f"{fixed_seen} genes became fixed, {broken} of them changed afterwards", fixed_seen > 0 and broken == 0)

    def worst_parents(shift):
        count = 0
        for seed in range(20):
            rows = A.ga(synthetic(40), **dict(A.GA, shift=shift, seed=seed))
            for g in range(1, 13):
                prev = {r["id"]: r["fitness"] for r in rows if r["generation"] == g - 1}
                if len(set(prev.values())) > 1:
                    worst = {str(i) for i, v in prev.items() if v == min(prev.values())}
                    count += sum(bool(worst & set(r["parents"].split("+"))) for r in rows
                                 if r["generation"] == g and r["age"] == 0)
        return count

    ws, wr = worst_parents(True), worst_parents(False)
    check("ga_shift_excludes_worst", "children whose parent had the lowest fitness of its generation, 20 seeds",
          "0 with shifted weights; at least 1 with raw weights", f"shifted {ws}, raw {wr} (of 1440 children each)",
          ws == 0 and wr > 0)

    bit_share, act_share = [], []
    for seed in range(200):
        last = [r for r in A.ga(lambda k, act: 0.5, **dict(A.GA, seed=seed)) if r["generation"] == 12]
        bit_share.append(np.mean([r["chrom"][:7] for r in last], axis=0))
        act_share.append([np.mean([r["act"] == a for r in last]) for a in A.ACTS])
    bit_share, act_share = np.array(bit_share), np.array(act_share)
    zb = (bit_share.mean(0) - 0.5) / (bit_share.std(0, ddof=1) / math.sqrt(200))
    za = (act_share.mean(0) - 1 / 3) / (act_share.std(0, ddof=1) / math.sqrt(200))
    check("ga_flat_fitness", "constant objective, default settings, 200 seeds: gene frequencies in the last generation",
          "share of 1-bits at each position within 4 SE of 0.5; each activation within 4 SE of 1/3",
          f"1-bit shares {np.round(bit_share.mean(0), 3).tolist()} (z {np.round(zb, 2).tolist()}); activation shares "
          f"{np.round(act_share.mean(0), 3).tolist()} (z {np.round(za, 2).tolist()})",
          bool(np.all(np.abs(zb) <= 4) and np.all(np.abs(za) <= 4)))

    rows = A.ga(lambda k, act: 0.0, **A.GA)
    res = A.ga_result(rows)[0]
    check("ga_all_zero", "an objective that is always 0, as if every training had diverged",
          "the run completes; the result is an individual of the last generation with fitness 0",
          f"{len(rows)} rows; result generation {res['generation']}, fitness {res['fitness']}",
          len(rows) == 156 and res["generation"] == 12 and res["fitness"] == 0.0)

    vals = [A.ga_result(A.ga(synthetic(40), **dict(A.GA, seed=s)))[0]["fitness"] for s in range(100)]
    hits = sum(v >= 0.98 for v in vals)
    check("ga_known_optimum", "objective with its only maximum (1.0) at k = 40 with tanh; default settings, 100 seeds",
          "result >= 0.98 in at least 80 seeds",
          f"{hits} of 100 seeds; mean result {np.mean(vals):.4f}, worst {min(vals):.4f}", hits >= 80)

    strip = lambda rows: [(r["generation"], r["id"], r["chrom"], r["parents"]) for r in rows]
    r1, r2, r3 = (strip(A.ga(synthetic(40), **dict(A.GA, seed=s))) for s in (0, 0, 1))
    check("ga_deterministic", "the same seed twice, and another seed", "identical records; a different record",
          f"same seed identical: {r1 == r2}; other seed differs: {r1 != r3}", r1 == r2 and r1 != r3)


# ---------------------------------------------------------------- ops: Bayesian Optimization

def recount(rows):
    """Repeat flags derived from the rows alone: a row is a repeat iff its (B, activation) appeared in an earlier row."""
    seen, flags = set(), []
    for r in rows:
        flags.append((r["B"], r["act"]) in seen)
        seen.add((r["B"], r["act"]))
    return flags


def bo_job(args):
    """One BO run of 6 + 24 evaluations on the synthetic objective: (best value, evaluations, repeats, flags correct)."""
    peak, seed = args
    _, _, rows = A.bo(synthetic(peak), 6, 24, A.BO["alpha"], seed)
    return max(r["target"] for r in rows), len(rows), sum(r["repeat"] for r in rows), [r["repeat"] for r in rows] == recount(rows)


def ops_bo():
    us = np.sort(np.random.default_rng(0).uniform(4, 10, 100_000))
    ks = [A.to_k(u) for u in us]
    ends = [A.BATCH[A.to_k(u)] for u in (4, 5, 10, 3.9, 10.1)]
    far = max(abs(u - (4 + 6 * k / 127)) for u, k in zip(us, ks))  # distance from a draw to the code it was mapped to
    check("bo_mapping", "100,000 uniform values of log2(B) in [4, 10] mapped to the search space",
          "all 128 indices reached; k never decreases; every draw goes to the nearest code (distance at most half a "
          "step, 0.0236); 4 -> 16, 5 -> 32, 10 -> 1024; 3.9 and 10.1 clipped to 16 and 1024",
          f"{len(set(ks))} indices, monotone: {ks == sorted(ks)}, largest distance {far:.4f}, batch sizes for "
          f"(4, 5, 10, 3.9, 10.1): {ends}",
          set(ks) == set(range(128)) and ks == sorted(ks) and far <= 3 / 127 + 1e-12 and ends == [16, 32, 1024, 16, 1024])

    opt, text, rows = A.bo(synthetic(40), 6, 10, A.BO["alpha"], 0)
    kinds = {type(r["act"]).__name__ for r in rows}
    check("bo_categories", "the activation values the package passes to the objective in a 6 + 10 run",
          "every one a str among relu, sigmoid, tanh", f"types {sorted(kinds)}, values {sorted({r['act'] for r in rows})}",
          kinds == {"str"} and {r["act"] for r in rows} <= set(A.ACTS))

    lines = [ln for ln in re.sub(r"\x1b\[[0-9;]*m", "", text).splitlines() if ln.startswith("|") and "iter" not in ln]
    targets = [float(ln.split("|")[2]) for ln in lines]
    first = max(rows, key=lambda r: r["target"])
    k_max = A.to_k(opt.max["params"]["log2_B"])
    flags = [r["repeat"] for r in rows]
    check("bo_progress", "saved progress output of the 6 + 10 run against the reported result",
          "16 evaluation rows, no escape character, the largest printed target is the result's target cut to 7 "
          "decimals, the result is the first row with the highest target, and the repeat flags equal a recount",
          f"{len(lines)} rows, escape characters: {text.count(chr(27))}, largest printed target {max(targets)}, result "
          f"target {opt.max['target']:.6f}, result (k {k_max}, {opt.max['params']['act']}) = first best row "
          f"(k {first['k']}, {first['act']}); repeats flagged {sum(flags)}, recounted {sum(recount(rows))}",
          len(lines) == 16 and chr(27) not in text and 0 <= opt.max["target"] - max(targets) < 1e-7
          and (k_max, opt.max["params"]["act"]) == (first["k"], first["act"]) and opt.max["target"] == first["target"]
          and flags == recount(rows))

    opt, _, rows = A.bo(synthetic(40), 3, 2, A.BO["alpha"], 0)
    before, point = len(opt.space), opt.res[0]["params"]
    with contextlib.redirect_stdout(io.StringIO()):
        opt.probe(point, lazy=False)
        opt.probe(point, lazy=False)
        added = len(opt.space) - before
        opt.maximize(init_points=0, n_iter=2)
    check("bo_exact_repeat", "the first point probed twice more on the optimizer that bo() returns, then 2 more iterations",
          "no error; 2 more points registered; 9 objective calls in total", f"registered {added} more, {len(rows)} objective calls",
          added == 2 and len(rows) == 9)

    opt, _, rows = A.bo(lambda k, act: 0.0, 6, 6, A.BO["alpha"], 0)
    check("bo_constant", "an objective that is always 0, 6 + 6 evaluations", "the run completes with result target 0",
          f"{len(rows)} evaluations, result target {opt.max['target']}", len(rows) == 12 and opt.max["target"] == 0.0)

    seq = lambda seed: [(r["k"], r["act"]) for r in A.bo(synthetic(40), 6, 10, A.BO["alpha"], seed)[2]]
    s1, s2, s3 = seq(0), seq(0), seq(1)
    check("bo_deterministic", "the same seed twice, and another seed",
          "the same sequence of evaluated configurations; a different sequence",
          f"same seed identical: {s1 == s2}; other seed differs: {s1 != s3}", s1 == s2 and s1 != s3)

    f, caught = counted(synthetic(40)), []
    scratch()
    (A.RESULTS / "evals.csv").write_text("the store\n")
    for call in (lambda: A.bo(f, 0, 5, A.BO["alpha"], 0), lambda: A.bo(f, 3, -1, A.BO["alpha"], 0),
                 lambda: A.table([-1], [0]), lambda: A.table([128], [0]),
                 lambda: A.run_ga(".", dict(A.GA)), lambda: A.run_bo("", dict(A.BO))):
        try:
            call()
            caught.append(False)
        except ValueError:
            caught.append(True)
    intact = (A.RESULTS / "evals.csv").read_text() == "the store\n" and len(list(A.RESULTS.iterdir())) == 1
    shutil.rmtree(A.RESULTS)
    A.RESULTS = RESULTS
    check("guards", "BO with 0 initial points and with -1 iterations; the table for index -1 and 128; a GA and a BO run "
          "whose output folder would be results/ itself (where the store is)",
          "six ValueErrors, 0 objective calls, and the store file untouched",
          f"{sum(caught)} of 6 raised ValueError, {f.calls} objective calls, store untouched: {intact}",
          all(caught) and f.calls == 0 and intact)


def ops_bo_pool():
    with get_context("spawn").Pool(12) as pool:
        res = pool.map(bo_job, [(peak, seed) for peak in (40, 0) for seed in range(12)])
    for name, part, where in (("bo_known_interior", res[:12], "k = 40"), ("bo_known_boundary", res[12:], "the boundary k = 0")):
        hits = sum(p[0] >= 0.99 for p in part)
        check(name, f"objective with its only maximum (1.0) at {where} with tanh; 6 + 24 evaluations, 12 seeds",
              "every run completes 30 evaluations; best >= 0.99 in at least 10 seeds; the repeat flags equal a recount",
              f"{hits} of 12 seeds; best values {[round(p[0], 4) for p in part]}; evaluations {sorted({p[1] for p in part})}; "
              f"repeated configurations per run {[p[2] for p in part]}; flags equal the recount in {sum(p[3] for p in part)} "
              "of 12 runs", hits >= 10 and {p[1] for p in part} == {30} and all(p[3] for p in part))

    real_data, real_cap = A.DATA, A.TRAIN["max_epochs"]
    A.DATA = Path(tempfile.mkdtemp(prefix="automl_data_"))
    for name in ("train_X.npy", "train_y.npy"):
        shutil.copy(real_data / name, A.DATA / name)
    scratch()
    A.TRAIN["max_epochs"] = 3
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            g = A.run_ga("ga", dict(A.GA, N=4, n_children=2, generations=2))
            b = A.run_bo("bo", dict(A.BO, init_points=2, n_iter=2))
            m = A.final("ga")
    finally:
        shutil.rmtree(A.DATA)
        shutil.rmtree(A.RESULTS)
        A.DATA, A.RESULTS, A.TRAIN["max_epochs"] = real_data, RESULTS, real_cap
    check("test_isolation", "both tuners and the final fit in a data folder that holds only the training files",
          "both tuners finish and report a choice; only the final evaluation reports that the test data is missing",
          f"GA chose (B {g['chosen']['B']}, {g['chosen']['act']}), BO chose (B {b['chosen']['B']}, {b['chosen']['act']}), "
          f"final test_f1: {m['test_f1']!r}",
          g["chosen"]["act"] in A.ACTS and b["chosen"]["act"] in A.ACTS and m["test_f1"] == "test data missing")


# ---------------------------------------------------------------- mutants: would the checks notice a bug?

MUTANTS = [  # (bug, function of automl.py, original text, mutated text, section of ops to re-run, rows that must FAIL)
    ("white-background images are not inverted", "load", "x = 1 - x", "x = x", ops_data, ["data_polarity"]),
    ("validation samples leak into the training part", "split", "perm[n // 5:], perm[:n // 5]", "perm, perm[:n // 5]",
     ops_data, ["split"]),
    ("macro-F1 replaced by accuracy", "macro_f1", "return float(torch.where(", "return float((y == p).double().mean()) if "
     "True else float(torch.where(", ops_objective, ["f1_not_accuracy", "f1_constant"]),
    ("SGD with momentum 0.9", "train", "torch.optim.SGD(model.parameters(), lr=lr)",
     "torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)", ops_objective, ["sgd_step"]),
    ("the last partial batch is dropped", "train", "for i in range(0, len(x), B):", "for i in range(0, len(x) - B + 1, B):",
     ops_objective, ["batch_of_one", "batch_larger_than_data"]),
    ("patience off by one", "train", "elif epoch - best_epoch >= wait:", "elif epoch - best_epoch > wait:",
     ops_objective, ["convergence_rule"]),
    ("objective read at the last epoch, not the best", "evaluate", 'r["hist"][r["best_epoch"] - 1]["val_f1"]',
     'r["hist"][-1]["val_f1"]', ops_objective, ["convergence_rule"]),
    ("chromosome bits read lowest first", "decode", "map(str, chrom[:7])", "map(str, chrom[6::-1])", ops_ga, ["chromosomes"]),
    ("roulette draws uniformly, ignoring the weights", "roulette",
     'return np.minimum(np.searchsorted(cum, rng.random(n) * cum[-1], side="right"), np.flatnonzero(w)[-1])',
     'return np.searchsorted(np.arange(1.0, len(w) + 1), rng.random(n) * len(w), side="right")', ops_ga,
     ["roulette_frequencies", "roulette_zero_weight"]),
    ("roulette without the limit at the end of the wheel", "roulette",
     'return np.minimum(np.searchsorted(cum, rng.random(n) * cum[-1], side="right"), np.flatnonzero(w)[-1])',
     'return np.searchsorted(cum, rng.random(n) * cum[-1], side="right")', ops_ga, ["roulette_wheel_end"]),
    ("crossover cut drawn from 0..8", "crossover", "rng.integers(1, len(a))", "rng.integers(0, len(a) + 1)", ops_ga,
     ["crossover_form"]),
    ("the activation gene always mutates to the next value", "mutate", "(c[7] + int(rng.integers(1, 3))) % 3",
     "(c[7] + 1) % 3", ops_ga, ["mutation_rate"]),
    ("roulette weights never shifted", "ga", "w = fit - fit.min() if shift else fit", "w = fit", ops_ga,
     ["ga_shift_excludes_worst"]),
    ("replacement by fitness instead of by age", "ga", "pop = pop[n_children:] + children",
     "pop = sorted(pop, key=lambda ind: ind['fitness'])[n_children:] + children", ops_ga, ["age_oldest_best"]),
    ("suggestions mapped with floor instead of nearest", "to_k", "+ 0.5)", ")", ops_bo, ["bo_mapping"]),
    ("exact repeats not registered", "optimizer", "allow_duplicate_points=True", "allow_duplicate_points=False", ops_bo,
     ["bo_exact_repeat"]),
    ("repeat flag never set", "bo", "repeat=(BATCH[k], act) in seen", "repeat=False", ops_bo, ["bo_progress"]),
    ("color codes left in the progress output", "bo", 'return opt, re.sub(r"\\x1b\\[[0-9;]*m", "", buf.getvalue()), rows',
     "return opt, buf.getvalue(), rows", ops_bo, ["bo_progress"]),
]


def mutants():
    """Re-define one function of automl.py with a bug, re-run the checks that should notice, and restore it."""
    for bug, func, old, new, section, targets in MUTANTS:
        original, source = getattr(A, func), inspect.getsource(getattr(A, func))
        assert source.count(old) == 1, (func, old)
        kept, crash = ROWS[:], ""
        ROWS.clear()
        exec(source.replace(old, new), A.__dict__)  # the function now carries the bug
        try:
            with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                section()
        except Exception as e:  # reported, but only rows that FAIL count as a detection
            crash = f"; then the section stopped with {type(e).__name__}"
        finally:
            setattr(A, func, original)
            A.DATA, A.RESULTS = DATA, RESULTS
        failed = sorted(r["name"] for r in ROWS if r["result"] == "FAIL")
        seen = f"{len(failed)} of {len(ROWS)} rows FAIL: {failed}{crash}"
        ROWS[:] = kept
        check(f"mutant: {bug}", f"`{func}` with `{old}` changed to `{new}`", f"FAIL in {targets}", seen,
              set(targets) <= set(failed))


# ---------------------------------------------------------------- runs: helpers

CONFIGS = [(B, act) for B in sorted(set(A.BATCH)) for act in A.ACTS]  # the 369 distinct configurations
COLOR = {"relu": "tab:blue", "sigmoid": "tab:orange", "tanh": "tab:green"}
N_GA, N_BO = 500, 20  # optimizer seeds per replay
ALPHAS = (1.0, 1e-6)  # GP noise term: measured in the pilot (seed SD / spread)^2, and the package default
plt = A.plt


def objective_table(seed, cfg=A.TRAIN):
    """{(B, act): store row} of one training seed."""
    tail = (seed, cfg["lr"], cfg["patience"], cfg["max_epochs"])
    return {key[:2]: row for key, row in A.read_store().items() if key[2:] == tail}


def read_csv(path, **kinds):
    with open(path, newline="") as f:
        return [{k: kinds.get(k, str)(v) for k, v in row.items()} for row in csv.DictReader(f)]


def curve(evals, top):
    """Regret after each distinct configuration, for an ordered list of ((B, act), value)."""
    seen, best, out = set(), -math.inf, []
    for cfg, value in evals:
        if cfg not in seen:
            seen.add(cfg)
            best = max(best, value)
            out.append(top - best)
    return out


def at(curves, n):
    """Regret of every run after at most n distinct trainings: a run that ended with fewer keeps its final value."""
    return np.array([c[min(n, len(c)) - 1] for c in curves])


def seed0_values(hide_max=False):
    """{(B, act): objective} of the seed-0 table. hide_max replaces the largest value by the median (boundary control)."""
    tab = {c: r["val_f1"] for c, r in objective_table(0).items()}
    if hide_max:
        tab[max(tab, key=tab.get)] = float(np.median(list(tab.values())))
    return tab


def bo_replay(args):
    """One BO run on the seed-0 table: the ordered ((B, act), value) evaluations."""
    alpha, seed, hide_max = args
    tab = seed0_values(hide_max)
    rows = A.bo(lambda k, act: tab[(A.BATCH[k], act)], A.BO["init_points"], A.BO["n_iter"], alpha, seed)[2]
    return [((r["B"], r["act"]), r["target"]) for r in rows]


def surrogate(evals, alpha):
    """The package's Gaussian process fitted to the given evaluations of the BO run.

    Returns the mean, its SD and the predictive SD on all 3 x 128 codes, and the fitted kernel length scale in log2(B).
    """
    opt = A.optimizer(None, alpha, 0)
    with contextlib.redirect_stdout(io.StringIO()):
        for r in evals:
            opt.register({"log2_B": r["log2_B"], "act": r["act"]}, r["target"])
        mu, sd = opt.predict([{"log2_B": 4 + 6 * k / 127, "act": a} for a in A.ACTS for k in range(128)], return_std=True)
    noise = alpha * np.var([r["target"] for r in evals])  # the GP's noise term in F1 units
    mu, sd = np.asarray(mu).reshape(3, 128), np.asarray(sd).reshape(3, 128)
    return mu, sd, np.sqrt(sd ** 2 + noise), float(opt._gp.kernel_.get_params()["length_scale"])


def load_runs():
    tabs = {s: objective_table(s) for s in (0, 1, 2)}
    short = {s: len(CONFIGS) - len(t) for s, t in tabs.items() if len(t) != len(CONFIGS)}
    if short:
        sys.exit(f"the table is incomplete (missing per seed: {short}); run `python automl.py table --seeds 0 1 2` first")
    f1 = {c: np.array([tabs[s][c]["val_f1"] for s in (0, 1, 2)]) for c in CONFIGS}
    # Noise model: f(c, s) = mu(c) + shift(activation of c, s) + eps(c, s). For one seed every configuration has the
    # same initial weights and the same shuffles, so a new seed moves all configurations of an activation together.
    dev = {c: v - v.mean() for c, v in f1.items()}
    shift = {a: np.mean([dev[c] for c in CONFIGS if c[1] == a], axis=0) for a in A.ACTS}
    resid = {c: dev[c] - shift[c[1]] for c in CONFIGS}
    dof = len(CONFIGS) * 2 - len(A.ACTS) * 2  # two free deviations per configuration, minus two per activation's shift
    R = types.SimpleNamespace(
        tabs=tabs, f1=f1, mean={c: float(v.mean()) for c, v in f1.items()},
        sigma=float(np.sqrt(np.mean([v.var(ddof=1) for v in f1.values()]))),  # pooled seed-to-seed SD of one configuration
        shift=shift, resid=resid, sigma_eps=float(np.sqrt(sum(float((r ** 2).sum()) for r in resid.values()) / dof)),
        top0=max(r["val_f1"] for r in tabs[0].values()),
        ga=json.loads((RESULTS / "ga" / "summary.json").read_text()),
        pop=read_csv(RESULTS / "ga" / "population.csv", generation=int, id=int, born=int, age=int, k=int, B=int, fitness=float),
        bo=json.loads((RESULTS / "bo" / "summary.json").read_text()),
        evals=read_csv(RESULTS / "bo" / "evals.csv", iter=int, log2_B=float, k=int, B=int, target=float,
                       repeat=lambda v: v == "True"),
        out={})
    R.choice = {"ga": (R.ga["chosen"]["B"], R.ga["chosen"]["act"]), "bo": (R.bo["chosen"]["B"], R.bo["chosen"]["act"])}
    # SE of the difference of two configurations' 3-seed means: the shared shift cancels inside an activation
    R.se_diff = lambda a, b: math.sqrt((2 * R.sigma_eps ** 2 + (np.var(shift[a[1]] - shift[b[1]], ddof=1) if a[1] != b[1]
                                                               else 0.0)) / 3)
    return R


# ---------------------------------------------------------------- runs: the tuner runs and the table

def runs_tuners(R):
    rows = [r for t in R.tabs.values() for r in t.values()]
    capped, diverged = sum(not r["converged"] for r in rows), sum(r["diverged"] for r in rows)
    R.out["table"] = dict(rows=len(rows), capped=capped, diverged=diverged, max_best_epoch=max(r["best_epoch"] for r in rows),
                          cpu_hours=sum(r["seconds"] for r in rows) / 3600,
                          cpu_hours_seed0=sum(r["seconds"] for r in R.tabs[0].values()) / 3600)
    check("table_complete", "the exhaustive table: 369 configurations x 3 seeds, trained to convergence",
          "1107 rows, none stopped by the epoch cap, none diverged",
          f"{len(rows)} rows, {capped} capped, {diverged} diverged, largest best epoch {R.out['table']['max_best_epoch']}, "
          f"{R.out['table']['cpu_hours']:.1f} CPU-hours", len(rows) == 3 * len(CONFIGS) and capped == 0 and diverged == 0)

    jobs = list(dict.fromkeys([R.choice["ga"], R.choice["bo"], (A.BATCH[10], "tanh"), (A.BATCH[40], "relu"), (A.BATCH[75], "sigmoid")]))
    with get_context("spawn").Pool(len(jobs)) as pool:
        fresh = pool.starmap(A.evaluate, [(B, act, 0, A.TRAIN) for B, act in jobs])
    same = [all(f[k] == R.tabs[0][c][k] for k in ("val_f1", "best_epoch", "epochs")) for c, f in zip(jobs, fresh)]
    check("stored_equals_fresh", f"both tuners' choices and three other configurations trained again from scratch: {jobs}",
          "every fresh objective, best epoch and epoch count is bit-identical to the stored one",
          f"{sum(same)} of {len(jobs)} identical; fresh values {[f['val_f1'] for f in fresh]}", all(same))

    N, n = R.ga["settings"]["N"], R.ga["settings"]["n_children"]
    gens = sorted({r["generation"] for r in R.pop})
    ids = {g: [r["id"] for r in R.pop if r["generation"] == g] for g in gens}  # file order = birth order, oldest first
    sizes = {len(v) for v in ids.values()}
    new = {sum(r["age"] == 0 for r in R.pop if r["generation"] == g) for g in gens[1:]}
    fifo = all(ids[g][:N - n] == ids[g - 1][n:] and min(ids[g][N - n:]) > max(ids[g - 1]) for g in gens[1:])
    exact = all(r["fitness"] == R.tabs[0][(r["B"], r["act"])]["val_f1"] for r in R.pop)
    check("ga_record", "the record of the deliverable GA run, generation by generation",
          f"population {N} in every generation; exactly {n} new individuals per generation; the {n} removed are the oldest "
          "of the previous generation; no age above 1; every fitness equals the table value of its configuration",
          f"{len(gens)} generations, population sizes {sorted(sizes)}, new per generation {sorted(new)}, oldest-first "
          f"replacement: {fifo}, max age {max(r['age'] for r in R.pop)}, fitness = table value: {exact}",
          sizes == {N} and new == {n} and fifo and max(r["age"] for r in R.pop) == 1 and exact)

    ch, be = R.ga["chosen"], R.ga["best_ever"]
    last = [r for r in R.pop if r["generation"] == gens[-1]]
    first_max = lambda rs: max(rs, key=lambda r: r["fitness"])  # the first maximum in birth order: ties go to the older
    agree = all((first_max(rs)["id"], first_max(rs)["generation"]) == (rec["id"], rec["generation"])
                for rs, rec in ((last, ch), (R.pop, be)))
    alive = (be["B"], be["act"]) in {(r["B"], r["act"]) for r in last}
    R.out["ga"] = dict(chosen=ch, best_ever=be, best_ever_alive=alive, gap=be["fitness"] - ch["fitness"])
    check("ga_last_vs_best", "the best of the last generation (the GA's answer) against the best individual of the whole run",
          "both individuals in summary.json equal a recomputation from population.csv (first maximum of the last "
          "generation, and of all rows); expected: the best-ever configuration is no longer in the population",
          f"chosen (B {ch['B']}, {ch['act']}) {ch['fitness']:.4f}; best ever (B {be['B']}, {be['act']}) {be['fitness']:.4f} "
          f"from generation {be['generation']}; gap {be['fitness'] - ch['fitness']:.4f}; equal to the recomputation: {agree}; "
          f"best-ever configuration still in the last generation: {alive}", agree and be["fitness"] >= ch["fitness"])

    raw = [g["pressure_raw"] for g in R.ga["generations"]]
    shifted = [g["pressure_shift"] for g in R.ga["generations"]]
    R.out["ga"]["pressure_raw_max"], R.out["ga"]["pressure_shift_range"] = max(raw), [min(shifted), max(shifted)]
    check("ga_raw_pressure", "N x the best individual's selection probability, per generation, under raw and shifted weights",
          "raw: at most 1.25 in every generation (expected about 1.01)",
          f"raw {min(raw):.4f} to {max(raw):.4f}; shifted {min(shifted):.2f} to {max(shifted):.2f}", max(raw) <= 1.25)

    text = (RESULTS / "bo" / "progress.txt").read_text()
    lines = [ln for ln in re.sub(r"\x1b\[[0-9;]*m", "", text).splitlines() if ln.startswith("|") and "iter" not in ln]
    printed = max(float(ln.split("|")[2]) for ln in lines)
    exact = all(r["target"] == R.tabs[0][(r["B"], r["act"])]["val_f1"] for r in R.evals)
    target, total = R.bo["chosen"]["target"], R.bo["settings"]["init_points"] + R.bo["settings"]["n_iter"]
    first = max(R.evals, key=lambda r: r["target"])  # the first row with the largest target
    flags = recount(R.evals)
    check("bo_run", "the deliverable BO run: progress output, repeats and result",
          f"{total} evaluation rows, no escape character, the largest printed target is the result cut to 7 decimals, "
          "every target equals the table value, the choice is the first row with the largest target, and the repeat "
          "flags and counts equal a recount from the rows",
          f"{len(lines)} printed rows, {len(R.evals)} evaluations, escape characters {text.count(chr(27))}, largest printed "
          f"{printed} vs result {target:.7f}, target = table value: {exact}, choice (B {R.choice['bo'][0]}, "
          f"{R.choice['bo'][1]}) = first best row (B {first['B']}, {first['act']}, iteration {first['iter']}); "
          f"{R.bo['distinct_configurations']} distinct configurations and {R.bo['repeats']} repeats in the summary, "
          f"{total - sum(flags)} and {sum(flags)} recounted",
          len(lines) == len(R.evals) == total and chr(27) not in text and 0 <= target - printed < 1e-7 and exact
          and target == first["target"] and R.choice["bo"] == (first["B"], first["act"])
          and [r["repeat"] for r in R.evals] == flags and R.bo["repeats"] == sum(flags)
          and R.bo["distinct_configurations"] == total - sum(flags))


def runs_table(R):
    by_mean = sorted(CONFIGS, key=lambda c: -R.mean[c])
    by_seed0 = sorted(CONFIGS, key=lambda c: -R.f1[c][0])
    best = by_mean[0]
    rank_mean = lambda c: 1 + int(sum(R.mean[x] > R.mean[c] for x in CONFIGS))  # 1 + the number of strictly better ones
    rank_seed0 = lambda c: 1 + int(sum(R.f1[x][0] > R.f1[c][0] for x in CONFIGS))
    R.out["best_by_mean"] = [dict(B=c[0], act=c[1], mean=R.mean[c], seeds=R.f1[c].tolist()) for c in by_mean[:5]]
    R.out["best_by_seed0"] = [dict(B=c[0], act=c[1], seed0=float(R.f1[c][0]), mean=R.mean[c]) for c in by_seed0[:5]]
    for name in ("ga", "bo"):
        c = R.choice[name]
        regret, se = R.mean[best] - R.mean[c], R.se_diff(best, c)
        R.out[f"regret_{name}"] = dict(B=c[0], act=c[1], seed0=float(R.f1[c][0]), mean=R.mean[c], regret=regret,
                                       se_of_difference=se, regret_in_se=regret / se, rank_mean=rank_mean(c),
                                       rank_seed0=rank_seed0(c), bound=3 * se, bound_assuming_independent_noise=
                                       3 * R.sigma * math.sqrt(2 / 3),
                                       training_seconds=sum(R.tabs[0][k]["seconds"] for k in
                                                            {(r["B"], r["act"]) for r in (R.pop if name == "ga" else R.evals)}))
        check(f"regret_{name}", f"the {name.upper()} choice (B {c[0]}, {c[1]}) against the best seed-averaged configuration "
              f"(B {best[0]}, {best[1]}, {R.mean[best]:.4f})",
              f"regret at most 3 SE of a difference of two 3-seed means = {3 * se:.4f} (the shared seed shift of an "
              "activation cancels; the bound with independent noise would be "
              f"{3 * R.sigma * math.sqrt(2 / 3):.4f})",
              f"seed-averaged F1 {R.mean[c]:.4f}, regret {regret:.4f} = {regret / se:.2f} SE; rank "
              f"{rank_mean(c)} of 369 by seed mean, rank {rank_seed0(c)} by the seed-0 value it was tuned on",
              regret <= 3 * se)

    means = np.array([R.mean[c] for c in CONFIGS])
    true_sd = math.sqrt(max(0.0, means.var(ddof=1) - R.sigma_eps ** 2 / 3))
    gap = abs(R.mean[R.choice["ga"]] - R.mean[R.choice["bo"]])
    shifts = {a: [round(float(v), 4) for v in R.shift[a]] for a in A.ACTS}
    sd_shift = float(np.sqrt(np.mean([np.var(R.shift[a], ddof=1) for a in A.ACTS])))
    R.out["noise"] = dict(sigma_seed=R.sigma, sigma_shared=sd_shift, sigma_idiosyncratic=R.sigma_eps, shifts=shifts,
                          se_gap_between_choices=R.se_diff(R.choice["ga"], R.choice["bo"]),
                          sd_seed_means=float(means.std(ddof=1)), sd_true_estimate=true_sd,
                          range_seed_means=[float(means.min()), float(means.max())], gap_between_choices=gap,
                          sd_seed0=float(np.std([R.f1[c][0] for c in CONFIGS], ddof=1)))
    check("noise_floor", "seed-to-seed SD of the objective (pooled over 369 configurations) against the spread across configurations",
          "pooled seed SD between 0.0018 and 0.0035 (pilot: 0.0026)",
          f"seed SD {R.sigma:.4f}, of which shared by all configurations of an activation {sd_shift:.4f} (shift per seed: "
          f"{shifts}) and specific to a configuration {R.sigma_eps:.4f}; SD of the 369 seed means {means.std(ddof=1):.4f} "
          f"(specific noise removed: {true_sd:.4f}); seed means from {means.min():.4f} to {means.max():.4f}; gap between "
          f"the two choices {gap:.4f} = {gap / R.se_diff(R.choice['ga'], R.choice['bo']):.2f} SE of that difference",
          0.0018 <= R.sigma <= 0.0035)

    top10 = by_seed0[:10]
    drop = float(np.mean([R.f1[c][0] - R.f1[c][1:].mean() for c in top10]))
    # the same drop minus the average drop of all configurations of the same activation: f0 - mean(f1, f2) = 1.5 * dev0
    excess = lambda c: 1.5 * float(R.resid[c][0])
    luck = float(np.mean([excess(c) for c in top10]))
    own = {name: excess(c) for name, c in R.choice.items()}
    R.out["winners_curse"] = dict(top10_seed0=float(np.mean([R.f1[c][0] for c in top10])),
                                  top10_other_seeds=float(np.mean([R.f1[c][1:].mean() for c in top10])), raw_drop=drop,
                                  excess_drop=luck, excess_drop_of_choices=own,
                                  top10_activations=sorted({c[1] for c in top10}))
    check("winners_curse", "the 10 configurations with the highest seed-0 value, re-scored on seeds 1 and 2",
          "they drop by more than the average configuration of their activation does (excess drop > 0, expected 0.001 "
          "to 0.003): part of a winning value is luck",
          f"top-10 mean on seed 0 {R.out['winners_curse']['top10_seed0']:.4f}, on seeds 1-2 "
          f"{R.out['winners_curse']['top10_other_seeds']:.4f}: raw drop {drop:+.4f}, excess over the seed shift of their "
          f"activation {luck:+.4f} = {luck / R.sigma_eps:.2f} specific SD; excess drop of the GA choice {own['ga']:+.4f}, of "
          f"the BO choice {own['bo']:+.4f}", luck > 0)

    Bs = sorted(set(A.BATCH))
    epoch = lambda c: R.tabs[0][c]["best_epoch"]
    rho_ep = {a: float(spearmanr(Bs, [epoch((B, a)) for B in Bs])[0]) for a in A.ACTS}
    rho_all = float(spearmanr([c[0] for c in CONFIGS], [epoch(c) for c in CONFIGS])[0])
    small, large = [B for B in Bs if B <= 32], [B for B in Bs if B >= 256]
    updates = {a: [round(float(np.mean([epoch((B, a)) * math.ceil(7614 / B) for B in part])) / 1000, 1) for part in (small, large)]
               for a in A.ACTS}  # thousands of SGD updates until the lowest validation loss
    check("theory_epochs_vs_B", "Spearman correlation of the best epoch with the batch size (seed 0)",
          ">= 0.9 inside each activation and >= 0.5 over all configurations",
          f"per activation {({a: round(v, 3) for a, v in rho_ep.items()})}, all configurations {rho_all:.3f}; thousands of "
          f"updates to the lowest loss for B <= 32 and for B >= 256: {updates}",
          min(rho_ep.values()) >= 0.9 and rho_all >= 0.5)

    slow = float(np.mean([max(A.ACTS, key=lambda a: epoch((B, a))) == "sigmoid" for B in Bs]))
    med = {a: float(np.median([epoch((B, a)) for B in Bs])) for a in A.ACTS}
    check("theory_sigmoid_slowest", "which activation needs the most epochs to converge, at each of the 123 batch sizes (seed 0)",
          "sigmoid at 80% or more of the batch sizes", f"sigmoid at {slow:.1%}; median best epoch {med}", slow >= 0.8)

    rho_f1 = {a: float(spearmanr(Bs, [R.mean[(B, a)] for B in Bs])[0]) for a in A.ACTS}
    rho_seed = {a: [round(float(spearmanr(Bs, [R.f1[(B, a)][s] for B in Bs])[0]), 2) for s in range(3)] for a in A.ACTS}
    bands = {a: [round(float(np.mean([R.mean[(B, a)] for B in part])), 4) for part in (small, large)] for a in A.ACTS}
    check("theory_f1_vs_B", "Spearman correlation of the seed-averaged objective with the batch size",
          "<= -0.2 for every activation (expected -0.4 to -0.8)",
          f"{({a: round(v, 3) for a, v in rho_f1.items()})}; the same correlation inside each seed: {rho_seed}; mean F1 for "
          f"B <= 32 and for B >= 256: {bands}", max(rho_f1.values()) <= -0.2)
    R.out["theory"] = dict(rho_epochs=rho_ep, rho_epochs_all=rho_all, sigmoid_slowest_share=slow, median_best_epoch=med,
                           rho_f1=rho_f1, rho_f1_per_seed=rho_seed, mean_f1_small_and_large_B=bands,
                           thousand_updates_small_and_large_B=updates)


# ---------------------------------------------------------------- runs: replays on the table

def runs_replays(R):
    look = lambda k, act: R.tabs[0][(A.BATCH[k], act)]["val_f1"]

    def ga_replay(shift):
        res = []
        for seed in range(N_GA):
            rows = A.ga(look, **dict(A.GA, shift=shift, seed=seed))
            chosen, best = A.ga_result(rows)
            order = {r["id"]: ((r["B"], r["act"]), r["fitness"]) for r in rows}  # one entry per individual, in creation order
            res.append(dict(result=chosen["fitness"], best=best["fitness"], quality=R.mean[(chosen["B"], chosen["act"])],
                            curve=curve([order[i] for i in sorted(order)], R.top0)))
        return res

    shifted, raw = ga_replay(True), ga_replay(False)
    rng = np.random.default_rng(0)
    rand = [curve([(CONFIGS[i], R.f1[CONFIGS[i]][0]) for i in rng.permutation(len(CONFIGS))[:84]], R.top0) for _ in range(N_GA)]
    used = R.bo["settings"]["alpha"]  # the setting of the deliverable run; the other one is shown next to it
    with get_context("spawn").Pool(12) as pool:
        replays = pool.map(bo_replay, [(alpha, seed, False) for alpha in ALPHAS for seed in range(N_BO)])
        control = pool.map(bo_replay, [(used, seed, True) for seed in range(N_BO)])
    bo_meas, bo_def = [curve(e, R.top0) for e in replays[:N_BO]], [curve(e, R.top0) for e in replays[N_BO:]]
    bo_used, bo_other, other = (bo_meas, bo_def, ALPHAS[1]) if used == ALPHAS[0] else (bo_def, bo_meas, ALPHAS[0])
    se = lambda a, b: math.sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b))

    a, b = np.array([r["result"] for r in shifted]), np.array([r["result"] for r in raw])
    qa, qb = np.mean([r["quality"] for r in shifted]), np.mean([r["quality"] for r in raw])
    check("replay_shift_vs_raw", "GA result over 500 seeds with shifted weights (f - min f) and with raw weights",
          "the mean seed-0 table value of the result is higher with shifted weights by more than 2 SE",
          f"shifted {a.mean():.4f}, raw {b.mean():.4f}, difference {a.mean() - b.mean():+.4f} (SE {se(a, b):.5f}); seed-averaged "
          f"F1 of the result: shifted {qa:.4f}, raw {qb:.4f}", a.mean() - b.mean() > 2 * se(a, b))

    lost = np.array([r["best"] - r["result"] for r in shifted])
    check("replay_age_cost", "GA over 500 seeds: the best individual of the whole run against the best of the last generation",
          "strictly better in at least 10% of seeds (expected above 50%)",
          f"best-ever is strictly better in {np.mean(lost > 0):.1%} of seeds; mean loss {lost.mean():.4f} = "
          f"{lost.mean() / R.sigma:.2f} sigma", np.mean(lost > 0) >= 0.10)

    n_ga = np.array([len(r["curve"]) for r in shifted])
    rand_mean = np.array([at(rand, n).mean() for n in range(1, 85)])
    ga_result, ga_best = R.top0 - a.mean(), np.mean([r["curve"][-1] for r in shifted])
    rand_same = float(rand_mean[n_ga - 1].mean())
    check("replay_ga_vs_random", "GA against random search at the same number of distinct trainings (500 seeds each)",
          "predicted direction: the GA's result has a larger regret than random search's best-so-far",
          f"GA runs train {n_ga.mean():.1f} distinct configurations on average; regret of the GA result {ga_result:.4f}, of "
          f"the GA best-ever {ga_best:.4f}, of random search at the same count {rand_same:.4f}", ga_result > rand_same)

    bm, rm = at(bo_used, 25), at(rand, 25)
    n_used, n_other = np.mean([len(c) for c in bo_used]), np.mean([len(c) for c in bo_other])
    check("replay_bo_vs_random", "BO (20 seeds) against random search (500 seeds) after at most 25 distinct trainings "
          "(a BO run that trained fewer in its 50 evaluations keeps its final value)",
          "BO's mean regret is not larger than random search's (low confidence)",
          f"BO with the run's alpha = {used:g}: {bm.mean():.4f} (SE {bm.std(ddof=1) / math.sqrt(len(bm)):.4f}; {n_used:.1f} "
          f"distinct trainings per run), random search {rm.mean():.4f} (SE {rm.std(ddof=1) / math.sqrt(len(rm)):.4f}); BO "
          f"with alpha = {other:g}: {at(bo_other, 25).mean():.4f} ({n_other:.1f} distinct trainings per run)",
          bm.mean() <= rm.mean())

    hidden = seed0_values(hide_max=True)
    top2, at_edge = max(hidden.values()), max(R.tabs[0], key=lambda c: R.tabs[0][c]["val_f1"])
    bc = at([curve(e, top2) for e in control], 25)
    rc = at([curve([(CONFIGS[i], hidden[CONFIGS[i]]) for i in rng.permutation(len(CONFIGS))[:84]], top2) for _ in range(N_GA)], 25)
    check("replay_bo_boundary", f"the same comparison with the table maximum {at_edge}, which lies on the edge of the range, "
          "replaced by the table median",
          "BO's mean regret after at most 25 distinct trainings is not smaller than random search's by more than 2 SE "
          "(medium confidence)",
          f"BO {bc.mean():.4f}, random search {rc.mean():.4f}, difference {bc.mean() - rc.mean():+.4f} (SE {se(bc, rc):.4f}); "
          f"with the maximum in place the difference is {bm.mean() - rm.mean():+.4f} (SE {se(bm, rm):.4f})",
          bc.mean() >= rc.mean() - 2 * se(bc, rc))

    fm, fd = np.array([c[-1] for c in bo_meas]), np.array([c[-1] for c in bo_def])
    quality = lambda runs: float(np.mean([R.mean[max(e, key=lambda t: t[1])[0]] for e in runs]))  # of each run's choice
    q_meas, q_def = quality(replays[:N_BO]), quality(replays[N_BO:])
    q_rand = float(np.mean([R.mean[max((CONFIGS[i] for i in rng.permutation(len(CONFIGS))[:50]), key=lambda c: R.f1[c][0])]
                            for _ in range(N_GA)]))
    total = A.BO["init_points"] + A.BO["n_iter"]
    rep_m, rep_d = np.mean([total - len(c) for c in bo_meas]), np.mean([total - len(c) for c in bo_def])
    check("replay_alpha", "BO over 20 seeds with the measured noise term and with the package default 1e-6",
          "final regret with the measured term not larger than with the default by more than 1 SE; at least as many repeats",
          f"final regret: measured ({ALPHAS[0]}) {fm.mean():.4f}, default {fd.mean():.4f} (SE of the difference "
          f"{se(fm, fd):.4f}); repeated configurations per run: measured {rep_m:.1f}, default {rep_d:.1f}; seed-averaged "
          f"F1 of the choice: measured {q_meas:.4f}, default {q_def:.4f} (random search with 50 trainings: {q_rand:.4f})",
          fm.mean() <= fd.mean() + se(fm, fd) and rep_m >= rep_d)

    R.out["replays"] = dict(
        ga_result_shifted=float(a.mean()), ga_result_raw=float(b.mean()), ga_quality_shifted=float(qa), ga_quality_raw=float(qb),
        ga_best_lost_share=float(np.mean(lost > 0)), ga_distinct_mean=float(n_ga.mean()), regret_ga_result=float(ga_result),
        regret_ga_best_ever=float(ga_best), regret_random_same_count=rand_same,
        regret_after_at_most={str(n): dict(random=float(at(rand, n).mean()), ga_best_so_far=float(at([r["curve"] for r in shifted], n).mean()),
                                bo_measured_alpha=float(at(bo_meas, n).mean()), bo_default_alpha=float(at(bo_def, n).mean()))
                   for n in (10, 25, 40)},
        bo_alpha_of_the_run=used, bo_measured_alpha=ALPHAS[0],
        boundary_control=dict(bo_regret_at_25=float(bc.mean()), random_regret_at_25=float(rc.mean()), se=se(bc, rc)),
        bo_final_regret=dict(measured_alpha=float(fm.mean()), default_alpha=float(fd.mean()), se_difference=se(fm, fd)),
        bo_repeats=dict(measured_alpha=float(rep_m), default_alpha=float(rep_d)),
        bo_distinct=dict(measured_alpha=float(total - rep_m), default_alpha=float(total - rep_d)),
        quality_of_choice=dict(ga_shifted=float(qa), ga_raw=float(qb), bo_measured_alpha=q_meas, bo_default_alpha=q_def,
                               random_50=q_rand, best_possible=max(R.mean.values())),
        found_table_max=dict(
            random_at_40=float(np.mean(at(rand, 40) == 0)), ga=float(np.mean([r["curve"][-1] == 0 for r in shifted])),
            bo_measured_alpha=float(np.mean(fm == 0)), bo_default_alpha=float(np.mean(fd == 0))))

    xs = np.arange(1, 61)
    plt.figure(figsize=(7, 2.9))
    for label, curves, color in (("random search (500 seeds)", rand, "0.4"),
                                 ("GA, best so far (500 seeds)", [r["curve"] for r in shifted], "tab:blue"),
                                 (f"BO, alpha = {used:g} (20 seeds)", bo_used, "tab:red")):
        m = np.array([at(curves, n) for n in xs])
        plt.fill_between(xs, np.quantile(m, 0.1, axis=1), np.quantile(m, 0.9, axis=1), color=color, alpha=0.15)
        plt.plot(xs, np.median(m, axis=1), color=color, label=label)
    plt.plot(xs, [np.median(at(bo_other, n)) for n in xs], "--", color="tab:orange", label=f"BO, alpha = {other:g} (median)")
    plt.plot(np.median(n_ga), np.median(R.top0 - a), "v", color="tab:blue", ms=9,
             label="GA result = best of the last generation (median)")
    plt.axhline(R.sigma, color="k", lw=0.8, ls=":", label=f"one seed-to-seed SD ({R.sigma:.4f})")
    plt.xlabel("distinct configurations trained (a run that has ended keeps its final value)")
    plt.ylabel("regret: table maximum - best found\n(seed-0 macro-F1)", fontsize=9)
    plt.title("Sample efficiency on the exhaustive table (median and 10-90% band)")
    plt.legend(fontsize=7)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / "efficiency.png", dpi=150)
    plt.close()


# ---------------------------------------------------------------- runs: controls, budget, surrogate, final models

def runs_models(R):
    x, y = A.load("train")
    tr, va = A.split(len(x))
    perm = torch.randperm(len(tr), generator=torch.Generator().manual_seed(0))
    r = A.train(x[tr], y[tr][perm], 64, "relu", 0, A.TRAIN["lr"], A.TRAIN["max_epochs"], val=(x[va], y[va]),
                patience=A.TRAIN["patience"])
    shuffled = r["hist"][r["best_epoch"] - 1]["val_f1"]
    check("control_shuffled", "training labels randomly permuted, validation labels true (B = 64, relu)",
          "objective at most 0.121 = chance (0.1) + 3 SE at 1,903 samples",
          f"objective {shuffled:.4f} at best epoch {r['best_epoch']} of {len(r['hist'])}; final training F1 on the permuted "
          f"labels {r['hist'][-1]['train_f1']:.4f}", shuffled <= 0.121)

    with torch.no_grad():
        untrained = {a: A.macro_f1(y[va], A.make_model(a, 0)(x[va]).argmax(1)) for a in A.ACTS}
    check("control_untrained", "validation macro-F1 of the three models before any training step", "at most 0.121",
          f"{({a: round(v, 4) for a, v in untrained.items()})}", max(untrained.values()) <= 0.121)

    cfg2 = dict(A.TRAIN, patience=2 * A.TRAIN["patience"], max_epochs=2 * A.TRAIN["max_epochs"])
    ks = list(range(0, 128, 8)) + [127]
    A.table(ks, [0], cfg=cfg2)  # trains the 51 configurations the first time; later runs read the store
    doubled = objective_table(0, cfg2)
    sub = [(A.BATCH[k], a) for k in ks for a in A.ACTS]
    change = np.array([doubled[c]["val_f1"] - R.tabs[0][c]["val_f1"] for c in sub])
    later = float(np.mean([doubled[c]["best_epoch"] > R.tabs[0][c]["best_epoch"] for c in sub]))
    rho = float(spearmanr([R.tabs[0][c]["val_f1"] for c in sub], [doubled[c]["val_f1"] for c in sub])[0])
    capped = sum(not doubled[c]["converged"] for c in sub)
    R.out["budget"] = dict(mean_change=float(change.mean()), sd_change=float(change.std(ddof=1)), later_share=later,
                           spearman=rho, capped=capped, configurations=len(sub))
    check("budget_sensitivity", f"patience {cfg2['patience']:,} updates and cap {cfg2['max_epochs']:,} epochs instead of "
          f"{A.TRAIN['patience']:,} and {A.TRAIN['max_epochs']:,}, on 17 batch sizes x 3 activations (seed 0)",
          f"mean change of the objective between 0 and one seed SD ({R.sigma:.4f}); no run reaches the cap; correlation reported",
          f"mean change {change.mean():+.4f} (SD {change.std(ddof=1):.4f}, largest {np.abs(change).max():.4f}); best epoch moved "
          f"later in {later:.0%} of runs; {capped} capped; Spearman with the standard objective {rho:.2f}",
          0 <= change.mean() <= R.sigma and capped == 0)

    mu, sd, pred, scale = surrogate(R.evals, R.bo["settings"]["alpha"])
    truth = np.array([[R.tabs[0][(A.BATCH[k], a)]["val_f1"] for k in range(128)] for a in A.ACTS])
    truth_mean = np.array([[R.mean[(A.BATCH[k], a)] for k in range(128)] for a in A.ACTS])
    cover, latent = float(np.mean(np.abs(truth - mu) <= 1.96 * pred)), float(np.mean(np.abs(truth - mu) <= 1.96 * sd))
    rmse = lambda m: float(np.sqrt(np.mean((m - truth_mean) ** 2)))
    flat = lambda m: float(np.mean(np.abs(m - np.median(m)) < 2e-4))  # share of the grid where the mean is one constant
    used = R.bo["settings"]["alpha"]
    other = ALPHAS[0] if used == ALPHAS[1] else ALPHAS[1]
    mu_other, _, _, scale_other = surrogate(R.evals, other)  # the same 50 evaluations, fitted with the other noise term
    const, step = float(truth_mean.std()), 6 / 127  # RMSE of the best constant; one grid step in log2(B)
    R.out["surrogate"] = dict(alpha=used, coverage_predictive=cover, coverage_latent=latent, rmse_to_seed_mean=rmse(mu),
                              flat_share=flat(mu), rmse_of_constant=const, length_scale=scale, grid_step=step,
                              other_alpha=other, other_rmse_to_seed_mean=rmse(mu_other), other_flat_share=flat(mu_other),
                              other_length_scale=scale_other)
    check("surrogate_coverage", "the final Gaussian process of the BO run against every value of the seed-0 table",
          "at least 80% of the table values within mean +- 1.96 predictive SD (a calibrated model gives about 95%)",
          f"{cover:.1%} within the predictive band, {latent:.1%} within the band of the mean alone. A process that has "
          "learned nothing also covers about 95%, so this row cannot show a bad fit; surrogate_skill can", cover >= 0.80)
    check("surrogate_skill", "the surrogate mean against the seed-averaged table, compared with the best constant",
          "RMSE below that of a constant (known to fail before this row was written: see the working log)",
          f"alpha = {used:g}: RMSE {rmse(mu):.4f} against {const:.4f} for a constant; fitted length scale {scale:.4f} in "
          f"log2(B), where one grid step is {step:.4f}; the mean is within 0.0002 of its median on {flat(mu):.0%} of the "
          f"grid. The same 50 evaluations fitted with alpha = {other:g}: RMSE {rmse(mu_other):.4f}, length scale "
          f"{scale_other:.2f}, flat on {flat(mu_other):.0%}", rmse(mu) < const)

    for name in ("ga", "bo"):
        m = json.loads((RESULTS / f"final_{name}" / "metrics.json").read_text())
        t, v = m["test_f1_seed0"], R.mean[R.choice[name]]
        se = math.sqrt(t * (1 - t) / m["n_test"])
        tied = ((m["B"], m["act"]) == R.choice[name] and m["n_train"] == len(y)
                and m["epochs"] == R.tabs[0][R.choice[name]]["best_epoch"])
        R.out[f"final_{name}"] = dict(test_f1_seed0=t, test_f1_mean=m["test_f1_mean"], test_f1_std=m["test_f1_std"],
                                      test_f1_without_copies_seed0=m["test_f1_without_copies"][0], epochs=m["epochs"],
                                      validation_seed_mean=v, validation_seed0=float(R.f1[R.choice[name]][0]), se=se)
        check(f"final_{name}", f"test macro-F1 of the final model of the {name.upper()} choice (B {m['B']}, {m['act']}, "
              f"{m['epochs']} epochs)", f"above 0.121, and within 3 SE ({3 * se:.4f}) of the seed-averaged validation "
              "value; the model is the tuner's current choice, fitted on all 9,517 samples for its stored best epoch",
              f"test {t:.4f} (3 seeds: {m['test_f1_mean']:.4f} +- {m['test_f1_std']:.4f}; without the "
              f"{m['n_test_copies_of_train']} copies of training images {m['test_f1_without_copies'][0]:.4f}); validation "
              f"{v:.4f}; difference {t - v:+.4f}; choice, {m['n_train']} samples and {m['epochs']} epochs as stored: {tied}",
              t > 0.121 and abs(t - v) <= 3 * se and tied)


# ---------------------------------------------------------------- runs: non-standard plots

def runs_plots(R):
    gens = sorted({r["generation"] for r in R.pop})
    norm = plt.Normalize(min(r["fitness"] for r in R.pop), max(r["fitness"] for r in R.pop))
    rgb = {a: matplotlib.colors.to_rgb(c) for a, c in COLOR.items()}
    fig, axes = plt.subplots(1, len(gens), figsize=(10, 3.3), sharey=True)
    for ax, g in zip(axes, gens):
        members = [r for r in R.pop if r["generation"] == g]  # oldest first
        img = np.ones((len(members), 10, 3))
        for i, r in enumerate(members):
            img[i, :7] = [[0.1] * 3 if bit == "1" else [0.93] * 3 for bit in r["bits"]]
            img[i, 7] = rgb[r["act"]]
            img[i, 9] = plt.cm.viridis(norm(r["fitness"]))[:3]
            if g and r["age"] == 0:
                ax.plot(-1.1, i, ">", color="crimson", ms=3.5, clip_on=False)
        ax.imshow(img, aspect="auto")
        ax.set_title(f"gen {g}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].set_ylabel("12 individuals, oldest on top", fontsize=9)
    handles = [plt.Line2D([], [], marker="s", ls="", color=c, label=a) for a, c in COLOR.items()]
    handles += [plt.Line2D([], [], marker="s", ls="", color="0.1", label="bit 1"),
                plt.Line2D([], [], marker="s", ls="", color="0.93", mec="0.6", label="bit 0"),
                plt.Line2D([], [], marker=">", ls="", color="crimson", label="born in this generation")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.text(0.47, 0.115, "columns of each block: 7 bits of the batch-size index (highest first), the activation gene, "
             "and the fitness", ha="center", fontsize=8)
    fig.suptitle("Genetic Algorithm genome map: every individual of every generation", fontsize=11)
    fig.subplots_adjust(left=0.04, right=0.9, top=0.84, bottom=0.18, wspace=0.3)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), cax=fig.add_axes([0.915, 0.18, 0.01, 0.66]),
                 label="fitness (validation macro-F1)")
    fig.savefig(RESULTS / "ga" / "genome_map.png", dpi=150)
    plt.close(fig)

    truth = {a: [R.tabs[0][(A.BATCH[k], a)]["val_f1"] for k in range(128)] for a in A.ACTS}
    truth_mean = {a: [R.mean[(A.BATCH[k], a)] for k in range(128)] for a in A.ACTS}
    steps = [R.bo["settings"]["init_points"], 16, 30, len(R.evals)]
    fig, axes = plt.subplots(3, len(steps), figsize=(10, 5.0), sharex=True, sharey=True)
    for i, t in enumerate(steps):
        mu, sd, pred, _ = surrogate(R.evals[:t], R.bo["settings"]["alpha"])
        for j, a in enumerate(A.ACTS):
            ax = axes[j, i]
            if not np.allclose(pred, sd, rtol=0, atol=1e-4):  # a visible noise term: show the predictive band too
                ax.fill_between(A.BATCH, mu[j] - 1.96 * pred[j], mu[j] + 1.96 * pred[j], color="tab:blue", alpha=0.12,
                                label="surrogate, +- 1.96 predictive SD")
            ax.fill_between(A.BATCH, mu[j] - 1.96 * sd[j], mu[j] + 1.96 * sd[j], color="tab:blue", alpha=0.3,
                            label="surrogate, +- 1.96 SD")
            ax.plot(A.BATCH, mu[j], color="tab:blue", label="surrogate mean")
            ax.plot(A.BATCH, truth[a], ".", color="0.6", ms=3, label="table, seed 0 (what BO is optimizing)")
            ax.plot(A.BATCH, truth_mean[a], color="k", lw=1, label="table, mean of 3 seeds")
            pts = [r for r in R.evals[:t] if r["act"] == a]
            ax.plot([r["B"] for r in pts], [r["target"] for r in pts], "o", color="crimson", ms=4, label="evaluations so far")
            ax.set_xscale("log", base=2)
            ax.set_xticks([16, 64, 256, 1024], ["16", "64", "256", "1024"])
            ax.set_title(f"{a}, after {t} evaluations", fontsize=9)
            ax.grid(alpha=0.3)
    lo, hi = min(min(v) for v in truth.values()), max(max(v) for v in truth.values())
    axes[0, 0].set_ylim(lo - 0.004, hi + 0.004)
    fig.supylabel("validation macro-F1", fontsize=10, x=0.012)
    for ax in axes[-1]:
        ax.set_xlabel("batch size B")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Bayesian Optimization: the surrogate against the exhaustive table as the run proceeds", fontsize=11)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.89, bottom=0.19, hspace=0.36, wspace=0.06)
    fig.savefig(RESULTS / "bo" / "surrogate.png", dpi=150)
    plt.close(fig)

    Bs = sorted(set(A.BATCH))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), sharey=True)
    legend = {}
    for ax, a in zip(axes, A.ACTS):
        m = np.array([R.mean[(B, a)] for B in Bs])
        s = np.array([R.f1[(B, a)].std(ddof=1) for B in Bs])
        ax.fill_between(Bs, m - s, m + s, color="0.85", label="mean +- 1 SD over 3 seeds")
        ax.plot(Bs, m, color="k", lw=1, label="mean of 3 seeds")
        ax.plot(Bs, [R.f1[(B, a)][0] for B in Bs], ".", color="0.45", ms=3, label="seed 0 (the tuning objective)")
        ga_pts = {(r["B"], r["fitness"]) for r in R.pop if r["act"] == a}
        bo_pts = {(r["B"], r["target"]) for r in R.evals if r["act"] == a}
        ax.plot(*zip(*sorted(ga_pts)), "^", color="tab:blue", ms=5, ls="", label="evaluated by the GA")
        ax.plot(*zip(*sorted(bo_pts)), "o", color="tab:red", ms=5, mfc="none", ls="", label="evaluated by BO")
        for name, color in (("ga", "tab:blue"), ("bo", "tab:red")):
            if R.choice[name][1] == a:
                ax.plot(R.choice[name][0], R.f1[R.choice[name]][0], "*", color=color, ms=16, mec="k",
                        label=f"{name.upper()} choice")
        ax.set_xscale("log", base=2)
        ax.set_xticks([16, 64, 256, 1024], ["16", "64", "256", "1024"])
        ax.set_xlabel("batch size B")
        ax.set_title(a, fontsize=10)
        ax.grid(alpha=0.3)
        legend.update(zip(*reversed(ax.get_legend_handles_labels())))  # label -> handle, over all three panels
    axes[0].set_ylabel("validation macro-F1 at convergence", fontsize=9)
    fig.legend(legend.values(), legend.keys(), loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Exhaustive table of the objective (369 configurations x 3 seeds) and what each tuner evaluated", fontsize=11)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.85, bottom=0.3, wspace=0.05)
    fig.savefig(RESULTS / "landscape.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    group = sys.argv[1] if len(sys.argv) > 1 else ""
    if group == "ops":
        for part in (ops_data, ops_objective, ops_ga, ops_bo, ops_bo_pool):
            part()
    elif group == "mutants":
        mutants()
    elif group == "runs":
        R = load_runs()
        for part in (runs_tuners, runs_table, runs_replays, runs_models, runs_plots):
            part(R)
        (RESULTS / "analysis.json").write_text(json.dumps(R.out, indent=1))
    else:
        sys.exit(__doc__)
    finish(group)
