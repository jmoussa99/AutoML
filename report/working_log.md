# Working log: HW4 AutoML (Genetic Algorithm and Bayesian Optimization)

Sections are in chronological order. Rule: write each check's expected outcome and its source here **before** the check first runs. A FAIL stays in the record with its root cause. Clock times are given only where they were read from the system (planning probe, file timestamps); the order of the sections is the record.

## Planning-probe facts (2026-12-09 13:10–13:30 CST)

- Repo https://github.com/jmoussa99/AutoML.git was empty (`git ls-remote` returned nothing). `HW/HW4` was initialized with `git init -b main` and `origin` set to that URL.
- Host: 48 cores, **load average about 54 from other users' jobs**, 93 GB RAM (70 GB available), 3 GPUs (two busy). All HW4 runs are CPU only, one thread per process.
- Python 3.13.5. The handout's "package here" link is https://github.com/bayesian-optimization/BayesianOptimization (PyPI `bayesian-optimization`, 3.4.0 is the newest).
- Facts read from the 3.4.0 source before writing any code:
  - `pbounds`: `(lo, hi)` float, `(lo, hi, int)` integer, any other sequence categorical (one-hot, snapped inside the kernel). Non-float parameters print an "experimental" warning.
  - GP: `Matern(nu=2.5)`, `alpha=1e-6`, `normalize_y=True`, 5 restarts. `alpha` is added after the targets are normalized, so it is a noise variance in units of the target variance.
  - Default acquisition: UCB with kappa = 2.576, maximized by 10,000 random samples plus differential evolution when any parameter is not a float.
  - `allow_duplicate_points=False`: an exact repeat is not registered and the logger prints the previous row again. `True`: the repeat is registered and a red notice is printed.
  - The progress table goes to stdout with ANSI color codes.
- Data source (user's answer on 2026-12-09: the data is the LEAF Federated EMNIST set; the handout says "the same dataset as Assignment 3"). The four handout-named files are not on this machine, so they are built from `HW/HW3/Assignment3-data/`. Planning count: labels 0–9 over all 100 clients give 9,517 training and 1,049 test images.
- Search-space arithmetic done during planning: `B_k = floor(16·64^(k/127) + 0.5)` gives 128 codes, 123 distinct values, B_0 = 16, B_127 = 1024. Two codes each for B = 17, 18, 19, 21, 24. With 7,614 training samples, B = 23 leaves a final batch of exactly 1 sample (7,614 = 331·23 + 1).

## Data facts (task 2.1, 2026-12-09 13:45)

`python automl.py data --src ../HW3/Assignment3-data` wrote `data/train_X.npy` (9517, 784) float32, `train_y.npy`, `test_X.npy` (1049, 784), `test_y.npy`. The planning counts hold.

| fact | value |
|---|---|
| train / test samples | 9,517 / 1,049, labels 0–9, all ten classes in both |
| train class counts (0..9) | 999, 1094, 904, 1015, 897, 819, 907, 997, 930, 955 |
| test class counts (0..9) | 103, 114, 118, 101, 100, 85, 105, 114, 115, 94 |
| source pixels | float32 [0, 1], mean 0.961, 87.9% of pixels exactly 1.0 (white background) |
| after `load` | inverted: mean 0.039, most frequent value 0.0, range [0, 1]. Test mean 0.039 |
| split (seed 0) | 7,614 training / 1,903 validation, overlap 0, union = all |
| class counts, training part | 783, 864, 738, 800, 717, 645, 722, 813, 752, 780 |
| class counts, validation part | 216, 230, 166, 215, 180, 174, 185, 184, 178, 175 (largest class-share gap to the training part 0.0107) |
| validation majority share | 0.1209 (class 1) |
| B = 23 | 332 steps per epoch, last batch = 1 sample |
| blank images | 0 in train, 0 in test |

**Edge case found in the data (not planned): exact duplicate images.**
- 20 pairs of identical images inside the training file (9,497 distinct of 9,517), every pair with one label.
- **5 test images are exact copies of a training image, with the same label** (test indices 129, 631, 639, 910, 1013; labels 2, 6, 7, 4, 7). They are real digits (74 to 102 ink pixels), not blanks.
- After the split, 9 of the 1,903 validation images have an exact copy in the training part.

Handling, decided now: the files are the assignment's data, so nothing is removed. The effect is bounded and reported: at most 9/1903 = 0.47% of validation predictions and 5/1049 = 0.48% of test predictions can be helped by memorization. The validation offset is the same for every configuration, so it cannot change which one a tuner prefers by more than that bound. `final` additionally reports the test macro-F1 on the 1,044 test images that are not copies of a training image.

## Core smoke runs (tasks 2.2–2.3, 2026-12-09 13:50)

- Model: 101,770 parameters. B = 23 on 7,614 samples: 332 optimizer steps in one epoch.
- Three real trainings (lr 0.1, patience 10, cap 200, seed 0), single thread on the loaded host:

| B | activation | val macro-F1 | best epoch | epochs run | converged | seconds |
|---|---|---|---|---|---|---|
| 64 | relu | 0.9677 | 137 | 147 | yes | 13.9 |
| 16 | tanh | 0.9615 | 44 | 54 | yes | 10.8 |
| 1024 | sigmoid | 0.8391 | 200 | 200 | **no (cap)** | 12.8 |

- Store: a second request for the same configuration trained nothing and returned the identical float; a new objective that re-read `evals.csv` returned the bit-identical value; a changed epoch cap trained again.
- One training is about 10–15 s, so 369 configurations × 3 seeds is roughly 4 CPU-hours, about 20–40 minutes with 12 processes.

## Expectations for `validate.py ops` (tasks 2.4, 3.1 and 4.1; written 2026-12-09, BEFORE any check code existed)

Data facts used: 7,614 / 1,903 split, validation share of class 1 = 230/1903. "4 SD" means 4 binomial standard deviations, √(n·p·(1−p)).

### Data and objective rows

| row | expectation | source |
|---|---|---|
| `data_polarity` | loaded train images: most frequent pixel 0, mean < 0.5 (0.039). The same images written with a black background, and as 0–255 integers, load to the same tensor within 1e-6 | loader contract |
| `split` | 7,614 / 1,903, overlap 0, union = all, identical on a second call, all ten classes in both parts | floor(0.2·n) of a seeded shuffle |
| `data_duplicates` | re-measures the 2.1 finding: 5 test images and 9 validation images are exact copies of a training-part image (found before this row was written, so this row is a regression check, not a prediction) | hashes of the image bytes |
| `f1_reference` | macro-F1 of a 3-epoch model on the validation part equals `sklearn.metrics.f1_score(average="macro", labels=0..9, zero_division=0)` within 1e-12 | independent implementation |
| `f1_constant` | always predicting class 1 on the validation labels: p = 230/1903 = 0.120862, macro-F1 = (2p/(1+p))/10 = **0.0215659**, within 1e-12 of the closed form | precision p, recall 1 |
| `f1_absent_class` | labels and predictions use classes 0–8 only and agree: macro-F1 = 9/10 = **0.9** exactly (the absent class contributes 0), equal to scikit-learn | definition |
| `f1_not_accuracy` | 90 samples of class 0 and 10 of class 1, all predicted 0: accuracy 0.9, two-class macro-F1 = (180/190 + 0)/2 = **0.4737** | definition |
| `sgd_step` | 50 samples, B = 64 ≥ n, 1 epoch, lr 0.1, tanh: weights = w₀ − lr·∇(mean CE) by separate autograd, max abs diff ≤ 1e-6 (expect about 1e-8) | one full-batch gradient step; also shows there is no momentum |
| `batch_of_one` | B = 23 on the 7,614 training samples, 1 epoch: 332 batches, 331 of size 23 and the last of size 1, every sample used exactly once | 7,614 = 331·23 + 1 |
| `batch_larger_than_data` | 50 samples, B = 64: 1 batch of 50 per epoch | B > n |
| `activations` | hidden outputs on the validation images: relu min = 0 exactly and max > 0; sigmoid strictly inside (0, 1); tanh strictly inside (−1, 1). The linear weights of the three models are bit-equal. `gelu` raises ValueError naming it | definitions; seeded init |
| `determinism` | two trainings of (B = 130, tanh, seed 0, 3 epochs) give identical histories; the same configuration evaluated in a worker process gives the bit-identical objective; seed 1 gives a different value | seeded, single thread |
| `store` | repeat: 0 trainings and the identical float; a re-read store returns the bit-identical float; a changed epoch cap trains again; a last line cut short is skipped on reading and the next row still starts on its own line | store contract |
| `cap_flag` | epoch cap 2: 2 epochs run, converged = False, a finite objective is still returned | cap rule |
| `diverged` | relu with lr = 1e30: objective exactly 0.0, diverged = True, no NaN | overflow of float32 after two steps |

### Genetic Algorithm rows

| row | expectation | source |
|---|---|---|
| `chromosomes` | all 384 chromosomes decode into the search space; all 128 indices and 3 activations occur; all-zero bits → 16, all-one bits → 1024; `BATCH` never decreases; batch sizes with two codes = [17, 18, 19, 21, 24] | planning arithmetic |
| `roulette_frequencies` | 200,000 draws, weights (1, 2, 3, 4): counts within 4 SD of 20,000 / 40,000 / 60,000 / 80,000 (±537, ±716, ±820, ±876) | p = w/Σw |
| `roulette_zero_weight` | 100,000 draws, weights (0, 1, 0, 3, 0): indices 0, 2, 4 drawn exactly 0 times; index 1 within 4 SD of 25,000 | zero-width slices |
| `roulette_equal` | 100,000 draws with five equal weights 0.7, and with five zero weights: every count within 4 SD of 20,000 (±506) | uniform fallback |
| `roulette_wheel_end` | with the largest value `random()` can return (1 − 2⁻⁵³), for 10,000 random weight vectors with trailing zeros, the drawn index is the last positive-weight one. Argument: fl(u·t) < t for every u ≤ 1 − 2⁻⁵³, so no guard is needed; if this row fails, a guard is added | IEEE rounding |
| `roulette_invalid` | NaN, −1 and inf weights each raise ValueError | spec |
| `roulette_close_fitness` | fitness (0.95, 0.96, 0.97, 0.98), 200,000 draws: shifted weights give (0, 1/6, 1/3, 1/2) within 4 SD with the first exactly 0; raw weights give every share inside [0.246, 0.254] ± 4 SD | f − min(f) against f |
| `crossover_form` | 70,000 crossovers of `0000000·relu` and `1111111·tanh`: child 1 = a[:cut]+b[cut:], child 2 the complement, cut ∈ 1..7 with every count within 4 SD of 10,000 (±370); a pure copy never occurs | definition |
| `crossover_conserves` | 10,000 random pairs: at each position the two children hold the two parents' genes | definition |
| `crossover_identical` | 1,000 random chromosomes crossed with themselves: both children equal the parent | definition |
| `mutation_rate` | 300,000 chromosomes at pm = 1/8 (2,100,000 bits, 300,000 activation genes; a superset of the spec's sample): flipped bits within 4 SD of 262,500 (±1,917); changed activation genes within 4 SD of 37,500 (±725); a changed gene takes each other value within 4 SD of half. pm = 0: nothing changes. pm = 1: every gene changes | independent Bernoulli draws |
| `age_oldest_best` | an objective that returns 1.00, 0.99, 0.98, … in call order makes the 6 oldest individuals the 6 fittest. After one generation (N = 12, 6 children) the population is exactly ids 6–11 plus the 6 children: none of ids 0–5 remains | replacement by age only |
| `age_lifespan` | N = 12, 6 children, 12 generations: population size 12 in all 13 generations; ids 0–5 appear in 1 generation, ids 6–11 and every child born in generations 1–11 in exactly 2, children of generation 12 in 1 | FIFO with lifespan N/n_children = 2 |
| `ga_parameters` | N = 1, n_children = 0, n_children = 13, generations = −1, pc = 1.5 and pm = −0.1 each raise ValueError naming the parameter, with 0 objective calls. generations = 0 gives 12 rows and the best of the initial population. n_children = 5 calls the objective exactly 12 + 5·12 = 72 times | validation before training; odd counts |
| `ga_selection_only` | pc = 0, pm = 0, 30 generations: every chromosome of every generation is in the initial population; the number of distinct chromosomes never rises | copies only |
| `ga_no_mutation` | pm = 0, pc = 1, 30 generations, 20 seeds: once all 12 individuals agree on a gene, they agree on the same value in every later generation | crossover creates no new allele |
| `ga_shift_excludes_worst` | default (shifted) weights, 20 seeds: an individual with the lowest fitness of its generation is never a parent, unless all are equal. With raw weights it is a parent at least once | weight 0 is never drawn |
| `ga_flat_fitness` | constant objective, default settings, 200 seeds: last-generation share of 1-bits at each of the 7 positions within 4 SE of 0.5; each activation's share within 4 SE of 1/3 (SE across seeds) | operators are symmetric; this is the row the 2-bit activation code would fail (39% / 30.5% / 30.5%) |
| `ga_all_zero` | objective ≡ 0: the run completes and the result is an individual of the last generation with fitness 0 | uniform fallback |
| `ga_known_optimum` | objective 1 − ((k−40)/127)² − 0.05·[act ≠ tanh], default settings, 100 seeds: the result is ≥ 0.98 in **at least 80 seeds**. Reasoning: ≥ 0.98 needs tanh and \|k − 40\| ≤ 17, which is 9.1% of the space; a random individual is there with probability 0.091, so a GA with no selection would have its best-of-12 there in 1 − 0.909¹² = 68% of seeds at most. Selection should do better; 80 leaves room for premature convergence in a population of 12 | known optimum |
| `ga_deterministic` | the same seed gives identical records; another seed gives a different one | seeding |

### Bayesian Optimization rows

| row | expectation | source |
|---|---|---|
| `bo_mapping` | 100,000 uniform log2_B in [4, 10]: all 128 indices reached, k never decreases with log2_B; 4 → B 16, 5 → B 32, 10 → B 1024; 3.9 and 10.1 are clipped to the ends | nearest-index rule |
| `bo_categories` | in a 6 + 10 run every activation passed to the objective is a `str` in the three names | package categorical type |
| `bo_known_interior` | the same synthetic objective (maximum at k = 40, tanh), 6 + 24 evaluations, 12 seeds: best value ≥ 0.99 (tanh and \|k − 40\| ≤ 12) in **at least 10 seeds** | a smooth one-peak function is what a GP models well |
| `bo_known_boundary` | maximum moved to k = 0: every run completes 30 evaluations, best ≥ 0.99 in at least 10 of 12 seeds, repeats reported | boundary optimum |
| `bo_exact_repeat` | probing the first evaluated point twice more on the optimizer returned by `bo` raises nothing and registers 2 more points; two further iterations then run | allow_duplicate_points=True |
| `bo_constant` | objective ≡ 0: a 6 + 6 run completes with result target 0 | all trainings failed |
| `bo_progress` | 6 + 10 run: 16 evaluation rows, no escape character, the largest target in the text equals the result's target, and the result is the first row with that target | captured output |
| `bo_deterministic` | the same seed gives the same sequence of (k, activation); another seed a different one | random_state, one thread |
| `test_isolation` | in a data folder with only the two training files, the GA (N = 4, 2 children, 2 generations) and BO (2 + 2) with epoch cap 3 both finish and report a choice; `final` then reports "test data missing" | test files are read only by `final` |

## First `ops` results: data, objective and GA sections (tasks 2.4 and 3.3, 2026-12-09)

33 rows run, **32 PASS on the first run, 1 FAIL (`f1_constant`), root cause in the check, now PASS.**

- **`f1_constant` FAIL, root cause:** the check computed the class share p as a float32 mean (`(y == 1).float().mean()`), which is only good to about 1e-8, and then compared a closed form built from it with the float64 macro-F1 at 1e-12. The metric was right: with p = 230/1903 in float64 the difference is 3.5e-18. The check now computes p from integer counts. The tolerance was not changed.
- Two faults in my own check code, found on the first runs (the code under test was fine):
  - `f1_reference` called `train` inside `torch.no_grad()`, so `backward()` failed.
  - **`determinism` exposed a real edge case of the environment:** PyTorch refuses to run autograd in a *forked* worker once the parent process has used autograd ("Unable to handle autograd's threading in combination with fork-based multiprocessing"). The `table` command would have hit the same error if anything trained before the pool started. Fix: every pool that trains uses the `spawn` start method (`automl.table` and the checks).
- Observed values against the expectations above: `sgd_step` 7.45e-9 (bound 1e-6); `batch_of_one` 332 batches, 331 × 23 + 1; `data_polarity` 0.0 difference for all four source formats; roulette counts [20154, 39803, 60276, 79767]; `roulette_close_fitness` shifted [0, 0.1654, 0.3341, 0.5006], raw [0.2463, 0.2492, 0.2509, 0.2536]; crossover cut counts 9,879 to 10,083; mutation 261,748 bit flips (expected 262,500 ± 1,917) and 37,458 activation changes (18,738 / 18,720); `ga_selection_only` distinct chromosomes 12 → 8 → 6 → … → 1 by generation 8 with 0 new chromosomes; `ga_no_mutation` 160 genes fixed, 0 changed afterwards; `ga_shift_excludes_worst` 0 of 1,440 children with shifted weights against 182 with raw weights; `ga_flat_fitness` all |z| ≤ 1.94; **`ga_known_optimum` 88 of 100 seeds** (threshold 80; mean result 0.9925, worst 0.9276).
- `roulette_wheel_end`: 0 wrong draws in 10,000, so the planned cap at the end of the wheel is not needed and was removed (design.md updated).

## Pilot at the planned settings (task 2.5, first pass): lr 0.1, patience 10, **cap 200**

`python automl.py table --k 0 64 127 --seeds 0 1 2`: 27 trainings in 58 s with 12 processes (mean 17.5 s each). No run diverged, so lr stays 0.1.

| B | activation | seed 0 | seed 1 | seed 2 | converged |
|---|---|---|---|---|---|
| 16 | relu | 0.9719 | 0.9697 | 0.9660 | yes (best epoch 31–36) |
| 16 | sigmoid | 0.9645 | 0.9672 | 0.9663 | yes (133–172) |
| 16 | tanh | 0.9615 | 0.9608 | 0.9663 | yes (44–56) |
| 130 | relu | 0.9645 | 0.9662 | 0.9630 | **no** in 2 of 3 |
| 130 | sigmoid | 0.9110 | 0.9170 | 0.9121 | **no** |
| 130 | tanh | 0.9598 | 0.9551 | 0.9615 | **no** |
| 1024 | relu | 0.9123 | 0.9135 | 0.9106 | **no** |
| 1024 | sigmoid | 0.8391 | 0.8423 | 0.8400 | **no** |
| 1024 | tanh | 0.8983 | 0.9000 | 0.8971 | **no** |

σ_seed (pooled over the 9 configurations) = 0.0024. σ_obj (SD of the 9 seed-0 values) = 0.045.

**Problem: 17 of 27 runs stop at the cap.** At cap 200 the objective for most of the search space is "F1 after 200 epochs", not "F1 at convergence", which is what the assignment asks for. The large differences in the table above (0.84 to 0.97) are differences in how far training got, not in where it ends.

**Pilot extension (cap 5000, seed 0, not stored), to see where training really ends:**

| B | relu | tanh | sigmoid |
|---|---|---|---|
| 59 | 0.9649 (best epoch 100) | 0.9623 (148) | 0.9650 (385) |
| 130 | 0.9628 (207) | 0.9622 (332) | 0.9635 (807) |
| 371 | 0.9648 (522) | 0.9608 (635) | 0.9610 (1,740) |
| 1024 | 0.9612 (903) | 0.9587 (1,534) | see below |
| 1024 (last probe run) | | | **0.9492 (3,071)** |

Every one of the 12 probe configurations converged by the patience rule. The slowest, B = 1024 with sigmoid, needs 3,071 epochs (213 s).

**Decision (2026-12-09): the epoch cap goes from 200 to 5,000.** Reasons:
1. The assignment defines the black box as the validation F1 "at the convergence of the model". With cap 200, two thirds of the pilot runs never converged.
2. Cap 5,000 is 1.6 times the slowest observed convergence, so the cap becomes a safety bound that should rarely bind. Runs that still reach it stay flagged.
3. The cost is affordable: the 12 probe runs took 18 to 213 s each.

**What this changes, written before any table exists:**
- **The landscape is nearly flat at convergence.** Probe and pilot values run from 0.949 to 0.972, and all but one lie in 0.959–0.972, against a seed-to-seed SD of 0.0024. The two hyperparameters mostly change the *cost* of training (best epoch from about 32 to 3,071), not the F1 it ends at. Both tuners will therefore be choosing among differences of a few noise SDs. This makes the noise-floor, winner's-curse and regret-in-noise-units rows the important ones.
- **Two theory predictions in the spec were written for the budget-limited objective and no longer follow.** "F1 falls with B among B ≥ 256 with Spearman ≤ −0.5" and "sigmoid has the lowest F1 at 80% of large batch sizes" both described how far training gets in 200 epochs. They are replaced below, before the table is built, and the spec is updated with this reason.
- **The budget-sensitivity expectation (Spearman ≥ 0.9 between the standard and the doubled-budget objective) assumed a landscape with large differences.** On a flat landscape two noisy evaluations of the same configurations cannot correlate at 0.9. It is restated below.
- **Order of runs.** One training now costs about 65 s on average instead of 17 s, so running the tuners one training at a time before the table would add about 1.7 hours. The table for seed 0 is built first in the pool and the tuners then read the store. That the tuners train on demand from an empty store is shown by `test_isolation`, and that stored values equal fresh training by the retraining row.
- **Table size.** design.md's rule gives 67 s × 369 × 3 / 12 = 103 minutes, just above its 90-minute limit for three seeds. The rule protected the schedule. The table runs in the background while the validation code and the report are written, and a flat landscape needs the seed-averaged table to tell signal from noise, so all three seeds are built: seed 0 first (the tuners need it), then seeds 1 and 2.

## Pilot at convergence (task 2.5, second pass): lr 0.1, patience 10, cap 5,000

27 trainings in 5.5 minutes with 12 processes. **All 27 converged, none diverged**, so lr stays 0.1.

| B | activation | seed 0 | seed 1 | seed 2 | mean | best epoch | mean seconds |
|---|---|---|---|---|---|---|---|
| 16 | relu | 0.9719 | 0.9697 | 0.9660 | **0.9692** | 31–36 | 22 (all B = 16) |
| 16 | sigmoid | 0.9645 | 0.9672 | 0.9663 | 0.9660 | 133–172 | |
| 16 | tanh | 0.9615 | 0.9608 | 0.9663 | 0.9628 | 44–56 | |
| 130 | relu | 0.9628 | 0.9662 | 0.9630 | 0.9640 | 175–207 | 45 (all B = 130) |
| 130 | sigmoid | 0.9635 | 0.9657 | 0.9648 | 0.9647 | 807–904 | |
| 130 | tanh | 0.9622 | 0.9582 | 0.9648 | 0.9617 | 272–369 | |
| 1024 | relu | 0.9612 | 0.9641 | 0.9598 | 0.9617 | 903–1,220 | 157 (all B = 1024) |
| 1024 | sigmoid | 0.9492 | 0.9563 | 0.9547 | 0.9534 | 3,071–**4,153** | |
| 1024 | tanh | 0.9587 | 0.9567 | 0.9619 | 0.9591 | 1,534–1,697 | |

- **σ_seed = 0.0026** (pooled over the 9 configurations). **σ_obj = 0.0059** (SD of the 9 seed-0 values). The whole spread of the objective is only 2.3 noise SDs.
- **`alpha` = (σ_seed / σ_obj)² = 0.19 → 0.2** by design.md's rule (one significant figure). `BO["alpha"] = 0.2`. The package default is 1e-6.
- **Cap raised once more, to 10,000.** One run needed 4,153 epochs, which is 83% of 5,000. With 24 table runs in that corner (B ≥ 814, sigmoid, 3 seeds) and a seed SD of about 540 epochs, at least one would probably have hit 5,000. The cap only has to never bind; a converged run gives the same value under any cap above its last epoch.
- The pilot rows (caps 200 and 5,000) are kept in `results/pilot/evals_pilot.csv`. `results/evals.csv` starts empty for the table at cap 10,000.
- Mean training time 75 s in the pilot, which over-weights B = 1024. Over the log-spaced grid I expect about 55 s, so about 45 minutes per seed with 12 processes on this loaded host.

## Predictions for the table, the replays and the final models (tasks 5.2, 5.3 and 6.1; written 2026-12-09)

Written while the seed-0 table was being built and **before any table row was read**. The only values seen so far are the pilot (9 configurations × 3 seeds) and the 12 probe runs above. σ = σ_seed = 0.0026 from the pilot.

### Theory rows, restated for the converged objective (replacing the two budget-limited predictions of the plan)

| row | prediction | source |
|---|---|---|
| `theory_epochs_vs_B` | Spearman(best epoch, B) ≥ 0.9 inside each activation and ≥ 0.5 over all 369 configurations (seed 0) | an epoch at batch size B has 7,614/B steps, so a larger B needs more epochs for the same number of updates. Pilot: 32 → 207 → 903 for relu |
| `theory_sigmoid_slowest` | sigmoid has the largest best epoch of the three activations at 80% or more of the 123 batch sizes | σ′(z) ≤ 1/4, while tanh′(0) = 1 and relu′ = 1 on its active side, so the hidden layer's gradient is at most a quarter as large near zero. Pilot: 148 vs 32/44, 807 vs 207/332, 3,071 vs 903/1,534 |
| `theory_f1_vs_B` | Spearman(seed-averaged F1, B) ≤ −0.2 for each activation over the 123 batch sizes (expected between −0.4 and −0.8) | at a fixed learning rate the SGD noise scale lr·N/B falls as B grows, and large-batch training generalizes slightly worse (Keskar et al. 2017; Smith & Le 2018). Pilot means fall for all three: relu 0.9692 → 0.9640 → 0.9617, sigmoid 0.9660 → 0.9647 → 0.9534, tanh 0.9628 → 0.9617 → 0.9591 |

### Noise, regret and the tuners' choices

| row | prediction | source |
|---|---|---|
| `noise_floor` | pooled seed SD over the table between 0.0018 and 0.0035 (pilot: 0.0026). Reported next to the SD across configurations and the gap between the two tuners' choices | pilot |
| `winners_curse` | the 10 configurations with the highest seed-0 value score lower on seeds 1–2: mean drop > 0, expected 0.002 to 0.006 | regression to the mean: selection intensity of the top 10 of 369 (about 2.3 SD) times σ²/σ_total ≈ 2.3 · 0.0026² / 0.004 ≈ 0.004 |
| `regret_ga`, `regret_bo` | the choice's seed-averaged F1 is within 3 SE of a difference of two 3-seed means (3·σ·√(2/3) = 2.45 σ ≈ 0.0064) of the best seed-averaged value in the table. Caveat written now: that best value is itself a maximum over 369 noisy means, inflated by up to about 0.004, so even a perfect choice shows a positive regret | the tuners should land within noise of the best |
| `ga_raw_pressure` | in the deliverable GA run, under raw weights the best individual's selection probability would be at most 1.25/N in every generation (expected about 1.01/N, since F1 values are within 1% of each other) | fitness-proportional selection on values in a narrow band |
| `ga_last_vs_best` | the best-ever individual has fitness ≥ the chosen one by definition; reported whether it is still alive in the last generation. Expected: it has died (lifespan 2 generations, 66% of children are mutated) | no elitism |

### Replays on the seed-0 table (500 seeds for GA and random search, 20 for BO)

| row | prediction | confidence |
|---|---|---|
| `replay_shift_vs_raw` | the GA's result has a higher mean table value with shifted weights than with raw weights, by more than 2 SE (expected +0.001 to +0.002) | high |
| `replay_age_cost` | the best individual of the whole run is strictly better than the result (last generation's best) in at least 10% of seeds (expected above 50%) | high |
| `replay_ga_vs_random` | reported, with a direction predicted: at the same number of distinct trainings the GA's *result* has a larger regret than random search's best-so-far, because the GA forgets its best; the GA's *best-ever* is about equal to random search | medium. In a 369-configuration space dominated by noise I do not expect the GA to beat random search |
| `replay_bo_vs_random` | at 25 distinct trainings, BO's mean regret is not larger than random search's | **low**. The landscape is nearly flat, so the surrogate has little structure to use. It should still find the small-B/relu region, whose seed means are about 0.005 higher |
| `replay_alpha` | with the measured noise term (0.2) BO's mean final regret is not larger than with the package default (1e-6) by more than 1 SE, and it makes at least as many repeated suggestions | low. At 1e-6 the GP must pass through every noisy point, which should shrink its length scale and make it explore almost at random |

### Controls, budget, surrogate, final models

| row | prediction | source |
|---|---|---|
| `control_shuffled` | training labels permuted (validation labels true): objective ≤ 0.121 = 0.1 + 3·√(0.1·0.9/1903) | no label signal |
| `control_untrained` | validation macro-F1 of the three untrained models ≤ 0.121 | random weights |
| `budget_sensitivity` (**restated**) | patience 20 and cap 20,000 on every eighth code plus the largest (17 batch sizes × 3 activations, seed 0): the mean change of the objective is between 0 and +0.0026 (one σ). The original expectation, Spearman ≥ 0.9 with the standard objective, assumed large differences between configurations; on a flat landscape two noisy evaluations cannot correlate that strongly, so the correlation is only reported (expected 0.3 to 0.7). Runs that reach the cap are counted (expected 0) | a longer patience can only move the best epoch later and lower the validation loss; the F1 should change by less than the seed noise |
| `surrogate_coverage` | at least 80% of the 369 seed-0 table values lie within the final surrogate's mean ± 1.96·√(std² + alpha·s_y²), where s_y is the SD of the observed targets. The band includes the noise term because the table values are single noisy evaluations. Coverage of the latent band (std only) is reported too | a calibrated GP gives about 95% |
| `final_*` | each final model's test macro-F1 is above 0.121 and within 3·√(p(1−p)/1049) ≈ 0.017 of its configuration's seed-averaged validation value | the test set comes from the same writers |

## `validate.py ops`, full run (tasks 2.4, 3.3, 4.3): **45/45 PASS**, exit 0, about 7 minutes next to the table build

BO rows against the expectations written above (alpha = 0.2):
- `bo_known_interior`: **12 of 12 seeds** reach ≥ 0.99 (threshold 10); best values 0.9999–1.0. Repeated configurations per 30-evaluation run: 3 to 11.
- `bo_known_boundary`: **12 of 12 seeds** find the boundary optimum exactly (1.0). **Repeats: 15 to 19 of 30 evaluations.** Once BO has found an optimum at the edge of the range it keeps suggesting the same configuration. This is the repeated-suggestion edge case at full strength: without the store, more than half of the trainings would have been wasted, and with `allow_duplicate_points=False` the package would have silently skipped them and printed the previous row again.
- `bo_progress`: 16 rows, 0 escape characters, largest printed target 0.9999379 against the result's 0.999938; the result is the first best row (k = 39, tanh; the true optimum is k = 40).
- `bo_exact_repeat`: 2 more points registered, no error, the run continued (9 objective calls).
- `bo_constant` completes; `bo_deterministic`: the same seed gives the same sequence.
- `test_isolation`: with only the training files present and an epoch cap of 3, the GA chose (B 33, relu), BO chose (B 103, sigmoid), and `final` reported "test data missing". Both tuners trained on demand from an empty store.
- `f1_constant` now PASS (p from integer counts). `determinism`: the spawned worker returns the bit-identical objective 0.7981533009377073.

## Spec scenario map: Genetic Algorithm (task 3.4)

| scenario (hyperparameter-tuning spec) | implemented at (`automl.py`) | checked by |
|---|---|---|
| Range ends; evaluated configurations in the space | `BATCH` (floor(16·64^(k/127) + 0.5)); `decode`; `to_k` clips to [0, 127] | `chromosomes`, `bo_mapping`, `ga_record` (runs) |
| Decoding; all chromosomes valid | `decode`: 7 bits, highest first, + activation gene | `chromosomes` |
| Proportional selection; zero weight; invalid weight | `roulette`: validation, cumsum, `searchsorted(side="right")` | `roulette_frequencies`, `roulette_zero_weight`, `roulette_invalid`, `roulette_wheel_end` |
| Close fitness values; all equal | `ga`: `w = fit − fit.min() if shift else fit`; `roulette`: equal weights if the sum is 0 | `roulette_close_fitness`, `roulette_equal`, `ga_shift_excludes_worst`, `ga_flat_fitness`, `ga_all_zero` |
| Complementary parents; identical parents | `crossover`: cut from `rng.integers(1, 8)`, tails swapped | `crossover_form`, `crossover_conserves`, `crossover_identical` |
| Mutation probability limits | `mutate`: `rng.random(8) < pm`; activation moves by +1 or +2 mod 3 | `mutation_rate` |
| The best individual is the oldest; fixed lifespan | `ga`: `pop = pop[n_children:] + children` on a list ordered by birth | `age_oldest_best`, `age_lifespan` |
| Record of a run | `ga` returns one row per individual per generation; `run_ga` writes `population.csv`, `summary.json`, `fitness.png` | `age_lifespan` (13 × 12 rows), `ga_record` (runs) |
| The best individual has died | `ga_result`: first maximum of the last generation, and of all rows | `ga_parameters` (zero generations), `ga_last_vs_best` (runs) |
| More children than individuals; zero generations | `ga`: parameter loop raising `ValueError` naming the parameter, before the first evaluation | `ga_parameters` |
| Genetic Algorithm repeated | all randomness from `default_rng(seed)` | `ga_deterministic` |

Functions and callers (grep): `decode` 2 (`ga`, checks), `roulette` 1 in `ga` plus direct checks, `crossover` and `mutate` likewise, `ga` 2 (`run_ga`, checks and replays), `ga_result` 2. pyflakes is clean on both files.

## Dry run of `validate.py runs` on a fake table (2026-12-09, while the seed-0 table was building)

To find bugs in the `runs` check code before the real table existed, it was run once in a scratch folder on a **fake** table (a falling line in log B plus Gaussian noise of SD 0.0026). Nothing from it is a result. Two things came out of it:

1. Layout fixes: the genome map's colorbar overlapped the last generation; two plot titles were cut off.
2. **A design problem with the measured noise term, seen before the real BO run.** On the fake table, BO with alpha = 0.2 trained only about 9 distinct configurations in 50 evaluations (41 repeats), against about 48 with the package default 1e-6, and ended with a larger regret. Cause, by reasoning: the GP's noise term says "each evaluation of the same point is a new noisy draw", so re-sampling the best region looks informative. But the tuning objective has a fixed training seed and is deterministic: a repeat returns the identical number and teaches nothing. The pilot's "measured noise" is noise *across seeds*, which BO never sees. The plan's rule (alpha from the seed SD) mixed these up.

**Decision rule for the deliverable run, written now, before any BO replay on the real table:** the deliverable keeps alpha = 0.2 (the plan's rule) unless, over 20 BO seeds on the real seed-0 table, it trains fewer than half as many distinct configurations as alpha = 1e-6 **and** has the larger mean final regret. In that case the deliverable uses the package default 1e-6, the change is reported, and the `replay_alpha` prediction stays on record as wrong. Both settings stay in the replays either way.

## Mutation tests of the checks (added during implementation; expectations written before the first run)

The `ops` group passes, but a passing check only matters if it would fail on a wrong implementation. `validate.py mutants` re-defines one function of `automl.py` with a deliberate bug (a one-line change of its source), re-runs the section of `ops` that should notice, and restores the function. **Expectation for every mutant: its target row FAILs.** A mutant that survives means the check is too weak, and the check is fixed, not the expectation.

Thinking the mutants through before writing them already showed three weak spots, fixed first:
- `bo_mapping` only tested log2_B = 4, 5, 10 and reachability, which a floor (instead of nearest) mapping also satisfies. It now also requires every one of the 100,000 draws to map to the *nearest* code (distance at most half a step, 3/127).
- `chromosomes` tested the all-zero and all-one chromosomes, which read the same in either bit order. It now also decodes the spec's example `0010101`·tanh → k = 21, B = 32.
- No row tested *where* the objective is read. New row `convergence_rule`: for (B = 64, relu) the history from `train` must have its best epoch at the argmin of the validation loss and end exactly 10 epochs later, and `evaluate` must return the validation F1 of that epoch (expected exactly; pilot value: best epoch 137 of 147, F1 0.9677).

| mutant (one-line bug) | target row(s) that must FAIL |
|---|---|
| `load`: white-background images are not inverted | `data_polarity` |
| `split`: the training part is the whole permutation (validation samples leak into training) | `split` |
| `macro_f1`: returns accuracy | `f1_not_accuracy`, `f1_constant` |
| `train`: the last partial batch is dropped | `batch_of_one`, `batch_larger_than_data` |
| `train`: patience off by one (`>` instead of `>=`) | `convergence_rule` |
| `evaluate`: F1 read at the last epoch instead of the best epoch | `convergence_rule` |
| `decode`: bits read lowest first | `chromosomes` |
| `roulette`: uniform draw that ignores the weights | `roulette_frequencies`, `roulette_zero_weight` |
| `crossover`: cut drawn from 0..8 | `crossover_form` |
| `mutate`: the activation always moves to the next value | `mutation_rate` |
| `ga`: weights never shifted | `ga_shift_excludes_worst` |
| `ga`: replacement by fitness (the 6 worst leave) instead of by age | `age_oldest_best` |
| `to_k`: floor instead of nearest | `bo_mapping` |
| `optimizer`: `allow_duplicate_points=False` | `bo_exact_repeat` |
| `bo`: color codes not removed | `bo_progress` |

## `validate.py ops`, second full run after the three strengthened checks: **46/46 PASS**, exit 0

- `convergence_rule` (new): lowest validation loss at epoch 137 of 147, so training ended exactly 10 epochs later; `evaluate` returned best epoch 137, 147 epochs, objective 0.9677 = the F1 at the lowest-loss epoch. The F1 at the last epoch was 0.9678, a different number, so reading the wrong epoch would be noticed.
- `chromosomes` now also decodes `0010101`·tanh → k 21, B 32, tanh. `bo_mapping`: largest distance from a draw to its code 0.0236 = half a step (3/127).

## `validate.py mutants`: **15/15 injected bugs are caught** (two runs)

First run: 15/15, but two mutants were only "caught" because a check crashed, which my first runner counted as a detection:
- the uniform-roulette mutant called `rng.integers`, which the stub generator of `roulette_wheel_end` does not have (AttributeError);
- with color codes left in the progress text, the `bo_progress` check failed while parsing a number (ValueError) before it could record its row.

A crash is not the evidence I want (the target row never ran or never recorded FAIL). Changes, then a second run:
- the runner now counts **only rows that record FAIL**; a crash is reported but is not a detection;
- the uniform-roulette mutant is written with `random()` so that every roulette row runs against it;
- `bo_progress` and `bo_run` parse a cleaned copy of the progress text, so a text with color codes fails the row instead of the parser.

Second run, rows that FAIL under each bug (target rows in bold):

| injected bug | rows that FAIL |
|---|---|
| images not inverted | **data_polarity** |
| validation leaks into training | **split**, data_duplicates |
| macro-F1 → accuracy | **f1_not_accuracy**, **f1_constant**, f1_absent_class, f1_reference, determinism |
| last partial batch dropped | **batch_of_one**, **batch_larger_than_data**, sgd_step, determinism |
| patience off by one | **convergence_rule** |
| objective read at the last epoch | **convergence_rule** |
| chromosome bits reversed | **chromosomes** |
| roulette uniform | **roulette_frequencies**, **roulette_zero_weight**, roulette_close_fitness, roulette_wheel_end, ga_shift_excludes_worst, ga_known_optimum |
| crossover cut 0..8 | **crossover_form** |
| activation always mutates to the next value | **mutation_rate** |
| weights never shifted | **ga_shift_excludes_worst**, ga_known_optimum |
| replacement by fitness | **age_oldest_best**, age_lifespan |
| floor instead of nearest | **bo_mapping** |
| exact repeats not registered | **bo_exact_repeat** |
| color codes left in | **bo_progress** |

Two side observations: without shifted weights (and with a uniform wheel) the GA no longer reaches the known optimum in 80 of 100 seeds, so `ga_known_optimum` is sensitive to selection actually working. `determinism` fails for the two training mutants because its spawned worker imports the unmutated file, so main and worker disagree.

## Seed-0 table with the 10-epoch patience rule: complete, and **invalid** (false convergence at large batch sizes)

`python automl.py table --seeds 0` finished: 369 runs, 0 capped, 0 diverged, 6.2 CPU-hours, largest best epoch 5,164 (B = 991, sigmoid). The objective ran from **0.9049** to 0.9719 (mean 0.9620, SD 0.0066).

**The low end is an artifact.** Ten configurations scored below 0.95, all at large batch sizes, and all stopped far earlier than their neighbours:

| B | activation | objective | best epoch | neighbours |
|---|---|---|---|---|
| 841 | sigmoid | 0.9049 | 832 | B = 814 sigmoid: best epoch 2,113; B = 991 sigmoid: 5,164 |
| 691 | sigmoid | 0.9065 | 687 | |
| 691 | tanh | 0.9067 | 214 | typical tanh at this B: above 1,000 |
| 928 | sigmoid | 0.9117 | 1,310 | |
| 627, 814, 738 | sigmoid | 0.9373, 0.9425, 0.9460 | 1,425, 2,113, 2,113 | |
| 841 | relu | 0.9490 | 410 | |

**Diagnosis** (six of these configurations trained again without early stopping, 2,500 to 6,000 epochs, validation loss recorded every epoch; `bump_probe` in the scratchpad, nothing stored):

| configuration | 10-epoch rule stops at | lowest loss within the horizon | F1 there | longest wait between two new lows before it | waits of 10 epochs or more |
|---|---|---|---|---|---|
| B 841, relu | epoch 420 (F1 0.9490) | epoch 1,688 of 2,500 | 0.9645 | 424 epochs = 4,240 updates | 28 |
| B 691, tanh | 224 (0.9067) | 2,235 of 3,500 | 0.9634 | 182 epochs = 2,184 updates | 37 |
| B 841, sigmoid | 842 (0.9049) | 5,987 of 6,000 (still falling) | 0.9640 | 137 epochs | 160 |
| B 691, sigmoid | 697 (0.9065) | 5,961 of 6,000 (still falling) | 0.9651 | 132 epochs | 153 |
| B 814, sigmoid | 2,123 (0.9425) | 5,978 of 6,000 (still falling) | 0.9629 | 30 epochs | 84 |
| B 928, sigmoid | 1,320 (0.9117) | 5,985 of 6,000 (still falling) | 0.9640 | 44 epochs | 104 |

Two causes, both specific to large batches:
1. **An epoch is not a fixed amount of training.** At B = 16 an epoch is 476 updates; at B = 841 it is 10. "10 epochs without improvement" is 4,760 updates in one case and 100 in the other.
2. **Large-batch training at lr 0.1 is not monotone.** The validation loss rises above its running minimum by up to 24% (B = 691, tanh, epoch 677) and comes back; the training loss rises with it. Runs go tens to hundreds of epochs between two new lows, dozens of times. A 10-epoch patience therefore stops such a run at an arbitrary early point. This was not limited to the ten visible outliers: most large-batch values in the table were read too early (B = 814 sigmoid "converged" at 0.9425 and reaches 0.9629).

A useful regularity came out of it: the number of *updates* to reach the lowest loss is roughly the same at every batch size (relu about 15–17 thousand at B = 16 and at B = 841; tanh 21–27 thousand; sigmoid above 60 thousand). So large batches cost more samples for the same result.

**Simulated on the six recorded curves, patience counted in updates:** 1,000 updates stops relu and tanh slightly early (0.9628, 0.9630); **5,000 updates reaches the lowest loss in both** (0.9645, 0.9634); the four sigmoid runs are still training at epoch 6,000 under any patience of 2,000 updates or more.

**Decision (2026-12-09): patience is counted in SGD updates: 10,000 updates without a new lowest validation loss** (converted to whole epochs per batch size: 22 epochs at B = 16, 85 at B = 64, 1,250 at B = 1024). 10,000 is 2.4 times the longest wait seen (4,240). The planned "10 epochs" was 4,760 updates at B = 16, so small batches are treated about as before and large batches equally strictly. The safety cap goes to 30,000 epochs, because sigmoid at large B is still improving at 6,000.

Consequences:
- The seed-0 table above is kept only as evidence (`results/pilot/evals_epoch_patience.csv`). The table is rebuilt under the new rule. It will cost about 15 CPU-hours per seed, mostly sigmoid at large B.
- The pilot's σ_seed, σ_obj and alpha came from values that were partly read too early at B = 130 and 1024. The pilot is rerun under the new rule and alpha is recomputed by the same formula.
- The preliminary BO replays on the invalid table (alpha 0.2: 13.4 distinct configurations, table maximum found in 20 of 20 seeds; alpha 1e-6: 40.5 distinct, 16 of 20) are void. The decision rule written before them stands and will be applied to the new table.
- Honesty note on the predictions written before the table: they stay as written. Since then I have seen the invalid table's extremes (B = 16 relu on top, the artifacts at the bottom). No prediction is changed.
- `convergence_rule` now expects the stop exactly ceil(10,000 / 119) = 85 epochs after the lowest loss at B = 64. `budget_sensitivity` doubles the patience to 20,000 updates and is now the direct test of whether 10,000 is enough.
- **Why the earlier checks did not catch this:** the pilot used B = 16, 130 and 1024 only, the 5,000-epoch probe happened to stop at plausible values, and `convergence_rule` tested B = 64, where the rule works. The exhaustive table did catch it, which is what it is for. The budget-sensitivity check (planned for later) would also have shown it.

## Pilot under the final rule (patience 10,000 updates, cap 30,000 epochs): 27 trainings, 16 minutes with 12 processes, 90 CPU-minutes

All 27 converged, none diverged, the longest ran 13,189 epochs.

| B | activation | seed 0 | seed 1 | seed 2 | mean | best epochs | mean seconds |
|---|---|---|---|---|---|---|---|
| 16 | relu | 0.9719 | 0.9697 | 0.9660 | **0.9692** | 31–36 | 13 |
| 16 | sigmoid | 0.9649 | 0.9672 | 0.9663 | 0.9661 | 172–191 | 46 |
| 16 | tanh | 0.9619 | 0.9608 | 0.9663 | 0.9630 | 49–57 | 18 |
| 130 | relu | 0.9650 | 0.9683 | 0.9646 | 0.9659 | 236–272 | 41 |
| 130 | sigmoid | 0.9651 | 0.9646 | 0.9658 | 0.9651 | 1,456–1,641 | 148 |
| 130 | tanh | 0.9639 | 0.9566 | 0.9659 | 0.9621 | 399–431 | 60 |
| 1024 | relu | 0.9664 | 0.9677 | 0.9633 | 0.9658 | 1,868–2,113 | 258 |
| 1024 | sigmoid | 0.9673 | 0.9646 | 0.9647 | 0.9655 | 11,239–11,939 | 857 |
| 1024 | tanh | 0.9644 | 0.9577 | 0.9664 | 0.9628 | 2,978–3,207 | 352 |

- **At real convergence the objective is flat.** The nine means lie between 0.9621 and 0.9692. Compare the same B = 1024 rows under the earlier rules: 0.84–0.91 with the 200-epoch cap, 0.949–0.964 with the 10-epoch patience, 0.963–0.966 now. Each fix of the convergence rule removed structure that was only an artifact of stopping early.
- **σ_seed = 0.0029, σ_obj = 0.0028** (SD of the nine seed-0 values). The spread across configurations is no larger than the seed noise.
- **`alpha` = (σ_seed / σ_obj)² = 1.07 → 1** by the same formula as before. `BO["alpha"] = 1.0`. A noise term equal to the whole target variance tells the Gaussian process that the differences it sees are mostly noise, which is what the pilot says. The decision rule written before the first replays still applies: keep the measured value unless it explores fewer than half as many distinct configurations as 1e-6 and also ends with the larger regret.
- What the hyperparameters do change is **cost**: from 13 s (B = 16, relu) to 857 s (B = 1024, sigmoid) for the same F1, a factor of 66. Updates to the lowest loss are about 15 thousand for relu, 23–27 thousand for tanh and 82–93 thousand for sigmoid at every batch size.
- Table cost estimate: about 14 CPU-hours per seed (relu 71 s, tanh 100 s, sigmoid 245 s on average over the log-spaced grid), about 1.5 hours per seed with 12 processes. All three seeds are built, seed 0 first.

## `validate.py ops` and `validate.py mutants` under the final rule (patience 10,000 updates, alpha 1.0): **46/46 PASS** and **15/15 bugs caught**

- `convergence_rule`: lowest validation loss at epoch 137 of 222, so training ended exactly 85 epochs later. The objective is 0.9677, the F1 at epoch 137. The F1 at the last epoch is 0.9700: the validation F1 keeps creeping up after the validation loss has turned, so the objective is not the largest F1 a run ever shows. That is intended (the epoch is chosen by the loss, not by the F1 itself), and the "last epoch" mutant is caught by this difference.
- BO rows with alpha = 1.0 on the noise-free synthetic objective: interior optimum 12 of 12 seeds (best 0.9998–1.0), boundary optimum 12 of 12, with 20–21 of 30 evaluations repeated at the boundary (15–19 with alpha 0.2). So a large noise term does not stop BO from finding a clear optimum; it makes it re-sample the optimum more.
- `test_isolation`: GA chose (B 33, relu), BO chose (B 148, sigmoid) with a 3-epoch cap and no test files; `final` reported "test data missing".

## Seed-0 table under the final rule: complete and valid (2026-12-09 16:28 CST)

`python automl.py table --seeds 0`: 360 trainings on top of the 9 pilot rows, 4,795 s of wall time with 12 processes, **14.8 CPU-hours** for the 369 rows (relu 2.4 h, tanh 3.3 h, sigmoid 9.1 h).

- **369 of 369 converged, 0 diverged, 0 reached the 30,000-epoch cap.** Largest best epoch 11,734 (B = 991, sigmoid).
- **No value below 0.95.** The ten artifacts of the 10-epoch rule are gone (B = 841 sigmoid: 0.9049 then, inside 0.9638–0.9679 now).
- Objective from **0.9619 to 0.9719**, mean 0.9652, **SD across configurations 0.0015**. That is smaller than the pilot's seed SD (0.0029): on one seed, the whole table is narrower than the noise of a single evaluation.
- By activation (123 batch sizes each): relu mean 0.9659 (SD 0.0015, 0.9627–0.9719), sigmoid 0.9661 (SD 0.0008, 0.9638–0.9679), tanh 0.9637 (SD 0.0008, 0.9619–0.9646).
- The eight highest values are all relu at B ≤ 75; the highest is **B = 16, relu, 0.9719, at the lower edge of the range** (a boundary optimum on this seed). The lowest five are tanh at B = 16–29 (0.9619).

## BO noise term: the decision rule applied (20 BO seeds per setting on the seed-0 table, `prelim_alpha.py`, 20 s)

| alpha | distinct configurations trained (of 50 evaluations) | mean final regret ± SE | table maximum found |
|---|---|---|---|
| 1.0 (measured, plan's rule) | 17.6 (13–25) | 0.0007 ± 0.0004 | 17 of 20 seeds |
| 1e-6 (package default) | 43.4 (35–48) | 0.0005 ± 0.0002 | 16 of 20 seeds |

The rule written before any replay: keep the measured value unless it trains fewer than half as many distinct configurations as 1e-6 **and** has the larger mean final regret.
- 17.6 < 43.4 / 2 = 21.7: **true**.
- 0.0007 > 0.0005: **true**.

**Both conditions hold, so the deliverable BO run uses the package default, `alpha = 1e-6`.** `BO["alpha"]` is changed in `automl.py`; `ALPHAS = (1.0, 1e-6)` in `validate.py` stays, so both settings remain in the replays.

Stated plainly, so the rule is not read as more than it is:
- The regret difference that tipped the rule (0.0002) is **inside its standard error** (about 0.00045). The two settings are not distinguishable by regret. The `replay_alpha` prediction ("the measured noise term is not worse by more than 1 SE, and repeats more") therefore looks correct, and the rule still fires, because the rule did not ask for significance. Both were written beforehand and both stand.
- The measured noise term reached the same regret with **17.6 trainings instead of 43.4**. Because repeats cost nothing (the store), it is the cheaper setting per result on this table. That is a point in its favour that the rule did not weigh.
- The argument for 1e-6 that does not depend on these numbers: the objective BO sees has a fixed training seed and is deterministic, so a repeat returns the identical value. A noise term models variation across seeds, which this objective does not have.

## The deliverable runs on the seed-0 table (task 5.1, 2026-12-09 16:31 CST)

Both runs read the store only: **0 trainings each**, the store had 388 lines before and after. Every choice is in the search space.

| | Genetic Algorithm (`python automl.py ga`) | Bayesian Optimization (`python automl.py bo`) |
|---|---|---|
| settings | N 12, 6 children, 12 generations, pc 0.9, pm 1/8, shifted weights, seed 0 | 6 random points + 44 iterations, UCB, alpha 1e-6, seed 0 |
| evaluations | 84 individuals (12 + 12 × 6) | 50 |
| distinct configurations | 57 | 38 |
| repeats (served by the store) | 27 | 12 |
| training time of the distinct configurations, one process | 7,991 s (133 min) | 8,605 s (143 min) |
| wall time of the run itself, table present | under 1 s (3.7 s with imports) | 4.1 s |
| **chosen** | **B = 30, relu**, fitness 0.9678 (best of generation 12; rank 19 of 369 in the seed-0 table) | **B = 16, relu**, target 0.9719 (rank 1 of 369: the table maximum) |
| best ever | B = 39, relu, 0.9698, born in generation 3 (rank 2 of 369), **not alive in the last generation** | the same as the choice; first reached at iteration 16 |

GA, per generation: highest fitness 0.9668 → 0.9694 (gen 1–2) → **0.9698 (gen 3–4)** → 0.9689 (gen 5–8) → **0.9659 (gen 9)** → 0.9676 → 0.9678 (gen 11–12). The highest fitness **falls twice**, when the best individual reaches age 2 and is removed. The average moves between 0.9650 and 0.9665. Selection pressure N·p(best): 1.001–1.004 with raw weights in every generation (so raw roulette would have been uniform sampling to within 0.4%), 1.6–2.5 with shifted weights. 10 self-matings (both parents the same individual). Distinct configurations in the population: 8 to 12 of 12. Individuals by activation: relu 44, sigmoid 30, tanh 10.

BO: the six random points gave 0.9639–0.9693. The package itself probed both ends of the range exactly (log2_B = 4.0 with sigmoid at iteration 7 and with relu at 16; 10.0 with tanh at 14). From iteration 16 on it kept returning to relu at the lower edge: B = 16 was suggested 5 times, B = 17, 20 and 21 three times each. The 12 repeats are all in that corner (the boundary-optimum pattern of `bo_known_boundary`). Distinct configurations by activation: sigmoid 18, relu 13, tanh 7.

Outputs present: `results/ga/{population.csv (156 rows = 13 × 12), summary.json, fitness.png}`, `results/bo/{progress.txt, evals.csv, summary.json}`. `fitness.png` opened: two labelled series (highest, average), 13 points each, title and axis labels present; the fall of the highest fitness at generations 5 and 9 is visible. **Task 3.2's plot check is closed with this.**

## Final models (task 5.3, 2026-12-09 16:32 CST)

Each choice retrained on all 9,517 non-test samples for its stored best epoch, seeds 0, 1, 2 (33 s and 26 s).

| | GA choice (B = 30, relu, 57 epochs) | BO choice (B = 16, relu, 32 epochs) |
|---|---|---|
| **test macro-F1, seed 0 (the deliverable)** | **0.9710** | **0.9705** |
| seeds 1, 2 | 0.9696, 0.9766 | 0.9727, 0.9720 |
| mean ± SD over the three seeds | 0.9724 ± 0.0037 | 0.9717 ± 0.0011 |
| without the 5 test images that are copies of training images | 0.9709, 0.9695, 0.9765 | 0.9704, 0.9726, 0.9718 |
| training macro-F1 at the last epoch | 0.9996–0.9997 | 0.9997–0.9998 |

The two test values differ by 0.0005 on seed 0, about a seventh of the GA model's own seed SD. The five copied test images change the third decimal place by at most 0.0001–0.0002.

Each directory holds `history.csv` (171 and 96 rows: epochs × 3 seeds), `train_f1.png` and `metrics.json`. Both plots opened: three labelled curves, title naming the configuration, axis labels. `load("test")` has **one caller in `automl.py`** (`final`). `validate.py` also loads the test images once, in the `data_duplicates` row, to count byte-identical copies: no labels, no model. The spec's isolation requirement now says so explicitly.

## `validate.py ops` and `validate.py mutants` with the deliverable's BO setting (alpha 1e-6): **46/46 PASS** and **15/15 bugs caught** (2026-12-09 16:33–16:42 CST; 2.4 and 6.4 minutes)

Re-run because `BO["alpha"]` changed. Only the BO rows can differ from the previous run:
- `bo_known_interior`: 12 of 12 seeds reach the planted optimum exactly (best value 1.0 in every seed; 0.9998–1.0 with alpha 1.0). Repeated configurations per 30-evaluation run: 15–17.
- `bo_known_boundary`: 12 of 12 seeds, best 1.0, repeats 18–20 of 30 (20–21 with alpha 1.0).
- So on a smooth noise-free objective the default noise term also re-suggests the optimum about half the time, at an interior optimum too. Repeats come from exploitation of a clear maximum, not only from the noise term. On the real table (rough at small scales) it was the other way round: 12 repeats with 1e-6 against about 32 with 1.0.
- `bo_progress`: 16 rows, 0 escape characters, result (k 40, tanh) = first best row. `bo_exact_repeat`: 2 more registered, 9 objective calls. `bo_constant`: completes with target 0.0. `bo_deterministic`: identical for one seed, different for another.
- `test_isolation`: GA chose (B 33, relu), BO chose (B 118, relu) with a 3-epoch cap and no test files; `final` reported "test data missing".
- Mutants: every one of the 15 injected bugs makes its target rows FAIL, as before. The three BO mutants (floor mapping → `bo_mapping`; repeats not registered → `bo_exact_repeat`; color codes left in → `bo_progress`) are caught with the new setting too.

## A control added before `validate.py runs`: is BO's result on this table a boundary effect? (written 2026-12-09, before the control was run)

What I have seen so far, all on the real seed-0 table: the deliverable BO run chose the table maximum (B = 16, relu), which lies on the lower edge of the batch-size range. Its progress output shows the package probing the edges exactly (log2_B = 4.0 at iterations 7 and 16, 10.0 at iteration 14). The preliminary replays found the table maximum in 16–17 of 20 seeds, and a layout preview of the efficiency plot (real seed-0 replays) shows BO's median regret reaching 0 after about 16–25 distinct trainings while random search stays near 0.003. A layout preview of the surrogate plot also shows that with alpha = 1e-6 the Gaussian process becomes a constant with narrow dips at the evaluated points after about 30 evaluations.

So BO's advantage here may not come from modelling the landscape. A Gaussian process is most uncertain at the edges of its domain, so an upper-confidence-bound search evaluates the edges early, and on this seed the best configuration happens to sit on an edge.

**Control (`replay_bo_boundary`):** the same 20 BO replays and 500 random-search replays on the seed-0 table with one value changed: the table maximum is replaced by the table median, so the best configuration is no longer on the boundary (the next best are relu at B = 39, 18, 20, 75).

**Prediction (medium confidence):** after 25 distinct trainings BO's mean regret on that table is not smaller than random search's by more than 2 SE. In words: without a winner on the edge, BO does not beat random search on this landscape. If the row FAILs, BO has an advantage that is not explained by the boundary, and the report says so.

## Clean-environment run (task 8.1, 2026-12-09 16:51–16:55 CST)

The 23 files git would publish (`git ls-files --others --exclude-standard`: source, README, requirements, report, results; no `data/`, `.venv/` or handout) were copied to an empty scratch directory. Then the README's setup, as written: `python3 -m venv .venv`, `pip install -r requirements.txt` (exit 0, 86 s), `automl.py data --src …/Assignment3-data` (3 s), `validate.py ops` (143 s).

- **46/46 PASS, exit 0.** Row names and results are the same as in the development environment, and **the observed text of every one of the 46 rows is identical**, including the bit-level values (`determinism`: 0.7981533009377073).
- The four data files built there are byte-identical (md5) to the development ones.
- So the pinned requirements install from scratch and reproduce the checks. If `automl.py` or the `ops` part of `validate.py` changes after this point, `ops` is run again in that copy.

## Independent code review (2026-12-09, 16:52–17:17 CST): findings, decisions, and corrected expectations

A second reviewer (a fresh agent that saw the assignment text and the two source files, not my conclusions) read `automl.py` and `validate.py`, read-only. It found **no correctness bug on the main path of `automl.py`** and no mismatch with the assignment, and 12 findings elsewhere. I checked each one. All of this happened **before `validate.py runs` was ever run on the real table**, so the corrections below are not reactions to its results.

### 1. The seed noise is mostly shared, so my standard errors were wrong (confirmed by me on the store, 318 configurations with seeds 0 and 1)

| activation | seed 1 − seed 0: mean | SD | sign |
|---|---|---|---|
| relu | +0.0013 | 0.0015 | negative in 20% |
| sigmoid | −0.0003 | 0.0015 | negative in 55% |
| tanh | **−0.0054** | 0.0017 | **negative in 107 of 107** |

For one seed every configuration starts from the same weights and sees the same per-epoch shuffles. A change of seed therefore moves all configurations of an activation together. The same cause shows inside seed 0: only 218 distinct objective values among 369; 40 tanh configurations (B = 126 to 1024) have the bit-identical value 0.964444722811628 (identical validation predictions at their best epochs); and 24 configurations of all three activations have their lowest validation loss at the same epoch, 635.

Consequences, and what changes:
- The pooled seed SD σ (about 0.0025–0.0029) is **not** the noise of a comparison between two configurations. Two configurations of one activation differ by much less than σ·√2 from seed to seed; two of different activations by more.
- **Noise model used from now on:** f(c, s) = μ(c) + shift(activation of c, s) + ε(c, s). `shift` is the mean seed deviation over the 123 configurations of an activation (9 numbers); σ_ε is the SD of what is left (732 degrees of freedom). `noise_floor` reports σ, the SD of the shifts, and σ_ε. Its written prediction (σ between 0.0018 and 0.0035) is about σ and stays.
- **`regret_ga`, `regret_bo`:** the written prediction is "within 3 SE of a difference of two 3-seed means". The formula I put behind it, 3·σ·√(2/3), assumed independent noise and is too loose for two relu configurations (about 0.006 where the right value is near 0.003). Corrected SE: √((2σ_ε² + [different activations]·Var_s(shift_a − shift_b)) / 3). The prediction's wording is unchanged; its number becomes stricter. Reason for the change: the independence assumption is refuted by the table above.
- **`winners_curse`:** the raw drop of the seed-0 top 10 on seeds 1–2 is confounded with the shift of their activation (relu scores higher on seed 1). Corrected measure: the drop of the top 10 **in excess of the average drop of all configurations of their activation**. Prediction unchanged in kind: the excess drop is positive. The raw drop is still printed. The expected size written before (0.002–0.006) assumed σ = 0.0026 of independent noise and is now too large; with σ_ε near 0.0015 I expect 0.001–0.003.
- The "noise removed" spread across configurations subtracts σ_ε²/3, not σ²/3.
- Meaning for the report: the tuners see seed 0 only, and on one seed the differences between configurations of an activation are *more* reliable than σ suggests (common random numbers), while the ranking *between* activations can flip with the seed (tanh is 0.005 lower on seed 1).

### 2. `surrogate_coverage` cannot fail for a collapsed surrogate (confirmed)

A Gaussian process at its prior covers about 95% of the table by construction, so "at least 80% covered" says nothing about the fit. Confirmed on the deliverable run's 50 evaluations: with alpha = 1e-6 the fitted Matérn length scale is **0.0148** in log2(B), a third of one grid step (0.047); with alpha = 1.0 it is 1.99, a third of the range. The reviewer measured the mean within 0.0002 of its median on 89.8% of the grid, 96.4% coverage, and an RMSE of 0.00225 against 0.00155 for a constant.
- The coverage row stays as predicted (it will pass, and the report says why that proves little).
- **New row `surrogate_skill`:** the RMSE of the surrogate mean to the seed-averaged table is below the RMSE of a constant (the mean of the table). **I already know from the review that this fails on seed-0 values, so this is not a prediction; it is a FAIL recorded with its cause:** the default noise term forces the process through every point of an objective that is rough at the scale of one grid step, the fitted length scale shrinks below the grid, and the surrogate predicts its prior mean everywhere except at the evaluated points. The row also prints the fitted length scale for both noise terms.
- This is the cost of the rule that chose 1e-6. The rule stays applied as written; the report states both sides.

### 3. Other findings and what was done

| # | finding | verified | action |
|---|---|---|---|
| 2 | `final` crashes with `IndexError` if the chosen configuration diverged (`best_epoch` 0 → 0 epochs) | by reading | `final` now stops with a clear message. New row `final_diverged` |
| 4 | `sgd_step` compares one update, and the first step of momentum SGD equals plain SGD, so the row cannot show "no momentum" | reviewer ran it | the row now compares **two** updates; new mutant "momentum 0.9" must make it FAIL |
| 5 | the `repeat` flag is only compared with a number derived from itself | by reading | independent recount (a row is a repeat iff its (B, activation) appeared in an earlier row) in `bo_progress`, `bo_known_*` and `bo_run`; `bo_run` also checks that the chosen (B, activation) is the first row holding the largest target; new mutant "repeat flag always False" |
| 6 | `at()` keeps a finished run's last value, so "after 25 distinct trainings" is mislabelled for BO runs that trained fewer (alpha 1.0: 15–21) | reviewer ran it | the behaviour is intended (a finished run has its final answer); the row texts, the plot axis and the report now say "at most n distinct trainings", and the mean number of distinct trainings per BO run is printed |
| 7 | ranks are arbitrary under ties (`index` in a sorted list) | reviewer computed (1024, tanh): rank 272 reported, 232 strictly better | rank = 1 + number of strictly better configurations |
| 8 | `final_*` rows do not tie `metrics.json` to the current choice | by reading | the rows now also require B and activation = the tuner's choice, `n_train` = 9,517 and `epochs` = the stored best epoch |
| 9 | `bo --out .` would overwrite the store (`results/evals.csv`) | reviewer checked the path | `--out` must name a subfolder; new row `guards` |
| 10 | `ga` accepts non-integer N, n_children, generations (error only after 12 evaluations); `table --k -1` trains B = 1024, `--k 128` is a bare `IndexError`; `bo --init_points 0` gets one random point from the package anyway | reviewer ran them | all rejected with `ValueError` before any evaluation; `ga_parameters` and `guards` cover them |
| 11 | `ga_last_vs_best` asserts a maximum over a superset; "largest printed target = result" allowed 5e-4 where 7 decimals are printed | by reading | `ga_last_vs_best` now recomputes both individuals from `population.csv` and compares them with `summary.json`; the printed tolerance is 5e-8 |
| 12 | `roulette` returns an out-of-range index for subnormal weights ([5e-324, 0]) and for a sum that overflows ([1e308, 1e308]); my comment "r < total always" is false for subnormals | reviewer ran it | the index is limited to the last positive slice and a non-finite sum raises `ValueError`. Unreachable with F1 differences, but the function now does what its comment says. `roulette_wheel_end` and `roulette_invalid` cover both |

My claim from earlier in this log, "the end-of-wheel cap is unnecessary", was wrong for subnormal weights; the cap is back.

### Expectations for the new and changed `ops` rows (written before they run)

- `sgd_step`: two full-batch updates on 50 samples equal w₂ = w₁ − lr·∇L(w₁), w₁ = w₀ − lr·∇L(w₀), computed with separate autograd calls, within 1e-6. With momentum 0.9 the second update differs by 0.9·lr·∇L(w₀), far above the tolerance.
- `roulette_wheel_end`: as before, plus weights [5e-324, 0] over 1,000 draws → always index 0.
- `roulette_invalid`: four `ValueError`s (NaN, negative, infinite, and a sum that overflows).
- `ga_parameters`: nine named `ValueError`s (the six before plus N = 12.0, n_children = 6.0, generations = 12.0) with 0 objective calls.
- `bo_progress`: also, the repeat flags of the 16 rows equal an independent recount, and the largest printed target equals the result within 5e-8.
- `bo_known_interior`, `bo_known_boundary`: also, in all 12 runs the repeat flags equal the recount.
- `guards` (new): `bo` with 0 initial points or a negative number of iterations raises `ValueError` with 0 objective calls; `table` with k = −1 or 128 raises `ValueError` and trains nothing; `run_ga` and `run_bo` with `--out .` raise `ValueError` and an existing store file is byte-identical afterwards.
- `final_diverged` (new): with lr = 1e30 a small GA run finishes (every fitness 0.0), and `final` then stops with a message that names the diverged choice; no traceback and no `metrics.json`.
- New mutants, each must make its target FAIL: "SGD with momentum 0.9" → `sgd_step`; "repeat flag always False" → `bo_progress` (only if that 16-evaluation run contains a repeat; if it does not, the check run is lengthened until it does).

## After the review fixes: `validate.py ops` **48/48 PASS**, `validate.py mutants` **18/18 bugs caught** (2026-12-09 17:23–17:33 CST)

New and changed rows against the expectations written above:
- `sgd_step` (two updates): largest weight difference 7.45e-09. The new mutant "SGD with momentum 0.9" makes it FAIL, so the row now does show plain SGD.
- `final_diverged`: `final` stopped with "final ga: the chosen configuration (B=64, relu) diverged during tuning; there is no model to fit"; no output folder.
- `roulette_wheel_end`: 0 wrong of 10,000, and the subnormal weight always gives index 0. The new mutant "roulette without the limit at the end of the wheel" makes exactly this row FAIL: the limit is needed, and my earlier removal of it was a mistake that no check could see at the time.
- `roulette_invalid`: 4 of 4. `ga_parameters`: 9 of 9 named errors with 0 objective calls.
- `bo_progress`: 2 repeats flagged, 2 recounted (so the 16-evaluation run does contain repeats, and the new mutant "repeat flag never set" is caught by it). `bo_known_*`: flags equal the recount in 12 of 12 runs each.
- `guards`: 6 of 6 `ValueError`s, 0 objective calls, store untouched.
- The training path of `automl.py` (from `load` to `_job`) is textually identical to the version that built the table; the diff of that region is empty. Only guards, the roulette limit and two plot sizes changed.

One of my new expectations was wrong, found on the real BO run before the official `runs`: "the largest printed target equals the result within 5e-8" assumed the package rounds to 7 decimals. **It cuts them:** over the 50 rows of the deliverable run, target − printed lies between 2.1e-09 and 9.9e-08 and is never negative (0.9719451757… is printed as 0.9719451). The condition is now 0 ≤ target − printed < 1e-7 in `bo_progress` and `bo_run`.

A crash test of the whole `runs` group in a scratch folder (real seed 0, GA run, BO run and final fits; stand-in values for seeds 1–2 and for the doubled-budget rows) ran all 26 rows without an exception. Its numbers are not results. The three rows in it that depend only on real data passed (`stored_equals_fresh`: the revised code reproduces five stored values bit for bit; `ga_record`; `ga_last_vs_best`), and `bo_run` failed on the rounding assumption above.

Re-run on the files as they stand after the print-precision fix (2026-12-09 17:33–17:43 CST): `validate.py ops` **48/48 PASS** (2.6 minutes), `validate.py mutants` **18/18 bugs caught** (7.3 minutes).

## Table build interrupted and resumed (2026-12-10 12:43 CST)

The session ended on the evening of 2026-12-09 while `python automl.py table --seeds 1 2` was running, and the job stopped with it. State found the next day: seed 0 complete (369), seed 1 complete (369), seed 2 at 305 of 369. The store had no cut line and no duplicate key, so nothing had to be repaired. The 64 missing seed-2 configurations are the slow ones (B = 467 to 991, all three activations; 7.0 CPU-hours by their seed-0 times).

The same command was started again and trains only what is missing ("64 trainings to run"). It now runs detached from the session. These 64 rows are trained by the current `automl.py`, whose training path (from `load` to `_job`) is textually identical to the version that trained the other 1,043 rows; `stored_equals_fresh` in `validate.py runs` checks five stored values against the current code.

## The exhaustive table is complete (task 5.2, 2026-12-10 13:32 CST)

1,107 rows: 369 configurations × seeds 0, 1 and 2, every key distinct. **0 runs reached the 30,000-epoch cap, 0 diverged.** Largest best epoch 11,939. 45.6 CPU-hours in total; wall time with 12 processes: 16 min (pilot) + 80 min (seed 0) + about 110 min (seeds 1–2 until the interruption) + 49 min (the last 64 runs).

## `validate.py runs` on the complete table (tasks 6.2–6.5, 2026-12-10 13:33–14:05 CST): **22 of 26 PASS, 4 FAIL**

First run 27 minutes (it trains the 51 doubled-budget configurations); it executed all 26 rows and then stopped while writing `analysis.json`, because the two ranks were numpy integers. That was the one step my scratch crash test had not exercised. Fixed (`int(...)`), the crash test now also serializes the summary, and the second run (4 minutes, stored trainings reused) gave the same 26 results and wrote both files. Between the two runs the two theory rows got more printed evidence (per-seed correlations, band means, updates to the lowest loss); no criterion changed. The store has 1,107 + 51 rows before and after the second run, so the replays train nothing.

### The numbers

- **Table:** 1,107 rows, 0 capped, 0 diverged, 45.6 CPU-hours. `stored_equals_fresh`: both choices and (22, tanh), (59, relu), (187, sigmoid), trained again by the current code in new processes, are bit-identical to the store (5 of 5).
- **Noise (`noise_floor`, PASS):** pooled seed SD σ = 0.0025 (predicted 0.0018–0.0035). Shared by the configurations of an activation: 0.0023. Specific to a configuration: σ_ε = 0.0010. Shift per seed: relu 0, +0.0013, −0.0013; sigmoid +0.0003, −0.0004, +0.0001; tanh +0.0012, −0.0043, +0.0030. SE of the difference of two 3-seed means inside an activation: 0.0008 (the independent-noise formula would have said 0.0021). Seed means run from 0.9616 to 0.9692; their SD is 0.0017 (0.0016 after removing σ_ε²/3).
- **Best configurations by seed mean:** (16, relu) 0.9692, then (56, relu) 0.9680, (18, relu) 0.9679, (39, relu) 0.9679, (23, relu) 0.9678. The best one lies on the lower edge of the allowed range and leads the second by 0.0012.
- **`regret_bo` PASS:** BO's choice (16, relu) is rank 1 by seed mean as well as by the seed-0 value. Regret 0.
- **`winners_curse` PASS:** the seed-0 top 10 (all relu) average 0.9692 on seed 0 and 0.9668 on seeds 1–2: raw drop 0.0024, excess over their activation's shift 0.0024 = 2.5 σ_ε (predicted 0.001–0.003). The BO choice alone drops 0.0041 (0.9719 → 0.9679): its winning value was the luckiest part of a truly good configuration.
- **GA rows:** `ga_record` PASS (13 generations of 12, 6 new each, oldest-first replacement, every fitness = table value). `ga_last_vs_best` PASS (both individuals equal the recomputation; gap 0.0021; the best-ever configuration is not in the last generation). `ga_raw_pressure` PASS (raw 1.0008–1.0041; shifted 1.59–2.53).
- **`bo_run` PASS:** 50 rows, no escape characters, choice = first best row (iteration 16), 38 distinct and 12 repeats both in the summary and recounted.
- **Theory:** `theory_epochs_vs_B` PASS (Spearman 0.998, 0.999, 0.999 inside the activations, 0.854 overall). Updates to the lowest loss are the same at small and large batch sizes: relu 14.8 and 15.8 thousand, tanh 24.8 and 24.4, sigmoid 86.3 and 90.8 (B ≤ 32 against B ≥ 256). `theory_sigmoid_slowest` PASS (sigmoid at 100% of batch sizes; median best epoch relu 305, tanh 453, sigmoid 1,677).
- **Replays, GA (500 seeds):** `replay_shift_vs_raw` PASS (result 0.9685 with shifted weights, 0.9677 with raw, +0.0008, SE 0.00008). `replay_age_cost` PASS (the best-ever is strictly better than the answer in 65.0% of seeds; mean loss 0.0010). `replay_ga_vs_random` PASS in the predicted direction: a GA run trains 56.0 distinct configurations; the regret of its answer is 0.0034, of its best-ever 0.0024, of random search at the same count 0.0026. The GA as specified is worse than random search because it forgets; with memory it would equal it. The GA finds the seed-0 table maximum somewhere in its run in 23.2% of seeds (random search with 40 trainings: 10.2%).
- **Replays, BO (20 seeds):** `replay_bo_vs_random` PASS (regret after at most 25 distinct trainings: BO 0.0012, SE 0.0003; random search 0.0035, SE 0.0001). `replay_alpha` PASS as predicted (final regret 0.0007 with the measured term, 0.0005 with the default, SE of the difference 0.0004; repeats per run 32.4 against 6.6; distinct trainings 17.6 against 43.4). BO finds the table maximum in 80% of seeds with the default term and 85% with the measured one. Seed-averaged F1 of the run's choice: BO 0.9689 (default) and 0.9687 (measured), GA 0.9670, random search with 50 trainings 0.9675, best possible 0.9692.
- **Controls:** `control_shuffled` PASS (objective 0.0239 with permuted training labels, best epoch 2 of 87, while the training F1 on the permuted labels reaches 0.4346: the model memorizes, and the validation score stays at chance). `control_untrained` PASS (0.0409, 0.0168, 0.0564).
- **`budget_sensitivity` PASS, and stronger than predicted:** with the patience doubled to 20,000 updates, all 51 configurations return the identical objective and the identical best epoch (mean change 0.0000, largest 0.0000, 0 capped, correlation 1.00). No run finds a lower validation loss in a second 10,000 updates. The convergence rule is not what sets the values.
- **`surrogate_coverage` PASS (96.4%), which proves little; see the FAIL below.**
- **Final models:** `final_ga` PASS (test 0.9710, seed-averaged validation 0.9662, difference +0.0048, 3 SE = 0.0155; tied to the choice, 9,517 samples, 57 epochs). `final_bo` PASS (test 0.9705, validation 0.9692, +0.0013; 32 epochs).

### The four FAILs and their causes

1. **`regret_ga` FAIL: the GA's answer is measurably worse than the best configuration.** (30, relu) has a seed mean of 0.9662, rank 58 of 369, regret 0.0031 = 3.86 SE against a bound of 3 SE = 0.0024. The gap has the same sign in every seed: (16, relu) − (30, relu) = +0.0041, +0.0024, +0.0026. Causes, each measured: (a) the GA never evaluated (16, relu); its smallest relu batch size was 17, and in replays it meets the table maximum in only 23% of seeds; (b) age-based selection removed its best individual, (39, relu), whose seed mean 0.9679 would have ranked 4th: the replays lose 0.0010 on average this way and 0.0021 in the real run; (c) part of the answer's seed-0 value was luck (excess drop 0.0024). With the independent-noise bound I first wrote (0.0062) this row would have passed. The review's correction is what makes the difference visible.
2. **`theory_f1_vs_B` FAIL: for tanh the correlation is +0.32, not below −0.2.** Cause: there is no batch-size effect for tanh, and hardly one for sigmoid. Inside single seeds the correlation changes sign (tanh +0.57, −0.53, +0.68; sigmoid +0.64, −0.82, −0.39), and the mean F1 at B ≤ 32 and at B ≥ 256 is 0.9625 and 0.9626 for tanh, 0.9666 and 0.9657 for sigmoid. Only relu falls in every seed (−0.59, −0.56, −0.58; 0.9671 → 0.9652). A correlation of ±0.6 inside one seed without a real effect is again the shared noise: for one seed the objective is a smooth curve along B. My prediction came from a pilot with three batch sizes whose large-batch values had been read too early (first convergence rule). The seed-averaged sigmoid value (−0.44) passes, but the per-seed signs say it should not be trusted either.
3. **`replay_bo_boundary` FAIL: my prediction was wrong, in BO's favour.** With the edge maximum replaced by the median, BO's regret after at most 25 distinct trainings is 0.0009 against 0.0017 for random search: 0.0008 better, 4.3 SE. With the maximum in place the advantage is 0.0023. So about two thirds of BO's advantage on this table came from the best configuration sitting on the edge, and one third did not. Limit of the control: the next-best configurations (relu at B = 18 to 75) are still at the low end of the range, so it removes the edge point, not the edge region.
4. **`surrogate_skill` FAIL (recorded before the run):** RMSE of the surrogate mean to the seed-averaged table 0.0028 against 0.0018 for a constant; fitted length scale 0.0148 where one grid step is 0.0472; the mean is one constant on 90% of the grid. With alpha = 1.0 on the same 50 evaluations: RMSE 0.0016 (better than a constant), length scale 1.99, constant on 34%. The surrogate plot shows when it happens: at 16 evaluations the process still has structure; at 30 it is a flat line with dips at the evaluated points. From then on the upper confidence bound is the same almost everywhere, and BO's later suggestions are close to random search plus returns to the best point. BO had found (16, relu) at iteration 16, before the collapse.

Taken together: on this table BO did better than the GA and better than random search, for three reasons that can be told apart: it keeps its best value, it looks at the edges early and the optimum is there, and it has some advantage beyond that. Its surrogate, with the setting my rule chose, did not model the landscape after about 30 evaluations.

### Plots (opened)

`landscape.png`: three panels, mean ± SD band, seed-0 points, GA triangles, BO circles, both stars, one legend. `ga/genome_map.png`: 13 blocks of 12 rows, 6 marked newborns in each block after the first, colorbar. `bo/surrogate.png`: 3 activations × 4 stages with band, mean, table values and evaluations. `efficiency.png`: three fans, the dashed median of the other noise setting, the GA-answer marker, the σ line. All have a title, axis labels and a legend.

## Report and README (tasks 5.4, 6.6, 7.1; 2026-12-10)

- **Page limit, measured instead of guessed.** The host has no PDF tools, so the report was rendered in a scratch environment (pandoc → Typst, US Letter, 12 pt, 1-inch margins; nothing from it is in the repository). The first complete draft with results was 12 pages. Three things brought it to **10 pages with the last page 59% full**: the four-column edge-case tables became numbered lists with the same four items (edge case, handling, check, result); every plot was made flatter (plot-only code changes; the run records are byte-identical before and after); and the sample-efficiency plot is no longer shown in the report (`results/efficiency.png` stays in the repository, the README describes it, and its numbers are in Sections 3.4 and 4). Word cuts alone did not remove a page, because a figure that does not fit leaves a gap.
- Final size: 3,240 words of prose, 6 figures, 2 tables. Figures in the report: landscape, GA fitness, GA final training F1, genome map, BO final training F1, surrogate.
- **Traceability.** An audit script compares every decimal number in the report with the numbers found in `results/` (JSON, CSV, TXT). All 156 result numbers are found; the only four it does not find are a Python version, two section numbers and the package version. For this, the no-early-stopping probe behind "0.9640 near epoch 5,987" was summarized into `results/pilot/no_early_stopping_probe.json` (it had existed only in the scratch folder).
- **README.** Results at a glance (both choices, test F1, check totals, the four FAILs), every command with its measured time and outputs, a row for each of the 48 `ops` checks, the 18 mutants and the 26 `runs` checks, the noise model, and the three evidence files in `results/pilot/`. A script confirmed that every check name in the three results files appears in the README and that the report cites only existing checks.
- Proofreading against the data found one wrong sentence of mine: "relu grows to 8 or 9 of 12 individuals in generations 4–8" (generation 6 has 7). Corrected to "between 7 and 9".
- Two plot defects appeared at the flatter sizes and were fixed: the legend of the final-model plot covered the end of a curve (now placed at the lower right), and the three row labels of the surrogate plot ran into each other (now one label for the figure).

## Final pass on the final files (tasks 8.1–8.3, 2026-12-10 14:32–14:47 CST)

After the last code change (two plot-only fixes), everything was run once more, in this order, by one detached script:

| step | result |
|---|---|
| `automl.py final ga`, `automl.py final bo` | metrics and histories byte-identical to the earlier ones (md5); only the plots changed |
| `validate.py runs` (4 minutes) | **22 of 26 PASS**; FAIL: `regret_ga`, `theory_f1_vs_B`, `replay_bo_boundary`, `surrogate_skill` (all four explained above); every row's text identical to the previous run |
| `validate.py ops` (2 minutes) | **48 of 48 PASS** |
| `validate.py mutants` (6 minutes) | **18 of 18 injected bugs caught** |
| `validate.py ops` in the clean copy (fresh environment from `requirements.txt`, final `automl.py` and `validate.py` copied in) | **48 of 48 PASS**, the observed text of every row identical to the development environment |

Audit of the two source files: pyflakes clean; every one of the 26 functions of `automl.py` and the 28 of `validate.py` is referenced; no TODO or debug output. `automl.py` is 520 lines, `validate.py` about 1,300 (two thirds of the code is checks). All seven plots were opened at their final sizes: each has a title that names the experiment and the quantity, both axis labels, and a legend where there are several series.

`git status` lists only untracked source, README, requirements, report and results files (`data/`, `.venv/`, `__pycache__/` and the handout PDF are ignored). Nothing was committed, nothing was pushed, and no PDF was put into the repository; the test render stays in the scratch folder.

## What changed against the plan, in one place

1. Convergence: cap 200 epochs → patience of 10 epochs → **patience of 10,000 SGD updates** (cap 30,000 as a safety bound). Found by the pilot and then by the exhaustive table.
2. Activation gene: 2 bits → **one three-valued gene** (bias under mutation).
3. BO noise term: measured value → **package default**, by a rule written before the replays; the surrogate-skill FAIL shows the price.
4. Roulette end-of-wheel limit: removed during implementation, **put back** after the review found the case it protects.
5. Standard errors: independent seed noise → **shared shift per activation plus a specific part**, after the review.
6. Added during implementation: mutation tests of the checks (18), the boundary control for BO, `surrogate_skill`, `final_diverged`, `guards`.
7. Report: edge-case tables → numbered lists; the efficiency plot is in the repository but not in the report (10-page limit).
