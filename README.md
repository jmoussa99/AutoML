# AutoML: tuning batch size and activation with a Genetic Algorithm and Bayesian Optimization

MLDS Assignment 4. Two tuners choose the mini-batch size B ∈ [16, 1024] and the hidden activation ∈ {ReLU, sigmoid, tanh} of a 784-128-10 digit classifier trained with plain mini-batch SGD, to maximize the validation macro-F1 on the digit subset (10 classes) of Federated EMNIST:

1. a Genetic Algorithm written by hand (roulette rule, one-point crossover, age-based selection), and
2. Bayesian Optimization with the [`bayesian-optimization`](https://github.com/bayesian-optimization/BayesianOptimization) package.

`automl.py` holds the data, model, training, tuning objective, both tuners, the final fit and the command line. `validate.py` holds the edge-case checks, the validation experiments and the non-standard plots.

The report is `report/report.pdf` (7 pages; source `report/report.md`, built with `report/build_pdf.py`). `report/working_log.md` is the working log: every expectation written before its check ran, and the longer analysis that the report leaves out.

## Results at a glance

| | Genetic Algorithm | Bayesian Optimization |
|---|---|---|
| chosen hyperparameters | B = 30, relu | B = 16, relu |
| validation macro-F1 on the tuning seed | 0.9678 | 0.9719 |
| validation macro-F1, mean of 3 seeds (rank of 369) | 0.9662 (58) | 0.9692 (1) |
| test macro-F1 of the final model (seed 0; mean ± SD of 3 seeds) | 0.9710; 0.9724 ± 0.0037 | 0.9705; 0.9717 ± 0.0011 |

Checks: `validate.py ops` 48 of 48 PASS, `validate.py mutants` 18 of 18 injected bugs caught, `validate.py runs` 22 of 26 PASS. The four FAILs are kept as findings, with their causes in the report and in `report/working_log.md`:

- `regret_ga`: the GA's choice is 0.0031 (3.9 standard errors) below the best configuration of the table.
- `theory_f1_vs_B`: the predicted fall of F1 with the batch size holds for relu only; for sigmoid and tanh the sign of the trend changes with the training seed.
- `replay_bo_boundary`: predicted that BO's advantage over random search would vanish once the best configuration, which lies on the edge of the range, is hidden; a third of the advantage remains.
- `surrogate_skill`: with the package-default noise term, BO's surrogate predicts the table worse than a constant.

## Setup

```bash
cd AutoML                            # this repository
python3 -m venv .venv                # tested with Python 3.13.5
.venv/bin/pip install -r requirements.txt
```

**Data.** The code reads four files: `data/train_X.npy`, `data/train_y.npy`, `data/test_X.npy` and `data/test_y.npy`. The folder is git-ignored, because the course data is not redistributed. There are two ways to get the files:

- Build them from the Assignment 3 data (the LEAF Federated EMNIST subset from Canvas, unzipped somewhere as `Assignment3-data/`):
  ```bash
  .venv/bin/python automl.py data --src ../HW3/Assignment3-data   # 2 s
  ```
  This pools the 100 clients and keeps the labels 0–9: 9,517 training and 1,049 test images.
- Or put four files with those names into `data/`. Images may be (n, 28, 28) or (n, 784), in [0, 1] or 0–255, with a white or a black background. The loader converts them all to (n, 784) in [0, 1] with ink high.

**CPU only, one thread per process.** The model has 101,770 parameters, so every run uses the CPU. The code sets `OMP_NUM_THREADS=1` and `torch.set_num_threads(1)`, which makes results bit-reproducible and keeps each process to one core.

**One training command at a time.** Every trained configuration is stored in `results/evals.csv`, which has a single writer. Do not run two commands that train at the same time.

## Running the experiments

All commands run from the repository root. The settings are three dicts at the top of `automl.py`:

- `TRAIN`: learning rate 0.1, patience 10,000 SGD updates, epoch cap 30,000, training seed 0.
- `GA`: 12 individuals, 6 children per generation, 12 generations, crossover probability 0.9, mutation probability 1/8 per gene, shifted roulette weights, seed 0.
- `BO`: 6 random + 44 guided evaluations, Gaussian-process noise term `alpha` = 1e-6 (the package default; the validation compares it with a measured value of 1.0), seed 0.

**Search space.** Both tuners search the same 369 configurations: 128 log-spaced batch-size codes `B_k = round(16 · 64^(k/127))` (16, 17, 17, 18, …, 991, 1024; 123 distinct values) × {relu, sigmoid, tanh}.

**Tuning objective.** The objective of a configuration is the validation macro-F1 at convergence: the model trains on 80% of the training file (7,614 samples) with plain mini-batch SGD until 10,000 updates pass without a new lowest validation loss, and the macro-F1 on the other 20% (1,903 samples) is read at the epoch of that lowest loss. Patience is counted in updates, not epochs, because an epoch is 476 updates at B = 16 and 8 at B = 1024 (a 10-epoch patience stopped large-batch runs far too early; see the report). The epoch cap of 30,000 is a safety bound. A diverged run scores 0. The training seed is fixed, so the objective is deterministic, and every trained configuration is stored in `results/evals.csv` and never trained twice.

| step | command | time | outputs |
|---|---|---|---|
| exhaustive table (optional, used by the validation) | `.venv/bin/python automl.py table --seeds 0 1 2` | about 4.3 hours with 12 processes (45.6 CPU-hours; sigmoid at large batch sizes takes most of it) | `results/evals.csv`: one row per (B, activation, seed) with the objective, best epoch, epochs run, converged, diverged, seconds. Can be interrupted and restarted |
| Part 1, Genetic Algorithm | `.venv/bin/python automl.py ga` | seconds when the table exists; 133 minutes of training from an empty store | `results/ga/population.csv` (every individual of every generation), `summary.json` (settings, chosen and best-ever individual, per-generation average and highest fitness), `fitness.png` |
| Part 2, Bayesian Optimization | `.venv/bin/python automl.py bo` | seconds when the table exists; 143 minutes of training from an empty store | `results/bo/progress.txt` (the package's progress output), `evals.csv` (iteration, log2_B, B, activation, target, repeat), `summary.json` |
| final models | `.venv/bin/python automl.py final ga` and `... final bo` | about 30 s each | `results/final_ga/`, `results/final_bo/`: `history.csv` (training loss and macro-F1 per epoch, 3 seeds), `train_f1.png`, `metrics.json` (test macro-F1) |

The tuners do not need the table: from an empty store they train each new configuration on demand, one at a time. The table was built first here only because the validation needs it anyway. Useful flags: `ga --seed 1 --out ga_seed1`, `ga --raw` (roulette on the raw fitness), `bo --alpha 1.0 --out bo_measured_noise`, `table --k 0 64 127 --seeds 0 1 2` (the pilot).

**Evidence kept from earlier convergence rules (`results/pilot/`).** These three files are not produced by the commands above; they record why the objective is defined as it is; the report and the working log quote them.

- `evals_pilot.csv`: the pilot with an epoch cap of 200 (17 of 27 runs stopped at the cap) and of 5,000.
- `evals_epoch_patience.csv`: the complete seed-0 table under a patience of 10 *epochs*. Ten of its values are below 0.95, all at large batch sizes, because those runs stopped too early.
- `no_early_stopping_probe.json`: six of those configurations trained again without early stopping, with the epoch where the 10-epoch rule stopped, the epoch of the lowest validation loss, and the longest wait between two new lowest values (up to 4,240 updates).

The final fit retrains the chosen configuration on all 9,517 training samples (training + validation part) for the number of epochs at which that configuration had its lowest validation loss during tuning, and only then reads the test files.

## Validation: edge cases and operator checks

```bash
.venv/bin/python validate.py ops      # about 3 minutes; writes results/validation_ops.json, exits 1 on any FAIL
```

Each row runs the real code on a constructed or real input and compares the result with an expectation written down *before* the check first ran (`report/working_log.md`). Each expectation comes from outside the code: an operator's definition, a closed form, a hand calculation, or an independent implementation. "4 SD" means four binomial standard deviations. Checks that need a store or data folder use a temporary one, so `results/` is not touched.

### Data and tuning objective

| check | what it does | how it validates (expected, source) |
|---|---|---|
| `data_polarity` | Loads the training images, then writes them in four source formats (white or black background, floats or 0–255 integers, flat or 28×28) and loads each. | Most frequent pixel 0 and mean below 0.5; every format gives the same tensor within 1e-6. Source: the loader's contract. Plain SGD collapses on white-background pixels, so polarity must not depend on the source file. |
| `split` | Splits the 9,517 training samples twice. | 7,614 / 1,903, no overlap, union = all, identical both times, ten classes in both parts. Source: floor(0.2·n) of a seeded shuffle. |
| `data_duplicates` | Hashes every image and counts exact copies across the parts. | 5 test images and 9 validation images are byte-identical to a training-part image. This is a property of the data, found when the files were built; the row keeps it visible. It bounds memorization at 0.48% of test and 0.47% of validation predictions. |
| `f1_reference` | Computes macro-F1 for a 3-epoch model on the validation part. | Equal to `sklearn.metrics.f1_score(average="macro")` within 1e-12 (independent implementation). |
| `f1_constant` | Scores a predictor that always answers class 1. | (2p/(1+p))/10 with p = 230/1903, i.e. 0.0215659 (closed form: precision p, recall 1, nine classes with F1 = 0). Shows that a collapsed model scores about 0.02, not 0.12 as accuracy would. |
| `f1_absent_class` | Labels and perfect predictions that never use class 9. | Exactly 0.9: the absent class contributes 0 to a mean over ten classes. Equal to scikit-learn with the ten labels listed. |
| `f1_not_accuracy` | 90 samples of class 0 and 10 of class 1, all predicted 0. | Accuracy 0.9 but macro-F1 0.4737, so the metric is the macro average and not accuracy. |
| `sgd_step` | Runs two epochs with B ≥ n on 50 samples (two full-batch updates). | Weights equal two hand-made steps w − lr·∇(mean cross-entropy), computed with separate autograd calls, within 1e-6. Two steps, because the first step of SGD with momentum equals plain SGD; the second does not. |
| `batch_of_one` | Records every batch of one epoch at B = 23 (a hook reads sample ids from the model input). | 332 batches: 331 of size 23 and a last batch of **one** sample (7,614 = 331·23 + 1), every sample used exactly once. |
| `batch_larger_than_data` | Same at B = 64 on 50 samples. | One batch of 50. |
| `activations` | Builds the three models from one seed and passes the validation images through the hidden layer. | ReLU output ≥ 0 with minimum exactly 0, sigmoid inside (0, 1), tanh inside (−1, 1); the linear weights are bit-equal, so configurations differ only in the nonlinearity. `gelu` raises `ValueError`. |
| `determinism` | Trains one configuration twice, and once more in a worker process. | Identical histories and a bit-identical objective; another seed gives another value. This is what lets each configuration be trained once and cached. |
| `store` | Repeats a configuration, re-reads the store, changes the epoch cap, and appends after a line cut short. | 1 / 0 / 1 trainings, bit-identical values, the cut line skipped and the next row intact. Source: the store's key is (B, activation, seed, lr, patience, epoch cap). |
| `cap_flag` | Trains with an epoch cap of 2. | 2 epochs, `converged = False`, and a finite objective is still returned. |
| `diverged` | Trains ReLU with lr = 1e30. | Objective exactly 0.0 and `diverged = True`, never NaN, so a tuner can keep going. |
| `final_diverged` | Runs the final fit on a store in which the tuner's choice is that diverged run. | It stops with a message that names the diverged choice, without a traceback and without writing an output folder (it used to crash with an `IndexError` after training for 0 epochs). |
| `convergence_rule` | Trains (B = 64, relu) to convergence and reads the history. | Training ends exactly 85 epochs after the epoch of the lowest validation loss (10,000 updates at 119 updates per epoch, rounded up), and `evaluate` returns the validation macro-F1 of that epoch, not of the last one. |

### Genetic Algorithm

| check | what it does | how it validates (expected, source) |
|---|---|---|
| `chromosomes` | Decodes all 384 chromosomes and one worked example. | All in the search space, 128 indices and 3 activations occur, `0000000` → 16 and `1111111` → 1024, `0010101`·tanh → k = 21, B = 32, and the batch sizes with two codes are [17, 18, 19, 21, 24] (rounding of the log-spaced grid). |
| `roulette_frequencies` | Draws 200,000 parents with weights 1, 2, 3, 4. | Counts within 4 SD of 20,000 / 40,000 / 60,000 / 80,000 (p = w/Σw, the roulette rule). |
| `roulette_zero_weight` | Draws 100,000 parents with weights 0, 1, 0, 3, 0. | The three zero-weight individuals are drawn exactly 0 times. |
| `roulette_equal` | Five equal weights, and five zero weights. | Uniform within 4 SD: no division by zero when every fitness is 0. |
| `roulette_wheel_end` | Draws at the largest number `random()` can return, for 10,000 weight vectors with trailing zeros; and 1,000 draws with the weights [5e-324, 0]. | Always the last positive-weight individual: rounding cannot push the pointer past the wheel or onto a zero-width slice. For the subnormal weight, r·total rounds up to the total, and only the limit at the end of the wheel keeps the index valid. |
| `roulette_invalid` | Passes NaN, negative and infinite weights, and weights whose sum overflows. | `ValueError` each time. |
| `roulette_close_fitness` | Fitness 0.95, 0.96, 0.97, 0.98 with shifted and with raw weights. | Shifted (f − min f): shares 0, 1/6, 1/3, 1/2. Raw: every share within [0.246, 0.254], which is almost uniform. This is why the weights are shifted. |
| `crossover_form` | Crosses `0000000`·relu with `1111111`·tanh 70,000 times. | Child 1 = a[:cut] + b[cut:], child 2 the complement; cut uniform on 1..7 within 4 SD; never a pure copy. |
| `crossover_conserves` | 10,000 random parent pairs. | At every position the two children hold the two parents' genes: crossover creates no new gene value. |
| `crossover_identical` | 1,000 chromosomes crossed with themselves. | Both children equal the parent (an individual drawn twice by the wheel only clones itself). |
| `mutation_rate` | Mutates 300,000 chromosomes at pm = 1/8, then pm = 0 and pm = 1. | Bit flips and activation changes within 4 SD of 1/8; a changed activation takes each other value half the time; nothing changes at 0, everything at 1. |
| `age_oldest_best` | An objective that falls with every call makes the 6 oldest individuals the 6 fittest. | After one generation none of them remains: replacement is by age, not by fitness. |
| `age_lifespan` | Reads the record of a 12-generation run. | Population 12 in all 13 generations; every individual lives N / n_children = 2 generations; no age above 1. |
| `ga_parameters` | Nine invalid parameter values (three of them not whole numbers, such as 6.0 children); zero generations; an odd number of children. | Nine `ValueError`s naming the parameter, with 0 objective calls; the best of the initial population; exactly 12 + 5·12 objective calls (the dropped sixth child is never trained). |
| `ga_selection_only` | Crossover and mutation off. | No chromosome outside the initial population ever appears and the number of distinct chromosomes never rises. |
| `ga_no_mutation` | Mutation off, crossover always, 20 seeds. | A gene the whole population agrees on never changes again. |
| `ga_shift_excludes_worst` | Reads the parents of every child over 20 seeds. | With shifted weights the worst individual of a generation is never a parent; with raw weights it is. |
| `ga_flat_fitness` | Constant objective over 200 seeds. | 1-bit share at every position within 4 SE of 0.5 and every activation within 4 SE of 1/3: the operators have no built-in preference. A 2-bit activation code would fail this row (39% / 30.5% / 30.5% under mutation alone). |
| `ga_all_zero` | Objective always 0. | The run completes and returns an individual of the last generation. |
| `ga_known_optimum` | Objective with one maximum at (k = 40, tanh), 100 seeds. | Result ≥ 0.98 in at least 80 seeds. |
| `ga_deterministic` | The same seed twice, and another seed. | Identical records; a different record. |

### Bayesian Optimization

| check | what it does | how it validates (expected, source) |
|---|---|---|
| `bo_mapping` | Maps 100,000 values of log2(B) to the search space. | All 128 indices reached, monotone, every draw mapped to the nearest code, 4 → 16, 5 → 32, 10 → 1024, out-of-range values clipped. |
| `bo_categories` | Records what the package passes as the activation. | Always a `str` among the three names: the package's categorical type, so no order between activations is imposed. |
| `bo_progress` | Compares the saved progress output with the reported result. | 16 rows for 6 + 10 evaluations, no color codes, the largest printed target equals the result to the 7 decimals the package prints (it cuts, it does not round), the result is the first row with that target, and the repeat flags equal a recount from the rows. |
| `bo_known_interior` | Objective with one maximum at (k = 40, tanh); 6 + 24 evaluations, 12 seeds. | Best value ≥ 0.99 in at least 10 seeds. |
| `bo_known_boundary` | The maximum moved to the boundary k = 0 (B = 16). | Every run completes 30 evaluations; best ≥ 0.99 in at least 10 seeds; the repeat flags of every run equal a recount (this also holds for `bo_known_interior`). |
| `bo_exact_repeat` | Probes an already evaluated point twice more on the optimizer `bo()` returns. | No error and both repeats registered (`allow_duplicate_points=True`); the run goes on. |
| `bo_constant` | Objective always 0. | The run completes. |
| `bo_deterministic` | The same seed twice, and another seed. | The same sequence of evaluated configurations; a different one. |
| `guards` | Calls BO with 0 initial points and with −1 iterations, the table for index −1 and 128, and a GA and a BO run whose output folder would be `results/` itself. | Six `ValueError`s, 0 objective calls, and the store file untouched. Without the guards: the package silently adds a random point, index −1 trains B = 1024, and `bo --out .` overwrites the store with its own `evals.csv`. |
| `test_isolation` | Runs both tuners and the final fit in a data folder that holds only the training files. | Both tuners finish and report a choice; only the final evaluation says "test data missing". The test files cannot have influenced tuning. |

## Validation: would the checks notice a bug?

```bash
.venv/bin/python validate.py mutants   # about 7 minutes; writes results/validation_mutants.json, exits 1 if a bug goes unnoticed
```

A passing check only counts if it fails on a wrong implementation. This group re-defines one function of `automl.py` at a time with a deliberate one-line bug (the function's source with one piece of text replaced), re-runs the section of `ops` that should notice, restores the function, and expects the target rows to FAIL. Nothing on disk is changed.

| injected bug | function | rows that must FAIL |
|---|---|---|
| white-background images are not inverted | `load` | `data_polarity` |
| validation samples leak into the training part | `split` | `split` |
| macro-F1 replaced by accuracy | `macro_f1` | `f1_not_accuracy`, `f1_constant` |
| SGD with momentum 0.9 | `train` | `sgd_step` |
| the last partial batch is dropped | `train` | `batch_of_one`, `batch_larger_than_data` |
| patience off by one (`>` for `>=`) | `train` | `convergence_rule` |
| objective read at the last epoch instead of the best | `evaluate` | `convergence_rule` |
| chromosome bits read lowest first | `decode` | `chromosomes` |
| roulette draws uniformly, ignoring the weights | `roulette` | `roulette_frequencies`, `roulette_zero_weight` |
| roulette without the limit at the end of the wheel | `roulette` | `roulette_wheel_end` |
| crossover cut drawn from 0..8 (a child can be a pure copy) | `crossover` | `crossover_form` |
| the activation gene always mutates to the next value | `mutate` | `mutation_rate` |
| roulette weights never shifted | `ga` | `ga_shift_excludes_worst` |
| replacement by fitness instead of by age | `ga` | `age_oldest_best` |
| BO suggestions mapped with floor instead of nearest | `to_k` | `bo_mapping` |
| exact repeats not registered | `optimizer` | `bo_exact_repeat` |
| repeat flag never set | `bo` | `bo_progress` |
| color codes left in the progress output | `bo` | `bo_progress` |

Writing these mutants found three checks that a bug would have passed, and they were strengthened before the first run: `bo_mapping` (now requires every draw to map to the nearest code), `chromosomes` (now decodes a worked example, which fixes the bit order) and the new row `convergence_rule` (training ends exactly the patience after the lowest validation loss, and the objective is the F1 of that epoch). An independent code review later found two more: `sgd_step` compared a single update, which momentum SGD also passes, and nothing recounted BO's repeat flags. Both rows were strengthened and each got a mutant.

## Validation: the tuner runs against an exhaustive table

```bash
.venv/bin/python validate.py runs     # 27 minutes the first time, 4 afterwards; needs the table (3 seeds), results/ga, results/bo and both final fits
```

The search space is small enough to train every configuration, so both tuners can be judged against the truth. `automl.py table --seeds 0 1 2` trains all 369 configurations for three training seeds. Seed 0 is the objective the tuners optimize; seeds 1 and 2 show how much of any value is seed noise. `validate.py runs` then writes `results/validation_runs.json`, `results/analysis.json` (every number the report quotes) and the plots `results/landscape.png`, `results/efficiency.png`, `results/ga/genome_map.png` and `results/bo/surrogate.png`. It trains only three things itself: five configurations again from scratch, the two controls, and 51 configurations with a doubled budget (stored, so a second run is fast).

"Replay" means running the unchanged `ga` or `bo` function with an objective that looks values up in the seed-0 table. This costs no training, so the tuners can be run from hundreds of optimizer seeds. "Regret" is the best seed-0 value in the table minus the best value a tuner found. σ is the pooled seed-to-seed standard deviation of the objective.

**Noise model.** For one training seed every configuration starts from the same weights and sees the same shuffles, so a new seed moves all configurations of an activation together. The checks therefore split the seed deviation of a configuration into a shift shared by its activation (9 numbers: 3 activations × 3 seeds) and a part specific to the configuration, with standard deviation σ_ε. The standard error of the difference of two 3-seed means is √(2σ_ε²/3) inside an activation; between activations the variance of the difference of the two shifts is added.

### The deliverable runs

| check | what it does | how it validates (expected, source) |
|---|---|---|
| `table_complete` | Counts the table rows and the runs that stopped at the epoch cap or diverged. | 1,107 rows, none capped, none diverged: every objective value is a value at convergence. |
| `stored_equals_fresh` | Trains both tuners' choices and three other configurations again from scratch in new processes. | Objective, best epoch and epoch count bit-identical to the store. Justifies caching and the replays. |
| `ga_record` | Reads `population.csv` generation by generation. | Population 12 throughout; exactly 6 new individuals per generation; the 6 removed are the oldest of the previous generation; no age above 1; every fitness equals the table value of its configuration. |
| `ga_last_vs_best` | Recomputes the GA's answer (first maximum of the last generation) and the best individual of the whole run from `population.csv`. | Both equal the individuals in `summary.json`; reports whether the best-ever configuration survived. Without elitism it can die of age. |
| `ga_raw_pressure` | Computes, per generation, how many times likelier than 1/N the best individual is to be drawn. | With raw weights at most 1.25 (expected about 1.01): fitness-proportional selection on F1 values barely selects. The shifted weights give the larger numbers shown next to it. |
| `bo_run` | Compares `progress.txt`, `evals.csv` and `summary.json`. | 50 rows, no color codes, largest printed target = result to the printed decimals, every target equals the table value, the choice is the first row with the largest target, and the repeat flags and counts equal a recount from the rows. |

### Against the table

| check | what it does | how it validates (expected, source) |
|---|---|---|
| `regret_ga`, `regret_bo` | Rank and regret of each choice against the best seed-averaged configuration. | Regret at most 3 standard errors of a difference of two 3-seed means. The SE uses the noise model below: the seed shift shared by an activation cancels between two configurations of that activation. Ranks (1 + the number of strictly better configurations) by seed mean and by the seed-0 value are both reported. |
| `noise_floor` | Pooled seed-to-seed SD over the 369 configurations, split into a shift shared by all configurations of an activation and a part specific to a configuration, next to the spread across configurations. | σ between 0.0018 and 0.0035 (first pilot 0.0026). Shows how much of the landscape is noise, and that most seed noise is shared: for one seed every configuration starts from the same weights and sees the same shuffles. |
| `winners_curse` | Re-scores the 10 configurations with the highest seed-0 value on seeds 1 and 2. | They drop by more than the average configuration of their activation does (regression to the mean): part of any winning value is luck. The raw drop is printed too; it is mixed with the seed shift of the activation. |
| `theory_epochs_vs_B` | Spearman correlation of the best epoch with B. | ≥ 0.9 inside each activation: an epoch at batch size B has 7,614/B updates. |
| `theory_sigmoid_slowest` | Which activation needs the most epochs at each batch size. | Sigmoid at ≥ 80% of batch sizes: its derivative is at most 1/4. |
| `theory_f1_vs_B` | Spearman correlation of the seed-averaged objective with B, per activation. | ≤ −0.2: at a fixed learning rate, larger batches generalize slightly worse. |

### Replays over many optimizer seeds

| check | what it does | how it validates (expected, source) |
|---|---|---|
| `replay_shift_vs_raw` | GA from 500 seeds with shifted and with raw roulette weights. | The result is better with shifted weights by more than 2 SE. |
| `replay_age_cost` | In the same replays, the best individual of the run against the best of the last generation. | Strictly better in at least 10% of seeds: the price of age-based selection without elitism. |
| `replay_ga_vs_random` | GA against random search at the same number of distinct trainings. | Predicted direction: the GA's answer has a larger regret than random search's best-so-far, because the GA forgets its best. |
| `replay_bo_vs_random` | BO (20 seeds) against random search after at most 25 distinct trainings (a BO run that trained fewer in its 50 evaluations keeps its final value). | BO's regret not larger (stated with low confidence). |
| `replay_bo_boundary` | The same comparison on the table with one value changed: its maximum, which lies on the edge of the batch-size range, is replaced by the table median. | Predicted: BO is then not better than random search by more than 2 SE. A Gaussian process is most uncertain at the edges of its domain, so BO evaluates the edges early; this control separates that habit from modelling the landscape. |
| `replay_alpha` | BO with the measured noise term (1.0) and with the package default (1e-6). | Final regret, repeated suggestions, and the seed-averaged F1 of the choice for both, against a prediction written beforehand. The deliverable run uses 1e-6 by a rule that was also written beforehand (see the report, Section 3.3). |

### Controls, budget, surrogate, final models

| check | what it does | how it validates (expected, source) |
|---|---|---|
| `control_shuffled` | Trains with the training labels permuted while validation labels stay true. | Objective ≤ 0.121 (chance + 3 SE): the objective measures what was learned from the labels, and nothing leaks from validation. |
| `control_untrained` | Scores the three models before any training step. | ≤ 0.121. |
| `budget_sensitivity` | Recomputes the objective with doubled patience (20,000 updates) and a doubled cap on 17 batch sizes × 3 activations. | Mean change between 0 and one σ, and no run at the cap: the convergence rule is not what decides the values. |
| `surrogate_coverage` | Fits the package's Gaussian process to the BO run's evaluations and predicts every table value. | At least 80% of the table inside the 95% predictive band. A process that has learned nothing also passes this, so the next row exists. |
| `surrogate_skill` | Compares the surrogate mean with the seed-averaged table and with the best constant; prints the fitted kernel length scale and the same numbers for the other noise term. | RMSE below that of a constant. **Known to FAIL, and kept as a finding:** with the package-default noise term the fitted length scale falls below one grid step and the surrogate predicts one constant almost everywhere. |
| `final_ga`, `final_bo` | Compares each final model's test macro-F1 with chance and with its validation value. | Above 0.121 and within 3 SE of the seed-averaged validation value; the fitted model is the tuner's current choice, trained on all 9,517 samples for its stored best epoch. Also reports the test F1 without the 5 test images that are copies of training images. |
