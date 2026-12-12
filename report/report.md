# MLDS Assignment 4: AutoML (Genetic Algorithm and Bayesian Optimization)

- GitHub username: **jmoussa99**
- Repository name: **AutoML**
- Link: https://github.com/jmoussa99/AutoML

## How to run

CPU only, Python 3.13, Linux. The README lists the run times, every output file and what each check does.

```bash
git clone https://github.com/jmoussa99/AutoML.git && cd AutoML
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python automl.py data --src <path>/Assignment3-data   # data/*.npy
.venv/bin/python automl.py table --seeds 0 1 2    # ground truth
.venv/bin/python automl.py ga                     # Part 1
.venv/bin/python automl.py bo                     # Part 2
.venv/bin/python automl.py final ga               # test F1 (also: final bo)
.venv/bin/python validate.py ops                  # also: mutants, runs
```

`validate.py` has three groups of checks. `ops` runs each operator on a constructed input: 48 of 48 pass. `mutants` injects 18 one-line bugs into `automl.py`, one at a time: each makes its target check fail. `runs` tests the real tuner runs against an exhaustive table: 22 of 26 pass. Every expected value was written into `report/working_log.md` before its check first ran. The four FAILs are predictions that turned out wrong; each is reported below with its cause. Names in code font are checks.

## 1. Setup shared by both parts

- **Data and model.** The digits of the Assignment 3 LEAF Federated EMNIST subset: 9,517 training and 1,049 test images. A seeded 80/20 split gives 7,614 training and 1,903 validation samples. The model is 784 → 128 → 10, trained with plain mini-batch SGD (learning rate 0.1).
- **Objective.** The validation macro-F1 at convergence: training stops when 10,000 SGD updates pass without a new lowest validation loss, and the F1 is read at the lowest-loss epoch. The seed is fixed, so each configuration is trained once and stored.
- **Search space, the same for both tuners.** 128 log-spaced batch sizes from 16 to 1024 (123 distinct values) times {relu, sigmoid, tanh}: 369 configurations.
- **Ground truth.** I trained all 369 configurations for 3 seeds (1,107 trainings). The tuners see seed 0; seeds 1 and 2 measure the noise. The 3-seed means run only from 0.9616 to 0.9692, and the standard error (SE) of a difference between two batch sizes of one activation is 0.0008. The table is plotted in `results/landscape.png`.

**Edge cases of the objective.**

1. **Patience in updates, not epochs.** An epoch is 476 updates at B = 16 and 10 at B = 841. With a patience of 10 epochs, (841, sigmoid) stopped at 0.9049; without early stopping it reaches 0.9640. With the patience in updates, none of the 1,107 runs hits the epoch cap or diverges (`table_complete`), and doubling the patience leaves 51 retrained objectives identical (`budget_sensitivity`).
2. **A final batch of one sample.** 7,614 = 331·23 + 1, and B = 23 is in the search space. The partial batch is kept (`batch_of_one`: 332 batches, every sample used once).
3. **Divergence.** A diverged run scores 0.0 with a flag, never NaN (`diverged`), and the final fit refuses a diverged choice (`final_diverged`).
4. **Test data.** Only the final fit opens the test files (`test_isolation`). 5 test images are byte-identical copies of training images; I report the test F1 with and without them.

**A failed prediction** (`theory_f1_vs_B` FAIL). I expected F1 to fall with the batch size for every activation. It does for relu in every seed (0.9671 at B ≤ 32, 0.9652 at B ≥ 256); for sigmoid and tanh the sign of the trend changes with the seed.

## 2. Part 1: Genetic Algorithm

**Solution** (numpy only, no GA package). A chromosome has 8 genes: seven bits for the batch-size index and one three-valued gene for the activation. The fitness is the objective. *Roulette rule:* two parents are drawn with probability w/Σw, where w = f − min f. *One-point crossover:* with probability 0.9 the parents swap tails at a cut drawn from 1 to 7; then each gene mutates with probability 1/8. *Age-based selection:* each generation adds 6 children and removes the 6 oldest individuals, whatever their fitness. With 12 individuals and 12 generations this is 84 evaluations.

**Results.** **Chosen hyperparameters: B = 30, activation relu** (validation macro-F1 0.9678), the best individual of the last generation (Figure 1). The 84 evaluations were 57 distinct configurations. The best individual of the whole run, (39, relu) with 0.9698, was born in generation 3 and removed by age in generation 5, which is why the highest-fitness curve falls.

![GA fitness](../results/ga/fitness.png)

*Figure 1. Highest and average fitness of the population in every generation.*

Retrained on the training and validation data for 57 epochs (the epoch of the lowest validation loss during tuning), the model has a **test macro-F1 of 0.9710** (Figure 2). Over three training seeds it is 0.9724 ± 0.0037, and 0.9709 without the 5 copied test images.

![GA final model](../results/final_ga/train_f1.png)

*Figure 2. Training macro-F1 per epoch of the GA's choice, retrained on all 9,517 non-test samples (seed 0 bold).*

**Edge cases.**

1. **F1 values are too close for the roulette rule.** With f/Σf, fitness of 0.95–0.98 gives every individual a share of 0.246–0.254: almost no selection. With w = f − min f the best individual of the real run is 1.6–2.5 times as likely as average, against 1.001–1.004 times (`ga_raw_pressure`). In 500 replays the shifted weights give a better answer by 0.0008 (SE 0.00008).
2. **Degenerate weights.** If all fitness values are equal, Σw = 0 and the wheel uses equal slices (`roulette_equal`). A zero-weight individual is never drawn (0 of 100,000 draws), and rounding cannot move the pointer past the last slice (`roulette_wheel_end`).
3. **Three activations do not fit two bits.** Repairing the invalid fourth code at random is biased under mutation (shares 39% / 30.5% / 30.5%), so one three-valued gene is used (`ga_flat_fitness`: with constant fitness the shares are 0.353 / 0.336 / 0.311).
4. **Degenerate crossovers.** Cuts 0 and 8 would only copy, so cuts are drawn from 1–7 (`crossover_form`). One individual drawn twice gives clones until mutation (10 such matings in the real run).
5. **The best individual dies of age,** so the answer can be worse than the best ever seen (0.9678 against 0.9698). In replays this happens in 65% of 500 seeds. I report the best of the last generation, as assigned.

**Tests.**

- **Operators against their definitions** (21 `ops` rows, all pass). Each compares the real function with a value derived outside the code: 200,000 roulette draws with weights 1:2:3:4 give 20,154 / 39,803 / 60,276 / 79,767, and a planted optimum is found in 88 of 100 seeds. Seven injected bugs (a uniform roulette, cuts from 0–8, replacement by fitness, and four more) are each caught.
- **The real run** (`ga_record`). 13 generations of 12 individuals, 6 new in each, the 6 oldest removed, every fitness equal to its table value.
- **The choice against the table** (`regret_ga` FAIL). Over three seeds the choice averages 0.9662, rank 58 of 369: 0.0031 = 3.9 SE below the best configuration, (16, relu) with 0.9692. Causes: the GA never evaluated (16, relu), and age removed (39, relu), which ranks 4th.
- **Replays** (500 seeds on the seed-0 table). As predicted, the GA's answer has a larger regret than random search with as many trainings (0.0034 against 0.0026) because it forgets: its best-ever individual has 0.0024.

**Non-standard plot.** In Figure 3 relu (blue) grows from 4 of 12 individuals to between 7 and 9 in generations 4–8. The yellow cell, (39, relu), enters in generation 3 and is gone in generation 5.

![Genome map](../results/ga/genome_map.png)

*Figure 3. Genome map of the GA run: one row per individual, one block per generation (oldest on top), fitness on the right.*

## 3. Part 2: Bayesian Optimization

**Solution.** `bayesian-optimization` 3.4.0 (the linked package): a Gaussian-process surrogate with the default upper-confidence-bound acquisition. `log2_B` is continuous on [4, 10] and is mapped to the nearest of the GA's 128 batch-size codes; `act` is categorical. 6 random points and 44 guided iterations give 50 evaluations.

**Results.** Table 1 is the package's progress output (`results/bo/progress.txt`) with log2_B decoded to the batch size.

| it | B, act, F1 | it | B, act, F1 | it | B, act, F1 | it | B, act, F1 |
|---|---|---|---|---|---|---|---|
| 1 | 158 sig 0.9656 | 14 | 1024 tanh 0.9644 | 27 | 587 sig 0.9662 | 39 | 396 relu 0.9654 |
| 2 | 532 sig 0.9673 | 15 | 227 relu 0.9648 | 28 | 869 sig 0.9668 | 40 | 691 sig 0.9640 |
| 3 | 213 tanh 0.9644 | 16 | **16 relu 0.9719** | 29 | 763 sig 0.9668 | 41 | 17 relu* 0.9678 |
| 4 | 100 tanh 0.9639 | 17 | 20 relu* 0.9693 | 30 | 16 relu* 0.9719 | 42 | 16 relu* 0.9719 |
| 5 | 20 relu 0.9693 | 18 | 17 relu 0.9678 | 31 | 72 relu 0.9661 | 43 | 21 relu 0.9682 |
| 6 | 80 tanh 0.9639 | 19 | 22 relu 0.9664 | 32 | 33 sig 0.9662 | 44 | 16 relu* 0.9719 |
| 7 | 16 sig 0.9649 | 20 | 16 relu* 0.9719 | 33 | 452 tanh 0.9644 | 45 | 19 relu* 0.9667 |
| 8 | 33 relu 0.9649 | 21 | 295 sig 0.9673 | 34 | 65 sig 0.9650 | 46 | 17 relu* 0.9678 |
| 9 | 20 relu* 0.9693 | 22 | 482 sig 0.9673 | 35 | 227 sig 0.9668 | 47 | 21 relu* 0.9682 |
| 10 | 991 sig 0.9668 | 23 | 19 relu 0.9667 | 36 | 199 sig 0.9651 | 48 | 21 relu* 0.9682 |
| 11 | 691 relu 0.9643 | 24 | 359 sig 0.9668 | 37 | 39 tanh 0.9635 | 49 | 18 relu 0.9694 |
| 12 | 18 tanh 0.9635 | 25 | 267 sig 0.9668 | 38 | 126 relu 0.9665 | 50 | 18 relu* 0.9694 |
| 13 | 325 sig 0.9673 | 26 | 437 sig 0.9668 |  |  |  |  |

*Table 1. Progress of Bayesian Optimization (sig = sigmoid). Iterations 1–6 are the random points. A star marks a configuration that was already trained.*

**Final hyperparameters: B = 16, activation relu** (validation macro-F1 0.9719), first reached at iteration 16. It is the highest of the 369 seed-0 values. The 50 evaluations were 38 distinct configurations. Retrained for 32 epochs, the model has a **test macro-F1 of 0.9705** (Figure 4). Over three seeds it is 0.9717 ± 0.0011, and 0.9704 without the 5 copied test images.

![BO final model](../results/final_bo/train_f1.png)

*Figure 4. Training macro-F1 per epoch of the BO choice, retrained on all 9,517 non-test samples (seed 0 bold).*

**Edge cases.**

1. **Continuous suggestions, discrete batch sizes.** log2_B is mapped to the nearest of the 128 codes (`bo_mapping`: every code is reached).
2. **The activation has no order.** Coding it 0/1/2 would tell the surrogate that sigmoid lies between relu and tanh; the categorical type avoids that (`bo_categories`).
3. **Repeated suggestions.** Different log2_B values map to one configuration, and an optimum on the boundary is suggested again and again. By default the package skips an exact repeat silently. Here the store answers repeats without training and `allow_duplicate_points=True` registers them: 12 of the 50 evaluations.
4. **The surrogate's noise term.** Set to the measured seed noise, BO re-samples what it knows (17.6 distinct configurations of 50, against 43.4 with the package default, over 20 seeds), so the default is kept. Its cost (`surrogate_skill` FAIL): the default forces the surrogate through every point of a rough objective, its length scale shrinks to a third of a grid step, and its mean predicts worse than a constant (RMSE 0.0028 against 0.0018).
5. **The reported maximum is a maximum over noisy values.** BO's winner drops from 0.9719 to 0.9679 on seeds 1 and 2 and is still the best by 3-seed mean (`winners_curse`).
6. **The optimum is on the edge of the range,** where a Gaussian process is most uncertain and probes early. I predicted that BO's advantage over random search would vanish with that one value replaced by the table median (`replay_bo_boundary` FAIL). It shrinks from 0.0023 to 0.0008 but is still more than 4 SE.

**Tests.**

- **Wrapper** (10 `ops` rows, all pass). With a planted optimum BO reaches it in 12 of 12 seeds, both in the interior and at the boundary B = 16. Four injected bugs (floor instead of nearest in the mapping, unregistered repeats, and two more) are each caught.
- **The real run.** `bo_run`: 50 rows, the choice is the first row with the largest target, 12 repeats flagged and recounted. `regret_bo`: the choice is also rank 1 of 369 by 3-seed mean.
- **Replays** (20 seeds). After at most 25 distinct trainings BO's regret is 0.0012 against 0.0035 for random search. BO finds the seed-0 maximum in 80% of seeds, the GA in 23%, random search with 40 trainings in 10%.

**Non-standard plot.** In Figure 5, at 16 evaluations the surrogate has found the rise toward small relu batches, and BO reaches its answer. At 30 and 50 it is a flat line with spikes at the evaluated points (edge case 4), so later suggestions are close to random.

![Surrogate](../results/bo/surrogate.png)

*Figure 5. The surrogate after 6, 16, 30 and 50 evaluations (columns) for each activation (rows): mean and 95% band, the evaluations so far, and the table.*

## 4. Comparison of the two methods

| | Genetic Algorithm | Bayesian Optimization |
|---|---|---|
| Choice | B = 30, relu | B = 16, relu |
| Validation macro-F1, seed 0 | 0.9678 | 0.9719 |
| Mean over 3 seeds (rank of 369) | 0.9662 (58) | 0.9692 (1) |
| Evaluations / distinct trainings | 84 / 57 | 50 / 38 |
| Test macro-F1: seed 0; 3 seeds | 0.9710; 0.9724 ± 0.0037 | 0.9705; 0.9717 ± 0.0011 |

Both chose relu with a small batch. On validation BO chose better: its configuration is the best of all 369, and the GA's is 3.9 SE below it. On the test set the two models cannot be told apart: 1,049 test images cannot show a difference of 0.003 (SE 0.005).

**Genetic Algorithm.** *Pros:* it needs no model of the objective, categorical genes are natural, and the children of a generation can be trained in parallel. *Cons:* as assigned (age-based selection, no elitism) it forgets its best individual and does worse than random search, and the roulette rule needs fitness scaling to select at all.

**Bayesian Optimization.** *Pros:* it keeps its best value and needs fewer trainings: it reached its answer at evaluation 16. *Cons:* evaluations are sequential, and the result depends on surrogate settings that are hard to choose (edge case 4).

## 5. Given 3 more months

1. **Make the noise visible to the tuners.** Evaluate a repeat with a new training seed, so that BO's noise term describes real noise and the GA can re-test its best individuals.
2. **A wider, joint search.** The best batch size is on the lower edge of the allowed range, so smaller ones should be tried, together with the learning rate.
3. **Variants.** Elitism and rank scaling for the GA; a fitted noise term for BO.
4. **A harder final test.** Ten seeds, several splits, a writer-disjoint validation split (LEAF has writer ids), and bootstrap intervals on the test F1 difference.
