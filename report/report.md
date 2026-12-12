# MLDS Assignment 4: AutoML (Genetic Algorithm and Bayesian Optimization)

GitHub username: **jmoussa99**. Repository: **AutoML**. Link: https://github.com/jmoussa99/AutoML

## How to run

CPU only, Python 3.13, Linux. Run times and every output file are listed in the README.

```bash
git clone https://github.com/jmoussa99/AutoML.git && cd AutoML
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python automl.py data --src <path>/Assignment3-data  # writes data/*.npy
.venv/bin/python automl.py table --seeds 0 1 2  # all configurations: ground truth
.venv/bin/python automl.py ga                   # Part 1
.venv/bin/python automl.py bo                   # Part 2
.venv/bin/python automl.py final ga             # final model and test F1 (also: final bo)
.venv/bin/python validate.py ops                # then: validate.py mutants, validate.py runs
```

`automl.py` holds the data, model, training, both tuners and the final fit; `validate.py` holds the checks. Each expected value was written into `report/working_log.md` before its check first ran, and a wrong expectation stays on record as a FAIL with its cause. **48 of 48 operator checks pass (`ops`), all 18 injected bugs are caught (`mutants`), and 22 of 26 checks against the exhaustive table pass (`runs`).** The four FAILs are findings (Sections 1, 2.4, 3.3).

## 1. Setup shared by both parts

- **Data and model.** The digit samples (labels 0–9) of the Assignment 3 LEAF Federated EMNIST subset, pooled over its 100 clients: 9,517 training and 1,049 test images. A seeded 80/20 split gives 7,614 training and 1,903 validation samples. The model is 784 → 128 → 10 with the tuned activation in the hidden layer, trained with plain mini-batch SGD (learning rate 0.1).
- **Objective.** The validation macro-F1 *at convergence*: training stops when 10,000 SGD updates pass without a new lowest validation loss, and the macro-F1 is read at the lowest-loss epoch. The training seed is fixed, so the objective is deterministic and each configuration is trained once and stored.
- **Search space, the same for both tuners.** 128 log-spaced batch sizes from 16 to 1024 (123 distinct values) times {relu, sigmoid, tanh}: 369 configurations.
- **Ground truth.** I trained all 369 configurations for 3 training seeds (1,107 trainings, 45.6 CPU-hours). Seed 0 is the objective the tuners see; seeds 1 and 2 measure its noise. Every test of a tuner's result uses this table (Figure 1).

**"Convergence" had to be fixed twice, and the exhaustive table caught it.** My plan capped training at 200 epochs; in a pilot 17 of 27 runs stopped at that cap. Without the cap and with a patience of 10 epochs, 10 seed-0 values lay below 0.95, all at B ≥ 627: (841, sigmoid) scored 0.9049 at epoch 832 but reaches 0.9640 near epoch 5,987 without early stopping. An epoch is 476 updates at B = 16 and only 10 at B = 841, so patience is now counted in updates.

**At convergence the objective is nearly flat, and its noise is mostly shared.** The 369 three-seed means run from 0.9616 to 0.9692. Another seed moves one configuration by σ = 0.0025, but most of that (0.0023) is a shift common to all configurations of an activation, because for one seed they all start from the same weights and see the same shuffles. The part specific to a configuration is σ_ε = 0.0010, so two batch sizes of one activation can be compared sharply (SE of a difference of 3-seed means: 0.0008). One prediction failed here (`theory_f1_vs_B` **FAIL**): I expected F1 to fall with the batch size for every activation. It does for relu in every seed (0.9671 at B ≤ 32, 0.9652 at B ≥ 256), but for tanh and sigmoid the sign of the trend changes with the seed. What the hyperparameters change most is cost: 13 s for (16, relu), 857 s for (1024, sigmoid).

![Exhaustive table](../results/landscape.png)

*Figure 1. The objective of all 369 configurations (mean ± 1 SD over 3 seeds, and seed 0), with what each tuner evaluated and chose.*

**Edge cases of the objective (both parts).** Code font names the check that executes the case; its group is in brackets.

1. **A final batch of one sample.** 7,614 = 331·23 + 1, and B = 23 is in the search space. The partial batch is kept. `batch_of_one` [ops]: 332 batches, the last of size 1, every sample used once.
2. **The convergence rule.** `convergence_rule` [ops]: at B = 64 training ends exactly 85 epochs (10,000 updates) after the lowest loss, and the objective is that epoch's F1 (0.9677), not the last epoch's (0.9700). `table_complete` [runs]: 1,107 runs, none capped, none diverged. `budget_sensitivity` [runs]: with the patience doubled, 51 retrained configurations return the identical objective.
3. **Divergence and degenerate predictions.** A diverged run scores 0.0 with a flag, never NaN (`diverged`), and the final fit refuses a diverged choice instead of crashing (`final_diverged`). A model that predicts one class has a macro-F1 of 0.0216, not 0.12 like accuracy (`f1_constant`, equal to scikit-learn).
4. **Data.** The loader accepts white or black backgrounds and [0, 1] or 0–255 pixels (`data_polarity`). 5 test and 9 validation images are byte-identical copies of training images; I kept them and also report the test F1 without the 5 copies (`data_duplicates`). Only the final fit opens the test files (`test_isolation`).
5. **Stored and parallel evaluations.** The store key holds every setting, a line cut short by an interrupted run is skipped (`store`), and an output folder that would overwrite the store is rejected (`guards`). PyTorch cannot run autograd in a forked worker once the parent has trained (`determinism` found this), so the pools use spawn.

**Tests of the tests.** `validate.py mutants` injects 18 one-line bugs into `automl.py`, one at a time (momentum in SGD, a patience off by one, replacement by fitness, and others); each makes its target check FAIL. An independent reviewer, given only the assignment and the code, found no bug in the tuners and 12 issues in guards and checks, all fixed before the table checks ran. The main one: my standard errors had assumed independent seed noise.

## 2. Part 1: Genetic Algorithm

### 2.1 Solution

No GA package is used; numpy supplies the random numbers.

- **Chromosome and fitness.** 8 genes: seven bits give the batch-size index (highest bit first) and one three-valued gene gives the activation, so all 384 chromosomes are valid. The fitness is the objective of Section 1.
- **Roulette rule.** Two parents are drawn with replacement, individual i with probability wᵢ/Σw, where wᵢ = fᵢ − min f (edge case 1).
- **One-point crossover and mutation.** With probability 0.9 the parents swap tails at a cut drawn uniformly from 1 to 7. Then each bit flips with probability 1/8, and with the same probability the activation gene moves to one of its two other values.
- **Age-based selection.** The population is a list ordered by birth. Each generation adds 6 children and removes the 6 oldest individuals, whatever their fitness.
- **Settings.** 12 individuals and 12 generations: 84 evaluations. The answer is the best individual of the last generation, as assigned.

### 2.2 Results

The run (Figure 2) evaluated 84 individuals, which were 57 distinct configurations (133 minutes of training when run alone; the 27 repeats come from the store). **Chosen hyperparameters: B = 30, activation relu** (validation macro-F1 0.9678), the best individual of generation 12. The best individual of the whole run, (39, relu) with 0.9698, was born in generation 3 and removed by age in generation 5: the highest-fitness curve falls there and again in generation 9. The average stays between 0.9650 and 0.9665.

![GA fitness](../results/ga/fitness.png)

*Figure 2. Highest and average fitness of the population in every generation.*

The final fit has no validation data to stop on, so it trains for the epoch count of the lowest validation loss during tuning: 57 epochs on the training and validation data (Figure 3). The model has a **test macro-F1 of 0.9710** (seed 0). Over three training seeds it is 0.9724 ± 0.0037, and 0.9709 without the 5 copied test images.

![GA final model](../results/final_ga/train_f1.png)

*Figure 3. Training macro-F1 per epoch of the GA's choice, retrained on all 9,517 non-test samples (seed 0 bold).*

### 2.3 Edge cases

1. **F1 values are too close for the roulette rule.** With f/Σf, fitness of 0.95–0.98 gives every individual a share of 0.246–0.254: almost no selection. I use wᵢ = fᵢ − min f, the roulette rule on shifted fitness (`roulette_close_fitness` [ops]: shares 0, 0.165, 0.334, 0.501). In the real run the best individual was 1.001–1.004 times as likely as average with raw weights and 1.6–2.5 times with shifted ones (`ga_raw_pressure` [runs]).
2. **Degenerate weights.** If all fitness values are equal or zero, Σw = 0 and the wheel uses equal slices (`roulette_equal`, `ga_all_zero`). A zero-weight individual is never drawn (0 of 100,000 draws), and the pointer cannot pass the last slice even when rounding makes r·Σw equal Σw (`roulette_wheel_end`). NaN, negative and infinite weights raise an error.
3. **Encoding.** Three activations do not fit two bits: repairing the invalid fourth code at random is biased under mutation (stationary shares 39% / 30.5% / 30.5%), so one three-valued gene is used (`ga_flat_fitness`: with constant fitness the shares are 0.353 / 0.336 / 0.311, within 1.33 SE of 1/3). Rounding gives two codes each to B = 17, 18, 19, 21 and 24, a small documented bias (`chromosomes`).
4. **Degenerate crossovers and settings.** Cuts 0 and 8 would only copy, so cuts are drawn from 1–7 (`crossover_form`). One individual drawn twice gives clones until mutation (10 such matings in the real run). A surplus child is dropped before it is trained, and settings such as 6.0 children are rejected first (`ga_parameters`).
5. **The best individual dies of age,** so the answer can be worse than the best ever seen. I report the answer as assigned and the best-ever individual next to it (0.9678 against 0.9698). `age_oldest_best` [ops]: the 6 fittest, being the oldest, are all removed. In replays the best-ever individual is strictly better than the answer in 65% of 500 seeds. The first generation's order is fixed before any fitness is known (`age_lifespan`).

### 2.4 Tests

- **Operators against their definitions (21 rows of `ops`, all PASS).** Each row compares the real function with a value derived outside the code: 200,000 roulette draws with weights 1:2:3:4 give 20,154 / 39,803 / 60,276 / 79,767 (within 4 binomial SD); a planted optimum is found in 88 of 100 seeds. Seven of the 18 injected bugs are in the GA (a uniform roulette, cuts from 0–8, replacement by fitness, and four more); each is caught.
- **The real run.** `ga_record` [runs]: 13 generations of 12 individuals, 6 new in each, the 6 oldest removed, every fitness equal to its table value. `regret_ga` **FAIL**: over three seeds the choice averages 0.9662, rank 58 of 369, which is 0.0031 = 3.9 SE below the best configuration, (16, relu) with 0.9692. Causes: the GA never evaluated (16, relu); age removed (39, relu), whose mean of 0.9679 ranks 4th; and 0.0024 of the answer's seed-0 value was luck.
- **Replays** (500 seeds of the unchanged `ga` function on the seed-0 table). Shifted weights beat raw weights by 0.0008 (SE 0.00008). As predicted, the GA's answer has a larger regret than random search with as many trainings (0.0034 against 0.0026), because it forgets: its best-ever individual has 0.0024.

### 2.5 Non-standard plot

In Figure 4 the top six rows of a block are the bottom six of the block before. Relu (blue) grows from 4 of 12 individuals to between 7 and 9 in generations 4–8; tanh disappears in generations 7–9 and returns by mutation. The yellow cell, (39, relu), enters in generation 3 and is gone in generation 5.

![Genome map](../results/ga/genome_map.png)

*Figure 4. Genome map of the GA run: one row per individual, one block per generation (oldest on top), fitness on the right.*

## 3. Part 2: Bayesian Optimization

### 3.1 Solution

- **Package.** `bayesian-optimization` 3.4.0 (the linked repository): a Gaussian-process surrogate with a Matérn 5/2 kernel and the default upper-confidence-bound acquisition.
- **Parameters.** `log2_B` is continuous on [4, 10] and is mapped to the nearest of the GA's 128 batch-size codes; `act` uses the package's categorical type. Both tuners therefore search the same 369 configurations.
- **Budget and settings.** 6 random points and 44 guided iterations: 50 evaluations. The answer is the evaluated configuration with the highest objective. `allow_duplicate_points=True` (edge case 3); the noise term stays at the package default 1e-6 (edge case 4).

### 3.2 Results

The package's progress output is `results/bo/progress.txt`. Table 1 is that output with log2_B decoded to the batch size.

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

*Table 1. Progress of Bayesian Optimization (sig = sigmoid). Iterations 1–6 are the random points. A star marks a configuration that was already trained and came from the store.*

**Final hyperparameters: B = 16, activation relu** (validation macro-F1 0.9719), first reached at iteration 16. It is the highest of the 369 seed-0 values. The 50 evaluations were 38 distinct configurations (143 minutes of training when run alone); the 12 repeats are all relu at B ≤ 21.

Retrained for 32 epochs (Figure 5), the model has a **test macro-F1 of 0.9705** (seed 0). Over three seeds it is 0.9717 ± 0.0011, and 0.9704 without the 5 copied test images.

![BO final model](../results/final_bo/train_f1.png)

*Figure 5. Training macro-F1 per epoch of the BO choice, retrained on all 9,517 non-test samples (seed 0 bold).*

### 3.3 Edge cases

1. **Continuous suggestions, discrete batch sizes.** log2_B is mapped to the nearest of the 128 codes and clipped (`bo_mapping` [ops]: all codes reached; largest distance 0.0236, half a grid step).
2. **The activation has no order.** Coding it 0/1/2 would tell the surrogate that sigmoid lies between relu and tanh; the package's categorical type avoids that (`bo_categories`).
3. **Repeated suggestions.** Different log2_B values map to one configuration, and a boundary optimum is suggested again and again. By default the package skips an exact repeat silently and prints the previous row again. Here the store answers repeats without training, `allow_duplicate_points=True` registers them, and their flags equal a recount. With a planted optimum at B = 16, 18–20 of 30 evaluations were repeats (`bo_known_boundary`); in the real run 12 of 50.
4. **The surrogate's noise term.** My plan set it from the measured seed noise (1.0 in the package's units), but a dry run showed that this makes BO re-sample what it knows. Before any replay on the table I wrote a rule: keep the measured value unless it trains fewer than half as many distinct configurations as the default and also ends with the larger regret. Over 20 seeds it trained 17.6 against 43.4 configurations and ended at 0.0007 against 0.0005, so the rule chose the default, although that difference is inside its standard error (0.0004). Edge case 7 shows the cost.
5. **Failed training and silent package behaviour.** A failed training returns 0.0, so the surrogate always gets a finite value (`bo_constant`). With 0 initial points the package adds a random point by itself, so such budgets are rejected (`guards`). Color codes are removed from the captured output (`bo_progress`).
6. **The reported maximum is a maximum over noisy values.** `winners_curse` [runs]: the 10 best seed-0 configurations drop by 0.0024 on seeds 1 and 2. BO's own winner drops from 0.9719 to 0.9679 and is still the best by 3-seed mean.
7. **The surrogate can collapse.** `surrogate_coverage` [runs] passes (96.4% of the table inside the 95% band), but so would a process that has learned nothing. `surrogate_skill` **FAIL**: the surrogate mean is worse than a constant (RMSE 0.0028 against 0.0018). The default noise term forces the process through every point of an objective that is rough from one batch size to the next, so its fitted length scale shrinks to 0.0148, a third of a grid step, and it predicts one constant on 90% of the grid. With the measured term the same 50 evaluations give a length scale of 1.99 and beat the constant (0.0016).
8. **The optimum on the edge of the range.** (16, relu) lies on the lower edge, and a Gaussian process is most uncertain at the edges, so BO evaluates them early (log2_B = 4.0 exactly at iterations 7 and 16). I predicted that BO's advantage over random search would vanish with that one value replaced by the table median. `replay_bo_boundary` **FAIL**: the advantage shrinks from 0.0023 to 0.0008 but is still more than 4 SE, so a third of it does not come from the edge.

### 3.4 Tests

- **Wrapper checks (10 rows of `ops`, all PASS).** With a planted optimum BO reaches it in 12 of 12 seeds, both for an interior optimum and for one at the boundary B = 16. Four injected bugs (mapping with floor instead of nearest, unregistered repeats, a repeat flag never set, color codes left in) are each caught.
- **The real run.** `bo_run` [runs]: 50 rows, no color codes, the choice is the first row with the largest target, 12 repeats flagged and recounted. `regret_bo`: the choice is rank 1 of 369 by 3-seed mean too; its regret is 0.
- **Replays (20 seeds).** After at most 25 distinct trainings BO's regret is 0.0012 against 0.0035 for random search. BO finds the seed-0 maximum in 80% of seeds, the GA in 23%, random search with 40 trainings in 10%.

### 3.5 Non-standard plot

In Figure 6, at 16 evaluations the surrogate has found the rise toward small relu batches, and BO reaches its answer. At 30 and 50 it is a flat line with spikes at the evaluated points, so the acquisition function is nearly the same everywhere and later suggestions are close to random.

![Surrogate](../results/bo/surrogate.png)

*Figure 6. The surrogate after 6, 16, 30 and 50 evaluations (columns) for each activation (rows): mean and 95% band, the evaluations so far, and the table.*

## 4. Comparison of the two methods

| | Genetic Algorithm | Bayesian Optimization |
|---|---|---|
| Choice | B = 30, relu | B = 16, relu |
| Validation macro-F1 on seed 0 (rank of 369) | 0.9678 (19) | 0.9719 (1) |
| Mean over 3 seeds (rank); regret | 0.9662 (58); 0.0031 = 3.9 SE | 0.9692 (1); 0 |
| Evaluations / distinct trainings / training time | 84 / 57 / 133 min | 50 / 38 / 143 min |
| Test macro-F1: seed 0; 3 seeds | 0.9710; 0.9724 ± 0.0037 | 0.9705; 0.9717 ± 0.0011 |
| Replays: finds the seed-0 maximum | 23% of 500 seeds | 80% of 20 seeds |
| Replays: 3-seed mean of the choice | 0.9670 | 0.9689 |

**Result.** On validation BO chose better: its configuration is the best of all 369 by 3-seed mean, and the GA's is 0.0031 (3.9 SE) below it. On the test set the two final models cannot be told apart (0.9710 and 0.9705, where the GA model alone varies by 0.0037 between seeds): 1,049 test images cannot show a difference of 0.003 (SE 0.005). Both choices are relu with a small batch, the cheapest corner of the space.

**Genetic Algorithm.** *Pros:* it needs no model of the objective, so nothing can be mis-specified; categorical genes are natural; the children of a generation can be trained in parallel. *Cons:* as assigned (roulette rule, age-based selection, no elitism) it forgets its best individual and does worse than random search with as many trainings; the roulette rule needs fitness scaling to select at all.

**Bayesian Optimization.** *Pros:* it keeps its best value; in replays its regret after 25 trainings is a third of random search's (the regret curves of both tuners and of random search are in `results/efficiency.png`); it reached its answer at evaluation 16. *Cons:* evaluations are sequential; the result depends on surrogate settings that are hard to choose (the default noise term collapsed the surrogate, the measured one repeats 32 of 50 evaluations); part of its success here is a habit of probing edges that happened to fit this problem.

## 5. Given 3 more months

1. **Make the noise visible to the tuners.** Evaluate a repeat with a new training seed, so that BO's noise term describes real noise and the GA can re-test its best individuals.
2. **A wider, joint search.** The best batch size is on the lower edge of the allowed range, so smaller ones should be tried, together with the learning rate (the two act through B/lr).
3. **A cost-aware objective.** Configurations differ 66-fold in cost and hardly at all in F1, so the useful question is F1 per second.
4. **Variants, more seeds, and a harder final test.** Elitism and rank scaling for the GA; a fitted noise term for BO; ten seeds and several splits; a writer-disjoint validation split (LEAF has writer ids) and bootstrap intervals on the test F1 difference.
