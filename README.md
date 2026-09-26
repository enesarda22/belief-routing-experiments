# A Comparative Analysis of Attention versus State-Space Models for In-Context Learning

Code, configurations, and results for reproducing the paper's experiments.
Figures and numerical summaries use the included results and need no GPU.

## Setup

Run all commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Kernel alignment used Python 3.13.7, PyTorch 2.11, and Apple MPS. The GPU
experiments used PyTorch 2.6.0 and CUDA 12.4. Plotting requires LaTeX with
`amsmath` and `times`, and Times New Roman or a compatible Times font.

## Layout

Each experiment folder contains a configuration, runner, plotting code, and a
`data/` folder with the results used to reproduce its figures and numerical
summaries. `practical_case2a/` and `practical_case2b/` each separate the
`logistic/` main-text task from the `beta_bernoulli/` appendix task. Shared
models, task utilities, and figure styling live in `src/belief_routing/`.
Training saves new results under `outputs/`; plotting saves figures under
`figures/`.

## Figures

Every plotting command accepts `--data PATH` and `--output PATH`.

| Paper section and figure | Command |
|---|---|
| D.1.1 / Fig. 2: kernel alignment | `python experiments/kernel_alignment/plot.py` |
| D.1.3 / Fig. 4: positional routing | `python experiments/practical_case2a/logistic/plot.py` |
| D.1.4 / Fig. 5: content mechanisms | `python experiments/practical_case2b/logistic/plot_mechanisms.py` |
| D.1.4 / Fig. 6: width scaling | `python experiments/practical_case2b/logistic/plot_scaling.py` |
| D.1.4 / Fig. 7: Fixed transitions | `python experiments/practical_case2b/logistic/plot_fixed_transitions.py` |
| D.2: Beta–Bernoulli positional routing | `python experiments/practical_case2a/beta_bernoulli/plot.py` |
| D.2: Beta–Bernoulli content mechanisms | `python experiments/practical_case2b/beta_bernoulli/plot_mechanisms.py` |
| D.2: Beta–Bernoulli width scaling | `python experiments/practical_case2b/beta_bernoulli/plot_scaling.py` |
| D.3.1: context-length scaling | `python experiments/analytical_case1/plot.py` |
| D.3.1: aggregation kernels | `python experiments/analytical_case1/plot_kernels.py` |
| D.3.2: analytical positional routing | `python experiments/analytical_case2a/plot.py` |
| D.3.3: analytical content routing | `python experiments/analytical_case2b/plot.py` |

## Numerical summaries

Each experiment's `run.py summarize` prints statistics from its included results,
without training. For example:

```bash
python experiments/kernel_alignment/run.py summarize
```

Kernel alignment reports the main experiment (20 seeds, 450 updates) and the
longer-training comparison (two seeds, 1800 updates) in separate sections.
The analytical kernel summary is `python experiments/analytical_case1/run_kernels.py summarize`.
Practical Case 2.a also provides `run.py memory` for parameter and buffer counts.

## Training

These workflows train new models and summarize their results. Use `--help` for options.

### Kernel alignment — D.1.1

`train` fits the models, `probe` estimates their effective kernels, and
`consolidate` combines the results into a plotting file. For the main experiment:

```bash
python experiments/kernel_alignment/run.py train --device mps
python experiments/kernel_alignment/run.py probe --device mps
python experiments/kernel_alignment/run.py consolidate
```

Train the two-seed, 1800-update comparison, then summarize both new result files:

```bash
python experiments/kernel_alignment/run.py train --steps 1800 --output outputs/kernel_alignment_1800 --device mps
python experiments/kernel_alignment/run.py probe --steps 1800 --input outputs/kernel_alignment_1800 --device mps
python experiments/kernel_alignment/run.py consolidate --steps 1800 --input outputs/kernel_alignment_1800 --output outputs/kernel_alignment_1800/plot_data.npz
python experiments/kernel_alignment/run.py summarize --data outputs/kernel_alignment/plot_data.npz --budget-data outputs/kernel_alignment_1800/plot_data.npz
```

### Practical Case 2.a: positional routing — D.1.3 and D.2

`list` reports how many training jobs the configuration defines. Run `train` once
for each job number `N`, starting at zero: for example, three jobs use `--index 0`,
`--index 1`, and `--index 2`. After all jobs finish, `select` chooses models by
validation score, and `test` evaluates them on independent episodes.

```bash
python experiments/practical_case2a/logistic/run.py list
python experiments/practical_case2a/logistic/run.py train --index N --device cuda
python experiments/practical_case2a/logistic/run.py select
python experiments/practical_case2a/logistic/run.py test --device cuda
python experiments/practical_case2a/logistic/run.py summarize --input outputs/practical_case2a/logistic/results.json
```

For Beta–Bernoulli bandits, replace `logistic` with `beta_bernoulli` in both paths.

### Practical Case 2.b: content routing — D.1.4 and D.2

Each suite has several studies. `grid --study STUDY` prints that study's jobs and
their count. Run `train --study STUDY --index N` for each job, numbering from zero,
and repeat for every study in the suite before running `select` and `test`.

| Suite | `--study` values |
|---|---|
| `logistic` | `mechanisms`, `scaling` |
| `beta_bernoulli` | `transformer_mechanisms`, `mamba_mechanisms`, `resource_scaling` |

```bash
python experiments/practical_case2b/logistic/run.py grid --study STUDY
python experiments/practical_case2b/logistic/run.py train --study STUDY --index N --device cuda
python experiments/practical_case2b/logistic/run.py select
python experiments/practical_case2b/logistic/run.py test --device cuda
python experiments/practical_case2b/logistic/run.py summarize --input outputs/practical_case2b/logistic
```

For Beta–Bernoulli bandits, replace `logistic` with `beta_bernoulli` in both paths
and use its three study names. `summarize` also writes the plot data.

The logistic suite selects by final-update validation score and reuses mechanism
runs for shared R=32 scaling groups. Figure 6 uses the smallest tested width
reaching validation score 0.8; tests do not change these choices. Fixed transitions
retains Full's writes but uses learnable input-independent decay in both layers.

### Analytical models — D.3

Case 1 first trains attention models. The kernel experiment then trains SSMs,
selects models from both families, and estimates their aggregation kernels:

```bash
python experiments/analytical_case1/run.py train --device cuda
python experiments/analytical_case1/run.py summarize --input outputs/analytical_case1
python experiments/analytical_case1/run_kernels.py train --device cuda
python experiments/analytical_case1/run_kernels.py select
python experiments/analytical_case1/run_kernels.py probe --device cpu
python experiments/analytical_case1/run_kernels.py summarize --data outputs/analytical_case1_kernels/kernel_data.npz
```

Cases 2.a and 2.b use the same workflow. `list` describes each numbered job;
run `train` for each job, then summarize. For Case 2.b, replace `analytical_case2a`
with `analytical_case2b` in both paths:

```bash
python experiments/analytical_case2a/run.py list
python experiments/analytical_case2a/run.py train --index N --device cuda
python experiments/analytical_case2a/run.py summarize --input outputs/analytical_case2a
```

There are no separate `select` or `test` steps for Cases 2.a and 2.b. The D.3
figures report validation-selected scores, not independent tests.

## Tests

`python -m unittest discover -s tests -v` checks model equations, task inputs,
Bayes predictors, initialization, and updates without running experiment grids.
