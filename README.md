# Paper experiments

Code, configurations, and plotting data for the paper. Run commands from this
directory. Figure and numerical summaries use bundled data and need no GPU.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Practical Case 1 used Python 3.13.7, PyTorch 2.11, and Apple MPS. The GPU
experiments used PyTorch 2.6.0 and CUDA 12.4. Training can vary across hardware
and library versions. Plotting requires LaTeX with `amsmath` and `times`, and
Times New Roman or a compatible Times font.

## Layout

Each folder in `experiments/` contains a configuration, runner, plotting code,
and compact data. `positional_routing/` and `content_routing/` each separate the
`logistic/` main-text task from the `beta_bernoulli/` appendix task. Shared
models, task utilities, and figure styling live in `src/belief_routing/`.
Run outputs go to `outputs/`; plots go to `figures/`. Neither is bundled.

## Figures

Every plotting command accepts `--data PATH` and `--output PATH`.

| Paper section and figure | Command |
|---|---|
| D.1.1 / Fig. 2: kernel alignment | `python experiments/kernel_alignment/plot.py` |
| D.1.3 / Fig. 4: positional routing | `python experiments/positional_routing/logistic/plot.py` |
| D.1.4 / Fig. 5: content mechanisms | `python experiments/content_routing/logistic/plot_mechanisms.py` |
| D.1.4 / Fig. 6: width scaling | `python experiments/content_routing/logistic/plot_scaling.py` |
| D.1.4 / Fig. 7: Fixed transitions | `python experiments/content_routing/logistic/plot_fixed_transitions.py` |
| D.2: Beta–Bernoulli positional routing | `python experiments/positional_routing/beta_bernoulli/plot.py` |
| D.2: Beta–Bernoulli content mechanisms | `python experiments/content_routing/beta_bernoulli/plot_mechanisms.py` |
| D.2: Beta–Bernoulli width scaling | `python experiments/content_routing/beta_bernoulli/plot_scaling.py` |
| D.3.1: context-length scaling | `python experiments/analytical_case1/plot.py` |
| D.3.1: aggregation kernels | `python experiments/analytical_case1/plot_kernels.py` |
| D.3.2: analytical positional routing | `python experiments/analytical_case2a/plot.py` |
| D.3.3: analytical content routing | `python experiments/analytical_case2b/plot.py` |

## Numerical summaries and training

With no input argument, `summarize` reads bundled data. The commands below
instead summarize newly generated outputs after training. Complete all listed
training indices before selection; independent indices can run in parallel.
Use one output directory throughout each reproduction, and a different
directory for another reproduction. Pass the generated plot data to the
plotting command with `--data PATH`.

### Kernel alignment — D.1.1

`summarize` reports fitted-kernel errors, R², prediction errors, and seed counts.

```bash
python experiments/kernel_alignment/run.py train --device mps
python experiments/kernel_alignment/run.py probe --device mps
python experiments/kernel_alignment/run.py consolidate
python experiments/kernel_alignment/run.py summarize --data outputs/kernel_alignment/plot_data.npz
```

The main experiment uses 20 seeds and 450 updates. The training-budget
comparison uses two seeds and 1800 updates:

```bash
python experiments/kernel_alignment/run.py train --steps 1800 --output outputs/kernel_alignment_1800 --device mps
python experiments/kernel_alignment/run.py probe --steps 1800 --input outputs/kernel_alignment_1800 --device mps
python experiments/kernel_alignment/run.py consolidate --steps 1800 --input outputs/kernel_alignment_1800 --output outputs/kernel_alignment_1800/plot_data.npz
python experiments/kernel_alignment/run.py summarize --data outputs/kernel_alignment/plot_data.npz --budget-data outputs/kernel_alignment_1800/plot_data.npz
```

### Logistic positional routing — D.1.3

`summarize` reports Fig. 4 scores and per-seed results; `memory` counts parameters
and persistent buffers.

```bash
python experiments/positional_routing/logistic/run.py memory
python experiments/positional_routing/logistic/run.py list
python experiments/positional_routing/logistic/run.py train --index N --device cuda
python experiments/positional_routing/logistic/run.py select
python experiments/positional_routing/logistic/run.py test --device cuda
python experiments/positional_routing/logistic/run.py summarize --input outputs/positional_routing/logistic/results.json
```

### Logistic content routing — D.1.4

The bundled data contain final-update validation scores, selections and tests.
`summarize` writes plot data. Train every index `N` in both grids before selection,
using the same output directory throughout. Shared R=32 groups reuse mechanism
runs. Selection and testing are create-only; `summarize` overwrites plot data.

```bash
python experiments/content_routing/logistic/run.py grid --study mechanisms
python experiments/content_routing/logistic/run.py grid --study scaling
python experiments/content_routing/logistic/run.py train --study mechanisms --index N --device cuda
python experiments/content_routing/logistic/run.py train --study scaling --index N --device cuda
python experiments/content_routing/logistic/run.py select
python experiments/content_routing/logistic/run.py test --device cuda
python experiments/content_routing/logistic/run.py summarize --input outputs/content_routing/logistic
```

Selection uses the eligible validation score at update 12,000, with
initialization identity and then rate breaking ties. Figure 6 uses the smallest
tested width reaching validation score 0.8. Independent test scores do not
change those choices. Fixed transitions uses learnable input-independent decay
while retaining Full's input-dependent writes, in both layers.

### Beta–Bernoulli bandits — D.2

For positional routing, use the same commands with `beta_bernoulli` in both
the script and output paths, ending with:

```bash
python experiments/positional_routing/beta_bernoulli/run.py summarize --input outputs/positional_routing/beta_bernoulli/results.json
```

For content routing, list and train every index
in each of the three studies, then select and test:

```bash
python experiments/content_routing/beta_bernoulli/run.py grid --study transformer_mechanisms
python experiments/content_routing/beta_bernoulli/run.py grid --study mamba_mechanisms
python experiments/content_routing/beta_bernoulli/run.py grid --study resource_scaling
python experiments/content_routing/beta_bernoulli/run.py train --study transformer_mechanisms --index N --device cuda
python experiments/content_routing/beta_bernoulli/run.py train --study mamba_mechanisms --index N --device cuda
python experiments/content_routing/beta_bernoulli/run.py train --study resource_scaling --index N --device cuda
python experiments/content_routing/beta_bernoulli/run.py select
python experiments/content_routing/beta_bernoulli/run.py test --device cuda
python experiments/content_routing/beta_bernoulli/run.py summarize --input outputs/content_routing/beta_bernoulli
```

Configurations specify task, checkpoint-selection rules, schedule, and evaluation
episodes. Summaries report independent test scores.

### Analytical models — D.3

Case 1 summaries report context optima and fitted-kernel statistics.

```bash
python experiments/analytical_case1/run.py train --device cuda
python experiments/analytical_case1/run.py summarize --input outputs/analytical_case1
python experiments/analytical_case1/run_kernels.py train --device cuda
python experiments/analytical_case1/run_kernels.py select
python experiments/analytical_case1/run_kernels.py probe --device cpu
python experiments/analytical_case1/run_kernels.py summarize --data outputs/analytical_case1_kernels/kernel_data.npz
```

For each of `analytical_case2a` and `analytical_case2b`, run `run.py list`,
then `run.py train --index N --device cuda` for every index. Summarize with:

```bash
python experiments/analytical_case2a/run.py summarize --input outputs/analytical_case2a
python experiments/analytical_case2b/run.py summarize --input outputs/analytical_case2b
```

These figures report validation-selected scores under the D.3 search, not
independent tests.

## Tests

`python -m unittest discover -s tests -v` checks model equations, task inputs,
Bayes predictors, initialization, and updates without running experiment grids.
