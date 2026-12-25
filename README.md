# A Comparative Analysis of Attention versus State-Space Models for In-Context Learning

[Enes Arda](https://enesarda.com/), Semih Cayci, and Atilla Eryilmaz<br>
**ICLR 2027**

[Paper](https://arxiv.org/abs/2609.32341) · [OpenReview](https://openreview.net/forum?id=BXWfMwBFFz)

Code, configurations, and results for the paper's experiments. Figures and
reported numbers can be reproduced from the included results without a GPU.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Run all commands from the repository root. Practical Case 1 used Python 3.13.7,
PyTorch 2.11, and Apple MPS; the GPU experiments used PyTorch 2.6.0 and CUDA 12.4.
Plotting requires LaTeX (`amsmath`, `times`) and a Times font.

## Layout

`experiments/` has one folder per experiment, each with a configuration, runner,
plotting code, and a `data/` folder of results. Practical Cases 2.a and 2.b each
contain the main-text `logistic/` task and the appendix `beta_bernoulli/` task.
Shared code is in `src/belief_routing/`.

## Figures

| Paper section and figure | Command |
|---|---|
| D.1.1 / Fig. 2 | `python experiments/practical_case1/plot.py` |
| D.1.3 / Fig. 4 | `python experiments/practical_case2a/logistic/plot.py` |
| D.1.4 / Fig. 5 | `python experiments/practical_case2b/logistic/plot_mechanisms.py` |
| D.1.4 / Fig. 6 | `python experiments/practical_case2b/logistic/plot_scaling.py` |
| D.1.4 / Fig. 7 | `python experiments/practical_case2b/logistic/plot_fixed_transitions.py` |
| D.2 / Fig. 8 | `python experiments/practical_case2a/beta_bernoulli/plot.py` |
| D.2 / Fig. 9 | `python experiments/practical_case2b/beta_bernoulli/plot_mechanisms.py` |
| D.2 / Fig. 10 | `python experiments/practical_case2b/beta_bernoulli/plot_scaling.py` |
| D.3.1 / Fig. 11 | `python experiments/analytical_case1/plot.py` |
| D.3.1 / Fig. 12 | `python experiments/analytical_case1/plot_kernels.py` |
| D.3.2 / Fig. 13 | `python experiments/analytical_case2a/plot.py` |
| D.3.3 / Fig. 14 | `python experiments/analytical_case2b/plot.py` |

Plotting scripts use the included results and save to `figures/`; `--data PATH` and
`--output PATH` override either.

## Reported numbers

`python experiments/FOLDER/run.py summarize` prints the paper's numbers from the
included results; for D.3.1's aggregation kernels, use
`analytical_case1/run_kernels.py summarize`. Practical Case 2.a's `run.py memory`
gives the memory comparison.

## Training

Each experiment's `run.py` (and `run_kernels.py` in Analytical Case 1) lists its
commands and options under `--help`. New results go to `outputs/`; pass them to
`summarize` with `--input`.

- Practical Case 1: `train` fits the models, `probe` estimates each model's
  aggregation kernel, `consolidate` collects the plot data, and `summarize`
  reports the results. Add `--steps 1800` for the training-budget comparison.
- Analytical Case 1: `run.py` covers Fig. 11 and `run_kernels.py` Fig. 12.
  `run.py train` fits the attention models; in `run_kernels.py`, `train` fits the
  SSMs, `select` picks each family's best run, and `probe` estimates its
  aggregation kernel. Each runner ends with `summarize`.
- Cases 2.a and 2.b, practical and analytical: `list` prints the numbered training
  runs, `train --index N` fits one, and `summarize` reports the results. The
  practical cases add two commands before `summarize`: `select` picks each configuration's best seed and
  learning rate by validation score, and `test` scores the selected models on
  independent episodes. For example, Practical Case 2.a:

  ```bash
  python experiments/practical_case2a/logistic/run.py list
  python experiments/practical_case2a/logistic/run.py train --index N --device cuda
  python experiments/practical_case2a/logistic/run.py select
  python experiments/practical_case2a/logistic/run.py test --device cuda
  python experiments/practical_case2a/logistic/run.py summarize --input outputs/practical_case2a/logistic/results.json
  ```

- Practical Case 2.b: `--study` chooses which figure's runs `list` and `train`
  cover: `mechanisms` (Figs. 5 and 7) or `scaling` (Fig. 6); for Beta–Bernoulli,
  `transformer_mechanisms` and `mamba_mechanisms` (Fig. 9) or `resource_scaling`
  (Fig. 10). Finish all studies before `select`.

## Tests

`python -m unittest discover -s tests` checks the models, tasks, Bayes
predictors, and initializations without running experiment grids.

## Citation

```bibtex
@inproceedings{arda2027comparative,
  title     = {A Comparative Analysis of Attention versus State-Space Models for In-Context Learning},
  author    = {Arda, Enes and Cayci, Semih and Eryilmaz, Atilla},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=BXWfMwBFFz}
}
```
