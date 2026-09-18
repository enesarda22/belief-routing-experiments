# Paper experiments

Code and bundled plotting data for the eight experimental figures in the paper
and appendix. Run commands from this directory. Experimental details are in
the paper's appendix and the configuration files beside each runner.

## Setup

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Plotting needs no GPU. For the paper's typography, install Times New Roman
and LaTeX with `amsmath` and `times`. Training results may vary with hardware
and library versions.

## Recreate the figures

These commands use bundled results and save figures under `figures/`.
Use `--data PATH` to plot a rerun and `--output PATH` to choose a destination.

| Figure | Command |
|---|---|
| Practical Case 1: kernel alignment | `python experiments/kernel_alignment/plot.py` |
| Practical Case 2.a: positional routing | `python experiments/positional_routing/plot.py` |
| Practical Case 2.b: mechanisms | `python experiments/content_routing/plot_mechanisms.py` |
| Practical Case 2.b: resource scaling | `python experiments/content_routing/plot_scaling.py` |
| Analytical Case 1: context length | `python experiments/analytical_case1/plot.py` |
| Analytical Case 1: optimal kernels | `python experiments/analytical_case1/plot_kernels.py` |
| Analytical Case 2.a | `python experiments/analytical_case2a/plot.py` |
| Analytical Case 2.b | `python experiments/analytical_case2b/plot.py` |

## Rerun the experiments

Raw checkpoints are not bundled. Training saves results and checkpoints under
`outputs/`, leaving bundled data unchanged. Commands below use CUDA; see each
runner's `--help` for options. The practical Transformer uses learned lag biases
in Case 1 and RoPE in Case 2. Heatmaps report best-attained performance,
not matched training efficiency.

### Case 1

Analytical context-length sweep:

```bash
python experiments/analytical_case1/run.py verify
python experiments/analytical_case1/run.py train --device cuda
python experiments/analytical_case1/run.py summarize
python experiments/analytical_case1/plot.py --data outputs/analytical_case1/plot_data.json
```

Analytical kernels (requires the attention checkpoints from the preceding sweep):

```bash
python experiments/analytical_case1/run_kernels.py train --device cuda
python experiments/analytical_case1/run_kernels.py summarize
python experiments/analytical_case1/run_kernels.py probe --device cuda
python experiments/analytical_case1/plot_kernels.py --data outputs/analytical_case1_kernels/kernel_data.npz
```

Practical kernel alignment (60 runs):

```bash
python experiments/kernel_alignment/run.py verify
python experiments/kernel_alignment/run.py train --device cuda
python experiments/kernel_alignment/run.py probe --device cuda
python experiments/kernel_alignment/run.py consolidate
python experiments/kernel_alignment/plot.py --data outputs/kernel_alignment/plot_data.npz
```

`consolidate` reports the paper's prediction-error ratios, intervals, and kernel
diagnostics. The default probe profile is `large`. For the appendix's
smaller-probe check, reuse the trained models:

```bash
python experiments/kernel_alignment/run.py probe --device cuda --profile small
python experiments/kernel_alignment/run.py consolidate --profile small --output outputs/kernel_alignment/plot_data_small.npz
```

The bundled smaller-probe results are in
`experiments/kernel_alignment/data/plot_data_small.npz`.
Case 1 runners support `list` and repeated `--cell INDEX` to split training jobs.

### Practical Case 2

Run every index from zero through `Jobs - 1`, substituting it for `N`.
Each runner's `list` command shows its grid; independent jobs can run in parallel.

| Study | Jobs | Command for one job |
|---|---:|---|
| Positional routing | 1650 | `python experiments/positional_routing/run.py run --index N --device cuda` |
| Content-routing Transformer heatmaps | 240 | `python experiments/content_routing/run.py run --study transformer_mechanisms --index N --device cuda` |
| Content-routing Mamba heatmaps | 1152 | `python experiments/content_routing/run.py run --study mamba_mechanisms --index N --device cuda` |
| Content-routing width scaling | 2592 | `python experiments/content_routing/run.py run --study resource_scaling --index N --device cuda` |

After completing the grids (all three studies for content routing):

```bash
python experiments/positional_routing/run.py summarize
python experiments/positional_routing/plot.py --data outputs/positional_routing/plot_data.json
python experiments/content_routing/run.py summarize --out outputs/content_routing/plot_data.json
python experiments/content_routing/plot_mechanisms.py --data outputs/content_routing/plot_data.json
python experiments/content_routing/plot_scaling.py --data outputs/content_routing/plot_data.json
```

Figure 6's five Mamba-2 frontier selections also have an independent test audit.
Their original validation scores and selected widths are retained; the bundled
scaling scores now report the corresponding test scores. The original weights
were unavailable, so the selected trajectories were reconstructed: all 306
recorded scalars across 34 checkpoints through the selected updates matched
exactly, without reselection.
Each fixed model was tested on 2,048 fresh episodes. Pointwise 95% intervals use
20,000 whole-episode bootstrap resamples, conditional on the selected model.

Verify the bundled scores/intervals without a GPU, or reproduce only these five
fixed trajectories and then test their saved checkpoints:

```bash
python experiments/content_routing/run_frontier_audit.py verify
python experiments/content_routing/run_frontier_audit.py replay --device cuda
python experiments/content_routing/run_frontier_audit.py evaluate --device cuda
```

The anonymous manifest and per-episode KL sums are in
`experiments/content_routing/data/mamba2_frontier_audit.json` and
`mamba2_frontier_episodes.npz`. They record selections, seeds, histories,
tolerances, and the reference environment (PyTorch 2.6.0+cu124, CUDA 12.4,
32 GB V100S). Replay stops on a failed historical check; testing requires all
five to pass. Other environments may not reproduce the recorded trajectories.
The full-grid `summarize` command retains Mamba's validation-based results;
this separate audit does not reselect its frontier or change Figure 5.

### Analytical Case 2

Replace `FOLDER` with `analytical_case2a` or `analytical_case2b`. Train every
index before summarizing: `N=0,...,3199` for Case 2.a and `N=0,...,1759` for Case 2.b.

```bash
python experiments/FOLDER/run.py train --index N --device cuda
python experiments/FOLDER/run.py summarize
python experiments/FOLDER/plot.py --data outputs/FOLDER/plot_data.json
```

## Code and tests

- `experiments/`: runners, configurations, plotting scripts, and bundled data.
- `src/tpomdp/`: models, tasks, Bayes predictors, and shared plotting utilities.
- `tests/`: small CPU correctness checks.

```bash
python -m unittest discover -s tests -v
```
