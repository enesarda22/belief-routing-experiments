# Paper experiments

Models, configurations, plotting data and scripts for all eight experimental
figures in the main paper and appendix. Run commands from this directory.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Plotting needs no GPU. To match the paper's typography, install Times New Roman
and put LaTeX on your PATH (the three Case 1 plots use `amsmath` and `times`).
Matplotlib is pinned to the version used to check the figures; font substitutions
can change text spacing. The recent practical sweeps used PyTorch 2.6.0, CUDA 12.4
and 32 GB V100 GPUs. Numerical training results can vary across hardware and
library versions.

## Recreate the figures

Each command reads the bundled `data/` beside its script. All plotters accept
only `--data` and `--output`; defaults preserve the paper's panels and design.

| Figure | Command | Output in `figures/` |
|---|---|---|
| Practical Case 1: kernel alignment | `python experiments/kernel_alignment/plot.py` | `kernel_alignment.pdf` |
| Practical Case 2.a: positional routing | `python experiments/positional_routing/plot.py` | `positional_routing.pdf` |
| Practical Case 2.b: mechanisms | `python experiments/content_routing/plot_mechanisms.py` | `content_routing.pdf` |
| Practical Case 2.b: resource scaling | `python experiments/content_routing/plot_scaling.py` | `resource_scaling.pdf` |
| Analytical Case 1: context length | `python experiments/analytical_case1/plot.py` | `analytical_case1_lstar.pdf` |
| Analytical Case 1: optimal kernels | `python experiments/analytical_case1/plot_kernels.py` | `analytical_case1_kernels.pdf` |
| Analytical Case 2.a | `python experiments/analytical_case2a/plot.py` | `analytical_case2a_k4.pdf` |
| Analytical Case 2.b | `python experiments/analytical_case2b/plot.py` | `analytical_case2b.pdf` |

Context length uses minimum final regret over five starts. Analytical kernel
curves probe the lowest-regret model among five starts; bands describe probe
uncertainty. Practical kernel curves show ten-seed means and pointwise 95%
bootstrap bands. Heatmaps show best-attained performance over fixed searches,
not typical-run performance. Practical Case 2 Transformer heatmaps report
independent-test scores of validation-selected runs; the other heatmaps
report maximum validation scores. Scaling selects the smallest swept `Hd` reaching
0.8; dashed curves are first-point-anchored guides, not fitted rates.

Heatmap coordinates are categorical. Practical Case 2.a displays Transformer
D=2 widths `{4,8,32,128,512}` and Mamba convolutions `{16,17,24,32,40}`;
other measured cells remain in the data. Analytical Case 2.b displays SSM widths
1–16, retaining 32 and 64 for the appendix discussion. Mamba/SSM `Hd` is per-layer
state size. Practical Case 2.b compares Ablated (read-selective, `T0W0R1`)
with Full stock Mamba-2 (`T1W1R1`); scaling includes smaller inner widths at `R=8,16`.

## Rerun the experiments

Configurations beside each runner define the fixed grids, seeds, optimization
and validation settings. Training creates raw results and checkpoints under
`outputs/`; summarization creates plotting input without changing the bundled
results. Independent runs can be distributed across GPUs.

### Case 1

Context-length sweep (140 runs):

```bash
python experiments/analytical_case1/run.py verify
python experiments/analytical_case1/run.py train --device cuda
python experiments/analytical_case1/run.py summarize
python experiments/analytical_case1/plot.py --data outputs/analytical_case1/plot_data.json
```

Optimal kernels (five SSM starts, reusing five `T=4096, L=L^star` attention
checkpoints from the preceding sweep): training remains at `T=4096`; the
behavioral probe uses fresh sequences of 501 observations to estimate lags
`u=0,...,500`, with 8,192 fitting episodes and 2,048 independent held-out episodes.
The probe fits only kernel features, without an intercept or affine controls.
Features are rescaled to unit root-mean-square without centering, and held-out
`R^2` measures kernel-only fidelity relative to the held-out prediction mean.
The summary reports fitted-versus-theoretical kernel errors and the fraction
of fitted kernel energy off the diagonal, as in the appendix.

```bash
python experiments/analytical_case1/run_kernels.py train --device cuda
python experiments/analytical_case1/run_kernels.py summarize
python experiments/analytical_case1/run_kernels.py probe --device cuda
python experiments/analytical_case1/plot_kernels.py --data outputs/analytical_case1_kernels/kernel_data.npz
```

Practical kernel alignment (60 runs): each model receives only scalar tokens
`[0, o_1, ..., o_128]`. The leading zero is an ordinary, unmasked token using
the same affine projection as every observation. There is no marker channel,
special prefix embedding, extra time feature, or loss on the prefix output.
The exact Bayes targets, ten paired seeds 5900–5909, model backbones, and
600 AdamW updates are fixed; every final model enters the figure, with no
checkpoint or seed selection. The Transformer uses learned relative lag
biases and context 129, not RoPE.

Initialization is matched to the earlier experiment, not a fresh native
one-dimensional linear-layer draw. First build its three-channel reference
initialization and apply the fixed half-strength counter-initialization when
applicable. Then replace the input affine map with
`weight = old_weight[:, :1]` and `bias = old_bias + old_weight[:, 1]`.
This preserves initial observation embeddings and all other initial weights.
The actual model trained and evaluated has one input channel, and all its
parameters remain trainable. An initial scalar zero embeds just like any
zero-valued observation.

The figure fits terminal model predictions to the 128 observation features,
`prediction_128 ≈ sum_u kernel[u] * observation[128-u]`, for lags 0–127.
The constant initial zero has no fitted coefficient. As in the analytical
Case 1 probe, this is kernel-only ridge regression, with no intercept or
affine controls, RMS feature scaling without centering, and ridge fraction
0.01. The default published `large` profile uses 131,072 fitting and 8,192
independent held-out episodes. The optional `small` profile uses 8,192/2,048;
its banks are prefixes of the larger banks. Both reuse the same trained
models and estimator, with no retraining, smoothing, or noise-floor subtraction.
The smaller profile was the original primary probe; the larger profile was
a preplanned robustness check and was adopted for publication after their
comparison. Frozen original profile labels (`primary` and `large`) remain
explicit in the configuration and bundled metadata; raw evidence is unchanged.

Banks use independent 8,192-episode blocks and are paired across the three
conditions for each task and training seed. Held-out `R^2` measures fidelity
to model predictions, not accuracy relative to Bayes targets. A Bayes-output
oracle fit exposes ridge and finite-probe bias. Each fit includes 100
fixed-model residual-sign perturbations. The figure instead shows ten-seed
means and pointwise 95% seed-bootstrap intervals from 2,000 resamples. Bottom
panels average seedwise absolute kernel errors, not the error of the mean.
History panels omit lag zero and stop exponential lags at 40, while all 128
coefficients remain in the bundled data.

Prediction error is evaluated separately at all observation times on the
original paired 8,192-episode banks. `normalized_mse` divides mean cumulative
squared error to the Bayes predictor by its mean cumulative squared energy;
condition ratios use the ten-seed means. Post-hoc kernel fitting does not
change this metric. The completed reference run used PyTorch 2.11.0 on Apple
MPS; numerical results can vary with hardware and library versions.

```bash
python experiments/kernel_alignment/run.py verify
python experiments/kernel_alignment/run.py train --device cuda
python experiments/kernel_alignment/run.py probe --device cuda
python experiments/kernel_alignment/run.py consolidate
python experiments/kernel_alignment/plot.py --data outputs/kernel_alignment/plot_data.npz
```

`consolidate` also prints the six ten-seed mean prediction errors, the two
default-architecture error ratios, and the counter-initialization percentage
reductions. These use the saved training errors, not fitted-kernel errors;
ratios are computed from unrounded means, not averaged seedwise ratios.
It reports paired-seed 95% intervals for both default ratios, both counter/default
ratios, and their exponential/uniform mismatch comparison, plus paired-seed win
counts. The appendix intervals use 2,000 resamples with seed 20260916, sharing
each resample across all six conditions and both tasks.

For the selected probe profile, the same command prints mean held-out `R^2`,
all-lag relative kernel error, displayed-lag and lag-zero absolute errors,
the approximate conditional stochastic error floor, and oracle-fit relative
error. All are averages of seedwise statistics. The stochastic floor is
`sqrt(2/pi) * mean(standard_error)` over displayed lags, without division by
the square root of the seed count; neither it nor oracle bias is subtracted.
Consolidate each profile below to reproduce the appendix's probe-size comparison.

The probe and consolidation default to `--profile large`. The bundled
`data/plot_data.npz` also contains the large-profile figure. To inspect the
already bundled smaller-probe check, or rerun it on the same trained models:

```bash
python experiments/kernel_alignment/plot.py --data experiments/kernel_alignment/data/plot_data_small.npz --output figures/kernel_alignment_small_probe.pdf
python experiments/kernel_alignment/run.py probe --device cuda --profile small
python experiments/kernel_alignment/run.py consolidate --profile small --output outputs/kernel_alignment/plot_data_small.npz
```

Training saves initial/final state dictionaries, prediction-error statistics,
and computation hashes with environment metadata. Probe records identify their
checkpoint hash and fitting/held-out block seeds. Resume accepts only complete,
compatible records. Repeated `--cell INDEX` selects individual training or
probe cells. `--steps N` supports smoke tests, but probing/consolidation requires
the full 600-step protocol. Raw checkpoints and the frozen source evidence are
kept outside the publication tree; bundled plot arrays and their summary
metadata suffice to regenerate both displayed profiles.

These runners' `list` command prints individual runs; repeated `--cell INDEX`
arguments select a subset for training.

### Practical Case 2

Run every index from zero through `Jobs - 1`, substituting the index for `N`.
`python experiments/FOLDER/run.py list` prints the counts.

| Study | Jobs | Command for one job |
|---|---:|---|
| Positional routing, both depths/families | 1650 | `python experiments/positional_routing/run.py run --index N --device cuda` |
| Content-routing Transformer heatmaps | 240 | `python experiments/content_routing/run.py run --study transformer_mechanisms --index N --device cuda` |
| Content-routing Mamba heatmaps | 1152 | `python experiments/content_routing/run.py run --study mamba_mechanisms --index N --device cuda` |
| Content-routing width scaling | 2592 | `python experiments/content_routing/run.py run --study resource_scaling --index N --device cuda` |

A Transformer heatmap job trains one seed/rate/width/mechanism candidate for
6,000 updates at context 256, saves its weights, Adam state and RNG, then
independently restores that parent and completes updates 6,001-12,000 at
every target context. Even weak finite parents continue at every target;
there is no context-dependent rescue or optimizer restart. Positional-routing
indices 0-209 are these grouped Transformer jobs (12 target contexts each);
the remaining 1,440 jobs are the unchanged direct Mamba runs. Content-routing
Transformer jobs have 13 target contexts each. Scaling has 1,320 Transformer
and 1,272 Mamba trajectories; its Transformer context is 256 throughout.

After completing each grid:

```bash
python experiments/positional_routing/run.py summarize
python experiments/positional_routing/plot.py --data outputs/positional_routing/plot_data.json
python experiments/content_routing/run.py summarize --out outputs/content_routing/plot_data.json
python experiments/content_routing/plot_mechanisms.py --data outputs/content_routing/plot_data.json
python experiments/content_routing/plot_scaling.py --data outputs/content_routing/plot_data.json
```

The practical Case 2 Transformers use RoPE rather than learned lag tables.
Case 2.a rotates all pairs with base 10,000 and unscaled positions. Its
first-layer first-head initialization retains the task-informed lag-16 hint:
a least-squares constant carrier from normalized valid-token embeddings and
phase-aligned query/key projections, with ideal adjacent-lag logit gap 8.
This is applied once at context 256 without changing input embeddings.
Case 2.b has no positional hint; it uses base 100,000 and positions divided
by 64. Complete adjacent pairs rotate and an odd last coordinate is unchanged.
At scaling width Hd=2, each head is one-dimensional and RoPE is the identity.

Both Transformer heatmaps use three paired initialization/data identities.
Case 2.a searches five width-specific rates; Case 2.b searches eight rates.
Selection uses only the final 12,000-update validation score; earlier
checkpoints (3k/6k/9k) are diagnostics. The plotted value is the selected
model's score on an independent 2,048-episode bank, never used for selection.
Summaries also retain within-seed validation-selected results and variability.
These are best-attained capability figures, not typical-seed performance.
All original widths and contexts remain in the bundled results: the displayed Case 2.a
two-layer rows are Hd=4,8,32,128,512 at L=16,17,32,64,128,256; both Case 2.b
Transformer panels display Hd=8,10,12,16 at L=16,24,32,40,63,64,256.
This is a plotting subset only; all 13 measured contexts remain available.
The source-arm auxiliary loss in Case 2.b stops at global update 1,000 and
does not restart when context changes.

Mamba retains its separate direct-training protocols. Case 2.a uses four
starts, five rates and three checkpoints, displaying validation scores with
an independent 1,024-episode audit. Its configuration and data correspond
to the clean repeat used in the paper, with disjoint training seed blocks.
Case 2.b Mamba heatmaps and scaling use eight identities, three rates and
seven checkpoints, selecting maximum validation scores without a separate
test bank. Thus the figures are not matched training-efficiency comparisons.
All runs use 12,000 updates; configuration, initialization and failure
handling are explicit in the runners.

Scaling selects the smallest tested width whose selected final validation
score reaches 0.8, then reports that model's independent fresh score without
reselecting the width. The published Transformer frontier is 10,8,10,12,16
at R=8,16,32,64,128; all five points independently pass. Preserve its
nonmonotonicity and unsuccessful widths. The dashed curves are reference
guides, not fitted scaling laws. R=128 has only two cycles at T=256.
The original scaling sweep reused all 120 matching R=32/L=256 heatmap
trajectories. For a self-contained reproduction, the runner trains all
1,320 Transformer scaling candidates, including those same seed/rate
configurations, without requiring an external checkpoint archive.

### Analytical Case 2

These use scalar Gaussian regression, not the practical bandit task. Case 2.a
has lag `K=4`, both depths and 3,200 runs; Case 2.b has eight keys and 1,760 runs.
Both use four starts, five rates and checkpoints at 3k/6k/12k updates.

For each folder `analytical_case2a` and `analytical_case2b`, run:

```bash
python experiments/FOLDER/run.py list
python experiments/FOLDER/run.py train --index N --device cuda
python experiments/FOLDER/run.py summarize
python experiments/FOLDER/plot.py --data outputs/FOLDER/plot_data.json
```

Substitute the folder name and run every index before summarizing (`0–3199`
for Case 2.a, `0–1759` for Case 2.b).

## Where the code lives

- `src/tpomdp/models/analytical/`: trainable analytical attention and SSM classes.
- `src/tpomdp/models/practical/`: Transformer, linear attention and Mamba-2.
- `src/tpomdp/worlds/`: Gaussian tasks and exact online Bayes predictors.
- `src/tpomdp/theory/stationary.py`: predicted stationary kernels and context length.
- `src/tpomdp/plotting.py`: shared colors and the paper's vector heatmap layout.
- `experiments/*/run*.py`: initialization, training, validation and aggregation;
  practical bandit task generators are also defined here.
- `experiments/*/config*.json`: experiment settings; `data/`: bundled plot inputs.

Small CPU tests check implementation equations, not expected experimental outcomes:

```bash
python -m unittest discover -s tests -v
```

Generated figures, training outputs, environments and caches are ignored and
are not part of the release. Publish clean Git contents, not an unfiltered ZIP
of a working directory.
