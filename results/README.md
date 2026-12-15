# Experiment results

For installation and saved-weight evaluation, see the [quick start](../README.md#quick-start). The [reproduction commands](../README.md#reproduction-commands) explain which files each command updates.

| Experiment | Summary | Details |
| --- | --- | --- |
| Preliminary distributions | [Wasserstein-1 distances](outputs-preliminary/summary/distribution_discrepancy_summary.csv) | [Four datasets](outputs-preliminary/figures/distribution.png) · [Before and after IN](outputs-preliminary/figures/SelfRegulationSCP1_instance_norm_illustration.png) |
| Preliminary normalization | [Accuracy, mean and Wilcoxon test](outputs-preliminary/summary/revin_effectiveness_summary.csv) | [Baseline vs. +IN](outputs-preliminary/figures/revin_effectiveness.png) · [Reproduction steps](../README.md#preliminary-analysis) |
| Main | [24 datasets](main/summary.csv) | [Five-member ensembles](main/runs/) · 85.59% mean accuracy |
| Ablation | [20 rows across four datasets](ablation/summary.csv) | [Plot](ablation/ablation.png) · [Runs](ablation/runs/) |
| Backbones | [Eight pairs](backbones/summary.csv) | [TimesNet](backbones/timesnet.png) · [PatchTST](backbones/patchtst.png) · [Runs](backbones/runs/) |
| Sharpness | [Four datasets](sharpness/summary.csv) | [Plot](sharpness/sharpness.png) · [Members](sharpness/sharpness.json) |
| Heartbeat Fisher traces | [25 members](fisher/heartbeat.csv) | [Calculations and pairing](#heartbeat-fisher-traces) · [Reproduction steps](../README.md#manuscript-figures-and-fisher-measurements) |
| Flatness | [Paired estimates](flatness/summary.csv) | [Plot](flatness/flatness.png) · [Members](flatness/flatness.json) · [Longer UW search](flatness/uw_48.json) |
| Landscape | [Handwriting](landscape/landscape.png) | [Loss grids](landscape/landscape.json) |
| SAM | [Comparison](sam/summary.csv) | [Timings](sam/timings.csv) · [Runs](sam/runs/) |
| Manuscript figures | [Figure sources](#manuscript-figures) | [Instance normalization](paper/instance-normalization.pdf) · [Gradient proxy](paper/sharpness.png) · [Handwriting](paper/handwriting.png) |

The ablation table contains a baseline and four FIC thresholds for each of four datasets. Heartbeat and UWaveGestureLibrary reuse the main ε = 2 runs, so the 20 rows use 18 additional ensembles. Together with the 24 main and four SAM ensembles, this gives 46 distinct ensembles. The `source` and `output_dir` columns in the summary tables are relative to this directory.

Run `python main.py study report` from the project root to rebuild the main, ablation, backbone, SAM, timing, sharpness and flatness tables. The [preliminary tables](../README.md#preliminary-analysis) and [Fisher measurements](../README.md#manuscript-figures-and-fisher-measurements) have their own generation commands.

## Manuscript figures

[Reproduction commands](../README.md#manuscript-figures-and-fisher-measurements) · [Plotting code for Figures 2, 4 and 5](../experiments/figures/paper.py)

| Figure | Source and calculation |
| --- | --- |
| [1. Distributions](outputs-preliminary/figures/distribution.png) | [First-channel histograms and Wasserstein distances](../experiments/preliminary/analysis/figure2.py) for two selected classes per panel. Rows use TRAIN classes and columns use TEST classes. Distances are rescaled separately in each panel. |
| [2. Instance normalization](paper/instance-normalization.pdf) | [Ten accuracy pairs](outputs-preliminary/summary/revin_effectiveness_summary.csv) from Table 9. Compute 100 × (IN − baseline) before rounding, excluding the two footer rows. The diamond is the unweighted mean. |
| [4. Gradient proxy](paper/sharpness.png) | Pair the [individual members](sharpness/sharpness.json) by seed at epoch 1,500. The log axis shows the squared norm of the full TRAIN gradient divided by one plus the mean loss. |
| [5. Handwriting](paper/handwriting.png) | Use each seed-0 model's own [center loss](landscape/landscape.json) plus 0.01. The measured grids contain 130 qualifying points for the baseline and 57 for FIC out of 441 each. |
| [6. Parameter perturbations](flatness/flatness.png) | Use the 12-step rows in the [paired search summary](flatness/summary.csv). Run `python -m experiments.figures.flatness --reuse` to redraw from saved measurements. |

Figure 3 is a manuscript schematic and has no plotting script in this repository. The original [accuracy bars](outputs-preliminary/figures/revin_effectiveness.png), [relative reduction bars](sharpness/sharpness.png) and [absolute loss contours](landscape/landscape.png) remain available alongside the manuscript versions.

## Heartbeat Fisher traces

The [post-training measurement](../experiments/figures/fisher.py) uses [five main models](main/runs/Heartbeat/) at ε = 2 and the [baseline and three other thresholds](ablation/runs/Heartbeat/). Each final model stays in evaluation mode on all 204 TRAIN recordings. This keeps BatchNorm running statistics fixed.

Let p be the probability of the normal class, y its binary indicator and j the gradient of the normal logit minus the abnormal logit. The [member CSV](fisher/heartbeat.csv) gives the following quantities.

- `model_trace` averages p(1 − p) ‖j‖² over recordings, summing over the two possible labels exactly.
- `empirical_trace` averages (p − y)² ‖j‖² using the observed labels.
- `mean_gradient_squared` is the squared norm of the full TRAIN mean cross-entropy gradient.
- `gradient_relative_error` compares the mean of (p − y) j to direct differentiation, relative to the norm of the direct gradient.

For Table 5, subtract the baseline from ε = 2 at each seed. Table 6 compares all four thresholds to the same five baselines, counting signs before rounding. For the clipping column, sum four times the epoch's `fic_clip_fraction` over each member's 1,500 [history rows](main/runs/Heartbeat/member_0/history.csv), then take the median across seeds. Table 7 lists the individual measurements. At ε = 2, the squared gradient and empirical trace fell in four pairs each, while the model trace fell in two.

## Parameter perturbations

Flatness uses the same 40 final checkpoints as the [gradient proxy](sharpness/sharpness.json). It pairs baseline and FIC (ε = 2) by seed at epoch 1,500 on Handwriting, Heartbeat, JapaneseVowels and UWaveGestureLibrary.

Run `python main.py study report` to rebuild the 30-row table from the saved measurements. To repeat the searches and replace the flatness outputs, run `python -m experiments.figures.flatness` from the project root. It uses CUDA when available. The full `python main.py study figures` command recomputes the gradient proxy first. The supplied measurements used PyTorch 2.5.1 on an RTX 3060 Laptop GPU. Search results can vary slightly across devices and PyTorch versions.

Let L be the mean cross-entropy on the official TRAIN split. We search for the largest observed `(L(θ + u) − L(θ)) / (1 + L(θ))` for parameter perturbations with L2 norm at most 0.01, 0.05 or 0.10. Each estimate is a lower bound on the maximum for that checkpoint. Center losses can differ within a pair.

- At each radius, start from the center and two Gaussian directions scaled to the boundary. Each seed shares directions across conditions and radii. Take 12 normalized gradient ascent steps of length `radius / 4`, projecting back onto the ball after each step.
- Use all trainable parameters and keep BatchNorm running statistics fixed in evaluation mode. Accumulate the full TRAIN gradient in batches of up to 128 with FP32 model operations and FP64 cross-entropy. Retain the largest loss across starts, iterates and smaller radii at each step budget.
- The [plot](flatness/flatness.png) shows five-member means after 12 steps on separate logarithmic scales. The [table](flatness/summary.csv) also records step 6 and a longer search at steps 24 and 48 on the same UWaveGestureLibrary pairs. `fic_lower` and `proxy_lower` count seeds where FIC gives a strictly smaller loss increase or gradient proxy, respectively. `agreement` counts seeds where both measurements give the same strict ordering.
