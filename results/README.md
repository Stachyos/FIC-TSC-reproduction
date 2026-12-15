# Local study

| Experiment | Summary | Details |
| --- | --- | --- |
| Preliminary distributions | [Wasserstein-1 distances](outputs-preliminary/summary/distribution_discrepancy_summary.csv) | [Four datasets](outputs-preliminary/figures/distribution.png) · [Before and after IN](outputs-preliminary/figures/SelfRegulationSCP1_instance_norm_illustration.png) |
| Preliminary normalization | [Accuracy, mean and Wilcoxon test](outputs-preliminary/summary/revin_effectiveness_summary.csv) | [Baseline vs. +IN](outputs-preliminary/figures/revin_effectiveness.png) · [Reproduction steps](../README.md#preliminary-analysis) |
| Main | [24 datasets](main/summary.csv) | [Runs](main/runs/) |
| Ablation | [Thresholds](ablation/summary.csv) | [Plot](ablation/ablation.png) · [Runs](ablation/runs/) |
| Backbones | [Eight pairs](backbones/summary.csv) | [TimesNet](backbones/timesnet.png) · [PatchTST](backbones/patchtst.png) · [Runs](backbones/runs/) |
| Sharpness | [Four datasets](sharpness/summary.csv) | [Plot](sharpness/sharpness.png) · [Members](sharpness/sharpness.json) |
| Flatness | [Paired estimates](flatness/summary.csv) | [Plot](flatness/flatness.png) · [Members](flatness/flatness.json) · [Longer UW search](flatness/uw_48.json) |
| Landscape | [Handwriting](landscape/landscape.png) | [Loss grids](landscape/landscape.json) |
| SAM | [Comparison](sam/summary.csv) | [Timings](sam/timings.csv) · [Runs](sam/runs/) |

Shared runs are stored once. The `source` and `output_dir` columns point to the original runs relative to this directory.

Run `python main.py study status` from the project root to check completion. [Reproduction guide](../README.md#quick-start)

## Parameter perturbations

Flatness uses the same 40 final checkpoints as the [gradient proxy](sharpness/sharpness.json). It pairs baseline and FIC (ε = 2) by seed at epoch 1,500 on Handwriting, Heartbeat, JapaneseVowels and UWaveGestureLibrary.

Run `python main.py study report` to rebuild the 30-row table from the saved measurements. To repeat the searches and replace the flatness outputs, run `python -m experiments.figures.flatness` from the project root. It uses CUDA when available. The full `python main.py study figures` command recomputes the gradient proxy first. The supplied measurements used PyTorch 2.5.1 on an RTX 3060 Laptop GPU. Search results can vary slightly across devices and PyTorch versions.

Let L be the mean cross-entropy on the official TRAIN split. We search for the largest observed `(L(θ + u) − L(θ)) / (1 + L(θ))` for parameter perturbations with L2 norm at most 0.01, 0.05 or 0.10. Each estimate is a lower bound on the maximum for that checkpoint. Center losses can differ within a pair.

- At each radius, start from the center and two Gaussian directions scaled to the boundary. Each seed shares directions across conditions and radii. Take 12 normalized gradient ascent steps of length `radius / 4`, projecting back onto the ball after each step.
- Use all trainable parameters and keep BatchNorm running statistics fixed in evaluation mode. Accumulate the full TRAIN gradient in batches of up to 128 with FP32 model operations and FP64 cross-entropy. Retain the largest loss across starts, iterates and smaller radii at each step budget.
- The [plot](flatness/flatness.png) shows five-member means after 12 steps on separate logarithmic scales. The [table](flatness/summary.csv) also records step 6 and a longer search at steps 24 and 48 on the same UWaveGestureLibrary pairs. `fic_lower` and `proxy_lower` count seeds where FIC gives a strictly smaller loss increase or gradient proxy, respectively. `agreement` counts seeds where both measurements give the same strict ordering.
