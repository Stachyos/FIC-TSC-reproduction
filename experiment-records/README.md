# Final-epoch experiment results

The main study reached **85.59% mean accuracy** over 24 datasets. On the four comparison datasets, adding FIC at ε = 2 improved mean accuracy on InceptionTime and TimesNet. PatchTST lost 0.58 percentage points on average. All changes below are calculated before rounding.

[Main results](fic_24.csv) · [Thresholds](ablation.csv) · [Backbones](model_pairs.csv) · [Sharpness](sharpness.csv) · [SAM vs FIC](sam_fic_eps2.csv) · [Timing samples](timings.csv)

## Protocol

- InceptionTime uses five members with seeds 0 through 4. Each member trains for 1,500 epochs. Classification uses the average of the five final-epoch probability vectors.
- The main results reuse saved final checkpoints and reevaluate the official TEST splits. The threshold sweep reuses the Heartbeat and UWaveGestureLibrary main runs at ε = 2.
- TimesNet and PatchTST each use seed 0 for the baseline and FIC pair. TimesNet trains for 30 epochs on HW, HB and UW, and 60 on JV. PatchTST trains for 100 epochs.
- All training uses the full TRAIN split. Normalization is fitted on TRAIN. No TEST scores select checkpoints, seeds or per-dataset comparison thresholds.
- Each dataset has equal weight in a mean. Accuracy columns in the individual CSV files are fractions unless the header ends in `_pct`. Changes use percentage points (pp).

## Main study

The 18 UCR datasets averaged **84.46%** and the six UEA datasets averaged **88.95%**. The links below open the per-sample predictions.

| Dataset | Archive | Correct / tested | Accuracy | Macro F1 |
| --- | --- | ---: | ---: | ---: |
| [ArrowHead](runs/ensembles/ArrowHead/eps2/test_predictions.csv) | UCR | 138 / 175 | 78.86% | 0.7910 |
| [CBF](runs/ensembles/CBF/eps2/test_predictions.csv) | UCR | 900 / 900 | 100.00% | 1.0000 |
| [CricketX](runs/ensembles/CricketX/eps2/test_predictions.csv) | UCR | 324 / 390 | 83.08% | 0.8329 |
| [DistalPhalanxOutlineAgeGroup](runs/ensembles/DistalPhalanxOutlineAgeGroup/eps2/test_predictions.csv) | UCR | 101 / 139 | 72.66% | 0.7296 |
| [DistalPhalanxTW](runs/ensembles/DistalPhalanxTW/eps2/test_predictions.csv) | UCR | 98 / 139 | 70.50% | 0.5539 |
| [ECG200](runs/ensembles/ECG200/eps2/test_predictions.csv) | UCR | 93 / 100 | 93.00% | 0.9226 |
| [Epilepsy](runs/ensembles/Epilepsy/eps2/test_predictions.csv) | UEA | 136 / 138 | 98.55% | 0.9859 |
| [FaceAll](runs/ensembles/FaceAll/eps2/test_predictions.csv) | UCR | 1384 / 1690 | 81.89% | 0.8797 |
| [GunPoint](runs/ensembles/GunPoint/eps2/test_predictions.csv) | UCR | 149 / 150 | 99.33% | 0.9933 |
| [Heartbeat](runs/ensembles/Heartbeat/eps2/test_predictions.csv) | UEA | 148 / 205 | 72.20% | 0.6959 |
| [ItalyPowerDemand](runs/ensembles/ItalyPowerDemand/eps2/test_predictions.csv) | UCR | 989 / 1029 | 96.11% | 0.9611 |
| [Libras](runs/ensembles/Libras/eps2/test_predictions.csv) | UEA | 162 / 180 | 90.00% | 0.8993 |
| [MedicalImages](runs/ensembles/MedicalImages/eps2/test_predictions.csv) | UCR | 609 / 760 | 80.13% | 0.7730 |
| [MiddlePhalanxOutlineAgeGroup](runs/ensembles/MiddlePhalanxOutlineAgeGroup/eps2/test_predictions.csv) | UCR | 87 / 154 | 56.49% | 0.4741 |
| [MiddlePhalanxTW](runs/ensembles/MiddlePhalanxTW/eps2/test_predictions.csv) | UCR | 75 / 154 | 48.70% | 0.3844 |
| [NATOPS](runs/ensembles/NATOPS/eps2/test_predictions.csv) | UEA | 174 / 180 | 96.67% | 0.9665 |
| [Plane](runs/ensembles/Plane/eps2/test_predictions.csv) | UCR | 105 / 105 | 100.00% | 1.0000 |
| [ProximalPhalanxOutlineAgeGroup](runs/ensembles/ProximalPhalanxOutlineAgeGroup/eps2/test_predictions.csv) | UCR | 175 / 205 | 85.37% | 0.7827 |
| [ProximalPhalanxTW](runs/ensembles/ProximalPhalanxTW/eps2/test_predictions.csv) | UCR | 161 / 205 | 78.54% | 0.4945 |
| [RacketSports](runs/ensembles/RacketSports/eps2/test_predictions.csv) | UEA | 134 / 152 | 88.16% | 0.8914 |
| [SwedishLeaf](runs/ensembles/SwedishLeaf/eps2/test_predictions.csv) | UCR | 598 / 625 | 95.68% | 0.9573 |
| [SyntheticControl](runs/ensembles/SyntheticControl/eps2/test_predictions.csv) | UCR | 300 / 300 | 100.00% | 1.0000 |
| [Trace](runs/ensembles/Trace/eps2/test_predictions.csv) | UCR | 100 / 100 | 100.00% | 1.0000 |
| [UWaveGestureLibrary](runs/ensembles/UWaveGestureLibrary/eps2/test_predictions.csv) | UEA | 282 / 320 | 88.12% | 0.8772 |

## Threshold sweep

The baseline uses the same network and optimizer with FIC disabled. The comparison threshold is fixed at 2. Each other threshold is a separate ablation condition.

| Dataset | Baseline | ε = 2 | ε = 4 | ε = 10 | ε = 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Handwriting (HW) | 73.41% | 74.24% | 71.65% | 74.82% | 72.59% |
| Heartbeat (HB) | 58.54% | 72.20% | 63.90% | 53.17% | 60.98% |
| JapaneseVowels (JV) | 99.19% | 99.73% | 99.19% | 98.65% | 99.73% |
| UWaveGestureLibrary (UW) | 89.06% | 88.12% | 89.38% | 89.06% | 89.06% |
| Mean | 80.05% | 83.57% | 81.03% | 78.93% | 80.59% |

![Accuracy changes from the baseline for each threshold](analysis/fictsc-epsilon-ablation.png)

## Single-model comparisons

| Backbone | Dataset | Baseline | FIC ε = 2 | Change (pp) |
| --- | --- | ---: | ---: | ---: |
| TimesNet | [Handwriting](runs/backbones/TimesNet/Handwriting/comparison.csv) | 32.94% | 33.18% | +0.24 |
| TimesNet | [Heartbeat](runs/backbones/TimesNet/Heartbeat/comparison.csv) | 68.29% | 70.73% | +2.44 |
| TimesNet | [JapaneseVowels](runs/backbones/TimesNet/JapaneseVowels/comparison.csv) | 97.03% | 96.76% | -0.27 |
| TimesNet | [UWaveGestureLibrary](runs/backbones/TimesNet/UWaveGestureLibrary/comparison.csv) | 87.50% | 87.19% | -0.31 |
| **TimesNet** | **Mean** | **71.44%** | **71.96%** | **+0.52** |
| PatchTST | [Handwriting](runs/backbones/PatchTST/Handwriting/comparison.csv) | 27.53% | 27.65% | +0.12 |
| PatchTST | [Heartbeat](runs/backbones/PatchTST/Heartbeat/comparison.csv) | 65.85% | 63.41% | -2.44 |
| PatchTST | [JapaneseVowels](runs/backbones/PatchTST/JapaneseVowels/comparison.csv) | 95.14% | 95.14% | +0.00 |
| PatchTST | [UWaveGestureLibrary](runs/backbones/PatchTST/UWaveGestureLibrary/comparison.csv) | 83.12% | 83.12% | +0.00 |
| **PatchTST** | **Mean** | **67.91%** | **67.33%** | **-0.58** |

[TimesNet figure](analysis/timesnet-fic-seed0.png) · [PatchTST figure](analysis/patchtst-fic-seed0.png)

## Training sharpness and loss landscapes

The sharpness estimate is the squared norm of the mean training loss gradient divided by one plus the mean training loss. The relative reduction is one minus the ratio of the FIC and baseline member averages.

| Dataset | Baseline estimate | FIC estimate | Relative reduction |
| --- | ---: | ---: | ---: |
| Handwriting | 1.6642e-05 | 2.2525 | -1.3535e+05 |
| Heartbeat | 58.32 | 27.195 | 0.53369 |
| JapaneseVowels | 0.012728 | 0.0019547 | 0.84643 |
| UWaveGestureLibrary | 6.3178e-11 | 2.9465e-11 | 0.53362 |

**Handwriting is an outlier.** Its baseline estimate is close to zero and the FIC estimate is larger. The resulting large negative ratio dominates the four-dataset mean. The [member estimates](analysis/fictsc-sharpness-reduction.json) and [sharpness plot](analysis/fictsc-sharpness-reduction.png) retain all four datasets.

The [Handwriting loss landscape](analysis/fictsc-hw-loss-landscape.png) uses member 0 in both conditions and the same two perturbation directions. The [two 21 × 21 grids](analysis/fictsc-hw-loss-landscape.json) contain the mean cross-entropy on the official TRAIN split.

## FIC and SAM

All four comparisons use ε = 2 for FIC and ρ = 0.05 for SAM. Timing uses an NVIDIA GeForce RTX 5080 Laptop GPU, FP32 and a GPU-resident batch of 64. Each member contributes 100 measured iterations after 20 warm-up iterations. Times refer to an optimizer update, not a full training run.

| Dataset | FIC accuracy | SAM accuracy | FIC − SAM (pp) | FIC (ms) | SAM (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Handwriting | 74.24% | 73.29% | +0.94 | 13.25 | 26.96 |
| Heartbeat | 72.20% | 70.24% | +1.95 | 16.54 | 36.30 |
| JapaneseVowels | 99.73% | 99.46% | +0.27 | 13.62 | 25.06 |
| UWaveGestureLibrary | 88.12% | 89.38% | -1.25 | 13.98 | 29.39 |
| Mean | 83.57% | 83.09% | +0.48 | 14.35 | 29.43 |

FIC averaged 0.48 percentage points higher accuracy and 51.24% less time per iteration. SAM had higher accuracy on UWaveGestureLibrary.

## Verification

Run this command from the repository root with the project dependencies installed.

```bash
python main.py study verify
```

The check reads the [file manifest](sha256.json) and the following portable records. All paths in the tables and diagnostics are relative to this directory.

- [46 ensembles](runs/ensembles/) contain class probabilities, predictions, metrics, settings and all 230 training histories. The 40 final diagnostic checkpoints include the original model tensors and source file digests. The exported checkpoint metadata uses portable paths.
- [Eight backbone pairs](runs/backbones/) contain paired labels, predictions, settings and logs.
- [Eight timing records](runs/timing/) contain 4,000 measured updates.
- [Analysis files](analysis/) contain the plots, member estimates and loss grids.

For a fresh export, run `python main.py study report` and `python main.py study figures` against completed local runs. Then run `python -m experiments.records NEW_DIRECTORY` with an unused destination. Local optimizer recovery files and raw datasets stay outside the snapshot.
