# FIC-TSC Uni. Reproduction

An independent PyTorch implementation of [FIC-TSC: Learning Time Series Classification with Fisher Information Constraint](https://proceedings.mlr.press/v267/chen25cq.html) (ICML 2025). It implements the paper's Fisher Information Constraint and Uni. hyperparameters on an InceptionTime backbone with a two-layer MLP head.

The full study evaluates FIC-TSC on **24 datasets** and compares thresholds, backbones, training sharpness and iteration time on four UEA datasets. Each InceptionTime ensemble averages the final predictions of five members. The smaller training commands run the first eight datasets by default.

## Current results

The [final-epoch study](experiment-records/README.md) achieved **85.59% mean accuracy** across 24 datasets. The four-dataset comparisons use the same fixed ε = 2 throughout. The threshold sweep reports each condition separately.

| Comparison | Reference | With FIC | Change |
| --- | ---: | ---: | ---: |
| [InceptionTime](experiment-records/ablation.csv) | 80.05% | 83.57% | +3.52 pp |
| [TimesNet](experiment-records/model_pairs.csv) | 71.44% | 71.96% | +0.52 pp |
| [PatchTST](experiment-records/model_pairs.csv) | 67.91% | 67.33% | −0.58 pp |
| [SAM vs FIC](experiment-records/sam_fic_eps2.csv) | 83.09% | 83.57% | +0.48 pp |

All means give each dataset equal weight. The reference is the corresponding baseline in the first three rows and SAM with ρ = 0.05 in the last row. On the measured GPU, FIC averaged 14.35 ms per training update and SAM averaged 29.43 ms.

Run `python main.py study verify` to check the included tables, predictions, timing samples and diagnostic files. This command reads only the repository snapshot and study configuration. It requires no downloads, GPU or local training runs.

## Project layout

| Location | Purpose |
| --- | --- |
| [main.py](main.py) | Command-line entry point for study and single-run commands |
| [configs/](configs/) | Frozen main study groups of [8](configs/fic_uni8.json) and [16](configs/fic_extra16.json) datasets |
| [tsbench/](tsbench/) | Data preparation, models, FIC, SAM, training, checkpoints and evaluation |
| [experiments/](experiments/) | Study plan, result checks, tables and figures |
| [benchmark_sam_fic.py](benchmark_sam_fic.py) | Paired GPU iteration measurements |
| [timesnet-patchtst/](timesnet-patchtst/) | Pinned upstream adapters for the two single-model comparisons |
| [preliminary-analysis/](preliminary-analysis/) | Optional distribution shift and instance normalization experiments |
| [experiment-records/](experiment-records/) | Portable final-epoch results, prediction files, measurements and figures |
| [tests/](tests/) | Offline unit and integration tests |

## Installation

Use an existing Conda environment, or create one:

```bash
conda create -n fic-tsc python=3.11 -y
conda activate fic-tsc
git clone https://github.com/Stachyos/FIC-TSC-reproduction.git
cd FIC-TSC-reproduction
python -m pip install -r requirements.txt
python main.py doctor
```

For GPU training, install a suitable CUDA-enabled PyTorch build using the [official PyTorch installer](https://pytorch.org/get-started/locally/). `doctor` reports the Python/package versions and detected GPU. Commands use the active environment's `python`; `--device auto` selects CUDA when available, otherwise CPU. No arguments (`python main.py`) display help.

## Complete study

From the repository root, inspect the plan before starting a full run.
The first two commands only read configuration and saved results.

```bash
python main.py study plan
python main.py study status
```

For a fresh study, follow the [backbone setup](timesnet-patchtst/README.md) first.
Use a CUDA-enabled environment for the timing and gradient analyses.
The study uses `.local/tslib-env` if available. Pass `--tslib-python PATH`
to `study run` to select another interpreter for the two upstream models.

```bash
python main.py study run
python main.py study figures
```

`study run` runs missing tasks sequentially and writes the summary tables.
It reuses completed results, evaluates trained ensembles and stops on a failed task.
Use `python main.py study report` to rebuild only the tables. The study reads
the current results from `results/final_epoch/` and `results/tslib/`.
Multiple matching results raise an error to prevent score-based selection.

| Study component | Scope | Output under `results/final_epoch/reports/` |
| --- | --- | --- |
| Main study | 24 ensembles with ε = 2 | `fic_24.csv` |
| Ablation | Baseline and ε = 2, 4, 10, 20 on four datasets | `ablation.csv` |
| TimesNet and PatchTST | Eight baseline and FIC pairs, seed 0 | `model_pairs.csv` |
| Sharpness | Baseline and ε = 2 on four TRAIN splits, all five members | `figures/fictsc-sharpness-reduction.json` |
| Loss landscape | Handwriting member 0, two 21 × 21 grids | `figures/fictsc-hw-loss-landscape.json` |
| SAM vs FIC | ρ = 0.05 and ε = 2 on the same four datasets | `sam_fic_eps2.csv`, `timings.csv` |

The four datasets are Handwriting, Heartbeat, JapaneseVowels and UWaveGestureLibrary.
The main study already covers two ε = 2 conditions, so the ablation schedules 18
additional ensembles. Four SAM ensembles, eight backbone pairs and eight timing
tasks bring the execution plan to 62 tasks. Figures reuse these results.
Each chart is saved in PNG and SVG format. Relative sharpness changes can be
large when baseline sharpness is close to zero. Inspect the per-member estimates
in the JSON file alongside the average.

## Train and test a single plan

Run these commands from the repository root:

```bash
# Train all eight datasets and save checkpoints.
python main.py train

# Evaluate the saved ensembles and write reports.
python main.py test

# Alternatively, train and test all eight in one command.
python main.py run
```

Select one or several datasets with `--datasets`:

```bash
python main.py train --datasets UWaveGestureLibrary
python main.py test --datasets UWaveGestureLibrary
python main.py run --datasets UWaveGestureLibrary Heartbeat FaceAll
python main.py run --suite selected8
```

New plans use `results/final_epoch/`. Testing requires a final-epoch plan with experiment seed 0. Recovery checkpoints are specific to their training protocol and training code revision. Use a separate output directory for new training after a code change.

With unchanged training settings and source code, a later command can add datasets to the same experiment plan. Completed members/runs are reused. `test` only evaluates saved weights; it does not train or refit preprocessing. Its dataset selection must belong to the saved plan.

## SAM and FIC iteration timing

Run FIC first and SAM second from the repository root with CUDA-enabled PyTorch.
Use the same dataset and run date for both commands.

```bash
python benchmark_sam_fic.py --dataset Heartbeat --method fic
python benchmark_sam_fic.py --dataset Heartbeat --method sam
```

The same commands work for `Handwriting`, `JapaneseVowels`, and
`UWaveGestureLibrary`. The default FIC bound is ε = 2 for all four datasets.
SAM uses radius 0.05. Both runs use the official training
split, TRAIN channel standardization, and five members (seeds 0–4, 1,500 epochs
each). Use the same explicit `--run-date YYYYMMDD` for both commands if running
them on different days. Each run requires a fresh output directory. Both output names include the comparison epsilon so separate epsilon pairs can share a run date.

To time saved weights without retraining, pass `--reuse-training DIR` to each
command. Use the directory containing the corresponding `run_plan.json`.
Use the ε = 2 FIC run for the first command and the ρ = 0.05 SAM run for the
second. SAM training is independent of the FIC threshold. The benchmark checks
the training settings, final checkpoints and predictions before saving results.

For each member, the script loads its final-epoch checkpoint and times the full AdamW
update in FP32 on the first 64 training samples already on the GPU. CUDA
synchronization brackets each update. After 20 warm-up iterations, it measures
100 iterations and records individual samples and mean seconds per iteration in
`results/final_epoch/*_local_YYYYMMDD/result.json`. The training wall time is recorded
separately.

## Default datasets

| Archive | Dataset |
| --- | --- |
| UEA | UWaveGestureLibrary |
| UEA | Heartbeat |
| UCR | FaceAll |
| UCR | MiddlePhalanxOutlineAgeGroup |
| UCR | MiddlePhalanxTW |
| UCR | DistalPhalanxOutlineAgeGroup |
| UCR | DistalPhalanxTW |
| UCR | ProximalPhalanxTW |

`selected8` and `fic_uni8` select this subset. `python main.py list` shows the catalog. The frozen configuration is [configs/fic_uni8.json](configs/fic_uni8.json):

```bash
python main.py train --config configs/fic_uni8.json
python main.py download                         # Download/check the eight datasets only.
```

Datasets are downloaded on demand from the [UCR/UEA archive](https://www.timeseriesclassification.com/) and cached under `data/`. Downloads support resumption and ZIP validation. Dataset files are not included in this repository. The selected subset, which includes related Phalanx tasks, is not a replacement for evaluating all 115 datasets.

## Model and paper parameters

| Component | Implementation |
| --- | --- |
| Backbone | InceptionTime: six modules, 32 filters per branch, kernels 40/20/10, bottlenecks and residual connections |
| Classifier | Temporal mean pooling, `Linear(128, 128)`, ReLU, `Linear(128, C)` |
| Loss | Mean cross-entropy |
| Optimizer | AdamW, learning rate `0.005`, weight decay `0.0001` |
| FIC bound | `epsilon = 2` |
| Uni. physical batch size | UEA: `64`; UCR: `16` |

The MLP, optimizer settings and archive-specific batches follow the paper's Appendix D and Uni. description. After one backward pass, FIC applies Equations (4)-(5) and Algorithm 1:

```text
g = gradient(mean_cross_entropy)
S = sum(g_i ** 2)                 # Across every trainable parameter.
if S >= epsilon:
    g *= sqrt(epsilon / S)
optimizer.step()
```

Thus `epsilon=2` bounds the global gradient L2 norm by `sqrt(2)`. It is not an L2 clipping threshold of 2, a per-example Fisher estimate, a full Fisher matrix, or an additional regularization loss. Epoch histories include FIC norms and clipping frequency.

## Reproduction choices

Use `--no-fic --sam-rho RHO` to train with standard L2 SAM
([Foret et al., Algorithm 1](https://arxiv.org/abs/2010.01412)).
Each update computes two gradients on the same batch. The first sets the weight
perturbation. The second updates the restored weights with the base optimizer.
BatchNorm retains the running statistics from the first pass.

The paper does not fully specify the epoch budget, scheduler, checkpoint selection, preprocessing, seeds or FIC ensemble size. This repository explicitly uses:

- **1,500 epochs per member**, fixed learning rate and no early stopping.
- **One ensemble per dataset**. FIC-TSC, InceptionTime and the SAM benchmark average the predicted probabilities of five members seeded 0, 1, 2, 3 and 4. The experiment ID is seed 0. Each member uses the same training split.
- **Final epoch**. Every member trains for the configured epoch count. By default it uses the full official TRAIN split. An explicit validation fraction adds diagnostic metrics only. The final epoch supplies the evaluation weights in both cases.
- **Single-model comparisons**. TimesNet, PatchTST and the preliminary instance-normalization comparison use seed 0 for both conditions.
- **Train-only channel standardization**, reused at test time. Missing values are interpolated within each series; wholly missing series are filled with zero. Padding, when required, participates in the saved normalization statistics. No input instance normalization is added.

The backbone is a PyTorch port of [the original InceptionTime implementation](https://github.com/hfawaz/InceptionTime). The paper used PyTorch 1.13 and an A100. Library versions, hardware and the reproduction choices above can affect results.

## Progress, resumption and outputs

```bash
python main.py status
python main.py report
```

Default output: `results/final_epoch/fic_uni8/fic_tsc/<dataset>/seed_0/<configuration-id>/`. Interrupt with Ctrl+C, then repeat the same training command to resume. Recovery checkpoints are saved every 50 epochs by default; work after the last save may be replayed.

| Output | Contents |
| --- | --- |
| `member_*/best.pt`, `latest.pt` | Final evaluation weights and resumable training state, respectively |
| `member_*/history.csv` | Epoch losses, learning rate and FIC diagnostics |
| `training_result.json` | Training completion and artifact checksums |
| `metrics.json` | Accuracy, balanced accuracy, macro-F1/precision/recall, confusion matrix and timing |
| `probabilities.npy`, `test_predictions.csv` | Ensemble probabilities and sample predictions |
| `config.json`, `environment.json`, `normalizer.npz` | Effective settings, environment and saved normalization |

The output root contains `run_plan.json` and coverage, per-run, per-dataset and summary CSV reports. Archive averages weight datasets equally; incomplete coverage is marked explicitly. Testing verifies all members and saved data/preprocessing identities before evaluation.

Use a new output directory after changing training settings or source code, and pass it to testing too:

```bash
python main.py train --output-dir results/another_run
python main.py test --output-dir results/another_run
```

`--overwrite` retrains an identical configuration. Changing the paper's optimizer, learning rate, weight decay, epsilon or batch settings marks the result as `custom`. `--auto-batch` is unavailable for FIC-TSC so its configured physical batches remain explicit. The `itime` model retains the original single-layer-head baseline for comparison.

## Preliminary analysis

A separate, self-contained reproduction of the paper's Section 3 ("Preliminary Analysis") lives in [preliminary-analysis/](preliminary-analysis/). It reproduces the two motivating observations: the train/test distribution shift (Wasserstein-1 histograms and dissimilarity matrices, Fig. 2) and the limited usefulness of Instance Normalization for classification (baseline vs. `+IN` accuracy, Fig. 3–4).

```bash
python main.py download --suite analysis10
cd preliminary-analysis
pip install -r requirements.txt
python analysis/distribution_discrepancy.py   # Section 3.1 — NumPy only, no torch
python analysis/revin_effectiveness.py        # Section 3.2 — needs torch
```

Figures and summaries are written to `preliminary-analysis/outputs/figures/`. The [configuration](preliminary-analysis/config.py) lists the dataset keys. The IN comparison evaluates the fixed final epoch on TEST for each condition.

## Validation and license

Run offline unit checks with `python -m pytest -q`. Tests cover FIC mathematics, the model, synthetic ensemble training/evaluation, resumption, preprocessing and mocked downloads. They do not establish benchmark accuracy on the selected datasets.

See [LICENSE](LICENSE) for GPL-3.0 and [source attribution](licenses/SOURCE.json). Please cite the [FIC-TSC paper](https://proceedings.mlr.press/v267/chen25cq.html) and [InceptionTime](https://github.com/hfawaz/InceptionTime) when using their methods.
