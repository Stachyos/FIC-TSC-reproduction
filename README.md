# FIC-TSC Uni. Reproduction

An independent PyTorch implementation of [FIC-TSC: Learning Time Series Classification with Fisher Information Constraint](https://proceedings.mlr.press/v267/chen25cq.html) (ICML 2025). It implements the paper's Fisher Information Constraint and Uni. hyperparameters on an InceptionTime backbone with a two-layer MLP head.

The default experiment uses **8 datasets, one experiment per dataset, and a five-member ensemble**. Each member trains for 1,500 epochs; member probabilities are averaged before calculating metrics. This is a paper-derived reproduction, not the authors' official implementation or a claim to reproduce their reported scores.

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

## Train and test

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

With unchanged training settings and source code, a later command can add datasets to the same experiment plan. Completed members/runs are reused. `test` only evaluates saved weights; it does not train or refit preprocessing. Its dataset selection must belong to the saved plan.

## SAM and FIC iteration timing

Run FIC first and SAM second from the repository root with CUDA-enabled PyTorch.
Use the same dataset and run date for both commands.

```bash
python benchmark_sam_fic.py --dataset Heartbeat --method fic
python benchmark_sam_fic.py --dataset Heartbeat --method sam
```

The same commands work for `Handwriting`, `JapaneseVowels`, and
`UWaveGestureLibrary`. The default FIC bound is 4 for Heartbeat and 10 for the
other three datasets. SAM uses radius 0.05. Both runs use the official training
split, TRAIN channel standardization, and five members (seeds 0–4, 1,500 epochs
each). Use the same explicit `--run-date YYYYMMDD` for both commands if running
them on different days. Each run requires a fresh output directory.

For each member, the script loads its best checkpoint and times the full AdamW
update in FP32 on the first 64 training samples already on the GPU. CUDA
synchronization brackets each update. After 20 warm-up iterations, it measures
100 iterations and records individual samples and mean seconds per iteration in
`results/*_local_YYYYMMDD/result.json`. The training wall time is recorded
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
- **One experiment, seed 0, five members with seeds 0-4**: 40 networks across the eight datasets. Five members are not five independent repetitions. The paper's UEA main table averages five runs; this default protocol differs.
- **All official TRAIN samples**, with the checkpoint selected by lowest epoch training loss. TEST never selects weights or fits normalization. `--val-fraction 0.2` instead holds out part of TRAIN and selects by validation loss.
- **Train-only channel standardization**, reused at test time. Missing values are interpolated within each series; wholly missing series are filled with zero. Padding, when required, participates in the saved normalization statistics. No input instance normalization is added.

The backbone is a PyTorch port of [the original InceptionTime implementation](https://github.com/hfawaz/InceptionTime). The paper used PyTorch 1.13 and an A100; current library/device differences and the choices above can affect results. No completed eight-dataset FIC benchmark is shipped.

## Progress, resumption and outputs

```bash
python main.py status
python main.py report
```

Default output: `results/fic_uni8/fic_tsc/<dataset>/seed_0/<configuration-id>/`. Interrupt with Ctrl+C, then repeat the same training command to resume. Recovery checkpoints are saved every 50 epochs by default; work after the last save may be replayed.

| Output | Contents |
| --- | --- |
| `member_*/best.pt`, `latest.pt` | Best weights; resumable model/AdamW/RNG state |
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
cd preliminary-analysis
pip install -r requirements.txt
python data/download_datasets.py             # all 10 UEA datasets (or --datasets UW SCP1 JV)
python analysis/distribution_discrepancy.py   # Section 3.1 — NumPy only, no torch
python analysis/revin_effectiveness.py        # Section 3.2 — needs torch
```

Figures and summaries are written to `preliminary-analysis/outputs/figures/`. See its [README](preliminary-analysis/README.md) for the dataset keys, settings and fidelity notes. These scripts keep their own data and outputs and do not touch the main benchmark.

## Validation and license

Run offline unit checks with `python -m pytest -q`. Tests cover FIC mathematics, the model, synthetic ensemble training/evaluation, resumption, preprocessing and mocked downloads. They do not establish benchmark accuracy on the selected datasets.

See [LICENSE](LICENSE) for GPL-3.0 and [source attribution](licenses/SOURCE.json). Please cite the [FIC-TSC paper](https://proceedings.mlr.press/v267/chen25cq.html) and [InceptionTime](https://github.com/hfawaz/InceptionTime) when using their methods.
