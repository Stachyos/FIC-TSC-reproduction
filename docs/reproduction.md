# Reproducing the study

[Project](../README.md) · [Results](../reports/README.md) · [Backbone setup](backbones.md)

## Reference environment

The [Windows x86-64 lock](../requirements-cu130.lock) pins the full study environment, including the CUDA 13.0 build of PyTorch 2.11.0, the two optional backbones and transitive dependencies. The hashes select wheels for [CPython 3.13.9](../.python-version). Start with that interpreter and a compatible NVIDIA driver. Run these commands in PowerShell from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-cu130.lock
python main.py doctor --locked
python main.py doctor
python -m experiments.backbones.setup
```

`doctor --locked` checks the active interpreter and package versions. `doctor` reports the GPU and CUDA availability. Setup uses Git to fetch the pinned model code. The study uses `.local/tslib-env` for backbone jobs if it exists. Pass `--tslib-python .venv/Scripts/python.exe` to use the new environment for those jobs too.

For offline result checks or a different platform, use [requirements.txt](../requirements.txt) for the pinned core packages. Other platforms need their own compatible [PyTorch build](https://pytorch.org/get-started/locally/) and [backbone setup](backbones.md) for full training. Hardware and library differences can affect training and timing.

## Full study

The repository includes the complete [training outputs](../results/README.md) and [portable snapshot](../reports/README.md). Use `python main.py study verify` and `python main.py study status` to inspect them offline. The default `study run` validates and reuses completed tasks.

After setup, start an independent study with `python main.py study run --fresh`. It creates a unique directory under `.local/studies/` and prints the resume command. Keep the original `results/` in place. To choose your own directory, use the following workflow.

```bash
python main.py study plan --fresh --results-dir .local/trial
python main.py study run --fresh --results-dir .local/trial
python main.py study status --results-dir .local/trial
python main.py study figures --results-dir .local/trial
python main.py study report --results-dir .local/trial
python main.py study export --results-dir .local/trial --destination .local/snapshot
```

The plan command only previews the tasks. Fresh runs refuse nonempty directories. To continue an interrupted run, use `python main.py study run --results-dir .local/trial`. Use the same root for all follow-up commands. Choose a separate directory inside the checkout, outside `results/`, `reports/`, `data/` and `.git/`. Export writes a new snapshot and verifies it. Individual training commands use `--output-dir`.

### Downloaded and manual data

Training downloads missing datasets automatically. For offline use, place both `<dataset>_TRAIN.ts` and `<dataset>_TEST.ts` in `data/<archive>/<dataset>/`, for example `data/UCR/CBF/`. Manual copies can omit `source.json`. When reusing weights, the evaluator checks the training and test arrays, labels, shapes and class mapping against the saved run. When both copies have archive hashes, those must match too. Keep the original split files for TimesNet and PatchTST, which also check the file hashes.

To reevaluate an existing run or compute diagnostics without training, supply the data first. The four comparison datasets can be downloaded together.

```bash
python main.py download --datasets Handwriting Heartbeat JapaneseVowels UWaveGestureLibrary
```

The [study configuration](../configs/study.json) lists all 24 main datasets. The comparison datasets are Handwriting, Heartbeat, JapaneseVowels and UWaveGestureLibrary. The 62 tasks cover 24 main ensembles, 18 additional ablation conditions, four SAM ensembles, eight backbone pairs and eight timing jobs. The two diagnostics reuse existing training weights.

The runner skips completed tasks and evaluates trained ensembles. It checks the protocol before reusing scores. A changed training revision needs a separate directory for new training. The report command rebuilds the local summaries without retraining. Export requires a new destination and verifies the snapshot before returning.

## Reading the files

The repository includes the full outputs in [results/](../results/) and a portable copy of each experiment in [reports/](../reports/). Paths in a CSV start at the corresponding root. Study runs keep the dataset, condition and model in the directory hierarchy. The plan and settings files record seeds, epochs, dates and revisions.

| Experiment | Files within the experiment |
| --- | --- |
| Main | `summary.csv` and `runs/<dataset>/` |
| Ablation | `summary.csv`, `ablation.png` and `runs/<dataset>/<condition>/` |
| Backbones | `summary.csv`, plots by model and `runs/<model>/<dataset>/` |
| Sharpness | `summary.csv`, `sharpness.json` and `sharpness.png` |
| Landscape | `landscape.json` and `landscape.png` |
| SAM | `summary.csv`, `timings.csv` and `runs/<dataset>/<method>/` |

The local training plan stores the original weights once. The report writer copies shared predictions, settings and metrics to the relevant comparisons. The exported ablation runs include the 40 final checkpoints for the TRAIN diagnostics. These diagnostic paths start at the snapshot root. All plots include SVG versions.

## Timing

The study measures FIC before SAM on the same GPU. Each member contributes 100 timed updates after 20 warm-up steps. The four datasets use ε = 2 and ρ = 0.05 throughout. The default commands reuse validated records offline. For a fresh comparison, download the dataset and run both commands on the same GPU with the same code, PyTorch version and output root. Each record goes under `<output-dir>/<dataset>/<method>/`. Repeating the commands checks and reuses the saved measurements. Choose a new root for another measurement.

```bash
python -m experiments.timing --dataset Heartbeat --method fic --reuse-training results/main/runs/Heartbeat --output-dir .local/repeats/timing
python -m experiments.timing --dataset Heartbeat --method sam --reuse-training results/sam/runs/Heartbeat/sam --output-dir .local/repeats/timing
```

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

New plans use `results/custom/`. Testing requires a final-epoch plan with experiment seed 0. Recovery checkpoints are specific to their training protocol and training code revision. Use a separate output directory for new training after a code change.

With unchanged training settings and source code, a later command can add datasets to the same experiment plan. Completed members/runs are reused. `test` only evaluates saved weights; it does not train or refit preprocessing. Its dataset selection must belong to the saved plan.

If a new evaluation fails, the study runner retries evaluation from completed training records. If you repeat a completed evaluation, a failed attempt preserves the previous predictions, metrics and completion status. Check the command's exit status and `test_failures.json` for errors.

## Datasets

By default, single-plan commands use eight datasets. Use `python main.py list` to inspect the catalog or pass `--config configs/study.json` to include all 24. The [UCR/UEA archive](https://www.timeseriesclassification.com/) downloads are cached in `data/`. Changing the selection does not change the protocol of an individual dataset.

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

Default output: `results/custom/fic_tsc/<dataset>/seed_0/<configuration-id>/`. Interrupt with Ctrl+C, then repeat the same training command to resume. Recovery checkpoints are saved every 50 epochs by default; work after the last save may be replayed.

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

These optional commands reproduce the paper’s distribution shift and instance normalization analyses. The outputs go to `results/preliminary/figures/`. The [configuration](../experiments/preliminary/config.py) lists the dataset keys.

```bash
python main.py download --suite analysis10
python -m experiments.preliminary.analysis.distribution_discrepancy
python -m experiments.preliminary.analysis.revin_effectiveness
```
