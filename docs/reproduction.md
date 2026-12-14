# Reproducing the study

[Project](../README.md) · [Results](../reports/README.md) · [Backbone setup](backbones.md)

## Setup

Use Python 3.11 or later. Run `python -m pip install -r requirements.txt` from the repository root. The comments in [requirements.txt](../requirements.txt) list the tested versions. Run `python main.py doctor` to inspect the active environment.

For the full study, install a compatible [CUDA build of PyTorch](https://pytorch.org/get-started/locally/) and complete the [backbone setup](backbones.md). The study uses the interpreter in `.local/tslib-env` if present. Override it with `study run --tslib-python PATH`.

## Full study

The repository includes the complete [training outputs](../results/README.md) and [portable snapshot](../reports/README.md). Run `python main.py study status` to list missing tasks. The default `study run` reuses finished work based on the plan and the presence of the expected output files.

After setup, start an independent study with `python main.py study run --fresh`. It creates a unique directory under `.local/studies/` and prints the resume command. Keep the original `results/` in place. To choose your own directory, use the following workflow.

```bash
python main.py study plan --fresh --results-dir .local/trial
python main.py study run --fresh --results-dir .local/trial
python main.py study status --results-dir .local/trial
python main.py study export --results-dir .local/trial --destination .local/snapshot
```

The plan command only previews the tasks. Fresh runs refuse nonempty directories. To continue an interrupted run, use `python main.py study run --results-dir .local/trial`. Use the same root for all follow-up commands. Choose a separate directory outside `results/`, `reports/`, `data/` and `.git/`. Export writes the tables, figures and supporting records to a new directory. Individual training commands use `--output-dir`.

### Downloaded and manual data

Training downloads missing datasets automatically. For offline use, keep `<dataset>_TRAIN.ts` and `<dataset>_TEST.ts` together. Training, analysis and backbone comparisons look first in `data/<archive>/<dataset>/` (for example `data/UCR/CBF/`), then in `data/<dataset>/` and finally in `data/`. Manual copies can omit `source.json`. Reuse the original splits when evaluating saved weights. The evaluator uses the saved preprocessing and checks the class order. It does not compare file contents. After changing data, code or experiment settings, use a new output directory to avoid mixing results.

To reevaluate an existing run or compute diagnostics without training, supply the data first. The four comparison datasets can be downloaded together.

```bash
python main.py download --datasets Handwriting Heartbeat JapaneseVowels UWaveGestureLibrary
```

The [study configuration](../configs/study.json) lists all 24 main datasets. The comparison datasets are Handwriting, Heartbeat, JapaneseVowels and UWaveGestureLibrary. The 62 core tasks cover 24 main ensembles, 18 additional ablation conditions, four SAM ensembles, eight backbone pairs and eight timing jobs. Fresh studies add four preliminary analyses and one figure generation step, for 67 tasks in total. A single run downloads missing inputs, measures both TRAIN diagnostics using the saved weights, creates all figures and writes the summaries. To regenerate only the plots or summaries, use `study figures` or `study report` with the same `--results-dir`.

If predictions or scores are missing, repeat the same command to evaluate the saved ensemble again. The printed resume command includes any custom `--tslib-python` path. Use `study report` to rebuild summaries from the saved metrics without loading weights.

## Reading the files

The repository includes the full outputs in [results/](../results/) and a portable copy of each experiment in [reports/](../reports/). Paths in a CSV start at the corresponding root. Study runs keep the dataset, condition and model in the directory hierarchy. The plan and settings files record seeds, epochs and dates.

| Experiment | Files within the experiment |
| --- | --- |
| Main | `summary.csv` and `runs/<dataset>/` |
| Ablation | `summary.csv`, `ablation.png` and `runs/<dataset>/<condition>/` |
| Backbones | `summary.csv`, plots by model and `runs/<model>/<dataset>/` |
| Sharpness | `summary.csv`, `sharpness.json` and `sharpness.png` |
| Landscape | `landscape.json` and `landscape.png` |
| SAM | `summary.csv`, `timings.csv` and `runs/<dataset>/<method>/` |

The local training plan stores the original weights once. The report writer copies shared predictions, settings and metrics to the relevant comparisons. The exported ablation runs include the 40 final checkpoints for the TRAIN diagnostics. These diagnostic paths start at the snapshot root. The five core plots include SVG versions. Exports also include preliminary PNGs and CSVs when present.

## Timing

Timing uses a single TRAIN batch, the saved normalizer and the final weights. The standalone command accepts trained or evaluated ensembles. It never runs inference on TEST or compares predictions, probabilities or accuracy. Timings go to `sam/timings.csv`. The accuracy columns in `sam/summary.csv` come from separate model evaluations. Older timing files may contain accuracy fields which the timer ignores.

Each member contributes 100 timed updates after 20 warm-up steps. The study uses ε = 2 and ρ = 0.05. FIC and SAM can run independently. For comparable timings, run both commands on the same GPU with the same software environment. The timer reuses a record only for the requested comparison threshold. The default path is `<output-dir>/<dataset>/<method>/result.json`. A new measurement with `--epsilon 4` goes under `<output-dir>/eps4/` for both methods. Choose a new root to repeat the same measurement.

```bash
python -m experiments.timing --dataset Heartbeat --method fic --reuse-training results/main/runs/Heartbeat --output-dir .local/repeats/timing
python -m experiments.timing --dataset Heartbeat --method sam --reuse-training results/sam/runs/Heartbeat/sam --output-dir .local/repeats/timing
python -m experiments.timing --dataset Heartbeat --method fic --epsilon 4 --reuse-training results/ablation/runs/Heartbeat/eps4 --output-dir .local/repeats/timing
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

New plans use `results/custom/`. With the same training settings you can append datasets to a plan. Completed runs are reused. The `test` command uses the saved weights and preprocessing for the selected datasets and seeds in the plan.

After copying or moving an experiment, point `--output-dir` at the new directory containing `run_plan.json`. Keep the folders beneath it together. Testing uses the copy's weights and writes its predictions there, even if the original directory still exists. Use `--data-dir` if the dataset cache has also moved.

For custom experiments, set `--seeds` and `--ensemble-size`. Member seeds start at the experiment seed multiplied by the ensemble size. For example, `--seeds 7 8 --ensemble-size 1` trains two individual models. Optional `--patience N` stops after N epochs without improvement in validation loss, or training loss when there is no validation split. Evaluation uses the last completed epoch.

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

The paper does not fully specify the epoch budget, scheduler, checkpoint selection, preprocessing, seeds or FIC ensemble size. The default study uses the following settings.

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
| `training_result.json` | Training completion and per-member results |
| `metrics.json` | Accuracy, balanced accuracy, macro-F1/precision/recall, confusion matrix and timing |
| `probabilities.npy`, `test_predictions.csv` | Ensemble probabilities and sample predictions |
| `config.json`, `environment.json`, `normalizer.npz` | Effective settings, environment and saved normalization |

The output root contains `run_plan.json` and coverage, per-run, per-dataset and summary CSV reports. Archive averages weight datasets equally; incomplete coverage is marked explicitly.

Use a new output directory after changing training settings or source code, and pass it to testing too:

```bash
python main.py train --output-dir results/another_run
python main.py test --output-dir results/another_run
```

`--overwrite` retrains an identical configuration. Changing the paper's optimizer, learning rate, weight decay, epsilon or batch settings marks the result as `custom`. `--auto-batch` is unavailable for FIC-TSC so its configured physical batches remain explicit. The `itime` model retains the original single-layer-head baseline for comparison.

## Preliminary analysis

The full study writes its preliminary results under `<study-dir>/preliminary/figures/`. Figure 2 uses ArrowHead from UCR and the remaining datasets from UEA. The instance normalization comparison uses seed 0 and 100 epochs by default. Both conditions use 29 time steps for JapaneseVowels and 93 for SpokenArabicDigits. Padding and truncation are independent of the other samples in a batch.

To run these steps separately, use the commands below. They write to `results/preliminary/figures/`. The [configuration](../experiments/preliminary/config.py) lists the dataset keys.

```bash
python main.py download --suite analysis10
python main.py download --datasets ArrowHead
python -m experiments.preliminary.analysis.distribution_discrepancy
python -m experiments.preliminary.analysis.figure2
python -m experiments.preliminary.analysis.instance_norm_illustration
python -m experiments.preliminary.analysis.revin_effectiveness --device cuda
```
