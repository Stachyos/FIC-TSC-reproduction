# TimesNet and PatchTST with FIC

These runners reproduce our paired baseline and FIC classification experiments
for Figures 6 and 7 of [FIC-TSC](https://proceedings.mlr.press/v267/chen25cq.html).
The TimesNet experiments cover Handwriting, Heartbeat, JapaneseVowels and
UWaveGestureLibrary. PatchTST supports the same four datasets using the settings in the pinned upstream classification script. [The current results](../reports/backbones/summary.csv) cover those four datasets for each backbone.

## Setup for training and evaluation

Existing comparisons can be read directly from `comparison.csv`. To run the models, install the dependencies below. When the current interpreter lacks `sktime`, evaluation uses `.local/tslib-env` if available.

Run these commands from the repository root with a CUDA-enabled PyTorch installation
for your machine. The [backbone requirements](../experiments/backbones/requirements.txt)
include the core dependencies and list tested versions in comments.

```sh
python -m pip install -r experiments/backbones/requirements.txt
python -m experiments.backbones.setup
python main.py download --datasets Handwriting Heartbeat JapaneseVowels UWaveGestureLibrary
```

The setup command uses Git to fetch the [pinned revisions](../experiments/backbones/run_pair.py) and apply the matching patches. It checks existing installations before reusing them. Use the same Python environment for installation and training.

The [Time-Series-Library](https://github.com/thuml/Time-Series-Library) checkout
supplies the models, UEA loader and classification loop under its MIT license.
The patch adds an optional call to this repository's `tsbench.fic` after
backpropagation, a seed argument, prediction logging, and import compatibility
changes. Both conditions keep the original gradient clipping at an L2 norm of 4.
The baseline leaves FIC disabled. Each pair uses the same seed and configuration.

## Evaluate saved weights

Use `--evaluate-only` to recalculate both accuracies from the saved checkpoints. Temporary predictions are discarded. This command never trains or changes the saved pair. To evaluate a copy, add `--output-dir PATH` where `PATH` contains `<model>/<dataset>/`.

```sh
python -m experiments.backbones.run_pair --model TimesNet --dataset Heartbeat --evaluate-only
python -m experiments.backbones.run_pair --model PatchTST --dataset Heartbeat --evaluate-only
```

## Run the experiments

```sh
python -m experiments.backbones.run_pair --model TimesNet --dataset Heartbeat --seed 0 --epsilon 2
python -m experiments.backbones.run_pair --model PatchTST --dataset Heartbeat --seed 0 --epsilon 2
```

Each command reuses a completed pair. It can rebuild a missing comparison table from predictions or recover missing predictions from the corresponding checkpoints. An empty directory starts baseline and FIC training with seed 0. To run a fresh comparison without changing the included results, complete the setup above and add `--output-dir .local/repeats/backbones`. The runner stores each pair under `<output-dir>/<model>/<dataset>/`. Use a new directory if the code or settings change.

The full study covers both backbones on all four datasets with `python main.py study run`.

Outputs go to `results/backbones/runs/`. Each completed pair has a protocol file, a
comparison CSV, commands, logs, checkpoints and test predictions. An interrupted
pair leaves a `run-*` directory with its logs. Retry with the same command.
The runner keeps the previous incomplete attempt in a sibling directory when restarting training.

## Final-epoch results

Each pair uses the maximum sequence length and channel statistics fitted on TRAIN.
The evaluation uses TEST once after the final epoch. Both conditions use seed 0.
The FIC condition uses ε = 2. The protocol file records the model settings and training schedule.

| Model | Baseline | FIC | Average change |
| --- | ---: | ---: | ---: |
| TimesNet | 71.44% | 71.96% | +0.52 pp |
| PatchTST | 67.91% | 67.33% | −0.58 pp |

See the [TimesNet plot](../reports/backbones/timesnet.png)
and [PatchTST plot](../reports/backbones/patchtst.png).
The [prediction bundles](../reports/backbones/runs/) include
both conditions, training logs and model protocols.
