# TimesNet and PatchTST with FIC

These runners reproduce our paired baseline and FIC classification experiments
for Figures 6 and 7 of [FIC-TSC](https://proceedings.mlr.press/v267/chen25cq.html).
The TimesNet experiments cover Handwriting, Heartbeat, JapaneseVowels and
UWaveGestureLibrary. PatchTST supports the same four datasets using the settings in the pinned upstream classification script. [The current results](../reports/backbones/summary.csv) cover those four datasets for each backbone.

## Setup for new training

You can read the included pairs with the commands below without setting up Time-Series-Library, downloading datasets or using a GPU. The runner verifies the recorded settings, logs and predictions. It accepts historical source hashes only for protocols matching the published checksum manifest. When the raw data is present, it also checks the split hashes.

The original backbone runs used Python 3.13 and PyTorch 2.10 with CUDA. The
[current reference environment](reproduction.md#reference-environment) pins
Python 3.13.9 and PyTorch 2.11.0+cu130 for the full project. If you installed
that lock, the backbone packages are already included. Otherwise install them
with the first command below. Run setup and download from the repository root.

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

## Run the experiments

```sh
python -m experiments.backbones.run_pair --model TimesNet --dataset Heartbeat --seed 0 --epsilon 2
python -m experiments.backbones.run_pair --model PatchTST --dataset Heartbeat --seed 0 --epsilon 2
```

Each command reuses a verified pair if available. Otherwise it trains one baseline and one FIC model with seed 0. To run a fresh comparison without changing the included results, complete the setup above and add `--output-dir .local/repeats/backbones`. The runner stores each pair under `<output-dir>/<model>/<dataset>/`. Use a new directory if the code or settings change.

The full study covers both backbones on all four datasets with `python main.py study run`.

Outputs go to `results/backbones/runs/`. Each completed pair has a protocol file, a
comparison CSV, commands, logs, checkpoints and test predictions. An interrupted
pair leaves a `run-*` directory with its logs. Retry with the same command to
start a new attempt.

## Final-epoch results

Each pair uses the maximum sequence length and channel statistics fitted on TRAIN.
The evaluation uses TEST once after the final epoch. Both conditions use seed 0.
The FIC condition uses ε = 2. Protocol files record hashes of the runner, patch,
model settings and TRAIN/TEST inputs.

| Model | Baseline | FIC | Average change |
| --- | ---: | ---: | ---: |
| TimesNet | 71.44% | 71.96% | +0.52 pp |
| PatchTST | 67.91% | 67.33% | −0.58 pp |

See the [TimesNet plot](../reports/backbones/timesnet.png)
and [PatchTST plot](../reports/backbones/patchtst.png).
The [prediction bundles](../reports/backbones/runs/) include
both conditions, training logs and model protocols. From the repository root,
run `python main.py study verify` to check the included measurements offline.
