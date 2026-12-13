# TimesNet and PatchTST with FIC

These runners reproduce our paired baseline and FIC classification experiments
for Figures 6 and 7 of [FIC-TSC](https://proceedings.mlr.press/v267/chen25cq.html).
The TimesNet experiments cover Handwriting, Heartbeat, JapaneseVowels and
UWaveGestureLibrary. PatchTST supports the same four datasets using the settings in the pinned upstream classification script. [The current results](../experiment-records/model_pairs.csv) cover those four datasets for each backbone.

## Setup

Run these commands from the repository root. The original runs used Python 3.13
and PyTorch 2.10 with CUDA. Use a CUDA-enabled PyTorch installation for your
machine.

```sh
python -m pip install -r timesnet-patchtst/requirements.txt
git clone --no-checkout https://github.com/thuml/Time-Series-Library.git .local/timesnet-patchtst-tslib
git -C .local/timesnet-patchtst-tslib checkout --detach 4c2fae5cf876be2da36f1ae3288877ad169662c2
git -C .local/timesnet-patchtst-tslib apply ../../timesnet-patchtst/tslib-fic.patch
git clone --no-checkout https://github.com/thuml/Time-Series-Library.git .local/patchtst-tslib
git -C .local/patchtst-tslib checkout --detach 4e938a1767106324dd753b2a44832bf870a0252e
git -C .local/patchtst-tslib apply ../../timesnet-patchtst/patchtst-fic.patch
python main.py download --datasets Handwriting Heartbeat JapaneseVowels UWaveGestureLibrary
```

The [Time-Series-Library](https://github.com/thuml/Time-Series-Library) checkout
supplies the models, UEA loader and classification loop under its MIT license.
The patch adds an optional call to this repository's `tsbench.fic` after
backpropagation, a seed argument, prediction logging, and import compatibility
changes. Both conditions keep the original gradient clipping at an L2 norm of 4.
The baseline leaves FIC disabled. Each pair uses the same seed and configuration.

## Run the experiments

```sh
python timesnet-patchtst/run_pair.py --model TimesNet --dataset Heartbeat --seed 0 --epsilon 2
python timesnet-patchtst/run_pair.py --model PatchTST --dataset Heartbeat --seed 0 --epsilon 2
```

Each invocation trains one baseline and one FIC model, both with seed 0.
The full study runs both backbones on all four datasets with `python main.py study run`.

Outputs go to `results/tslib/`. Each completed pair has a protocol file, a
comparison CSV, commands, logs, checkpoints and test predictions. An interrupted
pair leaves a `run-*` directory with its logs. Retry with the same command to
start a new attempt.

## Final-epoch results

Each pair uses the maximum sequence length and channel statistics fitted on TRAIN.
The evaluation uses TEST once after the final epoch. Both conditions use seed 0.
The FIC condition uses ε = 2. Directory fingerprints cover the runner, patch,
model settings and TRAIN/TEST inputs.

| Model | Baseline | FIC | Average change |
| --- | ---: | ---: | ---: |
| TimesNet | 71.44% | 71.96% | +0.52 pp |
| PatchTST | 67.91% | 67.33% | −0.58 pp |

See the [TimesNet plot](../experiment-records/analysis/timesnet-fic-seed0.png)
and [PatchTST plot](../experiment-records/analysis/patchtst-fic-seed0.png).
The [prediction bundles](../experiment-records/runs/backbones/) include
both conditions, training logs and model protocols. From the repository root,
run `python main.py study verify` to check the included measurements offline.
