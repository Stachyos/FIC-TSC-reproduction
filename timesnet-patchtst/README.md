# TimesNet and PatchTST with FIC

These runners reproduce our paired baseline and FIC classification experiments
for Figures 6 and 7 of [FIC-TSC](https://proceedings.mlr.press/v267/chen25cq.html).
The TimesNet experiments cover Handwriting, Heartbeat, JapaneseVowels and
UWaveGestureLibrary. The PatchTST experiment covers Heartbeat.

## Setup

Run these commands from the repository root. The original runs used Python 3.13
and PyTorch 2.10 with CUDA. Use a CUDA-enabled PyTorch installation for your
machine.

```sh
python -m pip install -r timesnet-patchtst/requirements.txt
git clone --no-checkout https://github.com/thuml/Time-Series-Library.git .local/timesnet-patchtst-tslib
git -C .local/timesnet-patchtst-tslib checkout --detach 4c2fae5cf876be2da36f1ae3288877ad169662c2
git -C .local/timesnet-patchtst-tslib apply ../../timesnet-patchtst/tslib-fic.patch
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
python timesnet-patchtst/run_pair.py --model TimesNet --dataset Heartbeat --seed 2021 --epsilon 2
python timesnet-patchtst/run_pair.py --model PatchTST --dataset Heartbeat --seed 2021 --epsilon 2
python timesnet-patchtst/run_timesnet_seeds.py --dataset Handwriting
python timesnet-patchtst/run_timesnet_seeds.py --dataset Heartbeat
python timesnet-patchtst/run_timesnet_seeds.py --dataset JapaneseVowels
python timesnet-patchtst/run_timesnet_seeds.py --dataset UWaveGestureLibrary
python timesnet-patchtst/run_timesnet_seeds.py --dataset Handwriting --epsilon 10
```

The Heartbeat seed list includes the two initial pairs as well as the ten-seed
sweep. The epsilon 10 runner trains both conditions under the same seed. The
original comparison reused compatible baseline runs when they were available.

Outputs go to `results/tslib/`. Each completed pair has a protocol file, a
comparison CSV, commands, logs, checkpoints and test predictions. An interrupted
pair leaves a `run-*` directory with its logs. Retry with the same command to
start a new attempt. Seed summaries report the mean paired gain and the
largest observed gain separately.

This reproduces the upstream classification protocol, which uses the official
TEST split to select checkpoints and then reports accuracy on that split. Treat
the scores as a reproduction of that protocol. Use a validation split from TRAIN
for checkpoint selection when reporting an independent test estimate.
