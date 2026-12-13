# Reproduction figures

These scripts reproduce four plots from our FIC-TSC analysis. Run the commands
below from the repository root. Each script writes PNG and SVG files to
`results/reproduced-figures/`. The sharpness and landscape scripts also write
the calculations to JSON.

```sh
python -m pip install -r figure-reproduction/requirements.txt
python figure-reproduction/plot_fictsc_epsilon_ablation.py
python figure-reproduction/plot_timesnet_fic_largest_gains.py
python figure-reproduction/evaluate_fictsc_sharpness.py
python figure-reproduction/plot_fictsc_loss_landscape.py
```

## FIC-TSC ablation, sharpness and loss landscape

Use `main.py run --config configs/fic_uni8.json` for each data set and
condition. Use `--no-fic` for the baseline and `--fic-epsilon` for each of
2, 4, 10 and 20. For example:

```sh
python main.py run --config configs/fic_uni8.json --datasets Handwriting --no-fic --output-dir results/handwriting_figure5/baseline
python main.py run --config configs/fic_uni8.json --datasets Handwriting --fic-epsilon 2 --output-dir results/handwriting_figure5/eps2
```

Use `eps4`, `eps10` and `eps20` for the other thresholds, and use the
following result directories for the other data sets.

| Data set | Directory under `results/` |
| --- | --- |
| Handwriting | `handwriting_figure5/` |
| Heartbeat | `heartbeat_figure5/` |
| JapaneseVowels | `japanese_vowels_figure5/` |
| UWaveGestureLibrary | `uwave_figure5/` |

The archived HB and UW epsilon-2 runs can also be read from
`results/heartbeat_fic_uni/` and `results/fic_uni8_cuda/`, respectively.
The ablation calculates accuracy gains over the baseline on TEST.

The sharpness and landscape scripts load the saved baseline and epsilon-2
checkpoints and use the official TRAIN split. The sharpness script needs all
four data sets and averages the estimated relative reductions equally. The
landscape script uses one matched Handwriting member and a 21-by-21 grid. Both
analysis scripts use CUDA and were verified with PyTorch 2.10.

## TimesNet comparison

Generate the epsilon-2 TimesNet pairs using [the TimesNet runner](../timesnet-patchtst/README.md).
The plotting script reads the archived per-seed runs when available, or the
current runner's outputs under `results/tslib/`. It verifies the saved
predictions and chooses the largest observed paired gain for each data set.
The average weights all four data sets equally.
