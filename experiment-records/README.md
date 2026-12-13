# Archived experiment records

The files in this directory correspond to slides 20–24 of the group presentation.
The indexes link each result to the run directory under [runs/](runs/). Values
come from saved training and evaluation artifacts.

| Slides | Evidence in this directory |
| --- | --- |
| 20 · FIC threshold ablation | [FIC-TSC index](fic-tsc-test-runs.csv). Four data sets × five conditions used in the figure, plus a later five-condition Handwriting rerun. Each group has its test predictions, metrics with the confusion matrix, configuration and training metadata. |
| 21 · TimesNet | [Pair index](model-pairs.csv). All 42 candidate ε = 2 pairs and the 10 later HW ε = 10 pairs. The original chart selection is marked in `used_in_timesnet_slide`. Each pair has the experiment protocol, tested label arrays, comparison CSV, training logs and arguments. |
| 21 · PatchTST | The [local HB run](runs/heartbeat_patchtst_figure7_upstream/comparison.csv) is saved for reference. Seed 2021, FIC ε = 2, 71.22% → 71.71%. The presentation chart shows 68.78% → 70.73% for HB, and its source was a group-provided image. The original commands, seeds, ε and paired predictions for the chart's HW, HB, JV and UW bars are pending. |
| 22–23 · Sharpness and HW loss landscape | [Sharpness calculation](analysis/fictsc-sharpness-reduction.json), [HW grid](analysis/fictsc-hw-loss-landscape.json), and all 40 `best.pt` files for the four data sets, two conditions and five members. The archived runs include the original artifact digests, preprocessing arrays, and per-member training history. The landscape uses member 0 of the HW baseline and ε = 2 pair. |
| 24 · SAM comparison | The table came from a group-provided comparison. The eight original `result.json` files covering four data sets × two methods were unavailable. [The benchmark code](../benchmark_sam_fic.py) is available separately. |

## Reproduce the plots with these records

In a checkout with a clean `results/` directory, run:

```sh
python experiment-records/restore_results.py
python main.py download --datasets Handwriting Heartbeat JapaneseVowels UWaveGestureLibrary
```

Then follow [the figure commands](../figure-reproduction/README.md).
The two accuracy figures use the archived metrics and paired predictions.
Sharpness and loss landscape additionally load the official TRAIN data and
the archived checkpoints. The UEA data are downloaded by the repository's
existing command. Only the baseline and ε = 2 runs used in these analyses
include the training checkpoints.

Run-plan paths were converted to paths relative to the repository. Arguments in
archived commands use a generic Python executable, and local paths in logs were
redacted. The original prediction arrays, checkpoint bytes and hashed training
artifacts were copied unchanged. Upstream prediction bundles are stored under
`test_results/archived/`, with their CSV paths updated to match. A reused
baseline points to its original archived run. The later HW rerun also retains
the original baseline directory name, which reflected the superseded sweep
request before the baseline was reused.
