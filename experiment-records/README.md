# Archived experiment records

The files in this directory correspond to slides 20–24 of the group presentation.
The indexes link each result to the run directory under [runs/](runs/). Values
come from saved training and evaluation artifacts.

| Slides | Evidence in this directory |
| --- | --- |
| 20 · FIC threshold ablation | [FIC-TSC index](fic-tsc-test-runs.csv). Four data sets × five conditions used in the figure, plus a later five-condition Handwriting rerun. Each group has its test predictions, metrics with the confusion matrix, configuration and training metadata. |
| 21 · TimesNet | [Pair index](model-pairs.csv). All 42 candidate ε = 2 pairs and the 10 later HW ε = 10 pairs. The original chart selection is marked in `used_in_timesnet_slide`. Each pair has the experiment protocol, tested label arrays, comparison CSV, training logs and arguments. |
| 21 · PatchTST | [Pair index](model-pairs.csv). The slide uses [HW seed 42](runs/hw_patchtst_slide21_seed_42/), [HB seed 3](runs/hb_patchtst_slide21_seed_3/), [JV seed 42](runs/jv_patchtst_slide21_seed_42/), and [UW seed 42](runs/uw_patchtst_slide21_seed_42/), all with FIC ε = 2. Each pair includes training logs, the protocol, and per-sample predictions exported from the saved checkpoints. The [separate HB reference](runs/heartbeat_patchtst_figure7_upstream/comparison.csv) uses seed 2021. |
| 22–23 · Sharpness and HW loss landscape | [Sharpness calculation](analysis/fictsc-sharpness-reduction.json), [HW grid](analysis/fictsc-hw-loss-landscape.json), and all 40 `best.pt` files for the four data sets, two conditions and five members. The archived runs include the original artifact digests, preprocessing arrays, and per-member training history. The landscape uses member 0 of the HW baseline and ε = 2 pair. |
| 24 · SAM comparison | [Timing index](sam-fic-timing.csv). Eight `result.json` records cover four data sets × two methods. Each contains the test score and 500 measured GPU iteration times across seeds 0–4. [Benchmark code](../benchmark_sam_fic.py) |


The slide 21 PatchTST arrays use the official TEST loader order, with the same
labels in each pair. The exported arrays reproduce the accuracy in each original
log. The run protocols list the original checkpoint SHA-256 digests. The timing
records retain their original data fields and values, with output paths made
relative to the workspace.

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
