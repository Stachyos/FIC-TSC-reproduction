# Local study

| Experiment | Summary | Details |
| --- | --- | --- |
| Main | [24 datasets](main/summary.csv) | [Runs](main/runs/) |
| Ablation | [Thresholds](ablation/summary.csv) | [Plot](ablation/ablation.png) · [Runs](ablation/runs/) |
| Backbones | [Eight pairs](backbones/summary.csv) | [TimesNet](backbones/timesnet.png) · [PatchTST](backbones/patchtst.png) · [Runs](backbones/runs/) |
| Sharpness | [Four datasets](sharpness/summary.csv) | [Plot](sharpness/sharpness.png) · [Members](sharpness/sharpness.json) |
| Landscape | [Handwriting](landscape/landscape.png) | [Loss grids](landscape/landscape.json) |
| SAM | [Comparison](sam/summary.csv) | [Timings](sam/timings.csv) · [Runs](sam/runs/) |

Shared runs are stored once. The `source` and `output_dir` columns point to the original runs relative to this directory.

Run `python main.py study status` from the project root to check completion. [Reproduction guide](../README.md#quick-start)
