# FIC-TSC

A PyTorch reproduction of [Fisher Information Constraint for time series classification](https://proceedings.mlr.press/v267/chen25cq.html). InceptionTime achieved **85.59% mean accuracy** across 24 UCR and UEA datasets using the final epoch of each ensemble member.

[Study results](reports/README.md) · [Reproduction guide](docs/reproduction.md) · [TimesNet and PatchTST](docs/backbones.md)

## Results

| Experiment | Scope | Evidence |
| --- | --- | --- |
| [Main](reports/main/) | 24 datasets, 5 members per ensemble | [Accuracy and F1](reports/main/summary.csv) |
| [Ablation](reports/ablation/) | Baseline and four FIC thresholds | [Table](reports/ablation/summary.csv) · [Plot](reports/ablation/ablation.png) |
| [Backbones](reports/backbones/) | TimesNet and PatchTST, seed 0 | [Table](reports/backbones/summary.csv) · [TimesNet](reports/backbones/timesnet.png) · [PatchTST](reports/backbones/patchtst.png) |
| [Sharpness](reports/sharpness/) | Training gradients across four datasets | [Table](reports/sharpness/summary.csv) · [Plot](reports/sharpness/sharpness.png) |
| [Loss landscape](reports/landscape/) | Two Handwriting loss grids | [Values](reports/landscape/landscape.json) · [Plot](reports/landscape/landscape.png) |
| [SAM comparison](reports/sam/) | Accuracy and time per update | [Table](reports/sam/summary.csv) · [Timings](reports/sam/timings.csv) |

The four comparison datasets use ε = 2 for FIC and ρ = 0.05 for SAM. InceptionTime averages probabilities from seeds 0–4 after 1,500 epochs. TimesNet and PatchTST each use seed 0. TEST is reserved for final evaluation.

## Quick start

Run from the repository root with Python 3.11 or later.

```bash
python -m pip install -r requirements.txt
python main.py study verify
python main.py study status
```

`verify` checks the published results offline. `status` inspects locally trained models, so a fresh clone shows pending work even when the published results pass verification.

For a small training run, use `python main.py smoke --datasets CBF`. See the [full workflow](docs/reproduction.md) before launching the complete study.

## Project guide

| Directory | Contents |
| --- | --- |
| [configs](configs/study.json) | Dataset list and training defaults |
| [tsbench](tsbench/) | Models, data loading, FIC, SAM, training and evaluation |
| [experiments](experiments/) | Study plan, paired comparisons, diagnostics and reporting |
| [reports](reports/) | Portable measurements, plots and predictions by experiment |
| [tests](tests/) | Offline tests, run with `python -m pytest -q` |

Local data, training files and optional dependencies stay in `data/`, `results/` and `.local/` respectively.

[GPL-3.0](LICENSE) · [Source attribution](licenses/SOURCE.json) · [InceptionTime](https://github.com/hfawaz/InceptionTime)
