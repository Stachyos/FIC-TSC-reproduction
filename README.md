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

Run from the repository root. The reference interpreter is [CPython 3.13.9](.python-version). The following commands install the core packages and check the existing results.

```bash
python -m pip install -r requirements.txt
python main.py study verify
python main.py study status
```

`verify` checks the published snapshot offline. `status` inspects the included training records. A full clone should show 62 completed tasks. Neither command needs downloaded datasets, CUDA or the optional backbone checkouts.

For the full Windows GPU environment, use the [hash-locked installation](docs/reproduction.md#reference-environment). After setup, `python main.py study run --fresh` starts all 62 tasks in a new directory and preserves the included results. Use `python main.py study plan --fresh` to preview the tasks without training.

For a small training run, use `python main.py smoke --datasets CBF`. See the [full workflow](docs/reproduction.md) before launching the complete study.

## Project guide

| Directory | Contents |
| --- | --- |
| [configs](configs/study.json) | Dataset list and training defaults |
| [tsbench](tsbench/) | Models, data loading, FIC, SAM, training and evaluation |
| [experiments](experiments/) | Study plan, paired comparisons, diagnostics and reporting |
| [reports](reports/) | Portable measurements, plots and predictions by experiment |
| [results](results/) | Full training records, weights, optimizer snapshots, predictions and logs |
| [tests](tests/) | Offline tests, run with `python -m pytest -q` |

Datasets are downloaded to `data/` on demand. Only fresh TimesNet and PatchTST training requires the [optional setup](docs/backbones.md) in `.local/`. To train independently, follow the [reproduction guide](docs/reproduction.md).

[GPL-3.0](LICENSE) · [Source attribution](licenses/SOURCE.json) · [InceptionTime](https://github.com/hfawaz/InceptionTime)
