# FIC-TSC

A PyTorch reproduction of [Fisher Information Constraint for time series classification](https://proceedings.mlr.press/v267/chen25cq.html). InceptionTime achieved **85.59% mean accuracy** across 24 UCR and UEA datasets using the final epoch of each ensemble member.

[All tables and figures](results/README.md) · [Main results](results/main/summary.csv) · [Study settings](configs/study.json)

## Quick start

Use Python 3.11+ and Git. From the project root, install the dependencies, set up TimesNet and PatchTST, then evaluate the included weights.

```bash
python -m pip install -r experiments/backbones/requirements.txt
python -m experiments.backbones.setup
python main.py study test
```

After setup, repeat **`python main.py study test`** to download missing datasets into `data/`, evaluate 46 ensembles and eight backbone pairs, and update predictions and tables in [results/](results/). This keeps the saved weights and reuses the timing, sharpness and flatness measurements. The two pinned [Time-Series-Library](https://github.com/thuml/Time-Series-Library) checkouts live in `.local/`.

For a quick check on one dataset, the core dependencies are enough.

```bash
python -m pip install -r requirements.txt
python main.py test --output-dir results/main/runs/CBF
```

For offline use, place the original TRAIN and TEST files together in `data/<archive>/<dataset>/`, such as `data/UCR/CBF/`.

## Other commands

| Command | Purpose |
| --- | --- |
| `python main.py study status` | Show completed and pending tasks. |
| `python main.py study report` | Rebuild the CSV tables from saved metrics. |
| `python main.py study figures` | Recompute sharpness, loss landscapes and flatness with CUDA, measure Heartbeat Fisher traces on CPU and redraw six study plots and three manuscript figures. |
| `python -m experiments.figures.flatness` | Recompute only the [parameter perturbation experiment](results/README.md#parameter-perturbations) on four datasets. Add `--reuse` to keep existing measurements and rebuild the table and plot. |
| `python main.py smoke --datasets CBF` | Try two training epochs on a small sample. |
| `python main.py study run` | Complete missing experiments and refresh the tables. |
| `python main.py study run --fresh` | Train from scratch, including preliminary analyses, under `.local/studies/`. |

Full training and timing require CUDA. To resume a fresh study, use its printed command with `--results-dir`. To evaluate a single backbone pair, run `python -m experiments.backbones.run_pair --model TimesNet --dataset Heartbeat --evaluate-only` after downloading Heartbeat.

## Manuscript figures and Fisher measurements

The [manuscript results](results/README.md#manuscript-figures) use the saved study outputs. With the core dependencies installed, redraw Figures 2, 4 and 5 offline in [results/paper/](results/paper/).

```bash
python -m experiments.figures.paper
```

To regenerate [Figure 1](results/outputs-preliminary/figures/distribution.png) from the original splits, run the following. The module name follows Figure 2 of Chen et al. Both the histogram and matrix use the dataset's class labels.

```bash
python main.py download --datasets ArrowHead FaceDetection PEMS-SF SelfRegulationSCP1
python -m experiments.preliminary.analysis.figure2
```

[Tables 5–7](results/README.md#heartbeat-fisher-traces) use a separate post-training measurement. The following commands recompute [25 Heartbeat rows](results/fisher/heartbeat.csv) on CPU from the included weights and run the tests, including the nine-recording double-precision check in Appendix A.

```bash
python main.py download --datasets Heartbeat
python -m experiments.figures.fisher
python -m unittest discover -s tests
```

These commands replace the corresponding figures and Fisher CSV and leave model weights and predictions unchanged. A fresh study runs both modules automatically. Use `python main.py study run` to fill in missing outputs in an existing study.

## Preliminary analysis

The [preliminary results](results/outputs-preliminary/) for Section 2 of our manuscript (Section 3 of Chen et al.) include three PNGs in `figures/` and two CSVs in `summary/`. The study reuses these files when present. To regenerate just this section, install `requirements.txt` and run the following from the project root. These commands replace the corresponding files. Set `FIC_TSC_RESULTS` to a different results root to keep the supplied copies.

```bash
python main.py download --datasets analysis10 ArrowHead
python -m experiments.preliminary.analysis.distribution_discrepancy
python -m experiments.preliminary.analysis.figure2
python -m experiments.preliminary.analysis.instance_norm_illustration
python -m experiments.preliminary.analysis.revin_effectiveness --device cuda
```

Using `--datasets` to run a subset of `distribution_discrepancy` or `revin_effectiveness` saves its outputs in `outputs-preliminary/subset/` and preserves the full results.

Only the last command trains models. It compares raw inputs with per-instance normalization on ten UEA datasets. Each condition uses one [small-kernel InceptionTime](experiments/preliminary/models/itime.py) model per dataset, seed 0, fixed-length padding and final-epoch evaluation after 100 epochs. AdamW uses a learning rate of 0.005, weight decay of 0.0001 and batch size 64. The included table was generated with PyTorch 2.11.0 and CUDA 13.0. Training scores may vary between runs. The main study uses a [different backbone](tsbench/models/native.py) and separate weights.

## Experiment settings

The [training code](tsbench/) fits channel statistics on TRAIN and reserves TEST for evaluation. For our reproduction we average the final probabilities of five InceptionTime members trained for 1,500 epochs with seeds 0–4. AdamW uses a learning rate of 0.005, weight decay of 0.0001 and batch sizes of 16 for UCR and 64 for UEA.

[FIC](tsbench/fic.py) rescales all gradients together when their squared norm reaches ε. The main comparison uses ε = 2 and [SAM](tsbench/sam.py) uses ρ = 0.05. TimesNet and PatchTST use seed 0 for both conditions. The [experiment scripts](experiments/) also cover threshold sweeps, timing and TRAIN diagnostics.

Timing measures 100 updates after 20 warm-up steps per member and varies by hardware. In the [sharpness results](results/sharpness/summary.csv), Handwriting has a near-zero baseline that dominates the mean relative reduction.

[GPL-3.0](LICENSE) · [Source attribution](licenses/SOURCE.json) · [InceptionTime](https://github.com/hfawaz/InceptionTime)
