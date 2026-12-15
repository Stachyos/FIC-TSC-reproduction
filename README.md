# FIC-TSC

A PyTorch reproduction of [Fisher Information Constraint for time series classification](https://proceedings.mlr.press/v267/chen25cq.html). The [FIC-TSC model](tsbench/models/native.py) uses an InceptionTime backbone and a two-layer classifier. With ε = 2, the five-member ensemble achieved **85.59% mean accuracy** across 18 UCR and 6 UEA datasets, giving each dataset equal weight.

[All tables and figures](results/README.md) · [Main results](results/main/summary.csv) · [Study settings](configs/study.json)

## Quick start

Use Python 3.11+ and Git. Run the following commands from the project root to evaluate the included weights. The first two commands install the dependencies and prepare two pinned [Time-Series-Library](https://github.com/thuml/Time-Series-Library) checkouts under `.local/` for TimesNet and PatchTST.

```bash
python -m pip install -r experiments/backbones/requirements.txt
python -m experiments.backbones.setup
python main.py study test
```

**`study test`** downloads missing datasets into `data/`, evaluates 46 ensembles and eight backbone pairs, and updates predictions and summary tables in [results/](results/). It keeps the weights, reuses saved timing, sharpness and flatness measurements, and leaves the preliminary results, Fisher CSV and figures unchanged.

For a quick check on one dataset, the core dependencies are enough.

```bash
python -m pip install -r requirements.txt
python main.py test --output-dir results/main/runs/CBF
```

For offline evaluation, prepare the dependencies and backbone checkouts first. Place the original `<dataset>_TRAIN.ts` and `<dataset>_TEST.ts` files together in `data/<archive>/<dataset>/`, such as `data/UCR/CBF/`.

## Reproduction commands

| Command | Purpose |
| --- | --- |
| `python main.py study status` | Check which tasks have their expected files. Use `study plan` to list each task. |
| `python main.py study report` | Rebuild seven study tables from saved metrics and measurements, including the timing table. |
| `python main.py study figures` | Recompute sharpness, loss landscapes and flatness on CUDA and Heartbeat Fisher traces on CPU. Redraw six study plots and three manuscript figures. Figure 2 reads the saved preliminary accuracy table. |
| `python -m experiments.figures.flatness` | Recompute only the [parameter perturbation experiment](results/README.md#parameter-perturbations) on four datasets. Add `--reuse` to keep existing measurements and rebuild the table and plot. |
| `python main.py smoke --datasets CBF` | Try two training epochs on a small sample. |
| `python main.py study run` | Reuse completed experiments, run pending tasks and refresh summary tables. Restore any missing saved weights before resuming a completed run. |
| `python main.py study plan --fresh` | Preview all 73 tasks without running them. |
| `python main.py study run --fresh` | Train from scratch and generate all experimental outputs, including preliminary analyses, Fisher traces and manuscript figures, under `.local/studies/`. |

The full study requires a CUDA-enabled PyTorch installation for timing, sharpness and loss landscapes. To resume a fresh study, use the printed command with `--results-dir`. Training scores, timings and floating-point measurements can vary across runs and hardware.

After `study figures`, run `python main.py study report` to refresh the sharpness CSV from the new measurements. The three [preliminary plots](#preliminary-analysis) have separate commands.

To check one backbone pair without replacing predictions, run `python -m experiments.backbones.run_pair --model TimesNet --dataset Heartbeat --evaluate-only` after downloading Heartbeat and setting up the backbones.

## Manuscript figures and Fisher measurements

The [manuscript results](results/README.md#manuscript-figures) use the saved study outputs. With the core dependencies installed, redraw Figures 2, 4 and 5 offline in [results/paper/](results/paper/).

```bash
python -m experiments.figures.paper
```

To regenerate [Figure 1](results/outputs-preliminary/figures/distribution.png) from the original splits, run the following. The module name follows Figure 2 of Chen et al. Both the histogram and matrix use the dataset's class labels. [Figure 6](results/flatness/flatness.png) can be redrawn with `python -m experiments.figures.flatness --reuse`.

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

The plotting and measurement commands replace their corresponding outputs and leave weights and predictions unchanged.

## Preliminary analysis

The [preliminary results](results/outputs-preliminary/) for Section 2 of our manuscript (Section 3 of Chen et al.) include three PNGs in `figures/` and two CSVs in `summary/`. To regenerate this section, install `requirements.txt` and run the commands below. They replace the corresponding files. Set `FIC_TSC_RESULTS` to another results root to keep the supplied copies.

```bash
python main.py download --datasets analysis10 ArrowHead
python -m experiments.preliminary.analysis.distribution_discrepancy
python -m experiments.preliminary.analysis.figure2
python -m experiments.preliminary.analysis.instance_norm_illustration
python -m experiments.preliminary.analysis.revin_effectiveness --device cuda
```

For a subset, append dataset keys such as `--datasets EC UW` to `distribution_discrepancy` or `revin_effectiveness`. Subset outputs go to `outputs-preliminary/subset/`. After a full normalization run, use `python -m experiments.figures.paper` to update the manuscript plot from the new accuracy table.

Only `revin_effectiveness` trains models. It compares raw inputs with instance normalization on ten UEA datasets. Each condition trains one [small-kernel InceptionTime](experiments/preliminary/models/itime.py) model per dataset with seed 0, fixed-length padding and final-epoch evaluation after 100 epochs. AdamW uses a learning rate of 0.005, weight decay of 0.0001 and batch size 64. The supplied table used PyTorch 2.11.0 and CUDA 13.0. The repository includes the preliminary scores and plots only, so regenerating the accuracy table requires training all 20 models.

## Experiment settings

The [training code](tsbench/) fits channel statistics on TRAIN and reserves TEST for evaluation. For our reproduction we average the final probabilities of five InceptionTime members trained for 1,500 epochs with seeds 0–4. AdamW uses a learning rate of 0.005, weight decay of 0.0001 and batch sizes of 16 for UCR and 64 for UEA.

[FIC](tsbench/fic.py) rescales all gradients together when their squared norm reaches ε. The main comparison uses ε = 2 and [SAM](tsbench/sam.py) uses ρ = 0.05. TimesNet and PatchTST use seed 0 for both conditions. The [experiment scripts](experiments/) also cover threshold sweeps, timing and TRAIN diagnostics.

Timing measures 100 updates after 20 warm-up steps per member and varies by hardware. In the [sharpness results](results/sharpness/summary.csv), Handwriting has a near-zero baseline that dominates the mean relative reduction.

[GPL-3.0](LICENSE) · [Source attribution](licenses/SOURCE.json) · [InceptionTime](https://github.com/hfawaz/InceptionTime)
