"""Global configuration for reproducing Section 3 (Preliminary Analysis).

Section 3 has two parts:
  3.1  Distribution Discrepancy  (histograms + Wasserstein-1 dissimilarity)
  3.2  Effectiveness of RevIN/IN (baseline vs. +Instance-Normalization accuracy)
"""

import csv

from ..layout import REPO, RESULTS

DATA_DIR = REPO / "data"
OUTPUT_DIR = RESULTS / "outputs-preliminary"
FIG_DIR = OUTPUT_DIR / "figures"
SUMMARY_DIR = OUTPUT_DIR / "summary"

# ---------------------------------------------------------------------------
# The ten UEA (multivariate) datasets used in Section 3.
#   key  -> UEA dataset name
# These are the same ten datasets listed in the paper (Fig. 4):
#   EC:EthanolConcentration, FD:FaceDetection, HW:Handwriting, HB:Heartbeat,
#   JV:JapaneseVowels, SCP1:SelfRegulationSCP1, SCP2:SelfRegulationSCP2,
#   SAD:SpokenArabicDigits, UW:UWaveGestureLibrary, PS:PEMS-SF.
# ---------------------------------------------------------------------------
DATASETS = {
    "EC": "EthanolConcentration",
    "FD": "FaceDetection",
    "HW": "Handwriting",
    "HB": "Heartbeat",
    "JV": "JapaneseVowels",
    "SCP1": "SelfRegulationSCP1",
    "SCP2": "SelfRegulationSCP2",
    "SAD": "SpokenArabicDigits",
    "UW": "UWaveGestureLibrary",
    "PS": "PEMS-SF",
}

# ---------------------------------------------------------------------------
# Training hyper-parameters (Appendix D of the paper).
# The paper uses AdamW, lr=5e-3, weight decay=1e-4, batch size 64 (UEA).
# ---------------------------------------------------------------------------
BATCH_SIZE = 64
LEARNING_RATE = 5e-3
WEIGHT_DECAY = 1e-4
EPOCHS = 100  # paper does not fix this for Section 3; 100 is a sane default
SEED = 0

# Number of InceptionTime blocks / filters per branch (4 * n_filters = 128 channels).
N_BLOCKS = 3
N_FILTERS = 32

# Files produced by each preliminary analysis.
DISTRIBUTION_CSV = SUMMARY_DIR / "distribution_discrepancy_summary.csv"
DISTRIBUTION_FIG = FIG_DIR / "distribution.png"
REVIN_CSV = SUMMARY_DIR / "revin_effectiveness_summary.csv"
REVIN_FIG = FIG_DIR / "revin_effectiveness.png"
OUTPUTS = {
    "distribution_discrepancy": (DISTRIBUTION_CSV,),
    "figure2": (DISTRIBUTION_FIG,),
    "instance_norm_illustration": (FIG_DIR / f"{DATASETS['SCP1']}_instance_norm_illustration.png",),
    "revin_effectiveness": (REVIN_CSV, REVIN_FIG),
}


def output_path(path, keys):
    if keys == list(DATASETS):
        return path
    return OUTPUT_DIR / "subset" / path.name


def output_ready(path):
    if not path.is_file():
        return False
    if path.suffix != ".csv":
        return True
    with path.open(encoding="utf-8-sig", newline="") as f:
        return set(DATASETS.values()).issubset(row.get("dataset") for row in csv.DictReader(f))
