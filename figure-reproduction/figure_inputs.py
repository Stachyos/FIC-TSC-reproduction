"""Result locations shared by the FIC-TSC reproduction figures."""

from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / 'results'
FIGURES = RESULTS / 'reproduced-figures'
EPSILONS = (2, 4, 10, 20)
DATASETS = (
    ('HW', 'Handwriting', 'handwriting_figure5'),
    ('HB', 'Heartbeat', 'heartbeat_figure5'),
    ('JV', 'JapaneseVowels', 'japanese_vowels_figure5'),
    ('UW', 'UWaveGestureLibrary', 'uwave_figure5'),
)
ARCHIVED_EPS2 = {'Heartbeat': 'heartbeat_fic_uni', 'UWaveGestureLibrary': 'fic_uni8_cuda'}


def condition_root(dataset, sweep, epsilon):
    condition = 'baseline' if epsilon is None else f'eps{epsilon}'
    root = RESULTS / sweep / condition
    if epsilon == 2 and dataset in ARCHIVED_EPS2 and not (root / 'run_plan.json').is_file():
        return RESULTS / ARCHIVED_EPS2[dataset]
    return root
