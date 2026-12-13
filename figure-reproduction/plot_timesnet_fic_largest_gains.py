"""Plot the largest observed paired TimesNet gains per tested dataset."""

import json
import re
from statistics import fmean

import matplotlib
import numpy as np

matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


from figure_inputs import FIGURES, RESULTS


OUTPUT = FIGURES / 'timesnet-fic-largest-gains'
REVISION = '4c2fae5cf876be2da36f1ae3288877ad169662c2'


def read_predictions(root, group):
    file, = (root / group / 'test_results').glob('*/test_predictions.npz')
    with np.load(file, allow_pickle=False) as scores:
        actual, predicted = scores['actual'], scores['predicted']
    if actual.ndim != 1 or predicted.shape != actual.shape or not len(actual):
        raise ValueError(f'{file}: invalid prediction arrays')
    correct = int(np.count_nonzero(actual == predicted))
    log = (root / group / 'run.log').read_text(encoding='utf-8', errors='replace')
    reported, = re.findall(r'^accuracy:([0-9.]+)$', log, flags=re.MULTILINE)
    if abs(float(reported) - correct / len(actual)) > 1e-12:
        raise ValueError(f'{file}: saved predictions disagree with score')
    return actual, correct


def best_pair(dataset, roots):
    pairs = []
    for root in roots:
        if not (root / 'comparison.csv').is_file():
            continue
        config = json.loads((root / 'protocol.json').read_text(encoding='utf-8'))
        if (config['fic_epsilon'] != 2 or config['upstream_revision'] != REVISION
                or config['model_selection'] != 'upstream early stopping on official TEST accuracy'):
            continue
        if 'dataset' in config:
            matches = config['dataset'] == dataset and config['model'] == 'TimesNet'
            fic_group = 'fic'
        else:
            matches = (config['data'] == f'UEA {dataset}'
                       and config['upstream_script'] == 'scripts/classification/TimesNet.sh')
            fic_group = 'fic_eps2'
        if not matches:
            continue
        truth, baseline = read_predictions(root, 'baseline')
        other_truth, fic = read_predictions(root, fic_group)
        if not np.array_equal(truth, other_truth) or len(truth) != config['test_samples']:
            raise ValueError(f'{root}: test split mismatch')
        n = len(truth)
        pairs.append(dict(seed=config['seed'], baseline=baseline / n, fic=fic / n,
                          gain=(fic - baseline) / n, source=root.name))
    if not pairs:
        raise ValueError(f'No comparable finished ε=2 pairs for {dataset}')
    return max(pairs, key=lambda row: (row['gain'], row['fic'], -row['seed'])), len(pairs)


def main():
    sources = {
        'HW': ('Handwriting', sorted(RESULTS.glob('hw_timesnet_seed_*'))),
        'HB': ('Heartbeat', [RESULTS / 'heartbeat_timesnet_figure6_upstream',
                            *sorted(RESULTS.glob('heartbeat_timesnet_seed_*'))]),
        'JV': ('JapaneseVowels', sorted(RESULTS.glob('jv_timesnet_seed_*'))),
        'UW': ('UWaveGestureLibrary', sorted(RESULTS.glob('uw_timesnet_seed_*'))),
    }
    selected = {}
    for short, (name, roots) in sources.items():
        if not any((root / 'comparison.csv').is_file() for root in roots):
            roots = sorted((RESULTS / 'tslib').glob(f'{short.lower()}_timesnet_e2_s*'))
        selected[short] = best_pair(name, roots)
    print(json.dumps(selected, indent=2))

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'svg.fonttype': 'none'})
    ink, edge, grid = '#20282C', '#344044', '#E0E5E7'
    fig, ax = plt.subplots(figsize=(10.8, 5.45), facecolor='white')
    fig.subplots_adjust(left=0.093, right=0.993, bottom=0.072, top=0.987)

    dataset_labels = [*selected, 'Avg.']
    centers = list(range(len(dataset_labels)))
    width = 0.36
    for key, label, direction, color in (
        ('baseline', 'TimesNet', -1, '#EBC9A1'),
        ('fic', '+FIC', 1, '#BE674E'),
    ):
        positions = [x + direction * width / 2 for x in centers]
        values = [row[key] for row, _ in selected.values()]
        values.append(fmean(values))
        ax.bar(positions, values, width, label=label, color=color,
               edgecolor=edge, linewidth=0.65, zorder=3)
        for x, score in zip(positions, values):
            ax.annotate(f'{score:.2%}', (x, score), xytext=(0, 4), textcoords='offset points',
                        ha='center', va='bottom', fontsize=10, color=ink,
                        bbox=dict(facecolor='white', edgecolor='none', pad=1))

    ax.set_ylabel('Accuracy', color=ink, labelpad=9, fontsize=13)
    ax.set_xticks(centers, dataset_labels, fontsize=11)
    ax.set_xlim(-0.52, len(dataset_labels) - 0.48)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.tick_params(axis='y', length=3, width=0.75, colors=ink)
    ax.tick_params(axis='x', length=3, width=0.75, pad=4, colors=ink)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=grid, linewidth=0.7)
    for spine in ax.spines.values():
        spine.set_color(edge)
        spine.set_linewidth(0.75)
    legend = ax.legend(loc='upper left', fontsize=11, framealpha=1, labelcolor=ink)
    legend.get_frame().set_edgecolor(grid)
    legend.get_frame().set_linewidth(0.7)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT.with_suffix('.png'), dpi=300, facecolor='white')
    fig.savefig(OUTPUT.with_suffix('.svg'), facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
