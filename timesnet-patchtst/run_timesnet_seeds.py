"""Run and summarize the recorded TimesNet seed sweeps."""

import argparse
import json
from statistics import fmean, stdev

from run_pair import DATASETS, MODULE, RESULTS, ensure_upstream, run_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--epsilon', type=int, choices=(2, 10), default=2)
    args = parser.parse_args()

    cohorts = json.loads((MODULE / 'seeds.json').read_text(encoding='utf-8'))
    seeds = cohorts.get(str(args.epsilon), {}).get(args.dataset)
    if seeds is None:
        parser.error('The recorded epsilon=10 sweep uses Handwriting')
    ensure_upstream()
    pairs = []
    for seed in seeds:
        baseline, fic = run_pair('TimesNet', args.dataset, seed, args.epsilon)
        gain = 100 * (fic['correct'] - baseline['correct']) / baseline['test_samples']
        pairs.append(dict(seed=seed, baseline_accuracy=baseline['accuracy'],
                          fic_accuracy=fic['accuracy'], gain_pp=gain))
        print(f'{args.dataset} seed {seed}: {gain:+.4f} pp', flush=True)

    gains = [pair['gain_pp'] for pair in pairs]
    summary = dict(dataset=args.dataset, epsilon=args.epsilon, pairs=pairs,
                   mean_gain_pp=fmean(gains), paired_gain_sd_pp=stdev(gains),
                   best_pairs=[pair for pair in pairs if pair['gain_pp'] == max(gains)])
    slug, _ = DATASETS[args.dataset]
    path = RESULTS / f'{slug}_timesnet_e{args.epsilon}_summary.json'
    path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote {path}')


if __name__ == '__main__':
    main()
