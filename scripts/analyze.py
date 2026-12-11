#!/usr/bin/env python3
"""Summarize experiment outputs (stdlib only; plots if matplotlib is installed).

  --train DIR...  training runs (one per seed): learning curve per epoch, final Q-table
  --test DIR      evaluation run: baselines vs RL tables (mean +- std over the tables)
  --traces DIR    trace CSVs (training run with --trace): quantiles of depth / LBD,
                  to choose --depth / --lbd thresholds near the medians
  --out DIR       also write CSV files (and PNG plots) there
"""
import argparse
import csv
import statistics
from pathlib import Path

STATE_NAMES = ['shallow/lowLBD', 'shallow/highLBD', 'deep/lowLBD', 'deep/highLBD']
ACTION_NAMES = ['First', 'Last', 'All']


def count(r, key):
    return int(r.get(key) or 0)  # older episodes.csv files have no all_uip columns


def read_csv(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def mean_std(values):
    values = list(values)
    if not values:
        return '', ''
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_qtable(path):
    lines = Path(path).read_text().split('\n')
    actions = int(lines[0].split()[2])
    values = [line.split() for line in lines[1:] if line.strip()]
    return [[(float(values[actions * s + a][0]), int(values[actions * s + a][1]))
             for a in range(actions)] for s in range(4)]


def analyze_train(dirs, out):
    print('## Training\n')
    curve = []
    by_epoch = {}
    for d in dirs:
        for r in read_csv(Path(d) / 'episodes.csv'):
            by_epoch.setdefault(int(r['epoch']), {}).setdefault(d, []).append(r)
    print('| epoch | mean conflicts | mean reward | Last-UIP fraction | all-UIP fraction | unsolved |')
    print('|---|---|---|---|---|---|')
    for epoch, runs in sorted(by_epoch.items()):
        # Average inside each run first, then across runs (seeds).
        conflicts = [statistics.mean(int(r['conflicts']) for r in rows) for rows in runs.values()]
        rewards = [statistics.mean(float(r['total_reward']) for r in rows) for rows in runs.values()]
        cuts = [max(1, sum(count(r, 'first_uip') + count(r, 'last_uip') + count(r, 'all_uip')
                           for r in rows)) for rows in runs.values()]
        last = [sum(count(r, 'last_uip') for r in rows) / n for rows, n in zip(runs.values(), cuts)]
        allu = [sum(count(r, 'all_uip') for r in rows) / n for rows, n in zip(runs.values(), cuts)]
        unsolved = [sum(r['status'] == 'INDETERMINATE' for r in rows) for rows in runs.values()]
        row = dict(epoch=epoch, runs=len(runs),
                   mean_conflicts=statistics.mean(conflicts), std_conflicts=mean_std(conflicts)[1],
                   mean_reward=statistics.mean(rewards), last_uip_fraction=statistics.mean(last),
                   all_uip_fraction=statistics.mean(allu),
                   unsolved=statistics.mean(unsolved))
        curve.append(row)
        print(f'| {epoch} | {row["mean_conflicts"]:.1f} (+-{row["std_conflicts"]:.1f}) | '
              f'{row["mean_reward"]:.1f} | {row["last_uip_fraction"]:.3f} | '
              f'{row["all_uip_fraction"]:.3f} | {row["unsolved"]:.1f} |')

    print('\nFinal Q-tables (gap = best Q - second best Q, visits = updates per action):\n')
    print('| run | state | Q values | gap | greedy | visits |')
    print('|---|---|---|---|---|---|')
    qrows = []
    for d in dirs:
        table = read_qtable(Path(d) / 'qtable.txt')
        for s, row in enumerate(table):
            qs = [q for q, _ in row]
            best = max(range(len(qs)), key=lambda a: (qs[a], -a))  # ties -> lowest action
            ordered = sorted(qs, reverse=True)
            gap = ordered[0] - ordered[1]
            names = ACTION_NAMES[:len(qs)]
            qrows.append(dict(run=d, state=STATE_NAMES[s], greedy=names[best], gap=gap,
                              **{f'q_{n.lower()}': q for n, q in zip(names, qs)},
                              **{f'visits_{n.lower()}': v for n, (_, v) in zip(names, row)}))
            print(f'| {Path(d).name} | {STATE_NAMES[s]} | '
                  + ' / '.join(f'{n} {q:.4f}' for n, q in zip(names, qs))
                  + f' | {gap:.2e} | {names[best]} | ' + '/'.join(str(v) for _, v in row) + ' |')
    print('\nA gap that is tiny compared with |Q| means the agent did not separate the '
          'actions; check that greedy actions agree across seeds.\n')
    if out:
        write_csv(out / 'train_curve.csv', curve)
        write_csv(out / 'train_qtables.csv', qrows)
    return curve


def analyze_test(directory, out):
    print('## Test\n')
    rows = read_csv(Path(directory) / 'summary.csv')
    metrics = ['solved_ratio', 'par2_conflicts', 'mean_solved_conflicts', 'median_conflict_ratio',
               'geomean_conflict_ratio', 'mean_solve_cpu_seconds', 'wins', 'losses',
               'wilcoxon_p', 'last_uip_fraction', 'all_uip_fraction']
    metrics = [m for m in metrics if m in rows[0]]
    groups = {'first_uip': [], 'last_uip': [], 'all_uip': [], 'rl (all tables)': []}
    for r in rows:
        groups['rl (all tables)' if r['mode'].startswith('rl_') else r['mode']].append(r)
    table = []
    print('| policy | n | ' + ' | '.join(metrics) + ' |')
    print('|---' * (len(metrics) + 2) + '|')
    for name, group in groups.items():
        if not group:
            continue
        line = dict(policy=name, n=len(group))
        cells = []
        for m in metrics:
            mean, std = mean_std(float(r[m]) for r in group if r[m] != '')
            line[m], line[m + '_std'] = mean, std
            cells.append('' if mean == '' else
                         f'{mean:.4g}' + (f' +-{std:.2g}' if len(group) > 1 else ''))
        table.append(line)
        print(f'| {name} | {len(group)} | ' + ' | '.join(cells) + ' |')
    if len(groups['rl (all tables)']) > 1:
        print('\nPer table:')
        for r in groups['rl (all tables)']:
            print(f'  {r["mode"]} {r.get("table", "")}: par2={r.get("par2_conflicts", "")} '
                  f'geomean_ratio={r.get("geomean_conflict_ratio", "")} p={r.get("wilcoxon_p", "")}')
    print('\nRatios > 1 and wins > losses mean fewer conflicts than First-UIP; '
          'wilcoxon_p tests the per-instance PAR-2 difference against First-UIP.\n')
    if out:
        write_csv(out / 'test_summary.csv', table)


def quantiles(values, qs=(0.1, 0.25, 0.5, 0.75, 0.9)):
    values = sorted(values)
    return {q: values[min(len(values) - 1, int(q * len(values)))] for q in qs}


def analyze_traces(directory, limit):
    print('## Traces (threshold calibration)\n')
    files = sorted(Path(directory).glob('*.csv'))[:limit]
    depth, lbd = [], []
    for path in files:
        for r in read_csv(path):
            depth.append(int(r['depth']))
            lbd.append(int(r['learnt_lbd']))
    if not depth:
        print('No traces found.\n')
        return
    print(f'{len(depth)} conflicts from {len(files)} traces\n')
    print('| quantile | depth (decision level) | learnt LBD |')
    print('|---|---|---|')
    qd, ql = quantiles(depth), quantiles(lbd)
    for q in qd:
        print(f'| {q:.2f} | {qd[q]} | {ql[q]} |')
    print(f'\nThresholds near the medians split states evenly: --depth {qd[0.5]} --lbd {ql[0.5]}\n')


def plot(curve, out):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('(matplotlib not installed: no plots)')
        return
    epochs = [r['epoch'] for r in curve]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].errorbar(epochs, [r['mean_conflicts'] for r in curve],
                     yerr=[r['std_conflicts'] for r in curve], marker='o', capsize=3)
    axes[0].set(xlabel='epoch', ylabel='mean conflicts / episode', title='Training conflicts')
    axes[1].plot(epochs, [r['last_uip_fraction'] for r in curve], marker='o')
    axes[1].set(xlabel='epoch', ylabel='fraction', title='Last-UIP choices', ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(out / 'train_curve.png', dpi=150)
    print(f'Plot: {out / "train_curve.png"}')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--train', nargs='+', type=Path, default=[])
    p.add_argument('--test', type=Path)
    p.add_argument('--traces', type=Path)
    p.add_argument('--trace-limit', type=int, default=200, help='max trace files to read')
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    if not (a.train or a.test or a.traces):
        p.error('give at least one of --train, --test, --traces')
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
    curve = analyze_train(a.train, a.out) if a.train else None
    if a.test:
        analyze_test(a.test, a.out)
    if a.traces:
        analyze_traces(a.traces, a.trace_limit)
    if a.out and curve:
        plot(curve, a.out)


if __name__ == '__main__':
    main()
