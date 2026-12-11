#!/usr/bin/env python3
"""Full study on one benchmark (BENCH/train, BENCH/val, BENCH/test).

  1. sweep        hyperparameter sweep on val            -> OUT/sweep/val_ranking.csv
  2. best         best (configuration, epoch) on val      -> OUT/best.json
  3. final        retrain it with new seeds                -> OUT/final/seed_S
  4. test         baselines + final tables on test, one run per solver seed
                  (and on --extra-test families)           -> OUT/test/<set>/solver_seed_K
  5. policies     all deterministic policies on val and test, per solver seed
                  (best static policy chosen on val)       -> OUT/policies/<set>/solver_seed_K
  6. report                                                -> OUT/report.md

Every step skips work already done, so the script can be relaunched with the
same arguments after an interruption.
"""
import argparse
import csv
import json
import shutil
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from run_experiments import wilcoxon_p  # noqa: E402


def run(command, log):
    command = [str(c) for c in command]
    print('$ ' + ' '.join(command), flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('w') as f:
        if subprocess.run(command, stdout=f, stderr=subprocess.STDOUT).returncode != 0:
            raise RuntimeError(f'failed, see {log}')


def read(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def fresh(directory):
    """True if DIRECTORY must be (re)computed; removes an unfinished one."""
    if (directory / 'summary.csv').exists():
        return False
    if directory.exists():
        shutil.rmtree(directory)
    return True


def stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return 'n/a'
    if len(values) == 1:
        return f'{values[0]:.4g}'
    return f'{statistics.mean(values):.4g} ± {statistics.stdev(values):.2g}'


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--solver', required=True, type=Path)
    p.add_argument('--bench', required=True, type=Path, help='directory with train/val/test')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--budget', type=int, required=True)
    p.add_argument('--depth', type=int, nargs='+', required=True,
                   help='depth threshold(s); several values are swept and chosen on val')
    p.add_argument('--lbd', type=int, nargs='+', required=True,
                   help='LBD threshold(s); several values are swept and chosen on val')
    p.add_argument('--extra-test', type=Path, nargs='*', default=[],
                   help='other CNF directories to test the final tables on')
    p.add_argument('--rewards', nargs='+', default=['conflict', 'lbd', 'backjump'])
    p.add_argument('--alphas', type=float, nargs='+', default=[0.01, 0.1])
    p.add_argument('--gammas', type=float, nargs='+', default=[0.9, 0.99])
    p.add_argument('--epsilons', type=float, nargs='+', default=[0.1])
    p.add_argument('--actions', type=int, nargs='+', default=[2, 3])
    p.add_argument('--penalty', type=float, default=-10.0)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--sweep-seeds', type=int, nargs='+', default=[1, 2, 3])
    p.add_argument('--final-seeds', type=int, nargs='+', default=[101, 102, 103, 104, 105])
    p.add_argument('--solver-seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    p.add_argument('--rnd-freq', type=float, default=0.01)
    p.add_argument('--jobs', type=int, default=8)
    p.add_argument('--skip-policies', action='store_true', help='skip step 5')
    a = p.parse_args()
    out = a.out.resolve()
    solver = a.solver.resolve()
    bench = a.bench.resolve()
    common = ['--solver', solver, '--budget', a.budget, '--rnd-freq', a.rnd_freq]

    # 1. sweep
    run([sys.executable, SCRIPTS / 'sweep.py', *common, '--train', bench / 'train',
         '--val', bench / 'val', '--out', out / 'sweep', '--rewards', *a.rewards,
         '--alphas', *a.alphas, '--gammas', *a.gammas, '--epsilons', *a.epsilons,
         '--actions', *a.actions, '--depths', *a.depth, '--lbds', *a.lbd,
         '--penalties', a.penalty, '--seeds', *a.sweep_seeds, '--epochs', a.epochs,
         '--jobs', a.jobs], out / 'logs' / 'sweep.log')

    # 2. best (configuration, epoch) on validation
    best = read(out / 'sweep' / 'val_ranking.csv')[0]
    best = dict(config=best['config'], reward=best['reward'], alpha=float(best['alpha']),
                gamma=float(best['gamma']), epsilon=float(best['epsilon']),
                actions=int(best['actions']), epoch=int(best['epoch']),
                depth=int(best['depth']), lbd=int(best['lbd']),
                val_par2=float(best['mean_par2_conflicts']),
                val_first_uip_par2=float(best['first_uip_par2_conflicts']))
    (out / 'best.json').write_text(json.dumps(best, indent=2))
    print(f'best on val: {best}', flush=True)
    # every later step uses the thresholds of the selected configuration
    a.depth, a.lbd = best['depth'], best['lbd']

    # 3. retrain the best configuration with new seeds, for the selected number of epochs
    def train(seed):
        d = out / 'final' / f'seed_{seed}'
        if (d / 'qtable.txt').exists():
            return d
        if d.exists():
            shutil.rmtree(d)
        run([sys.executable, SCRIPTS / 'train_rl.py', '--solver', solver,
             '--instances', bench / 'train', '--out', d, '--epochs', best['epoch'],
             '--budget', a.budget, '--seed', seed, '--rnd-freq', a.rnd_freq,
             '--alpha', best['alpha'], '--gamma', best['gamma'], '--epsilon', best['epsilon'],
             '--reward', best['reward'], '--actions', best['actions'], '--depth', a.depth,
             '--lbd', a.lbd, '--penalty', a.penalty], out / 'logs' / f'final_seed{seed}.log')
        return d
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        finals = list(pool.map(train, a.final_seeds))
    tables = [d / 'qtable.txt' for d in finals]

    # 4. test: baselines + final tables, once per solver seed
    test_sets = [('test', bench / 'test')] + [(t.name, t.resolve()) for t in a.extra_test]
    for name, instances in test_sets:
        for k in a.solver_seeds:
            d = out / 'test' / name / f'solver_seed_{k}'
            if fresh(d):
                run([sys.executable, SCRIPTS / 'run_experiments.py', *common,
                     '--instances', instances, '--out', d, '--depth', a.depth, '--lbd', a.lbd,
                     '--solver-seed', k, '--order-seed', k, '--jobs', a.jobs,
                     '--tables', *tables], out / 'logs' / f'test_{name}_{k}.log')

    # 5. all deterministic policies on val and test
    if not a.skip_policies:
        for name in ('val', 'test'):
            for k in a.solver_seeds:
                d = out / 'policies' / name / f'solver_seed_{k}'
                if fresh(d):
                    tables_dir = d.parent / (d.name + '_tables')
                    if tables_dir.exists():
                        shutil.rmtree(tables_dir)
                    run([sys.executable, SCRIPTS / 'all_policies.py', '--actions',
                         max(a.actions), '--out', d, '--', *common, '--instances', bench / name,
                         '--depth', a.depth, '--lbd', a.lbd, '--solver-seed', k,
                         '--order-seed', k, '--jobs', a.jobs],
                        out / 'logs' / f'policies_{name}_{k}.log')

    # 6. report
    lines = [f'# Study: {bench.name}', '',
             f'budget={a.budget} depth={a.depth} lbd={a.lbd} rnd-freq={a.rnd_freq} '
             f'solver seeds={a.solver_seeds}', '',
             f'Best on validation: `{best["config"]}` epoch {best["epoch"]} '
             f'(val PAR-2 {best["val_par2"]:.0f} vs First-UIP {best["val_first_uip_par2"]:.0f})',
             f'Final tables: seeds {a.final_seeds}', '']
    for name, _ in test_sets:
        runs = [read(out / 'test' / name / f'solver_seed_{k}' / 'summary.csv')
                for k in a.solver_seeds]
        lines += [f'## Test: {name}', '',
                  'Mean ± std over solver seeds (and over the final tables for RL). '
                  'Ratio > 1 = fewer conflicts than First-UIP.', '',
                  '| policy | solved | PAR-2 conflicts | geomean ratio | wins/losses | '
                  'median p (per run) | pooled p | Last / all-UIP fraction |',
                  '|---|---|---|---|---|---|---|---|']
        groups = {'first_uip': ['first_uip'], 'last_uip': ['last_uip'], 'all_uip': ['all_uip'],
                  'RL (final tables)': [f'rl_{i:03d}' for i in range(1, len(tables) + 1)]}
        for label, modes in groups.items():
            rows = [r for summary in runs for r in summary if r['mode'] in modes]
            f = lambda key: [float(r[key]) for r in rows if r[key] != '']
            # pooled Wilcoxon over every (instance, solver seed, table) pair
            diffs = []
            for k in a.solver_seeds:
                episodes = read(out / 'test' / name / f'solver_seed_{k}' / 'episodes.csv')
                par2 = {}
                for e in episodes:
                    v = int(e['conflicts']) if e['status'] != 'INDETERMINATE' else 2 * a.budget
                    par2[(e['instance'], e['mode'])] = v
                for (inst, mode), v in par2.items():
                    if mode in modes and mode != 'first_uip':
                        diffs.append(par2[(inst, 'first_uip')] - v)
            pooled = wilcoxon_p(diffs) if diffs else ''
            wl = f'{statistics.mean(f("wins")):.1f}/{statistics.mean(f("losses")):.1f}'
            lines.append(
                f'| {label} | {stats(f("solved_ratio"))} | {stats(f("par2_conflicts"))} | '
                f'{stats(f("geomean_conflict_ratio"))} | {wl} | '
                f'{statistics.median(f("wilcoxon_p")):.2g} | '
                + (f'{pooled:.2g}' if pooled != '' else '') + ' | '
                f'{stats(f("last_uip_fraction"))} / {stats(f("all_uip_fraction"))} |'
                if f('wilcoxon_p') else
                f'| {label} | {stats(f("solved_ratio"))} | {stats(f("par2_conflicts"))} | 1 | '
                f'- | - | - | 0 / 0 |')
        lines.append('')

    if not a.skip_policies:
        names = 'FLA'
        per_set = {}
        for name in ('val', 'test'):
            scores = {}
            for k in a.solver_seeds:
                for r in read(out / 'policies' / name / f'solver_seed_{k}' / 'summary.csv'):
                    scores.setdefault(r['mode'], []).append(float(r['par2_conflicts']))
            per_set[name] = {m: statistics.mean(v) for m, v in scores.items()}
        n = max(a.actions)

        def code(mode):
            if not mode.startswith('rl_'):
                return mode
            k = int(mode[3:]) - 1
            return ''.join(names[k // n ** s % n] for s in range(4))
        policies = [m for m in per_set['val'] if m.startswith('rl_')]
        chosen = min(policies, key=lambda m: per_set['val'][m])
        oracle = min(policies, key=lambda m: per_set['test'][m])
        lines += ['## All deterministic policies', '',
                  f'{len(policies)} policies (action per state: shallow/low, shallow/high, '
                  'deep/low, deep/high LBD; F First, L Last, A all-UIP), mean PAR-2 over '
                  'solver seeds.', '',
                  '| policy | val PAR-2 | test PAR-2 |', '|---|---|---|']
        for label, m in [('First-UIP', 'first_uip'), ('Last-UIP', 'last_uip'),
                         ('all-UIP', 'all_uip'),
                         (f'best on val ({code(chosen)})', chosen),
                         (f'best on test, optimistic ({code(oracle)})', oracle)]:
            lines.append(f'| {label} | {per_set["val"][m]:.0f} | {per_set["test"][m]:.0f} |')
        ranking = sorted(policies, key=lambda m: per_set['val'][m])[:10]
        lines += ['', 'Top 10 on val: ' + ', '.join(
            f'{code(m)} ({per_set["val"][m]:.0f} / {per_set["test"][m]:.0f})' for m in ranking), '']

    analysis = subprocess.run([sys.executable, SCRIPTS / 'analyze.py', '--train',
                               *map(str, finals)], capture_output=True, text=True).stdout
    lines += ['## Final training runs', '', analysis]
    (out / 'report.md').write_text('\n'.join(lines))
    print(f'Report: {out / "report.md"}')


if __name__ == '__main__':
    main()
