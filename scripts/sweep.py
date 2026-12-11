#!/usr/bin/env python3
"""Hyperparameter sweep: train every configuration x seed, evaluate every epoch
checkpoint on the validation set, then rank configurations.

Each (configuration, seed) is trained sequentially (one shared Q-table), but
different (configuration, seed) pairs run in parallel (--jobs). The sweep can be
relaunched with the same arguments after an interruption: finished runs are
skipped, unfinished ones are restarted from scratch.
"""
import argparse
import csv
import itertools
import shutil
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent


def fmt(x):
    return f'{x:g}'


def config_name(c):
    name = (f'{c["reward"]}_a{fmt(c["alpha"])}_g{fmt(c["gamma"])}_e{fmt(c["epsilon"])}'
            f'_d{c["depth"]}_l{c["lbd"]}_p{fmt(c["penalty"])}')
    return name + ('_A3' if c['actions'] == 3 else '')  # 2-action names unchanged


def run_logged(command, log, dry_run):
    print(' '.join(map(str, command)), flush=True)
    if dry_run:
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('w') as f:
        result = subprocess.run(list(map(str, command)), stdout=f, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise RuntimeError(f'Command failed (see {log}): {command}')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--solver', required=True, type=Path)
    p.add_argument('--train', required=True, type=Path, help='training CNF directory')
    p.add_argument('--val', required=True, type=Path, help='validation CNF directory')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--budget', type=int, default=10000)
    p.add_argument('--rnd-freq', type=float, default=0.0)
    p.add_argument('--alphas', type=float, nargs='+', default=[0.0])
    p.add_argument('--gammas', type=float, nargs='+', default=[0.9])
    p.add_argument('--epsilons', type=float, nargs='+', default=[0.1])
    p.add_argument('--rewards', nargs='+', default=['conflict'],
                   choices=['conflict', 'lbd', 'backjump'])
    p.add_argument('--depths', type=int, nargs='+', default=[10])
    p.add_argument('--lbds', type=int, nargs='+', default=[5])
    p.add_argument('--penalties', type=float, nargs='+', default=[-10.0])
    p.add_argument('--actions', type=int, nargs='+', default=[2], choices=[2, 3],
                   help='2 = First/Last-UIP, 3 = First/Last/all-UIP')
    p.add_argument('--jobs', type=int, default=4, help='parallel (configuration, seed) runs')
    p.add_argument('--eval-jobs', type=int, default=1, help='parallel solver runs per evaluation')
    p.add_argument('--dry-run', action='store_true', help='print the commands only')
    a = p.parse_args()

    out = a.out.resolve()
    solver = a.solver.resolve()
    keys = ['reward', 'alpha', 'gamma', 'epsilon', 'depth', 'lbd', 'penalty', 'actions']
    grid = [dict(zip(keys, values)) for values in itertools.product(
        a.rewards, a.alphas, a.gammas, a.epsilons, a.depths, a.lbds, a.penalties, a.actions)]
    runs = [(c, seed) for c in grid for seed in a.seeds]
    print(f'{len(grid)} configurations x {len(a.seeds)} seeds = {len(runs)} runs', flush=True)

    def run(job):
        c, seed = job
        name = config_name(c)
        train_dir = out / 'train' / name / f'seed_{seed}'
        val_dir = out / 'val' / name / f'seed_{seed}'
        last = train_dir / 'checkpoints' / f'epoch_{a.epochs:03d}.txt'
        if not (last.exists() and (train_dir / 'qtable.txt').exists()):
            if train_dir.exists() and not a.dry_run:
                shutil.rmtree(train_dir)  # unfinished run: restart it
            run_logged([sys.executable, SCRIPTS / 'train_rl.py', '--solver', solver,
                        '--instances', a.train, '--out', train_dir,
                        '--epochs', a.epochs, '--budget', a.budget, '--seed', seed,
                        '--rnd-freq', a.rnd_freq, '--alpha', c['alpha'],
                        '--gamma', c['gamma'], '--epsilon', c['epsilon'],
                        '--reward', c['reward'], '--depth', c['depth'], '--lbd', c['lbd'],
                        '--penalty', c['penalty'], '--actions', c['actions']],
                       out / 'logs' / f'{name}_seed{seed}_train.log', a.dry_run)
        if not (val_dir / 'summary.csv').exists():
            if val_dir.exists() and not a.dry_run:
                shutil.rmtree(val_dir)
            checkpoints = [train_dir / 'checkpoints' / f'epoch_{e:03d}.txt'
                           for e in range(1, a.epochs + 1)]
            run_logged([sys.executable, SCRIPTS / 'run_experiments.py', '--solver', solver,
                        '--instances', a.val, '--out', val_dir, '--budget', a.budget,
                        '--depth', c['depth'], '--lbd', c['lbd'], '--solver-seed', seed,
                        '--rnd-freq', a.rnd_freq, '--jobs', a.eval_jobs,
                        '--tables', *checkpoints],
                       out / 'logs' / f'{name}_seed{seed}_val.log', a.dry_run)
        return c, seed

    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        for c, seed in pool.map(run, runs):
            print(f'done: {config_name(c)} seed={seed}', flush=True)
    if a.dry_run:
        return

    # Ranking: one row per (configuration, epoch), metrics averaged over seeds.
    # rl_XXX in a validation summary is the checkpoint of epoch XXX.
    ranking = []
    for c in grid:
        name = config_name(c)
        per_epoch = {}
        baseline = []
        for seed in a.seeds:
            with (out / 'val' / name / f'seed_{seed}' / 'summary.csv').open() as f:
                for row in csv.DictReader(f):
                    if row['mode'] == 'first_uip':
                        baseline.append(float(row['par2_conflicts']))
                    elif row['mode'].startswith('rl_'):
                        per_epoch.setdefault(int(row['mode'][3:]), []).append(row)
        for epoch, rows in sorted(per_epoch.items()):
            par2 = [float(r['par2_conflicts']) for r in rows]
            geo = [float(r['geomean_conflict_ratio']) for r in rows if r['geomean_conflict_ratio']]
            ranking.append(dict(
                config=name, **c, epoch=epoch, seeds=len(rows),
                mean_par2_conflicts=statistics.mean(par2),
                std_par2_conflicts=statistics.stdev(par2) if len(par2) > 1 else 0.0,
                first_uip_par2_conflicts=statistics.mean(baseline),
                mean_geomean_conflict_ratio=statistics.mean(geo) if geo else '',
                mean_solved_ratio=statistics.mean(float(r['solved_ratio']) for r in rows),
                mean_last_uip_fraction=statistics.mean(
                    [float(r['last_uip_fraction']) for r in rows if r['last_uip_fraction']] or [0.0]),
                mean_all_uip_fraction=statistics.mean(
                    [float(r.get('all_uip_fraction') or 0) for r in rows] or [0.0])))
    ranking.sort(key=lambda r: r['mean_par2_conflicts'])
    with (out / 'val_ranking.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(ranking[0]))
        writer.writeheader()
        writer.writerows(ranking)
    print('\nBest (configuration, epoch) on validation, lower PAR-2 conflicts is better:')
    for r in ranking[:10]:
        print(f'  {r["config"]} epoch={r["epoch"]}: par2={r["mean_par2_conflicts"]:.1f} '
              f'(+-{r["std_par2_conflicts"]:.1f}, first_uip={r["first_uip_par2_conflicts"]:.1f}) '
              f'last_uip_frac={r["mean_last_uip_fraction"]:.2f} '
              f'all_uip_frac={r["mean_all_uip_fraction"]:.2f}')
    print(f'Ranking: {out / "val_ranking.csv"}')


if __name__ == '__main__':
    main()
