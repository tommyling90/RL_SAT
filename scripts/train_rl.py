#!/usr/bin/env python3
"""Train across CNFs and save rewards, solver metrics, traces and Q snapshots."""
import argparse
import random
import shutil
from pathlib import Path
from experiment_io import instances, prepare, run_episode, snapshot_table


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--solver', required=True, type=Path)
    p.add_argument('--instances', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--table', type=Path)  # Optional output; defaults to OUT/qtable.txt.
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--budget', type=int, default=10000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--solver-seed', type=int, default=None,
                   help='MiniSat -rnd-seed (default: --seed); only matters if --rnd-freq > 0')
    p.add_argument('--rnd-freq', type=float, default=0.0,
                   help='MiniSat random decision frequency (0 = deterministic solver)')
    p.add_argument('--alpha', type=float, default=0.0,
                   help='constant learning rate; 0 = 1/(n+1) per state-action (original)')
    p.add_argument('--reward', choices=['conflict', 'lbd', 'backjump'], default='conflict')
    p.add_argument('--actions', type=int, choices=[2, 3], default=2,
                   help='2 = First/Last-UIP, 3 = First/Last/all-UIP')
    p.add_argument('--depth', type=int, default=10)
    p.add_argument('--lbd', type=int, default=5)
    p.add_argument('--epsilon', type=float, default=0.1)
    p.add_argument('--gamma', type=float, default=0.9)
    p.add_argument('--penalty', type=float, default=-10)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--trace', action='store_true')
    a = p.parse_args()
    solver = a.solver.resolve()
    files = instances(a.instances)
    table = a.table.resolve() if a.table else a.out.resolve() / 'qtable.txt'
    if a.epochs < 1 or a.budget < 1:
        p.error('epochs and budget must be positive')
    if a.solver_seed is None:
        a.solver_seed = a.seed
    if a.solver_seed < 1:
        p.error('MiniSat needs a solver seed >= 1')
    if not 0 <= a.alpha <= 1 or not 0 <= a.rnd_freq <= 1:
        p.error('alpha and rnd-freq must be in [0, 1]')
    if table.exists() and not a.resume:
        p.error('table exists; use --resume or choose a new table')
    if a.resume and not table.exists():
        p.error('--resume requires an existing --table')
    out = prepare(a.out, {k: str(v) if isinstance(v, Path) else v
                         for k, v in vars(a).items()}, files, solver,
                  [table] if a.resume else [])
    table.parent.mkdir(parents=True, exist_ok=True)
    (out / 'checkpoints').mkdir()
    if a.resume:
        shutil.copyfile(table, out / 'initial_qtable.txt')
    rng = random.Random(a.seed)
    episode = 0
    for epoch in range(1, a.epochs + 1):
        order = list(files)
        rng.shuffle(order)
        for instance in order:
            episode += 1
            agent_seed = rng.randrange(2147483647)
            options = ['-rl', '-rl-train', f'-rl-output={table}',
                       f'-rl-budget={a.budget}', f'-rl-seed={agent_seed}',
                       f'-rl-depth={a.depth}', f'-rl-lbd={a.lbd}',
                       f'-rl-epsilon={a.epsilon}', f'-rl-gamma={a.gamma}',
                       f'-rl-penalty={a.penalty}', f'-rl-alpha={a.alpha}',
                       f'-rl-reward={a.reward}', f'-rnd-freq={a.rnd_freq}',
                       f'-rl-actions={a.actions}']
            if table.exists():
                options.append(f'-rl-input={table}')
            row = run_episode(solver, instance, options, out, episode, epoch,
                              'rl_train', a.seed, agent_seed, a.solver_seed,
                              a.trace, table)
            snapshot_table(table, out, episode)
            print(f'epoch={epoch} episode={episode} {instance.name} '
                  f'{row["status"]} conflicts={row["conflicts"]} '
                  f'reward={row["total_reward"]}', flush=True)
        shutil.copyfile(table, out / 'checkpoints' / f'epoch_{epoch:03d}.txt')
    # Archive final table even when --table points outside the results directory.
    if table != out / 'qtable.txt':
        shutil.copyfile(table, out / 'qtable.txt')
    print(f'Results: {out}')


if __name__ == '__main__':
    main()
