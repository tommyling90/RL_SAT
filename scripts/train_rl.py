#!/usr/bin/env python3
"""Train minisat_core across CNFs; keep a shared Q-table between processes."""
import argparse
import random
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--solver', required=True, type=Path)
    parser.add_argument('--instances', required=True, type=Path)
    parser.add_argument('--table', type=Path, default=Path('models/qtable.txt'))
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--budget', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--depth', type=int, default=10)
    parser.add_argument('--lbd', type=int, default=5)
    parser.add_argument('--epsilon', type=float, default=0.1)
    parser.add_argument('--gamma', type=float, default=0.9)
    parser.add_argument('--penalty', type=float, default=-10)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    solver = args.solver.resolve()
    table = args.table.resolve()
    if not solver.is_file():
        parser.error('solver executable not found')
    if table.exists() and not args.resume:
        parser.error('table exists; use --resume or choose a new --table')
    files = sorted(p for p in args.instances.rglob('*')
                   if p.is_file() and (p.name.endswith('.cnf') or p.name.endswith('.cnf.gz')))
    if not files:
        parser.error('no .cnf or .cnf.gz instances found')
    if args.epochs < 1 or args.budget < 1:
        parser.error('epochs and budget must be positive')
    table.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    for epoch in range(args.epochs):
        order = list(files)
        rng.shuffle(order)
        for i, instance in enumerate(order):
            command = [str(solver), '-verb=0', '-rl', '-rl-train',
                       f'-rl-output={table}', f'-rl-budget={args.budget}',
                       f'-rl-seed={rng.randrange(2147483647)}',
                       f'-rl-depth={args.depth}', f'-rl-lbd={args.lbd}',
                       f'-rl-epsilon={args.epsilon}', f'-rl-gamma={args.gamma}',
                       f'-rl-penalty={args.penalty}']
            if table.exists():
                command.append(f'-rl-input={table}')
            command.append(str(instance.resolve()))
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode not in (0, 10, 20):
                raise SystemExit(f'{instance}: exit={result.returncode}\n'
                                 f'{result.stdout}\n{result.stderr}')
            status = {0: 'BUDGET/INTERRUPT', 10: 'SAT', 20: 'UNSAT'}[result.returncode]
            print(f'epoch {epoch+1}/{args.epochs} '
                  f'instance {i+1}/{len(order)} {instance.name}: {status}', flush=True)
    print(f'Q-table saved: {table}')


if __name__ == '__main__':
    main()
