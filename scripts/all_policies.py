#!/usr/bin/env python3
"""Evaluate every deterministic policy of the 4-state space: 2^4 = 16 with
2 actions, 3^4 = 81 with --actions 3.

Any Q-table, once frozen, is one of these policies, so this gives the best
result Q-learning can reach with the current state definition. Policy k picks,
in state s, the base-A digit s of k (0 First-UIP, 1 Last-UIP, 2 all-UIP;
states: 0 shallow/lowLBD, 1 shallow/highLBD, 2 deep/lowLBD, 3 deep/highLBD).
rl_001 is k = 0 (= First-UIP everywhere). The printed code gives the action per
state in that order, e.g. FFLA.

Extra arguments are passed to run_experiments.py, e.g.:
  python3 scripts/all_policies.py --out results/all_policies_val -- \\
    --solver cmake-build-release/minisat_core --instances benchmarks_hard/val \\
    --budget 30000 --depth 10 --lbd 7 --jobs 12
"""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--actions', type=int, choices=[2, 3], default=2)
    p.add_argument('rest', nargs=argparse.REMAINDER, help='-- then run_experiments.py arguments')
    a = p.parse_args()
    rest = a.rest[1:] if a.rest[:1] == ['--'] else a.rest
    tables_dir = a.out.resolve().parent / (a.out.name + '_tables')
    tables_dir.mkdir(parents=True, exist_ok=False)
    tables = []
    n = a.actions
    for k in range(n ** 4):
        choice = [k // n ** s % n for s in range(4)]
        lines = [f'RL_SAT_QTABLE_V1 4 {n}']
        for s in range(4):
            lines += ['0 0' if act == choice[s] else '-1 0' for act in range(n)]
        path = tables_dir / f'policy_{k:02d}.txt'
        path.write_text('\n'.join(lines) + '\n')
        tables.append(path)
        print(f'rl_{k + 1:03d}: ' + ''.join('FLA'[c] for c in choice))
    subprocess.run([sys.executable, str(Path(__file__).resolve().parent / 'run_experiments.py'),
                    '--out', str(a.out), *rest, '--tables', *map(str, tables)], check=True)


if __name__ == '__main__':
    main()
