#!/usr/bin/env python3
"""Evaluate fixed First-UIP, Last-UIP and frozen Q-tables on identical CNFs."""
import argparse
import csv
import random
import shutil
import statistics
from pathlib import Path
from experiment_io import instances, prepare, run_episode


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--solver', required=True, type=Path)
    p.add_argument('--instances', required=True, type=Path)
    p.add_argument('--tables', required=True, nargs='+', type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--budget', type=int, default=10000)
    p.add_argument('--depth', type=int, default=10)
    p.add_argument('--lbd', type=int, default=5)
    p.add_argument('--solver-seed', type=int, default=42)
    p.add_argument('--order-seed', type=int, default=42)
    p.add_argument('--trace', action='store_true')
    a = p.parse_args()
    if a.budget < 1:
        p.error('budget must be positive')
    solver = a.solver.resolve()
    files = instances(a.instances)
    tables = [t.resolve() for t in a.tables]
    out = prepare(a.out, {k: [str(t) for t in v] if isinstance(v, list)
                         else str(v) if isinstance(v, Path) else v
                         for k, v in vars(a).items()}, files, solver, tables)
    (out / 'tables').mkdir()
    policies = [('first_uip', [], None), ('last_uip', ['-last-uip'], None)]
    for i, source in enumerate(tables, 1):
        table = out / 'tables' / f'policy_{i:03d}.txt'
        shutil.copyfile(source, table)
        policies.append((f'rl_{i:03d}', ['-rl', f'-rl-input={table}'], table))
    tasks = [(instance, policy) for instance in files for policy in policies]
    random.Random(a.order_seed).shuffle(tasks)
    rows = []
    for episode, (instance, (mode, flags, table)) in enumerate(tasks, 1):
        options = [*flags, f'-rl-budget={a.budget}',
                   f'-rl-depth={a.depth}', f'-rl-lbd={a.lbd}']
        row = run_episode(solver, instance, options, out, episode, 0, mode,
                          '', 42, a.solver_seed, a.trace, table)
        rows.append(row)
        print(f'{mode} {instance.name}: {row["status"]} '
              f'conflicts={row["conflicts"]}', flush=True)
    # A frozen agent is never saved back to the archived table.
    for instance in files:
        statuses = {r['status'] for r in rows
                    if r['instance'] == str(instance) and r['status'] != 'INDETERMINATE'}
        if len(statuses) > 1:
            raise RuntimeError(f'SAT/UNSAT disagreement: {instance}')
    summary = []
    reference = {r['instance']: r for r in rows if r['mode'] == 'first_uip'}
    for mode, _, _ in policies:
        group = [r for r in rows if r['mode'] == mode]
        solved = [r for r in group if r['status'] != 'INDETERMINATE']
        paired = [r for r in solved if reference[r['instance']]['status'] != 'INDETERMINATE']
        ratios = [reference[r['instance']]['conflicts'] / r['conflicts']
                  for r in paired if r['conflicts'] > 0 and reference[r['instance']]['conflicts'] > 0]
        summary.append(dict(mode=mode, instances=len(group), solved=len(solved),
                            solved_ratio=len(solved)/len(group),
                            sat=sum(r['status'] == 'SAT' for r in group),
                            unsat=sum(r['status'] == 'UNSAT' for r in group),
                            indeterminate=sum(r['status'] == 'INDETERMINATE' for r in group),
                            mean_solve_wall_seconds=statistics.mean(r['solve_wall_seconds'] for r in group),
                            mean_solved_conflicts=statistics.mean(r['conflicts'] for r in solved) if solved else '',
                            paired_solved=len(paired), ratio_instances=len(ratios),
                            median_conflict_ratio=statistics.median(ratios) if ratios else ''))
    with (out / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f'Results: {out}')


if __name__ == '__main__':
    main()
