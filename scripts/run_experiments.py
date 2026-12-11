#!/usr/bin/env python3
"""Evaluate fixed First-UIP, Last-UIP and frozen Q-tables on identical CNFs."""
import argparse
import csv
import json
import math
import random
import shutil
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from experiment_io import instances, prepare, run_episode


def training_config(table):
    """Config of the training run that produced TABLE (qtable.txt or checkpoints/epoch_XXX.txt)."""
    for folder in (table.parent, table.parent.parent):
        path = folder / 'config.json'
        if path.exists():
            config = json.loads(path.read_text()).get('config', {})
            if 'epochs' in config:  # a training manifest, not an evaluation one
                return config
    return None


def wilcoxon_p(diffs):
    """Two-sided Wilcoxon signed-rank p-value (normal approximation, tie-corrected)."""
    d = [x for x in diffs if x != 0]
    n = len(d)
    if n == 0:
        return ''
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    tie_term = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    w_plus = sum(r for r, x in zip(ranks, d) if x > 0)
    mean = n * (n + 1) / 4
    var = n * (n + 1) * (2 * n + 1) / 24 - tie_term / 48
    if var <= 0:
        return ''
    delta = w_plus - mean
    z = (abs(delta) - 0.5) / math.sqrt(var) if abs(delta) >= 0.5 else 0.0
    return math.erfc(z / math.sqrt(2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--solver', required=True, type=Path)
    p.add_argument('--instances', required=True, type=Path)
    p.add_argument('--tables', nargs='*', default=[], type=Path,
                   help='frozen Q-tables; omit to run the two baselines only')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--budget', type=int, default=10000)
    p.add_argument('--depth', type=int, default=10)
    p.add_argument('--lbd', type=int, default=5)
    p.add_argument('--solver-seed', type=int, default=42)
    p.add_argument('--rnd-freq', type=float, default=0.0,
                   help='MiniSat random decision frequency (0 = deterministic solver)')
    p.add_argument('--order-seed', type=int, default=42)
    p.add_argument('--jobs', type=int, default=1,
                   help='parallel solver runs; keep 1 when comparing times')
    p.add_argument('--trace', action='store_true')
    a = p.parse_args()
    if a.budget < 1 or a.jobs < 1 or a.solver_seed < 1:
        p.error('budget, jobs and solver-seed must be positive')
    solver = a.solver.resolve()
    files = instances(a.instances)
    tables = [t.resolve() for t in a.tables]
    for table in tables:
        config = training_config(table)
        if config and (config.get('depth') != a.depth or config.get('lbd') != a.lbd):
            p.error(f'{table} was trained with depth={config.get("depth")} '
                    f'lbd={config.get("lbd")}; pass the same --depth/--lbd')
    out = prepare(a.out, {k: [str(t) for t in v] if isinstance(v, list)
                         else str(v) if isinstance(v, Path) else v
                         for k, v in vars(a).items()}, files, solver, tables)
    (out / 'tables').mkdir()
    policies = [('first_uip', [], None, ''), ('last_uip', ['-last-uip'], None, ''),
                ('all_uip', ['-all-uip'], None, '')]
    for i, source in enumerate(tables, 1):
        table = out / 'tables' / f'policy_{i:03d}.txt'
        shutil.copyfile(source, table)
        policies.append((f'rl_{i:03d}', ['-rl', f'-rl-input={table}'], table, str(source)))
    tasks = [(instance, policy) for instance in files for policy in policies]
    random.Random(a.order_seed).shuffle(tasks)

    def run(job):
        episode, (instance, (mode, flags, table, _)) = job
        options = [*flags, f'-rl-budget={a.budget}', f'-rl-depth={a.depth}',
                   f'-rl-lbd={a.lbd}', f'-rnd-freq={a.rnd_freq}']
        row = run_episode(solver, instance, options, out, episode, 0, mode,
                          '', 42, a.solver_seed, a.trace, table)
        print(f'{mode} {instance.name}: {row["status"]} '
              f'conflicts={row["conflicts"]}', flush=True)
        return row

    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        rows = list(pool.map(run, enumerate(tasks, 1)))
    # A frozen agent is never saved back to the archived table.
    for instance in files:
        statuses = {r['status'] for r in rows
                    if r['instance'] == str(instance) and r['status'] != 'INDETERMINATE'}
        if len(statuses) > 1:
            raise RuntimeError(f'SAT/UNSAT disagreement: {instance}')

    def par2(r):  # unsolved instances count as twice the budget
        return r['conflicts'] if r['status'] != 'INDETERMINATE' else 2 * a.budget

    summary = []
    reference = {r['instance']: r for r in rows if r['mode'] == 'first_uip'}
    for mode, _, _, source in policies:
        group = [r for r in rows if r['mode'] == mode]
        solved = [r for r in group if r['status'] != 'INDETERMINATE']
        paired = [r for r in solved if reference[r['instance']]['status'] != 'INDETERMINATE']
        # ratio > 1: fewer conflicts than First-UIP.
        ratios = [reference[r['instance']]['conflicts'] / r['conflicts']
                  for r in paired if r['conflicts'] > 0 and reference[r['instance']]['conflicts'] > 0]
        diffs = [par2(reference[r['instance']]) - par2(r) for r in group]  # > 0: better than First-UIP
        cuts = sum(r['first_uip'] + r['last_uip'] + r['all_uip'] for r in group)
        summary.append(dict(
            mode=mode, table=source, instances=len(group), solved=len(solved),
            solved_ratio=len(solved) / len(group),
            sat=sum(r['status'] == 'SAT' for r in group),
            unsat=sum(r['status'] == 'UNSAT' for r in group),
            indeterminate=sum(r['status'] == 'INDETERMINATE' for r in group),
            mean_solve_wall_seconds=statistics.mean(r['solve_wall_seconds'] for r in group),
            mean_solve_cpu_seconds=statistics.mean(r['solve_cpu_seconds'] for r in group),
            mean_solved_conflicts=statistics.mean(r['conflicts'] for r in solved) if solved else '',
            par2_conflicts=statistics.mean(par2(r) for r in group),
            paired_solved=len(paired), ratio_instances=len(ratios),
            median_conflict_ratio=statistics.median(ratios) if ratios else '',
            geomean_conflict_ratio=statistics.geometric_mean(ratios) if ratios else '',
            wins=sum(d > 0 for d in diffs), losses=sum(d < 0 for d in diffs),
            ties=sum(d == 0 for d in diffs),
            wilcoxon_p=wilcoxon_p(diffs) if mode != 'first_uip' else '',
            last_uip_fraction=sum(r['last_uip'] for r in group) / cuts if cuts else '',
            all_uip_fraction=sum(r['all_uip'] for r in group) / cuts if cuts else '',
            all_uip_removed_per_conflict=(sum(r['all_uip_removed'] for r in group) /
                                          sum(r['conflicts'] for r in group))))
    with (out / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f'Results: {out}')


if __name__ == '__main__':
    main()
