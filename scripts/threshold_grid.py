#!/usr/bin/env python3
"""Grid over the state thresholds (depth, LBD): does the state definition matter?

Any frozen Q-table is one of the 3^4 = 81 deterministic policies (2^4 = 16 with
--actions 2), so for each threshold pair this script measures the best policy
the state allows, without training noise:

  1. val       all policies on BENCH/val, per solver seed   -> OUT/val/dD_lL/solver_seed_K
  2. select    best policy on val (mean PAR-2 over seeds)   -> OUT/selected/dD_lL.txt
  3. test      the selected policy + baselines on BENCH/test (and --extra-test)
                                                            -> OUT/test/<set>/dD_lL/solver_seed_K
  4. report    paired comparison with First-UIP and all-UIP -> OUT/report.md, OUT/grid.csv

Pick the grid values from the depth / LBD quantiles of a trace
(scripts/analyze.py --traces), e.g. the quartiles. Relaunch with the same
arguments after an interruption: finished runs are skipped.
"""
import argparse
import csv
import math
import random
import shutil
import statistics as st
import subprocess
import sys
from collections import defaultdict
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


def fresh(directory):
    if (directory / 'summary.csv').exists():
        return False
    if directory.exists():
        shutil.rmtree(directory)
    tables = directory.parent / (directory.name + '_tables')
    if tables.exists():
        shutil.rmtree(tables)
    return True


def read(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def per_instance(dirs, budget):
    """mode -> instance -> list of PAR-2 conflicts over the given run directories."""
    out = defaultdict(lambda: defaultdict(list))
    for d in dirs:
        for r in read(d / 'episodes.csv'):
            c = int(r['conflicts']) if r['status'] in ('SAT', 'UNSAT') else 2 * budget
            out[r['mode']][Path(r['instance']).name].append(c)
    return out


def compare(a, b, nboot=4000):
    """PAR-2 change of A vs B in %, bootstrap 95% CI over instances, Wilcoxon p."""
    inst = sorted(set(a) & set(b))
    ma = [st.mean(a[i]) for i in inst]
    mb = [st.mean(b[i]) for i in inst]
    rng = random.Random(0)
    boots = sorted(sum(ma[i] for i in idx) / sum(mb[i] for i in idx) - 1
                   for idx in ([rng.randrange(len(inst)) for _ in inst] for _ in range(nboot)))
    p = wilcoxon_p([x - y for x, y in zip(ma, mb)])
    return (100 * (sum(ma) / sum(mb) - 1), 100 * boots[int(.025 * nboot)],
            100 * boots[int(.975 * nboot)], p if p != '' else math.nan)


def fmt(c):
    m, lo, hi, p = c
    return f'{m:+.1f} % [{lo:+.1f}, {hi:+.1f}], p={p:.2g}'


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--solver', required=True, type=Path)
    p.add_argument('--bench', required=True, type=Path, help='directory with val/ and test/')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--budget', type=int, required=True)
    p.add_argument('--depths', type=int, nargs='+', required=True)
    p.add_argument('--lbds', type=int, nargs='+', required=True)
    p.add_argument('--actions', type=int, choices=[2, 3], default=3)
    p.add_argument('--extra-test', type=Path, nargs='*', default=[])
    p.add_argument('--solver-seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    p.add_argument('--rnd-freq', type=float, default=0.01)
    p.add_argument('--jobs', type=int, default=8)
    a = p.parse_args()
    out, bench = a.out.resolve(), a.bench.resolve()
    common = ['--solver', a.solver.resolve(), '--budget', a.budget, '--rnd-freq', a.rnd_freq]
    pairs = [(d, l) for d in a.depths for l in a.lbds]
    n = a.actions

    def code(k):
        return ''.join('FLA'[k // n ** s % n] for s in range(4))

    # 1. every policy on val, for every threshold pair
    for d, l in pairs:
        for k in a.solver_seeds:
            run_dir = out / 'val' / f'd{d}_l{l}' / f'solver_seed_{k}'
            if fresh(run_dir):
                run([sys.executable, SCRIPTS / 'all_policies.py', '--actions', n, '--out', run_dir,
                     '--', *common, '--instances', bench / 'val', '--depth', d, '--lbd', l,
                     '--solver-seed', k, '--order-seed', k, '--jobs', a.jobs],
                    out / 'logs' / f'val_d{d}_l{l}_{k}.log')

    # 2. best policy on val for each pair
    selected = {}
    (out / 'selected').mkdir(parents=True, exist_ok=True)
    for d, l in pairs:
        scores = defaultdict(list)
        for k in a.solver_seeds:
            for r in read(out / 'val' / f'd{d}_l{l}' / f'solver_seed_{k}' / 'summary.csv'):
                scores[r['mode']].append(float(r['par2_conflicts']))
        val = {m: st.mean(v) for m, v in scores.items()}
        best = min((m for m in val if m.startswith('rl_')), key=val.get)
        k = int(best[3:]) - 1
        src = out / 'val' / f'd{d}_l{l}' / f'solver_seed_{a.solver_seeds[0]}_tables' / f'policy_{k:02d}.txt'
        table = out / 'selected' / f'd{d}_l{l}.txt'
        shutil.copyfile(src, table)
        selected[(d, l)] = dict(code=code(k), table=table, val=val[best], val_first=val['first_uip'],
                                val_all=val['all_uip'])
        print(f'd={d} l={l}: best on val {code(k)} ({val[best]:.0f}; First-UIP '
              f'{val["first_uip"]:.0f}, all-UIP {val["all_uip"]:.0f})', flush=True)

    # 3. selected policies on test
    test_sets = [('test', bench / 'test')] + [(t.name, t.resolve()) for t in a.extra_test]
    for name, instances in test_sets:
        for (d, l), s in selected.items():
            for k in a.solver_seeds:
                run_dir = out / 'test' / name / f'd{d}_l{l}' / f'solver_seed_{k}'
                if fresh(run_dir):
                    run([sys.executable, SCRIPTS / 'run_experiments.py', *common,
                         '--instances', instances, '--out', run_dir, '--depth', d, '--lbd', l,
                         '--solver-seed', k, '--order-seed', k, '--jobs', a.jobs,
                         '--tables', s['table']], out / 'logs' / f'test_{name}_d{d}_l{l}_{k}.log')

    # 4. report
    rows = []
    lines = [f'# Threshold grid: {bench.name}', '',
             f'budget={a.budget} actions={n} rnd-freq={a.rnd_freq} solver seeds={a.solver_seeds}',
             '', 'For each (depth, LBD) threshold pair: best of the '
             f'{n ** 4} deterministic policies on val (action per state: shallow/low, '
             'shallow/high, deep/low, deep/high LBD; F First, L Last, A all-UIP), then the same '
             'policy on test. Mean PAR-2 over solver seeds; paired changes over per-instance '
             'means (negative = fewer conflicts), bootstrap 95 % CI, Wilcoxon p.', '']
    for name, _ in test_sets:
        lines += [f'## Test: {name}', '',
                  '| depth | LBD | policy | val PAR-2 (First / all-UIP) | test PAR-2 | '
                  'vs First-UIP | vs all-UIP |', '|---|---|---|---|---|---|---|']
        for (d, l), s in selected.items():
            dirs = [out / 'test' / name / f'd{d}_l{l}' / f'solver_seed_{k}' for k in a.solver_seeds]
            m = per_instance(dirs, a.budget)
            pol = m['rl_001']
            par2 = st.mean(st.mean(v) for v in pol.values())
            vf, va = compare(pol, m['first_uip']), compare(pol, m['all_uip'])
            lines.append(f'| {d} | {l} | {s["code"]} | {s["val"]:.0f} ({s["val_first"]:.0f} / '
                         f'{s["val_all"]:.0f}) | {par2:.0f} | {fmt(vf)} | {fmt(va)} |')
            rows.append(dict(set=name, depth=d, lbd=l, policy=s['code'], val_par2=s['val'],
                             val_first_uip=s['val_first'], val_all_uip=s['val_all'],
                             test_par2=par2, vs_first_pct=vf[0], vs_first_lo=vf[1],
                             vs_first_hi=vf[2], vs_first_p=vf[3], vs_all_pct=va[0],
                             vs_all_lo=va[1], vs_all_hi=va[2], vs_all_p=va[3]))
        base = per_instance([out / 'test' / name / f'd{pairs[0][0]}_l{pairs[0][1]}' /
                             f'solver_seed_{k}' for k in a.solver_seeds], a.budget)
        lines += ['', f'all-UIP vs First-UIP on {name}: '
                  f'{fmt(compare(base["all_uip"], base["first_uip"]))}', '']
    with (out / 'grid.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / 'report.md').write_text('\n'.join(lines))
    print(f'Report: {out / "report.md"}')


if __name__ == '__main__':
    main()
