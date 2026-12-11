#!/usr/bin/env python3
"""Paired statistics for study.py results: per-instance PAR-2 averaged over solver
seeds, bootstrap 95% CI of the PAR-2 change, Wilcoxon, and val/test rank
correlation of the 81 static policies.

Usage: python3 scripts/paired_stats.py [results_dir]   (default: results)
"""
import csv, sys, math, random, statistics as st
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_experiments import wilcoxon_p
R = Path(sys.argv[1] if len(sys.argv) > 1 else 'results'); B = 30000
def code(k, n=3): return ''.join('FLA'[k // n**s % n] for s in range(4))
def load(d):
    """mode -> instance -> list of PAR-2 conflicts (over solver seeds)"""
    out = defaultdict(lambda: defaultdict(list))
    for f in sorted(Path(d).glob('solver_seed_*/episodes.csv')):
        for r in csv.DictReader(open(f)):
            c = int(r['conflicts']) if r['status'] in ('SAT', 'UNSAT') else 2 * B
            out[r['mode']][Path(r['instance']).name].append(c)
    return out
def par2(m): return st.mean(st.mean(v) for v in m.values())
def compare(a, b, label, nboot=4000):
    inst = sorted(set(a) & set(b))
    ma = [st.mean(a[i]) for i in inst]; mb = [st.mean(b[i]) for i in inst]
    diff = [x - y for x, y in zip(ma, mb)]
    rel = (sum(ma) - sum(mb)) / sum(mb)
    rng = random.Random(0); boots = []
    for _ in range(nboot):
        idx = [rng.randrange(len(inst)) for _ in inst]
        boots.append(sum(ma[i] for i in idx) / sum(mb[i] for i in idx) - 1)
    boots.sort()
    geo = math.exp(st.mean(math.log(y / x) for x, y in zip(ma, mb)))
    p = wilcoxon_p(diff)
    print(f'  {label:28s} PAR2 {sum(ma)/len(ma):8.0f} vs {sum(mb)/len(mb):8.0f}  diff {rel*100:+5.1f}% '
          f'[IC95 {boots[int(.025*nboot)]*100:+5.1f}, {boots[int(.975*nboot)]*100:+5.1f}]  geo {geo:.3f}  wilcoxon p={p:.3g}')
def spearman(x, y):
    def rk(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); r = [0]*len(v)
        for j, i in enumerate(o): r[i] = j
        return r
    a, b = rk(x), rk(y); n = len(a)
    return 1 - 6 * sum((p - q)**2 for p, q in zip(a, b)) / (n * (n*n - 1))
for study, extra in [('study_hard', []), ('study_flat', ['flat200-479'])]:
    print(f'\n===== {study}')
    pv, pt = load(R/study/'policies/val'), load(R/study/'policies/test')
    keys = [f'rl_{k+1:03d}' for k in range(81)]
    v = [par2(pv[k]) for k in keys]; t = [par2(pt[k]) for k in keys]
    print(f'  81 policies: Spearman(val, test) = {spearman(v, t):.2f}')
    order = sorted(range(81), key=lambda i: v[i])
    print('  rang test des 5 meilleures sur val:', [(code(i), sorted(range(81), key=lambda j: t[j]).index(i) + 1) for i in order[:5]])
    fu = pt['first_uip']; best = keys[order[0]]
    print('  -- test (moyenne par instance sur 5 graines), contre First-UIP:')
    compare(pt['all_uip'], fu, 'all-UIP')
    compare(pt['last_uip'], fu, 'Last-UIP')
    compare(pt[best], fu, f'meilleure sur val ({code(order[0])})')
    compare(pt[best], pt['all_uip'], f'{code(order[0])} vs all-UIP')
    for name in ['test'] + extra:
        tt = load(R/study/'test'/name)
        rl = defaultdict(list)
        for m, d in tt.items():
            if m.startswith('rl'):
                for i, c in d.items(): rl[i] += c
        print(f'  -- RL final (5 tables x 5 graines) sur {name}:')
        compare(rl, tt['first_uip'], 'RL vs First-UIP')
        compare(rl, tt['all_uip'], 'RL vs all-UIP')
        if name != 'test':
            compare(tt['all_uip'], tt['first_uip'], 'all-UIP vs First-UIP')
            compare(tt['last_uip'], tt['first_uip'], 'Last-UIP vs First-UIP')
