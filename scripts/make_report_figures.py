#!/usr/bin/env python3
"""Figures of the project report, from the results of scripts/study.py.

Usage: python3 scripts/make_report_figures.py RESULTS_DIR FIGURES_DIR
(needs matplotlib). RESULTS_DIR holds study_hard/ and study_flat/.
"""
import csv
import math
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
B = 30000
STUDIES = {'study_hard': '3-SAT aléatoire', 'study_flat': 'Coloration (générée)'}
COL = {'First-UIP': '#4c72b0', 'Last-UIP': '#c44e52', 'all-UIP': '#55a868',
       'RL': '#8172b2', 'statique (val)': '#dd8452'}
ACT = 'FLA'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 200, 'savefig.bbox': 'tight'})


def code(k, n=3):
    return ''.join(ACT[k // n ** s % n] for s in range(4))


def load(d):
    out = defaultdict(lambda: defaultdict(list))
    for f in sorted(Path(d).glob('solver_seed_*/episodes.csv')):
        for r in csv.DictReader(open(f)):
            c = int(r['conflicts']) if r['status'] in ('SAT', 'UNSAT') else 2 * B
            out[r['mode']][Path(r['instance']).name].append(c)
    return out


def pool_rl(d):
    rl = defaultdict(list)
    for m, v in d.items():
        if m.startswith('rl'):
            for i, c in v.items():
                rl[i] += c
    return rl


def par2(m):
    return st.mean(st.mean(v) for v in m.values())


def rel_ci(a, b, nboot=4000):
    inst = sorted(set(a) & set(b))
    ma = [st.mean(a[i]) for i in inst]
    mb = [st.mean(b[i]) for i in inst]
    rng = random.Random(0)
    boots = sorted(sum(ma[i] for i in idx) / sum(mb[i] for i in idx) - 1
                   for idx in ([rng.randrange(len(inst)) for _ in inst] for _ in range(nboot)))
    return 100 * (sum(ma) / sum(mb) - 1), 100 * boots[int(.025 * nboot)], 100 * boots[int(.975 * nboot)]


def policy_scores(study):
    keys = [f'rl_{k + 1:03d}' for k in range(81)]
    pv, pt = load(R / study / 'policies/val'), load(R / study / 'policies/test')
    return pv, pt, [par2(pv[k]) for k in keys], [par2(pt[k]) for k in keys]


data = {}
for s in STUDIES:
    pv, pt, v, t = policy_scores(s)
    best = min(range(81), key=lambda i: v[i])
    data[s] = dict(pv=pv, pt=pt, v=v, t=t, best=best, test=load(R / s / 'test/test'))
sat = load(R / 'study_flat/test/flat200-479')

# 1. Forest plot: PAR-2 change vs First-UIP, with bootstrap 95% CI.
rows = []
for s, name in STUDIES.items():
    d = data[s]
    fu = d['test']['first_uip']
    rows.append((name, 'Last-UIP', rel_ci(d['test']['last_uip'], fu)))
    rows.append((name, 'all-UIP', rel_ci(d['test']['all_uip'], fu)))
    rows.append((name, 'statique (val)', rel_ci(d['pt'][f'rl_{d["best"] + 1:03d}'], d['pt']['first_uip'])))
    rows.append((name, 'RL', rel_ci(pool_rl(d['test']), fu)))
for lab in ['Last-UIP', 'all-UIP', 'RL']:
    key = {'Last-UIP': 'last_uip', 'all-UIP': 'all_uip'}.get(lab)
    rows.append(('SATLIB flat200', lab, rel_ci(sat[key] if key else pool_rl(sat), sat['first_uip'])))
fig, ax = plt.subplots(figsize=(6.2, 3.6))
y, ticks, labels, prev = 0, [], [], None
for grp, lab, (m, lo, hi) in rows:
    if prev is not None and grp != prev:
        y += 0.8
    ax.errorbar(m, -y, xerr=[[m - lo], [hi - m]], fmt='o', color=COL[lab], capsize=3, ms=5)
    ticks.append(-y)
    labels.append(f'{grp} — {lab}')
    prev = grp
    y += 1
ax.axvline(0, color='k', lw=0.8)
ax.set_yticks(ticks, labels)
ax.set_xlabel('Variation du PAR-2 par rapport à First-UIP (%)   ← mieux | pire →')
fig.savefig(OUT / 'forest.png')
plt.close(fig)

# 2. Cactus plots: instances solved vs conflicts (pooled over solver seeds).
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.7), sharey=False)
for ax, (s, name) in zip(axs, STUDIES.items()):
    d = data[s]['test']
    curves = {'First-UIP': d['first_uip'], 'Last-UIP': d['last_uip'],
              'all-UIP': d['all_uip'], 'RL': pool_rl(d)}
    for lab, m in curves.items():
        vals = sorted(c for v in m.values() for c in v if c <= B)
        nrep = len(next(iter(m.values())))
        ax.plot(vals, [(i + 1) / nrep for i in range(len(vals))], color=COL[lab], label=lab, lw=1.3)
    ax.set_xscale('log')
    ax.set_xlabel('Conflits')
    ax.set_title(name)
axs[0].set_ylabel('Instances résolues (moyenne)')
axs[0].legend(frameon=False, loc='upper left')
fig.tight_layout()
fig.savefig(OUT / 'cactus.png')
plt.close(fig)

# 3. Learning curves of the final runs.
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.5))
for ax, (s, name) in zip(axs, STUDIES.items()):
    fu = st.mean(c for v in data[s]['test']['first_uip'].values() for c in v)
    for run in sorted((R / s / 'final').glob('seed_*')):
        per = defaultdict(list)
        for r in csv.DictReader(open(run / 'episodes.csv')):
            c = int(r['conflicts']) if r['status'] in ('SAT', 'UNSAT') else 2 * B
            per[int(r['epoch'])].append(c)
        ep = sorted(per)
        ax.plot(ep, [st.mean(per[e]) for e in ep], marker='.', lw=1, label=run.name.replace('seed_', 'graine '))
    ax.set_title(name)
    ax.set_xlabel('Epoch')
axs[0].set_ylabel('PAR-2 moyen (entraînement)')
axs[1].legend(frameon=False, fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(OUT / 'learning.png')
plt.close(fig)

# 4. Val vs test PAR-2 of the 81 static policies.
fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.0))
for ax, (s, name) in zip(axs, STUDIES.items()):
    d = data[s]
    nL = [code(k).count('L') for k in range(81)]
    sc = ax.scatter(d['v'], d['t'], c=nL, cmap='viridis', s=14)
    for k, lab, mk in [(0, 'First-UIP', 's'), (40, 'Last-UIP', 'X'), (80, 'all-UIP', 'D')]:
        ax.scatter(d['v'][k], d['t'][k], marker=mk, s=60, facecolor='none', edgecolor=COL[lab], lw=1.5, label=lab)
    b = d['best']
    ax.scatter(d['v'][b], d['t'][b], marker='*', s=120, color=COL['statique (val)'], label=f'meilleure sur val ({code(b)})')
    ax.set_xlabel('PAR-2 validation')
    ax.set_title(name)
axs[0].set_ylabel('PAR-2 test')
axs[0].legend(frameon=False, fontsize=7, loc='lower right')
axs[1].legend(frameon=False, fontsize=7, loc='lower right')
cb = fig.colorbar(sc, ax=axs, shrink=0.8)
cb.set_label('États avec Last-UIP')
fig.savefig(OUT / 'policies.png')
plt.close(fig)

# 5. Greedy action per state in the final Q-tables.
STATE = ['peu prof.\nLBD bas', 'peu prof.\nLBD haut', 'profond\nLBD bas', 'profond\nLBD haut']
cmap = matplotlib.colors.ListedColormap([COL['First-UIP'], COL['Last-UIP'], COL['all-UIP']])
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.4))
for ax, (s, name) in zip(axs, STUDIES.items()):
    grid, txt = [], []
    for run in sorted((R / s / 'final').glob('seed_*')):
        lines = (run / 'qtable.txt').read_text().split('\n')
        n = int(lines[0].split()[2])
        q = [float(x.split()[0]) for x in lines[1:] if x.strip()]
        row, trow = [], []
        for st_ in range(4):
            vals = q[st_ * n:(st_ + 1) * n]
            order = sorted(range(n), key=lambda a: -vals[a])
            row.append(order[0])
            trow.append(f'{ACT[order[0]]}\n{vals[order[0]] - vals[order[1]]:.1f}')
        grid.append(row)
        txt.append(trow)
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=2, aspect='auto')
    for i, trow in enumerate(txt):
        for j, t_ in enumerate(trow):
            ax.text(j, i, t_, ha='center', va='center', color='white', fontsize=7)
    ax.set_xticks(range(4), STATE, fontsize=7)
    ax.set_yticks(range(len(grid)), [f'graine {101 + i}' for i in range(len(grid))], fontsize=7)
    ax.set_title(name)
fig.tight_layout()
fig.savefig(OUT / 'qtables.png')
plt.close(fig)

# 6. Hyperparameter search: val PAR-2 of every (configuration, epoch).
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.5))
for ax, (s, name) in zip(axs, STUDIES.items()):
    rows = list(csv.DictReader(open(R / s / 'sweep/val_ranking.csv')))
    rel = [100 * (float(r['mean_par2_conflicts']) / float(r['first_uip_par2_conflicts']) - 1) for r in rows]
    ax.hist(rel, bins=30, color='#999999')
    ax.axvline(0, color=COL['First-UIP'], lw=1.2, label='First-UIP (val)')
    ax.axvline(min(rel), color=COL['statique (val)'], ls='--', label='retenue (val)')
    test_rl = rel_ci(pool_rl(data[s]['test']), data[s]['test']['first_uip'])[0]
    ax.axvline(test_rl, color=COL['RL'], lw=1.5, label='retenue, sur test')
    ax.set_xlabel('PAR-2 vs First-UIP (%)')
    ax.set_title(name)
axs[0].set_ylabel('Nb. (config., epoch)')
axs[0].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(OUT / 'sweep.png')
plt.close(fig)

# 7. Threshold grid (scripts/threshold_grid.py): best static policy per (depth, LBD) pair.
GRIDS = {'grid_hard': '3-SAT aléatoire', 'grid_flat': 'Coloration (générée)'}
if all((R / g / 'grid.csv').exists() for g in GRIDS):
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 5.0), layout='constrained')
    norm = matplotlib.colors.TwoSlopeNorm(vmin=-15, vcenter=0, vmax=15)
    for row, (g, name) in zip(axs, GRIDS.items()):
        rows = [r for r in csv.DictReader(open(R / g / 'grid.csv')) if r['set'] == 'test']
        depths = sorted({int(r['depth']) for r in rows})
        lbds = sorted({int(r['lbd']) for r in rows})
        cell = {(int(r['depth']), int(r['lbd'])): r for r in rows}
        for ax, (title, value) in zip(row, [
                ('validation', lambda r: 100 * (float(r['val_par2']) / float(r['val_all_uip']) - 1)),
                ('test', lambda r: float(r['vs_all_pct']))]):
            grid = [[value(cell[(d, l)]) for l in lbds] for d in depths]
            im = ax.imshow(grid, cmap='RdBu_r', norm=norm, aspect='auto')
            for i, d in enumerate(depths):
                for j, l in enumerate(lbds):
                    r = cell[(d, l)]
                    star = '*' if title == 'test' and float(r['vs_all_p']) < 0.05 else ''
                    ax.text(j, i, f"{r['policy']}\n{grid[i][j]:+.1f}{star}", ha='center',
                            va='center', fontsize=7,
                            color='white' if abs(grid[i][j]) > 9 else 'black')
            ax.set_xticks(range(len(lbds)), lbds)
            ax.set_yticks(range(len(depths)), depths)
            if g == 'grid_flat':
                ax.set_xlabel('seuil LBD')
            if title == 'validation':
                ax.set_ylabel('seuil profondeur')
            ax.set_title(f'{name} — {title}', fontsize=8)
    cb = fig.colorbar(im, ax=axs, shrink=0.7)
    cb.set_label('PAR-2 vs all-UIP (%)')
    fig.savefig(OUT / 'thresholds.png')
    plt.close(fig)

# Numbers for the text: CPU time per 1000 conflicts.
for s, name in STUDIES.items():
    acc = defaultdict(lambda: [0.0, 0])
    for f in (R / s / 'test/test').glob('solver_seed_*/episodes.csv'):
        for r in csv.DictReader(open(f)):
            m = 'rl' if r['mode'].startswith('rl') else r['mode']
            acc[m][0] += float(r['solve_cpu_seconds'])
            acc[m][1] += int(r['conflicts'])
    print(name, {m: round(1e6 * a / c, 2) for m, (a, c) in acc.items()}, 'µs CPU / conflit')
print('figures in', OUT)
