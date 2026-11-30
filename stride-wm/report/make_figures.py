"""Figures for the final report, made from the saved results (nothing is re-run).

Run from stride-wm/:  .venv/bin/python report/make_figures.py
Writes report/fig_compounding.png and report/fig_planning.png. Figure 2 of the report is
results_a100_3/fig_e1_e4_depth.png, made by scripts/report.py.
"""
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
plt.rcParams.update({'font.family': 'Arial', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 9.5, 'axes.titleweight': 'bold', 'legend.frameon': False})
BLUES = {1: '#9ecae1', 2: '#6baed6', 4: '#3182bd', 8: '#08519c'}

# ---- Figure 3: where the stride advantage comes from
c = pd.read_csv(ROOT / 'results_a100' / 'compounding.csv')
c['variant'] = c['variant'].fillna('')
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={'width_ratios': [1.25, 1]})
for k in (1, 2, 4, 8):
    for var, ls in (('', '-'), (f'-u{16 // k}', '--')):
        d = c[(c.k == k) & (c.variant == var) & (c.arch == 'chunk')]
        if d.empty:
            continue
        m = d.groupby('depth')['total'].mean()
        m = m[m.index % k == 0]
        a.plot(m.index, m.values, ls, color=BLUES[k], lw=1.8, label=f'k={k}' if ls == '-' else None)
a.plot([], [], 'k-', lw=1.2, label='trained on one k-step')
a.plot([], [], 'k--', lw=1.2, label='trained on 16 chained steps')
a.set_xlabel('rollout depth (environment steps)')
a.set_ylabel('latent MSE')
a.set_title('(a) Open-loop error, default vs equal-span training')
a.legend(fontsize=7, ncol=2, loc='upper left')
a.set_xlim(0, 41)

d40 = c[(c.depth == 40) & (c.variant == '') & (c.arch == 'chunk')].groupby('k')[['fresh', 'propagated']].mean()
ks = [1, 2, 4, 8]
x = range(len(ks))
b.bar(x, d40.loc[ks, 'fresh'], color='#bdbdbd', label='fresh error of the last call')
b.bar(x, d40.loc[ks, 'propagated'], bottom=d40.loc[ks, 'fresh'], color='#3182bd', label='error carried in from earlier calls')
b.set_xticks(list(x), [f'k={k}\n({40 // k} calls)' for k in ks])
b.set_ylabel('latent MSE at 40 steps')
b.set_title('(b) Error at 40 steps, split by source')
b.legend(fontsize=7.5, loc='upper right')
fig.tight_layout()
fig.savefig(OUT / 'fig_compounding.png', dpi=220)
plt.close(fig)

# ---- Figure 4: planning success at a 40-step goal, with Wilson 95% intervals
rows = [json.loads(l) for l in open(ROOT / 'results_a100_3' / 'plan.jsonl')]
rows = [r for r in rows if r['offset'] == 40 and r['horizon'] == 40 and r['samples'] == 100]


def pick(f):
    v = [r for r in rows if f(r)]
    return sum(r['success'] for r in v), len(v)


def wilson(s, n, z=1.96):
    p, den = s / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / den, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (mid - half), 100 * (mid + half)


GRAY, SIM, LEARN = '#969696', '#3182bd', '#e6550d'
items = [
    ('Expert replay (pipeline check)', pick(lambda r: r['arch'] == 'replay'), GRAY),
    ('Simulator + true cube distance', pick(lambda r: r['arch'] == 'oracle' and r['cost'] == 'true_cube'), SIM),
    ('Simulator + refit probe cost', pick(lambda r: r['arch'] == 'oracle' and r['cost'] == 'probe_cube_rand'), SIM),
    ('Simulator + original probe cost', pick(lambda r: r['arch'] == 'oracle' and r['cost'] == 'probe_cube'), SIM),
    ('Simulator + latent MSE cost', pick(lambda r: r['arch'] == 'oracle' and r['cost'] == 'latent'), SIM),
] + [
    (f'Learned k={k} + refit probe cost',
     pick(lambda r, k=k: r['arch'] == 'chunk' and r['k'] == k and r.get('variant', '') == '' and r['cost'] == 'probe_cube_rand'),
     LEARN) for k in (1, 2, 4, 8)
] + [('Random actions (chance)', pick(lambda r: r['arch'] == 'random'), GRAY)]

fig, ax = plt.subplots(figsize=(7.2, 3.3))
for i, (name, (s, n), col) in enumerate(items):
    y = len(items) - 1 - i
    lo, hi = wilson(s, n)
    ax.barh(y, 100 * s / n, color=col, height=0.62)
    ax.plot([lo, hi], [y, y], color='k', lw=1)
    ax.text(hi + 1.5, y, f'{s}/{n}', va='center', fontsize=8)
ax.set_yticks(range(len(items)), [it[0] for it in items][::-1])
ax.set_xlim(0, 105)
ax.set_xlabel('success rate (%), cube within 4 cm of its goal; bars show 95% Wilson intervals')
ax.axvline(100 * items[-1][1][0] / items[-1][1][1], color=GRAY, ls=':', lw=1)
fig.tight_layout()
fig.savefig(OUT / 'fig_planning.png', dpi=220)
plt.close(fig)
print('wrote', OUT / 'fig_compounding.png', OUT / 'fig_planning.png')
