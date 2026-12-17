"""Fig. 9 from hitandrun_results.json.

Usage: python plots/hitandrun.py [outdir] [--titles]
"""
import json, sys, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

args = [a for a in sys.argv[1:] if not a.startswith('--')]
out = args[0] if args else 'results'
TITLES = '--titles' in sys.argv  # figure numbers go in the LaTeX captions by default
r = json.load(open(os.path.join(out, 'hitandrun_results.json')))['rows']
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
Ds = sorted({x['D'] for x in r})
get = lambda pol, Ls, key: [next(x[key] for x in r if x['D'] == D and x['policy'] == pol and x['Ls'] == Ls) for D in Ds]

fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.3))
ax = axs[0]
ax.plot(Ds, get('P0', 0, 'undefended_peak'), 'k--', label='No defence (b·σ_L·D)')
ax.plot(Ds, get('P1', 37, 'peak_med'), 'o-', c='#aec7e8', label='P1 agent-gated, L_s = 37 s')
ax.plot(Ds, get('P1', 196, 'peak_med'), 'o-', c='#1f77b4', label='P1 agent-gated, L_s = 196 s')
ax.plot(Ds, get('P0', 0, 'peak_med'), 's-', c='#2ca02c', label='P0 / P0+auto / P3 (contain at fast alarm)')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Burst half-length D (s); burst lasts 2D')
ax.set_ylabel('Median peak level-reading error (m)')
ax.set_title('(a) Damage a hit-and-run attacker can do', fontsize=10); ax.legend(frameon=False, fontsize=8)

ax = axs[1]
for pol, Ls, c, m, lab in [('P0', 0, '#d62728', 's', 'P0 (operator reset after 10 min)'),
                           ('P0+auto', 0, '#2ca02c', 's', 'P0+auto (fast-loop re-check every 30 s)'),
                           ('P1', 196, '#1f77b4', 'o', 'P1, L_s = 196 s, no re-check'),
                           ('P1+recheck', 196, '#17becf', 'o', 'P1 + re-check, L_s = 196 s'),
                           ('P3+recheck', 196, '#9467bd', '^', 'P3 + re-check, L_s = 196 s')]:
    ax.plot(Ds, get(pol, Ls, 'healthy_min'), m + '-', c=c, label=lab)
ax.set_xscale('log'); ax.set_xlabel('Burst half-length D (s)')
ax.set_ylabel('Healthy-device minutes contained (per burst)')
ax.set_title('(b) Cost of stale / lingering containment', fontsize=10); ax.legend(frameon=False, fontsize=8)
if TITLES:
    fig.suptitle('Fig. 9  Hit-and-run attacker (stealth ramp up and down, adaptive CSI, b = 2)', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(out, 'fig09_hit_and_run.png'), dpi=180); plt.close(fig)

