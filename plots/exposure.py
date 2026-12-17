"""Figs. 7 and 8 from exposure_results.json.

Usage: python plots/exposure.py [outdir] [--titles]
"""
import json, sys, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

args = [a for a in sys.argv[1:] if not a.startswith('--')]
out = args[0] if args else 'results'
TITLES = '--titles' in sys.argv  # figure numbers go in the LaTeX captions by default
r = json.load(open(os.path.join(out, 'exposure_results.json')))
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
COL = dict(csi='#1f77b4', proc='#ff7f0e', fused='#2ca02c', par='#d62728')
LAB = dict(csi='CSI CUSUM', proc='Process CUSUM', fused='Fisher-sum CUSUM', par='Parallel CUSUM (CSI ∪ process)')

# Fig. 7
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw=dict(width_ratios=[2.2, 1]))
atk = list(r['delays'].keys()); x = np.arange(len(atk)); w = 0.2
for i, d in enumerate(['csi', 'proc', 'fused', 'par']):
    med = [r['delays'][a][d]['med'] for a in atk]
    p90 = [r['delays'][a][d]['p90'] for a in atk]
    axs[0].bar(x + (i - 1.5) * w, med, w, color=COL[d], label=LAB[d],
               yerr=[np.zeros(len(atk)), np.maximum(np.array(p90) - np.array(med), 0)], capsize=1.5)
axs[0].set_yscale('log'); axs[0].axhline(1200, ls=':', c='k', lw=0.8)
axs[0].text(len(atk) - 0.5, 1300, 'not detected within 1200 s', ha='right', fontsize=8)
axs[0].set_xticks(x); axs[0].set_xticklabels([a.replace(' ', '\n', 1) for a in atk], fontsize=8)
axs[0].set_ylabel('Detection delay after onset (s), median / p90')
axs[0].set_title('(a) Delay at target ARL0 = 1 false alarm per hour per device', fontsize=10)
axs[0].legend(frameon=False, fontsize=8, loc='upper left', ncol=2)
st = r['stride']; ks = sorted(int(k) for k in st)
axs[1].errorbar(ks, [st[str(k)]['med'] for k in ks],
                yerr=[np.zeros(len(ks)), [st[str(k)]['p90'] - st[str(k)]['med'] for k in ks]],
                fmt='o-', c=COL['par'], capsize=2)
axs[1].set_xlabel('Acquisition stride (sample every s-th packet)'); axs[1].set_ylabel('Delay (s), median / p90')
axs[1].set_title('(b) Snapshot cadence, adaptive b = 3', fontsize=10)
if TITLES:
    fig.suptitle('Fig. 7  Sequential detection of double-forging attackers', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(out, 'fig07_sequential_delay.png'), dpi=180); plt.close(fig)

# Fig. 8
P = r['policies']
fig, ax = plt.subplots(figsize=(7.8, 4.8))
sty = {'P0 fast-autonomous': ('#d62728', 's'), 'P1 agent-gated': ('#1f77b4', 'o'), 'P3 hybrid': ('#2ca02c', '^')}
for pol, (c, m) in sty.items():
    pts = [p for p in P if p['policy'] == pol and p['a'] == 1.0]
    ax.plot([p['fc_min_per_hr'] for p in pts], [p['err_med'] for p in pts], m + '-', c=c, label=pol, ms=7)
    for p in pts:
        if p['Ls']:
            ax.annotate(f"{p['Ls']} s", (p['fc_min_per_hr'], p['err_med']), textcoords='offset points',
                        xytext=(5, 4), fontsize=7, color=c)
ax.set_yscale('log'); ax.set_xscale('log')
ax.set_xlabel('False-containment cost (healthy device-minutes contained per hour, per device)')
ax.set_ylabel('Median level-reading error at containment (m)')
ax.axhline(2.0, ls=':', c='gray'); ax.text(0.5, 2.1, 'tank setpoint scale (2 m)', fontsize=8, color='gray')
if TITLES:
    ax.set_title('Fig. 8  Exposure vs false-containment cost  (labels = slow-loop latency L_s; agent reliability 1.0)', fontsize=9)
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(out, 'fig08_policy_tradeoff.png'), dpi=180); plt.close(fig)
print('ok')
