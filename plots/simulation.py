"""Figs. 1-4 from results.json.

Usage: python plots/simulation.py [outdir] [--titles]
"""
import json, sys, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

args = [a for a in sys.argv[1:] if not a.startswith('--')]
out = args[0] if args else 'results'
TITLES = '--titles' in sys.argv  # figure numbers go in the LaTeX captions by default
r = json.load(open(os.path.join(out, 'results.json')))
LAB = dict(csi='CSI only', proc='Process only', fused='Fused (Fisher)', minp='Fused (min-p)')
COL = dict(csi='#1f77b4', proc='#ff7f0e', fused='#2ca02c', minp='#9467bd')
DETS = ['csi', 'proc', 'fused', 'minp']
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

# Fig. 1
e1 = {k: v for k, v in r['e1'].items() if not k.startswith('_')}
fig, ax = plt.subplots(figsize=(10, 4.2))
x = np.arange(len(e1)); w = 0.2
for i, d in enumerate(DETS):
    m = [e1[a][d]['tpr'][0] for a in e1]; s = [e1[a][d]['tpr'][1] for a in e1]
    ax.bar(x + (i - 1.5) * w, m, w, yerr=s, capsize=2, label=LAB[d], color=COL[d])
ax.axhline(0.01, ls=':', c='k', lw=1)
ax.set_xticks(x); ax.set_xticklabels([a.replace(' (', '\n(') for a in e1], fontsize=9)
ax.set_ylabel('Per-packet detection rate at 1 % target FPR'); ax.set_ylim(0, 1.05)
ax.legend(ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.15), frameon=False)
if TITLES:
    ax.set_title('Fig. 1  Detection by attack class (mean ± sd over 10 seeds)', y=1.15, fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(out, 'fig01_attack_classes.png'), dpi=180); plt.close(fig)

# Fig. 2
e2 = r['e2']; nobs, spe, bg = e2['nobs'], e2['spe'], e2['bgrid']
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
i = spe.index(0.25)
M = np.array(e2['tpr']['fused'][i])            # (nobs, b)
im = axs[0].imshow(M.T, origin='lower', aspect='auto', cmap='viridis', vmin=0, vmax=1)
axs[0].set_xticks(range(len(nobs))); axs[0].set_xticklabels(nobs)
axs[0].set_yticks(range(len(bg))); axs[0].set_yticklabels(bg)
axs[0].set_xlabel('Attacker CSI log size  n_obs'); axs[0].set_ylabel('Stealth bias b (residual-σ units)')
axs[0].set_title('(a) Fused detection rate, σ_pe = 0.25', fontsize=10)
for a in range(len(nobs)):
    for b_ in range(len(bg)):
        axs[0].text(a, b_, f'{M[a, b_]:.2f}', ha='center', va='center', fontsize=7,
                    color='w' if M[a, b_] < 0.6 else 'k')
fig.colorbar(im, ax=axs[0], fraction=0.046)
j = nobs.index(300)
for d in ['proc', 'fused', 'minp']:
    y = [e2['b_star'][d][ii][j] for ii in range(len(spe))]
    axs[1].plot(spe, y, 'o-', c=COL[d], label=LAB[d])
axs[1].set_xlabel('Attacker pre-equalisation error σ_pe (per-feature-std units)')
axs[1].set_ylabel('Max undetected bias b*  (detection ≤ 10 %)')
axs[1].set_title('(b) Evasion frontier, n_obs = 300', fontsize=10); axs[1].legend(frameon=False)
axs[1].set_ylim(0, 2)
if TITLES:
    fig.suptitle('Fig. 2  What a double-forging attacker can get away with', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(out, 'fig02_evasion_frontier.png'), dpi=180); plt.close(fig)

# Fig. 3
e3 = r['e3']; dg = np.array(e3['dgrid'])
fig, ax = plt.subplots(figsize=(7.5, 4))
for d in DETS:
    ax.errorbar(dg, e3['tpr'][d], yerr=e3['tpr_sd'][d], fmt='o-', c=COL[d], label=LAB[d], capsize=2, ms=4)
ax.set_xscale('log'); ax.set_xlabel('Attacker–victim distance d (m); λ = 0.33 m at 915 MHz')
ax.set_ylabel('Detection rate (stealth bias b = 1.5σ)'); ax.set_ylim(0, 1.05)
ax2 = ax.twinx(); dd = np.logspace(-2, 1.7, 600)
from scipy.special import j0
ax2.plot(dd, np.abs(j0(2 * np.pi * dd / 0.3277)), c='gray', lw=0.8, alpha=0.6)
ax2.set_ylabel('|ρ(d)| = |J0(2πd/λ)|  (gray)', color='gray'); ax2.set_ylim(0, 1.05)
ax2.spines['right'].set_visible(True)
ax.legend(frameon=False, loc='center right'); ax.set_title('Fig. 3  Proximity attacker (no CSI learning)', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(out, 'fig03_proximity.png'), dpi=180); plt.close(fig)

# Fig. 4
e4, e5 = r['e4'], r['e5']
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
for k, d in enumerate(DETS):
    axs[0].plot(e4['drifts'], [100 * row[k] for row in e4['fpr']], 'o-', c=COL[d], label=LAB[d])
axs[0].axhline(1, ls=':', c='k', lw=1)
axs[0].set_xlabel('Environment drift δ over test period'); axs[0].set_ylabel('Benign false-alarm rate (%)')
axs[0].set_title('(a) Conformal validity under drift (target 1 %)', fontsize=10); axs[0].legend(frameon=False)
for k, d in enumerate(DETS):
    axs[1].plot(e5['kds'], [row[k] for row in e5['A3']], 'o-', c=COL[d], label=LAB[d])
axs[1].set_xlabel('Dynamic share of scatter power κ_dyn'); axs[1].set_ylabel('Detection of stealth forgery (A3)')
axs[1].set_ylim(0, 1.05); axs[1].set_title('(b) Sensitivity to a busier RF environment', fontsize=10)
if TITLES:
    fig.suptitle('Fig. 4  Robustness checks', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(out, 'fig04_robustness.png'), dpi=180); plt.close(fig)
print('figures written')
