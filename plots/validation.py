#!/usr/bin/env python3
"""Figs. 5 and 6 from the validation results.

Usage: python plots/validation.py <outdir>
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

S1, S2, S3, S4 = '#257de0', '#f47230', '#00b894', '#6a4ce2'
REF = '#666666'
TXT = '#191919'
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': '#999999', 'axes.labelcolor': TXT,
                     'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6',
                     'grid.linewidth': 0.6, 'lines.linewidth': 2, 'legend.frameon': False})

out = sys.argv[1]
csi = json.load(open(os.path.join(out, 'csi_results.json')))
hai = json.load(open(os.path.join(out, 'hai_results.json')))
sim = json.load(open(os.path.join(out, 'sim_reference.json')))

# Fig. 5: CSI fingerprint on measured CSI
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
for area, col, lab in (('meeting_LOS', S1, 'Meeting room (LOS)'), ('lab_NLOS', S2, 'Lab (NLOS)')):
    d = csi['areas'][area]['1ant_29feat']['tpr_vs_distance']
    ax[0].plot(d['dist_m_assumed'], np.array(d['tpr']) * 100, '-o', color=col, ms=4, label=lab)
ax[0].axhline(1, color=REF, lw=1, ls=':')
ax[0].text(2.75, 3, '1 % target FPR', color=REF, ha='right', fontsize=7)
ax[0].set_ylim(0, 100)
ax[0].set_xlabel('Attacker-victim distance (m, 0.6 m grid assumed)')
ax[0].set_ylabel('CSI-only detection (%)')
ax[0].set_title('(a) Attacker radio at another location', fontsize=8, loc='left')
ax[0].legend(loc='center right')

spe = csi['areas']['meeting_LOS']['1ant_29feat']['learned_attacker']['sigma_pe']
n_idx = csi['areas']['meeting_LOS']['1ant_29feat']['learned_attacker']['n_obs'].index(300)
for area, col, lab in (('meeting_LOS', S1, 'Meeting room (measured)'), ('lab_NLOS', S2, 'Lab (measured)')):
    t = np.array(csi['areas'][area]['1ant_29feat']['learned_attacker']['tpr'])[:, n_idx]
    ax[1].plot(spe, t * 100, '-o', color=col, ms=4, label=lab)
ax[1].plot(sim['sigma_pe'], np.array(sim['csi_tpr_n300']) * 100, '--s', color=REF, ms=4, lw=1.5,
           label='Simulation (paper)')
ax[1].set_ylim(0, 100)
ax[1].set_xticks(spe)
ax[1].set_xlabel(r'Replica pre-equalisation error $\sigma_{pe}$ (feature SDs)')
ax[1].set_ylabel('CSI-only detection (%)')
ax[1].set_title(r'(b) Learned replica, $n_{obs}=300$', fontsize=8, loc='left')
ax[1].legend(loc='upper left')
fig.tight_layout()
fig.savefig(os.path.join(out, 'fig05_csi_measured.png'), dpi=300)
plt.close(fig)

# Fig. 6: process residuals on HAI
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
ib = hai['injected_bias']
bg = np.array(ib['bgrid'])
tpr = np.array(ib['tpr']) * 100
names = list(hai['devices'])
show = [('level_LIT01', S1, 'HAI level (mass balance)'), ('pressure_PIT01', S2, 'HAI pressure PIT01'),
        ('flow_FT03Z', S3, 'HAI flow FT03Z')]
for key, col, lab in show:
    ax[0].plot(bg, tpr[:, names.index(key)], '-', color=col, label=lab)
ax[0].plot(sim['bgrid'], np.array(sim['proc_tpr_vs_b_mean_over_devices']) * 100, '--', color=REF, lw=1.5,
           label='Simulation (paper)')
ax[0].axhline(10, color=REF, lw=1, ls=':')
ax[0].text(0.05, 12, '10 % (defines $b^*$)', color=REF, fontsize=7)
ax[0].set_xlabel(r'Stealth bias $b$ (residual $\sigma$)')
ax[0].set_ylabel('Process-only detection (%)')
ax[0].set_ylim(0, 100)
ax[0].set_title('(a) Injected bias on attack-free HAI data', fontsize=8, loc='left')
ax[0].legend(loc='upper left')

fp = hai['per_packet_fpr']
tr3 = np.array(fp['train3']) * 100
tst = np.array([fp['test_files_benign_rows'][k] for k in fp['test_files_benign_rows']]).mean(0) * 100
lbl = ['PIT01', 'PIT02', 'FT03Z', 'LIT01']
x = np.arange(4)
w = 0.38
b1 = ax[1].bar(x - w / 2 - 0.01, tr3, w, color=S1, label='Later normal days (train3)')
b2 = ax[1].bar(x + w / 2 + 0.01, tst, w, color=S2, label='Normal rows of attack files')
for bars in (b1, b2):
    for r in bars:
        v = r.get_height()
        ax[1].text(r.get_x() + r.get_width() / 2, v * 1.15, f'{v:.1f}', ha='center', fontsize=6.5, color=TXT)
ax[1].set_yscale('log')
ax[1].set_ylim(0.1, 2000)
ax[1].axhline(1, color=REF, lw=1, ls=':')
ax[1].set_xticks(x, lbl)
ax[1].set_ylabel('Per-packet false alarms (%)')
ax[1].set_title('(b) Benign false alarms, 1 % target', fontsize=8, loc='left')
ax[1].legend(loc='upper left', ncol=2, fontsize=7)
ax[1].grid(axis='x', visible=False)
fig.tight_layout()
fig.savefig(os.path.join(out, 'fig06_hai_residuals.png'), dpi=300)
plt.close(fig)
print('figures written')
