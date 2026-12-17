#!/usr/bin/env python3
"""
Cross-layer detection of spoofed oilfield IoT field devices.

Fuses (i) physical-layer Channel State Information (CSI) fingerprints with
(ii) physics-based process-telemetry consistency checks, and measures how much
an adaptive attacker (one that forges BOTH layers) can evade.

Everything is computational; no field data is required.

Layers
------
CSI layer      : sub-GHz (915 MHz, 802.11ah-like, 16 MHz, K=16 subcarriers) multipath
                 channel = LOS + L scatterers (static metallic clutter + a dynamic part).
                 Sync-offset-invariant features -> per-device Gaussian fingerprint
                 (Mahalanobis score) enrolled on benign packets.
Process layer  : pump -> pipeline -> tank plant with transients (pump/valve/demand steps).
                 Leave-one-out physics residuals from an imperfect twin
                 (3 % parameter mismatch): static pressure-drop law, mass balance.
Fusion         : split-conformal p-values per layer, Fisher combination, threshold
                 calibrated at a target per-packet FPR on a held-out benign set.

Attackers (all impersonate field device k)
------------------------------------------
naive      : own radio channel, large random fabricated process bias.
replay     : own radio channel, replays process values from `lag` steps earlier.
stealth    : own radio channel, process bias b*sigma that sits below the process alarm gate.
adaptive   : learned CSI mimicry (Gaussian model from n_obs leaked CSI-feature logs,
             pre-equalisation error sigma_pe) + stealth process bias.
proximity  : physical attacker at distance d from victim (Bessel spatial correlation).
insider    : genuine (compromised) device: authentic CSI, forged process values.

Usage: python -m xlayer.sim [outdir]
"""
import json, os, sys, time
import numpy as np
from scipy.special import j0
from scipy.stats import rankdata

C = 3e8
FC = 915e6
LAM = C / FC
K = 16
DF = 1e6
FREQS = (np.arange(K) - K / 2) * DF

CFG = dict(D=4, L=8, k_db=3.0, tau_rms=200e-9, kd=0.15, rho_t=0.9,
           snr_db=np.array([28., 25., 22., 19.]),
           burn=300, n_enr=500, n_calA=2000, n_calB=2000, n_test=2000,
           fpr=0.01, lag=300, mismatch=0.03, alpha=0.1)


# Channel / CSI
def cplx(rng, shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def ar_gains(rng, var, T, rho):
    """Complex AR(1) gains, stationary variance `var` (D,L) -> (T,D,L)."""
    s = np.sqrt(var)
    w = cplx(rng, (T,) + var.shape)
    g = np.empty_like(w)
    g[0] = w[0] * s
    a = np.sqrt(1 - rho ** 2)
    for t in range(1, T):
        g[t] = rho * g[t - 1] + a * s * w[t]
    return g


def csi_from_gains(rng, g, tau, los, snr_db):
    """g:(T,D,L) path gains, tau:(D,L) excess delays -> noisy CSI (T,D,K)."""
    E = np.exp(-2j * np.pi * FREQS[None, None, :] * tau[:, :, None])      # (D,L,K)
    H = los + np.einsum('tdl,dlk->tdk', g, E)
    nv = 10 ** (-np.asarray(snr_db) / 10)
    return H + cplx(rng, H.shape) * np.sqrt(nv)[None, :, None]


def features(H):
    """Gain- and sync-offset-invariant features: log-magnitude shape (K-1) and
    adjacent-subcarrier phase differences with the mean slope removed (K-1)."""
    mag = 20 * np.log10(np.abs(H) + 1e-12)
    mag = mag - mag.mean(-1, keepdims=True)
    z = H[..., :-1] * np.conj(H[..., 1:])
    mu = np.angle(z.sum(-1, keepdims=True))
    ph = np.angle(z * np.exp(-1j * mu))
    return np.concatenate([mag[..., :-1], ph], -1)


def csi_fit(F, alpha):
    mu = F.mean(0)
    S = np.cov(F.T)
    p = len(mu)
    S = (1 - alpha) * S + alpha * np.trace(S) / p * np.eye(p)
    return mu, np.linalg.inv(S)


def csi_score(F, mu, Si):
    d = F - mu
    return np.einsum('...i,ij,...j->...', d, Si, d)


# Process plant + imperfect digital twin
PLANT = dict(Kq=10., tq=15., P0=2., Kp=6., Rp=0.01, Rl=0.02, A=500.)
SIGMA_MEAS = np.array([0.02, 0.02, 0.10, 0.004])   # P1, P2, q, L sensor noise


def simulate_plant(rng, T):
    p = PLANT
    u, v = 0.8, 0.9
    q = p['Kq'] * u * v
    L = 2.0
    dist = 0.0
    nu = nv_ = nd = 0
    Y = np.zeros((T, 4))
    dvec = np.zeros(T)
    for t in range(T):
        if t >= nu:
            u = rng.uniform(0.6, 1.0); nu = t + rng.integers(150, 500)
        if t >= nv_:
            v = rng.uniform(0.7, 1.0); nv_ = t + rng.integers(300, 900)
        if t >= nd:
            dist = rng.uniform(-2, 2); nd = t + rng.integers(200, 600)
        P1 = p['P0'] + p['Kp'] * u ** 2 - p['Rp'] * q ** 2
        P2 = P1 - p['Rl'] * q ** 2
        d = q + 2.0 * (L - 2.0) + dist
        Y[t] = np.array([P1, P2, q, L]) + SIGMA_MEAS * rng.standard_normal(4)
        dvec[t] = d
        L_next = L + (q - d) / p['A']
        q = q + (p['Kq'] * u * v - q) / p['tq']
        L = L_next
    return Y, dvec


def residuals(Y, d, Rl_hat, A_hat):
    """Leave-one-out twin residuals; column i corresponds to sensor/device i."""
    P1, P2, q, L = Y.T
    R = np.zeros_like(Y)
    R[:, 0] = P1 - (P2 + Rl_hat * q ** 2)
    R[:, 1] = P2 - (P1 - Rl_hat * q ** 2)
    R[:, 2] = q - np.sqrt(np.maximum(P1 - P2, 0) / Rl_hat)
    R[1:, 3] = (L[1:] - L[:-1]) - (q[:-1] - d[:-1]) / A_hat
    return R


# Conformal helpers
def pvals(s, cal):
    cal = np.sort(cal)
    cnt = len(cal) - np.searchsorted(cal, s, side='left')    # #{cal >= s}
    return (1 + cnt) / (len(cal) + 1)


def auc(neg, pos):
    r = rankdata(np.concatenate([neg, pos]))
    n1, n2 = len(neg), len(pos)
    return (r[n1:].sum() - n2 * (n2 + 1) / 2) / (n1 * n2)


# World
class World:
    def __init__(self, seed, cfg=CFG, drift=0.0):
        self.cfg, self.seed = cfg, seed
        rng = np.random.default_rng(seed)
        D, L, kd = cfg['D'], cfg['L'], cfg['kd']
        b, ne, nA, nB, nt = (cfg[k] for k in ('burn', 'n_enr', 'n_calA', 'n_calB', 'n_test'))
        T = b + ne + nA + nB + nt
        self.sl = dict(enr=slice(b, b + ne), A=slice(b + ne, b + ne + nA),
                       B=slice(b + ne + nA, b + ne + nA + nB), test=slice(T - nt, T))
        kf = 10 ** (cfg['k_db'] / 10)
        self.los = np.sqrt(kf / (kf + 1))
        p_sc = 1 / (kf + 1)
        self.tau = 20e-9 + rng.exponential(cfg['tau_rms'], (D, L))
        pw = np.exp(-self.tau / cfg['tau_rms'])
        self.pw = pw / pw.sum(1, keepdims=True) * p_sc
        gs = cplx(rng, (D, L)) * np.sqrt(self.pw * (1 - kd))
        gs_new = cplx(rng, (D, L)) * np.sqrt(self.pw * (1 - kd))
        mix = np.zeros(T)
        mix[T - nt:] = drift * np.linspace(0, 1, nt)               # slow environment morph
        gs_eff = np.sqrt(1 - mix ** 2)[:, None, None] * gs[None] + mix[:, None, None] * gs_new[None]
        self.g = gs_eff + ar_gains(rng, self.pw * kd, T, cfg['rho_t'])
        H = csi_from_gains(rng, self.g, self.tau, self.los, cfg['snr_db'])
        self.F = features(H)
        # CSI fingerprints + calibration
        self.fit = [csi_fit(self.F[self.sl['enr'], d], cfg['alpha']) for d in range(D)]
        sc = lambda sl: np.stack([csi_score(self.F[sl, d], *self.fit[d]) for d in range(D)], 1)
        self.cA, self.cB, self.cT = sc(self.sl['A']), sc(self.sl['B']), sc(self.sl['test'])
        # process
        self.Y, self.dvec = simulate_plant(rng, T)
        e = cfg['mismatch']
        self.Rl_hat = PLANT['Rl'] * (1 + rng.uniform(-e, e))
        self.A_hat = PLANT['A'] * (1 + rng.uniform(-e, e))
        self.R = residuals(self.Y, self.dvec, self.Rl_hat, self.A_hat)
        RA = self.R[self.sl['A']]
        self.sig = 1.4826 * np.median(np.abs(RA - np.median(RA, 0)), 0)
        sp = lambda sl: (self.R[sl] / self.sig) ** 2
        self.pA, self.pB, self.pT = sp(self.sl['A']), sp(self.sl['B']), sp(self.sl['test'])
        # thresholds at target FPR
        q = 1 - cfg['fpr']
        fB = self.fuse(self.cB, self.pB)
        self.thr = dict(csi=np.quantile(self.cB, q, axis=0), proc=np.quantile(self.pB, q, axis=0),
                        **{k: np.quantile(v, q, axis=0) for k, v in fB.items()})
        self.bT = dict(csi=self.cT, proc=self.pT, **self.fuse(self.cT, self.pT))
        self.fpr = {k: float(np.mean(self.bT[k] > self.thr[k])) for k in self.bT}
        self._replay = None

    # fusion
    def fuse(self, sc, sp):
        """Split-conformal p-values per layer, then two combination rules:
        'fused' = Fisher (-2 sum ln p);  'minp' = -ln min(p_csi, p_proc) (union / Bonferroni-type)."""
        D = self.cfg['D']
        pc = np.stack([pvals(sc[:, d], self.cA[:, d]) for d in range(D)], 1)
        pp = np.stack([pvals(sp[:, d], self.pA[:, d]) for d in range(D)], 1)
        return dict(fused=-2 * (np.log(pc) + np.log(pp)), minp=-np.log(np.minimum(pc, pp)))

    def evaluate(self, sc, sp):
        S = dict(csi=sc, proc=sp, **self.fuse(sc, sp))
        out = {}
        for k, s in S.items():
            tpr = np.mean([np.mean(s[:, d] > self.thr[k][d]) for d in range(self.cfg['D'])])
            a = np.mean([auc(self.bT[k][:, d], s[:, d]) for d in range(self.cfg['D'])])
            out[k] = dict(tpr=float(tpr), auc=float(a))
        return out

    # CSI attack scores
    def csi_physical(self, d, rng):
        """Attacker radio at distance d (m) from victim; d=None -> independent link."""
        rho = 0.0 if d is None else float(j0(2 * np.pi * d / LAM))
        cfg, nt = self.cfg, self.cfg['n_test']
        D, L, kd = cfg['D'], cfg['L'], cfg['kd']
        ind = (cplx(rng, (D, L)) * np.sqrt(self.pw * (1 - kd)))[None] + \
            ar_gains(rng, self.pw * kd, nt, cfg['rho_t'])
        g = rho * self.g[self.sl['test']] + np.sqrt(1 - rho ** 2) * ind
        F = features(csi_from_gains(rng, g, self.tau, self.los, cfg['snr_db']))
        return np.stack([csi_score(F[:, d], *self.fit[d]) for d in range(D)], 1)

    def csi_learned(self, n_obs, sigma_pe, rng):
        """Attacker fits a Gaussian to n_obs leaked benign CSI-feature logs (from the
        start of the record, i.e. stale w.r.t. later drift) and replays samples with
        pre-equalisation error sigma_pe (in units of per-feature std)."""
        cfg, nt = self.cfg, self.cfg['n_test']
        out = np.zeros((nt, cfg['D']))
        for d in range(cfg['D']):
            X = self.F[:n_obs, d, :]
            mu = X.mean(0)
            Xc = X - mu
            f = mu + rng.standard_normal((nt, n_obs)) @ Xc / np.sqrt(max(n_obs - 1, 1))
            f = f + sigma_pe * X.std(0) * rng.standard_normal(f.shape)
            out[:, d] = csi_score(f, *self.fit[d])
        return out

    def csi_genuine(self):
        return self.cT.copy()

    # process attack scores
    def proc(self, mode, b, rng):
        R = self.R[self.sl['test']]
        sig = self.sig
        if mode == 'shift':
            r = R + b * sig * rng.choice([-1.0, 1.0], size=R.shape)
        elif mode == 'naive':
            r = R + 8 * sig * rng.standard_normal(R.shape)
        elif mode == 'replay':
            if self._replay is None:
                lag = self.cfg['lag']
                rr = np.zeros_like(self.R)
                for k in range(4):
                    Ya = self.Y.copy()
                    Ya[lag:, k] = self.Y[:-lag, k]
                    rr[:, k] = residuals(Ya, self.dvec, self.Rl_hat, self.A_hat)[:, k]
                self._replay = rr[self.sl['test']]
            r = self._replay
        else:
            raise ValueError(mode)
        return (r / sig) ** 2

    def attack(self, spec, rng):
        c = spec['csi']
        if c['mode'] == 'phys':
            sc = self.csi_physical(c.get('d'), rng)
        elif c['mode'] == 'learned':
            sc = self.csi_learned(c['n_obs'], c['sigma_pe'], rng)
        else:
            sc = self.csi_genuine()
        p = spec['proc']
        sp = self.proc(p['mode'], p.get('b', 0.0), rng)
        return sc, sp


def mean_sd(xs):
    xs = np.asarray(xs, float)
    return float(xs.mean()), float(xs.std(ddof=1)) if len(xs) > 1 else 0.0


def b_star(bgrid, tpr, tau=0.10):
    """Largest stealth bias (in residual-sigma units) whose detection rate stays <= tau."""
    t = np.maximum.accumulate(np.asarray(tpr))
    if t[0] > tau:
        return 0.0
    if t[-1] <= tau:
        return float(bgrid[-1])          # censored at grid max
    i = int(np.argmax(t > tau))
    return float(np.interp(tau, [t[i - 1], t[i]], [bgrid[i - 1], bgrid[i]]))


# Experiments
ATTACKS = {
    'A1 naive spoof':        dict(csi=dict(mode='phys', d=None), proc=dict(mode='naive')),
    'A2 replay':             dict(csi=dict(mode='phys', d=None), proc=dict(mode='replay')),
    'A3 stealth forgery':    dict(csi=dict(mode='phys', d=None), proc=dict(mode='shift', b=1.5)),
    'A4 adaptive (learned)': dict(csi=dict(mode='learned', n_obs=300, sigma_pe=0.25),
                                  proc=dict(mode='shift', b=1.5)),
    'A5 insider (genuine)':  dict(csi=dict(mode='genuine'), proc=dict(mode='shift', b=1.5)),
}
DETS = ['csi', 'proc', 'fused', 'minp']


def exp1(R=10):
    res = {a: {d: dict(tpr=[], auc=[]) for d in DETS} for a in ATTACKS}
    fpr = {d: [] for d in DETS}
    for s in range(R):
        w = World(s)
        for d in DETS:
            fpr[d].append(w.fpr[d])
        for i, (name, spec) in enumerate(ATTACKS.items()):
            o = w.attack(spec, np.random.default_rng(1000 * s + i))
            ev = w.evaluate(*o)
            for d in DETS:
                res[name][d]['tpr'].append(ev[d]['tpr'])
                res[name][d]['auc'].append(ev[d]['auc'])
    return res, fpr


def exp2(R=5, nobs=(10, 30, 100, 300, 1000), spe=(0.0, 0.25, 0.5, 1.0),
         bgrid=(0, .5, 1, 1.5, 2, 2.5, 3, 3.5, 4)):
    tpr = {d: np.zeros((R, len(spe), len(nobs), len(bgrid))) for d in DETS}
    csi_only = np.zeros((R, len(spe), len(nobs)))
    for s in range(R):
        w = World(s)
        rng = np.random.default_rng(5000 + s)
        sp_cache = {b: w.proc('shift', b, rng) for b in bgrid}
        for i, e in enumerate(spe):
            for j, n in enumerate(nobs):
                sc = w.csi_learned(n, e, rng)
                csi_only[s, i, j] = w.evaluate(sc, sp_cache[0])['csi']['tpr']
                for k, b in enumerate(bgrid):
                    ev = w.evaluate(sc, sp_cache[b])
                    for d in DETS:
                        tpr[d][s, i, j, k] = ev[d]['tpr']
    return dict(nobs=list(nobs), spe=list(spe), bgrid=list(bgrid),
                tpr={d: tpr[d].mean(0).tolist() for d in DETS},
                tpr_sd={d: tpr[d].std(0, ddof=1).tolist() for d in DETS},
                csi_only=csi_only.mean(0).tolist())


def exp3(R=5, dgrid=(0.01, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.5, 1, 2, 5, 50), b=1.5):
    out = {d: np.zeros((R, len(dgrid))) for d in DETS}
    for s in range(R):
        w = World(s)
        rng = np.random.default_rng(7000 + s)
        sp = w.proc('shift', b, rng)
        for i, dd in enumerate(dgrid):
            ev = w.evaluate(w.csi_physical(dd, rng), sp)
            for d in DETS:
                out[d][s, i] = ev[d]['tpr']
    return dict(dgrid=list(dgrid), b=b, tpr={d: out[d].mean(0).tolist() for d in DETS},
                tpr_sd={d: out[d].std(0, ddof=1).tolist() for d in DETS},
                rho=[float(j0(2 * np.pi * x / LAM)) for x in dgrid])


def exp4(R=5, drifts=(0.0, 0.1, 0.2, 0.3, 0.5)):
    out = {k: np.zeros((R, len(drifts), len(DETS))) for k in ('fpr', 'A3', 'A4')}
    for s in range(R):
        for i, dr in enumerate(drifts):
            w = World(s, drift=dr)
            rng = np.random.default_rng(9000 + s)
            for d_i, d in enumerate(DETS):
                out['fpr'][s, i, d_i] = w.fpr[d]
            for key in ('A3 stealth forgery', 'A4 adaptive (learned)'):
                ev = w.evaluate(*w.attack(ATTACKS[key], rng))
                for d_i, d in enumerate(DETS):
                    out[key[:2]][s, i, d_i] = ev[d]['tpr']
    return dict(drifts=list(drifts), dets=DETS,
                **{k: v.mean(0).tolist() for k, v in out.items()},
                **{k + '_sd': v.std(0, ddof=1).tolist() for k, v in out.items()})


def exp5(R=5, kds=(0.05, 0.15, 0.3, 0.5)):
    out = {k: np.zeros((R, len(kds), len(DETS))) for k in ('fpr', 'A3', 'A4')}
    for s in range(R):
        for i, kd in enumerate(kds):
            cfg = dict(CFG, kd=kd)
            w = World(s, cfg)
            rng = np.random.default_rng(11000 + s)
            for d_i, d in enumerate(DETS):
                out['fpr'][s, i, d_i] = w.fpr[d]
            for key in ('A3 stealth forgery', 'A4 adaptive (learned)'):
                ev = w.evaluate(*w.attack(ATTACKS[key], rng))
                for d_i, d in enumerate(DETS):
                    out[key[:2]][s, i, d_i] = ev[d]['tpr']
    return dict(kds=list(kds), dets=DETS, **{k: v.mean(0).tolist() for k, v in out.items()})


def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    r1, fpr = exp1(10);            print('E1 done', round(time.time() - t0, 1), 's', flush=True)
    r2 = exp2(5);                  print('E2 done', round(time.time() - t0, 1), 's', flush=True)
    r3 = exp3(5);                  print('E3 done', round(time.time() - t0, 1), 's', flush=True)
    r4 = exp4(5);                  print('E4 done', round(time.time() - t0, 1), 's', flush=True)
    r5 = exp5(5);                  print('E5 done', round(time.time() - t0, 1), 's', flush=True)
    # summarise E1
    e1 = {a: {d: dict(tpr=mean_sd(v[d]['tpr']), auc=mean_sd(v[d]['auc'])) for d in DETS}
          for a, v in r1.items()}
    e1['_benign_fpr'] = {d: mean_sd(fpr[d]) for d in DETS}
    # evasion frontier b*(n_obs, sigma_pe)
    bg, tau = r2['bgrid'], 0.10
    bs = {d: [[b_star(bg, r2['tpr'][d][i][j], tau) for j in range(len(r2['nobs']))]
              for i in range(len(r2['spe']))] for d in DETS}
    r2['b_star'] = bs
    r2['b_star_tau'] = tau
    json.dump(dict(cfg={k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in CFG.items()},
                   plant=PLANT, e1=e1, e2=r2, e3=r3, e4=r4, e5=r5),
              open(os.path.join(outdir, 'results.json'), 'w'), indent=1)
    print('saved', outdir, round(time.time() - t0, 1), 's')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'results')
