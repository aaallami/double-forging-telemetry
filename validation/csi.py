#!/usr/bin/env python3
"""
External validity for the CSI fingerprint detector.

Runs the paper's CSI layer (gain-invariant features -> shrinkage-Gaussian
fingerprint -> Mahalanobis score -> split-conformal p-value, 1 % FPR) on a public
measured CSI dataset:

  Zhu et al., "CSI-dataset-for-indoor-localization"
  https://github.com/qiang5love1314/CSI-dataset-for-indoor-localization
  Intel 5300 NIC, 3 rx antennas x 30 subcarriers, 1500 packets per location.
  Meeting room (LOS, 7 x 10 m, 176 locations) and computer lab (NLOS,
  13.5 x 11 m, 317 locations). Files "coordinateXXYY.mat" hold the CSI
  amplitude in dB (verified: |Im H| <= 10^(A/20) for 100 % of entries);
  the real part is not published, so the phase is not recoverable and the
  detector uses the magnitude-shape features only.

Mapping to the paper
  * each location = an enrolled transmitter position (victim)
  * an attacker radio at another location = A1-A3 ("own radio") CSI
  * attacker learned from leaked CSI logs (n_obs, sigma_pe) = A4 CSI, using
    the same Gaussian-replica model as xlayer.sim.World.csi_learned, applied to
    real features
  * the victim's own later packets = A5 / benign
Per-location split (packets in recorded order): enrol 0-499, cal A 500-799,
cal B 800-1099, test 1100-1499.

Cross-layer fusion is semi-real: CSI p-values from this dataset are paired with
process p-values of the HAI level mass-balance residual (output of
validation/hai.py, file hai_scores_for_fusion.npz), with a stealth
bias injected into the HAI residual.

Usage: python -m validation.csi <dataset repo dir> <hai npz> <outdir>
"""
import glob, json, os, re, sys, time
import numpy as np
import scipy.io as sio
from scipy.stats import rankdata

ALPHA = 0.1
FPR = 0.01
SL = dict(enr=slice(0, 500), A=slice(500, 800), B=slice(800, 1100), test=slice(1100, 1500))
AREAS = {'meeting_LOS': 'Meeting Room Dataset', 'lab_NLOS': 'Lab Dataset'}
DB_FLOOR = -6.0  # below the smallest non-zero 5300 amplitude (about -5 dB)
GRID_M = 0.6     # assumed grid spacing (room size / grid count); distances also given in grid units


def load_area(root, sub):
    files = sorted(glob.glob(os.path.join(root, sub, 'coordinate*', 'coordinate*.mat')))
    locs, A = [], []
    for f in files:
        code = re.search(r'coordinate(\d+)\.mat$', f).group(1)
        x, y = int(code[:-2]), int(code[-2:])
        a = sio.loadmat(f)['myData']             # (3, 30, 1500) amplitude, dB
        a = np.where(np.isfinite(a), a, DB_FLOOR)  # zero-amplitude entries are stored as -inf
        if a.shape != (3, 30, 1500):
            continue
        locs.append((x, y))
        A.append(a.astype(np.float32))
    return np.array(locs), np.stack(A)        # (N,2), (N,3,30,1500)


def features(a, antennas):
    """a: (3,30,T) dB amplitude -> (T, n_ant*29) mean-removed log-magnitude shape."""
    f = []
    for r in antennas:
        m = a[r].T                                # (T,30)
        m = m - m.mean(1, keepdims=True)
        f.append(m[:, :-1])
    return np.concatenate(f, 1).astype(np.float64)


def csi_fit(F, alpha=ALPHA):
    mu = F.mean(0)
    S = np.cov(F.T)
    p = len(mu)
    S = (1 - alpha) * S + alpha * np.trace(S) / p * np.eye(p)
    return mu, np.linalg.inv(S)


def score(F, mu, Si):
    d = F - mu
    return np.einsum('...i,ij,...j->...', d, Si, d)


def pvals(s, cal_sorted):
    cnt = len(cal_sorted) - np.searchsorted(cal_sorted, s, side='left')
    return (1 + cnt) / (len(cal_sorted) + 1)


def auc(neg, pos):
    r = rankdata(np.concatenate([neg, pos]))
    n1, n2 = len(neg), len(pos)
    return (r[n1:].sum() - n2 * (n2 + 1) / 2) / (n1 * n2)


def learned(Fv, n_obs, sigma_pe, nt, rng):
    """Same replica model as xlayer.sim.World.csi_learned, on real features."""
    X = Fv[:n_obs]
    mu = X.mean(0)
    Xc = X - mu
    f = mu + rng.standard_normal((nt, n_obs)) @ Xc / np.sqrt(max(n_obs - 1, 1))
    return f + sigma_pe * X.std(0) * rng.standard_normal(f.shape)


def b_star(bgrid, tpr, tau=0.10):
    t = np.maximum.accumulate(np.asarray(tpr))
    if t[0] > tau:
        return 0.0
    if t[-1] <= tau:
        return float(bgrid[-1])
    i = int(np.argmax(t > tau))
    return float(np.interp(tau, [t[i - 1], t[i]], [bgrid[i - 1], bgrid[i]]))


def run_area(locs, A, antennas, hai, rng, n_victims=None):
    N = len(locs)
    F = [features(A[i], antennas) for i in range(N)]
    vict = np.arange(N) if n_victims is None else rng.choice(N, n_victims, replace=False)
    dist = np.sqrt(((locs[:, None, :] - locs[None, :, :]) ** 2).sum(-1))
    out = dict(n_locations=int(N), n_features=int(F[0].shape[1]), antennas=list(antennas))
    # temporal structure of benign features
    acf = []
    for i in vict[:40]:
        s = F[i][:, :].mean(1)
        acf.append(np.corrcoef(s[1:], s[:-1])[0, 1])
    out['feature_acf1_median'] = float(np.median(acf))

    fpr, fpr_shuf = [], []
    near_tpr, all_tpr, all_auc = [], [], []
    by_d = {}
    SPE, NOBS = (0.0, 0.25, 0.5, 1.0, 2.0), (10, 30, 100, 300)
    lrn = np.zeros((len(vict), len(SPE), len(NOBS)))
    # fusion with HAI level residual (device index 3)
    pB_h, rT_h = hai['pB'][:, 3], hai['rT'][:, 3]
    med, sig, calP = hai['med'][3], hai['sig'][3], hai['calS3']
    pT_h = hai['pT'][:, 3]
    BG = np.round(np.arange(0, 4.01, 0.25), 2)
    fus = {k: {d: [] for d in ('csi', 'proc', 'fisher', 'minp')} for k in
           ('benign', 'A3_random_location', 'A3_nearest_location', 'A4_learned_300_0.25', 'A5_genuine')}
    front = {d: np.zeros((len(vict), len(SPE), len(BG))) for d in ('csi', 'proc', 'fisher', 'minp')}
    nt = SL['test'].stop - SL['test'].start
    for vi, i in enumerate(vict):
        mu, Si = csi_fit(F[i][SL['enr']])
        sA = np.sort(score(F[i][SL['A']], mu, Si))
        sB = score(F[i][SL['B']], mu, Si)
        thr = np.quantile(sB, 1 - FPR)
        sT = score(F[i][SL['test']], mu, Si)
        fpr.append(np.mean(sT > thr))
        # exchangeable control: same packets 500-1499, randomly reassigned to cal A/B/test
        perm = 500 + rng.permutation(1000)
        sAs = np.sort(score(F[i][perm[:300]], mu, Si))
        thr_s = np.quantile(score(F[i][perm[300:600]], mu, Si), 1 - FPR)
        fpr_shuf.append(np.mean(score(F[i][perm[600:]], mu, Si) > thr_s))
        # attacker radios at every other location (their test packets)
        others = np.array([j for j in range(N) if j != i])
        sO = np.stack([score(F[j][SL['test']], mu, Si) for j in others])   # (N-1, nt)
        tpr_j = (sO > thr).mean(1)
        all_tpr.append(tpr_j.mean())
        all_auc.append(np.mean([auc(sT, sO[k]) for k in rng.choice(len(others), 10, replace=False)]))
        dj = dist[i, others]
        near_tpr.append(tpr_j[dj == dj.min()].mean())
        for dd, t in zip(dj, tpr_j):
            key = float(np.round(dd, 2))
            by_d.setdefault(key, []).append(float(t))
        # learned attacker
        for a_, e in enumerate(SPE):
            for b_, n in enumerate(NOBS):
                f = learned(F[i], n, e, nt, rng)
                lrn[vi, a_, b_] = np.mean(score(f, mu, Si) > thr)
        # semi-real fusion
        pc_B = pvals(sB, sA)
        o = rng.integers(0, len(pB_h) - len(pc_B))
        pp_B = pB_h[o:o + len(pc_B)]
        fB = -2 * (np.log(pc_B) + np.log(pp_B))
        mB = -np.log(np.minimum(pc_B, pp_B))
        thr_f = dict(csi=np.quantile(-np.log(pc_B), 1 - FPR), proc=np.quantile(-np.log(pp_B), 1 - FPR),
                     fisher=np.quantile(fB, 1 - FPR), minp=np.quantile(mB, 1 - FPR))

        def proc_p(b, start):
            seg = rT_h[start:start + nt]
            sgn = rng.choice([-1.0, 1.0])
            s = ((seg + sgn * b * sig - med) / sig) ** 2
            return pvals(s, calP)

        def rates(sc, pp):
            pc = pvals(sc, sA)
            S = dict(csi=-np.log(pc), proc=-np.log(pp), fisher=-2 * (np.log(pc) + np.log(pp)),
                     minp=-np.log(np.minimum(pc, pp)))
            return {d: float(np.mean(S[d] > thr_f[d])) for d in S}

        st = rng.integers(0, len(rT_h) - nt)
        cases = dict(benign=(sT, pT_h[st:st + nt]),
                     A3_random_location=(sO[rng.integers(len(others))], proc_p(1.5, st)),
                     A3_nearest_location=(sO[np.argmin(dj)], proc_p(1.5, st)),
                     A4_learned_300_0_25=None,
                     A5_genuine=(sT, proc_p(1.5, st)))
        cases.pop('A4_learned_300_0_25')
        cases['A4_learned_300_0.25'] = (score(learned(F[i], 300, 0.25, nt, rng), mu, Si), proc_p(1.5, st))
        for k, (sc, pp) in cases.items():
            r = rates(sc, pp)
            for d in r:
                fus[k][d].append(r[d])
        # frontier: learned (n_obs=300) x bias
        for a_, e in enumerate(SPE):
            sc = score(learned(F[i], 300, e, nt, rng), mu, Si)
            for k_, b in enumerate(BG):
                r = rates(sc, proc_p(b, st))
                for d in r:
                    front[d][vi, a_, k_] = r[d]
    out['benign_fpr'] = dict(target=FPR, mean=float(np.mean(fpr)), median=float(np.median(fpr)),
                             p90=float(np.quantile(fpr, 0.9)), frac_locations_over_5pct=float(np.mean(np.array(fpr) > 0.05)),
                             shuffled_split_mean=float(np.mean(fpr_shuf)))
    out['other_location_attacker'] = dict(tpr_mean=float(np.mean(all_tpr)), auc_mean=float(np.mean(all_auc)),
                                          nearest_grid_neighbour_tpr=float(np.mean(near_tpr)))
    keys = sorted(by_d)
    out['tpr_vs_distance'] = dict(dist_grid=keys[:12], dist_m_assumed=[k * GRID_M for k in keys[:12]],
                                  tpr=[float(np.mean(by_d[k])) for k in keys[:12]],
                                  n=[len(by_d[k]) for k in keys[:12]])
    far = [np.mean(by_d[k]) for k in keys if k >= 5]
    out['tpr_vs_distance']['tpr_beyond_5_grid'] = float(np.mean(far)) if far else None
    out['learned_attacker'] = dict(sigma_pe=list(SPE), n_obs=list(NOBS), tpr=lrn.mean(0).tolist())
    out['fusion_with_hai_level_b1.5'] = {k: {d: float(np.mean(v)) for d, v in dd.items()} for k, dd in fus.items()}
    out['frontier_learned_n300'] = dict(
        sigma_pe=list(SPE), bgrid=BG.tolist(),
        tpr={d: v.mean(0).tolist() for d, v in front.items()},
        b_star={d: [b_star(BG, v.mean(0)[a_]) for a_ in range(len(SPE))] for d, v in front.items()})
    return out


def main(root, hai_npz, outdir):
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    hai = dict(np.load(hai_npz))
    res = dict(dataset='Zhu et al. CSI-dataset-for-indoor-localization (Intel 5300, 3x30, 1500 pkts/location)',
               url='https://github.com/qiang5love1314/CSI-dataset-for-indoor-localization',
               split={k: [v.start, v.stop] for k, v in SL.items()}, grid_spacing_m_assumed=GRID_M,
               areas={})
    for name, sub in AREAS.items():
        locs, A = load_area(root, sub)
        print(name, A.shape, round(time.time() - t0, 1), 's', flush=True)
        res['areas'][name] = {}
        for tag, ant in (('1ant_29feat', (0,)), ('3ant_87feat', (0, 1, 2))):
            rng = np.random.default_rng(42)
            res['areas'][name][tag] = run_area(locs, A, ant, hai, rng)
            r = res['areas'][name][tag]
            print(' ', tag, 'fpr', round(r['benign_fpr']['mean'], 4), 'other-loc tpr',
                  round(r['other_location_attacker']['tpr_mean'], 3), 'nearest',
                  round(r['other_location_attacker']['nearest_grid_neighbour_tpr'], 3),
                  round(time.time() - t0, 1), 's', flush=True)
        del A
    json.dump(res, open(os.path.join(outdir, 'csi_results.json'), 'w'), indent=1)
    print('saved', round(time.time() - t0, 1), 's')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
