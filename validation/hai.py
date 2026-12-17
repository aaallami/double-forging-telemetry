#!/usr/bin/env python3
"""
External validity for the process-residual detector.

Runs the paper's process layer (leave-one-out twin residuals -> robust MAD
scale -> squared score -> split-conformal p-value -> per-packet threshold at
1 % FPR, and a CUSUM on e = -2 ln p - 2 with k = 0.5) on the public HAI 21.03
dataset (https://github.com/icsdataset/hai, boiler process P1, 1 Hz).

HAI has no published plant equations, so the "twin" is identified from
attack-free data: for each monitored sensor a leave-one-out ARX model predicts
it from the OTHER P1 sensors (lags 0..2), fitted by ridge least squares.
The level residual keeps the paper's increment form r4 = dL(t) - f(flows),
i.e. a mass balance on the return-water tank (inflow FT01Z, outflow FT03Z).

Splits (all attack-free, different days):
  fit   : train1  (2020-07-11..13)
  cal A : train2 first half   (conformal reference distribution)
  cal B : train2 second half  (per-packet thresholds, CUSUM h)
  test  : train3  (2020-08-04..10)  realised FPR / ARL0, injected attacks
  attacks: test1..test5 (labelled HAI attacks)

Usage: python -m validation.hai <hai-21.03 dir> <outdir>
"""
import json, os, sys, time
import numpy as np
import pandas as pd
from scipy.stats import rankdata

TARGETS = {            # "device" -> (column, residual form)
    'pressure_PIT01': ('P1_PIT01', 'level'),
    'pressure_PIT02': ('P1_PIT02', 'level'),
    'flow_FT03Z':     ('P1_FT03Z', 'level'),
    'level_LIT01':    ('P1_LIT01', 'increment'),
}
INPUTS = ['P1_PIT01', 'P1_PIT02', 'P1_FT01Z', 'P1_FT02Z', 'P1_FT03Z', 'P1_LIT01',
          'P1_TIT01', 'P1_TIT02', 'P1_FCV01Z', 'P1_FCV02Z', 'P1_FCV03Z',
          'P1_LCV01Z', 'P1_PCV01Z', 'P1_PCV02Z']
RAW_TWIN = {'P1_FT03Z': 'P1_FT03', 'P1_FT01Z': 'P1_FT01'}
LAGS = (0, 1, 2)
FPR = 0.01
K_CUSUM = 0.5
ARL0 = 3600.0
BGRID = np.round(np.arange(0, 4.01, 0.25), 2)


def load(d, name):
    return pd.read_csv(os.path.join(d, name + '.csv.gz'))


def design(df, target):
    col, form = TARGETS[target]
    others = [c for c in INPUTS if c != col]
    X = []
    for c in others:
        v = df[c].to_numpy(float)
        for l in LAGS:
            X.append(np.r_[np.full(l, v[0]), v[:len(v) - l]])
    X = np.column_stack(X + [np.ones(len(df))])
    y = df[col].to_numpy(float)
    if form == 'increment':
        y = np.r_[0.0, np.diff(y)]
        # mass balance driver: inflow - outflow, lagged
    return X, y


class Twin:
    """Leave-one-out ARX ridge twin for one monitored sensor."""

    def __init__(self, target, df_fit, lam=1e-3):
        self.target = target
        X, y = design(df_fit, target)
        X, y = X[3:], y[3:]
        self.mx = X[:, :-1].mean(0)
        self.sx = X[:, :-1].std(0) + 1e-9
        Z = np.column_stack([(X[:, :-1] - self.mx) / self.sx, X[:, -1]])
        A = Z.T @ Z + lam * len(Z) * np.diag(np.r_[np.ones(Z.shape[1] - 1), 0])
        self.w = np.linalg.solve(A, Z.T @ y)

    def resid(self, df):
        X, y = design(df, self.target)
        Z = np.column_stack([(X[:, :-1] - self.mx) / self.sx, X[:, -1]])
        r = y - Z @ self.w
        r[:3] = 0.0
        return r


def pvals(s, cal_sorted):
    cnt = len(cal_sorted) - np.searchsorted(cal_sorted, s, side='left')
    return (1 + cnt) / (len(cal_sorted) + 1)


def auc(neg, pos):
    r = rankdata(np.concatenate([neg, pos]))
    n1, n2 = len(neg), len(pos)
    return (r[n1:].sum() - n2 * (n2 + 1) / 2) / (n1 * n2)


def cusum_alarms(e, h, k=K_CUSUM):
    """Return alarm indices; S resets to 0 after each alarm."""
    S, out = 0.0, []
    for t, x in enumerate(e):
        S = max(0.0, S + x - k)
        if S > h:
            out.append(t)
            S = 0.0
    return out


def cusum_first(e, h, k=K_CUSUM):
    S = 0.0
    for t, x in enumerate(e):
        S = max(0.0, S + x - k)
        if S > h:
            return t
    return None


def calibrate_h(e, arl0, k=K_CUSUM):
    """Smallest h whose alarm rate on the benign stream e is <= 1/arl0 (bisection)."""
    lo, hi = 0.0, 50.0
    while len(cusum_alarms(e, hi, k)) > len(e) / arl0:
        hi *= 2
    for _ in range(40):
        mid = (lo + hi) / 2
        if len(cusum_alarms(e, mid, k)) > len(e) / arl0:
            lo = mid
        else:
            hi = mid
    return hi


def segments(mask):
    m = np.r_[0, mask.astype(int), 0]
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def main(hai_dir, outdir):
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    tr1, tr2, tr3 = (load(hai_dir, n) for n in ('train1', 'train2', 'train3'))
    tests = {n: load(hai_dir, n) for n in ('test1', 'test2', 'test3', 'test4', 'test5')}
    print('loaded', round(time.time() - t0, 1), 's', flush=True)
    half = len(tr2) // 2
    calA, calB = tr2.iloc[:half].reset_index(drop=True), tr2.iloc[half:].reset_index(drop=True)
    devs = list(TARGETS)
    res = dict(dataset='HAI 21.03 (boiler process P1), 1 Hz', devices={d: TARGETS[d][0] for d in devs},
               split=dict(fit='train1', calA='train2[:half]', calB='train2[half:]', test='train3',
                          attacks='test1..test5'),
               n=dict(fit=len(tr1), calA=len(calA), calB=len(calB), test=len(tr3)))
    twins = {d: Twin(d, tr1) for d in devs}
    R = {}
    for name, df in [('A', calA), ('B', calB), ('T', tr3)] + list(tests.items()):
        R[name] = np.column_stack([twins[d].resid(df) for d in devs])
    rA = R['A'][3:]
    med = np.median(rA, 0)
    sig = 1.4826 * np.median(np.abs(rA - med), 0)
    score = {k: ((v - med) / sig) ** 2 for k, v in R.items()}
    for k in score:
        score[k][:3] = 0.0
    calS = [np.sort(score['A'][3:, i]) for i in range(len(devs))]
    pv = {k: np.column_stack([pvals(score[k][:, i], calS[i]) for i in range(len(devs))]) for k in score}
    thr = np.quantile(score['B'][3:], 1 - FPR, axis=0)
    # residual quality: twin fit (R^2) and lag-1 autocorrelation of residuals
    q = {}
    for i, d in enumerate(devs):
        _, y = design(tr3, d)
        r = R['T'][3:, i]
        q[d] = dict(sigma_mad=float(sig[i]), r2_test=float(1 - np.var(r) / np.var(y[3:])),
                    acf1=float(np.corrcoef(r[1:], r[:-1])[0, 1]),
                    acf10=float(np.corrcoef(r[10:], r[:-10])[0, 1]),
                    kurtosis_excess=float(pd.Series(r / sig[i]).kurt()))
    res['residual_quality'] = q
    # realised per-packet FPR on independent benign days
    fpr_T = (score['T'][3:] > thr).mean(0)
    fpr_testbenign = {}
    for n, df in tests.items():
        m = (df['attack'].to_numpy() == 0)
        m[:3] = False
        fpr_testbenign[n] = ((score[n][m] > thr).mean(0)).tolist()
    res['per_packet_fpr'] = dict(target=FPR, train3=fpr_T.tolist(), test_files_benign_rows=fpr_testbenign)
    # drift of FPR over train3 days
    nday = len(tr3) // 86400
    res['per_packet_fpr']['train3_by_day'] = [
        ((score['T'][3 + 86400 * j:3 + 86400 * (j + 1)] > thr).mean(0)).tolist() for j in range(nday)]
    print('fpr', fpr_T, round(time.time() - t0, 1), 's', flush=True)

    # injected stealth bias on real benign residuals (train3), both signs
    rT = R['T'][3:]
    det = np.zeros((len(BGRID), len(devs)))
    aucs = np.zeros((len(BGRID), len(devs)))
    for j, b in enumerate(BGRID):
        for i in range(len(devs)):
            tp = []
            for sgn in (1, -1):
                s = ((rT[:, i] + sgn * b * sig[i] - med[i]) / sig[i]) ** 2
                tp.append(np.mean(s > thr[i]))
            det[j, i] = np.mean(tp)
            s = ((rT[:, i] + b * sig[i] - med[i]) / sig[i]) ** 2
            aucs[j, i] = auc(score['T'][3:, i][::20], s[::20])
    bstar = []
    for i in range(len(devs)):
        t = np.maximum.accumulate(det[:, i])
        if t[0] > 0.10:
            bstar.append(0.0)
        elif t[-1] <= 0.10:
            bstar.append(float(BGRID[-1]))
        else:
            k = int(np.argmax(t > 0.10))
            bstar.append(float(np.interp(0.10, [t[k - 1], t[k]], [BGRID[k - 1], BGRID[k]])))
    res['injected_bias'] = dict(bgrid=BGRID.tolist(), tpr=det.tolist(), auc=aucs.tolist(),
                                tpr_at_1p5=det[list(BGRID).index(1.5)].tolist(),
                                b_star_10pct=bstar)
    # sanity: same pipeline on iid Gaussian residuals (what the simulation's noise looks like)
    g = np.random.default_rng(0).standard_normal(200000)
    thr_g = np.quantile(g[:100000] ** 2, 1 - FPR)
    res['injected_bias']['gaussian_reference_tpr_at_1p5'] = float(
        np.mean([np.mean((g[100000:] + s * 1.5) ** 2 > thr_g) for s in (1, -1)]))
    print('bias sweep done', round(time.time() - t0, 1), 's', flush=True)

    # CUSUM: calibrate h on cal B (per device, ARL0 = 3600 s), check on train3
    eB = -2 * np.log(pv['B'][3:]) - 2
    eT = -2 * np.log(pv['T'][3:]) - 2
    h = [calibrate_h(eB[:, i], ARL0) for i in range(len(devs))]
    nal = [len(cusum_alarms(eT[:, i], h[i])) for i in range(len(devs))]
    res['cusum'] = dict(k=K_CUSUM, arl0_target=ARL0, h=h,
                        train3_alarms=nal, train3_hours=len(eT) / 3600,
                        train3_realised_arl0=[len(eT) / max(n, 1) for n in nal])
    # i.i.d. theory comparison: h for iid exponential evidence
    eg = -2 * np.log(np.random.default_rng(1).uniform(size=400000)) - 2
    res['cusum']['h_if_iid'] = calibrate_h(eg, ARL0)
    print('cusum h', h, 'alarms', nal, round(time.time() - t0, 1), 's', flush=True)

    # CUSUM delay to a constant creeping bias b (both signs), random onsets in train3
    rng = np.random.default_rng(7)
    delays = {}
    for b in (1.0, 1.5, 2.0, 3.0):
        dd = {d: [] for d in devs}
        for i, d in enumerate(devs):
            for o in rng.integers(4000, len(rT) - 2000, 40):
                for sgn in (1, -1):
                    seg = rT[o - 3600:o + 1200, i].copy()
                    seg[3600:] += sgn * b * sig[i]
                    s = ((seg - med[i]) / sig[i]) ** 2
                    e = -2 * np.log(pvals(s, calS[i])) - 2
                    # start from a warm CUSUM (1 h of benign before onset);
                    # an alarm before onset is a false alarm -> restart at onset
                    S, t_al = 0.0, None
                    for t, x in enumerate(e):
                        S = max(0.0, S + x - K_CUSUM)
                        if S > h[i]:
                            if t < 3600:
                                S = 0.0
                                continue
                            t_al = t - 3600
                            break
                    dd[d].append(t_al)
        delays[str(b)] = {d: dict(median=float(np.median([x if x is not None else np.inf for x in v])),
                                  detected=float(np.mean([x is not None for x in v])))
                          for d, v in dd.items()}
    res['cusum']['injected_delay_s'] = delays
    print('delays done', round(time.time() - t0, 1), 's', flush=True)

    # labelled HAI attacks: per-attack detection by any device CUSUM
    att = []
    fa_hours, fa_n = 0.0, 0
    fa_dev = [0] * len(devs)
    for n, df in tests.items():
        lab = df['attack'].to_numpy()
        e = -2 * np.log(pv[n]) - 2
        e[:3] = 0
        alarms = [np.array(cusum_alarms(e[:, i], h[i])) for i in range(len(devs))]
        allal = np.sort(np.concatenate(alarms)) if any(len(a) for a in alarms) else np.array([])
        segs = segments(lab == 1)
        inatt = np.zeros(len(df), bool)
        for a, b_ in segs:
            inatt[a:min(len(df), b_ + 300)] = True
        fa_n += int(np.sum(~inatt[allal.astype(int)])) if len(allal) else 0
        for i in range(len(devs)):
            fa_dev[i] += int(np.sum(~inatt[alarms[i].astype(int)])) if len(alarms[i]) else 0
        fa_hours += (~inatt).sum() / 3600
        pp = (score[n] > thr)
        for a, b_ in segs:
            first = {}
            for i, d in enumerate(devs):
                al = alarms[i]
                hit = al[(al >= a) & (al < b_ + 300)] if len(al) else al
                first[d] = int(hit[0] - a) if len(hit) else None
            ds = [v for v in first.values() if v is not None]
            procs = [p for p in ('P1', 'P2', 'P3') if df[f'attack_{p}'].iloc[a:b_].any()]
            att.append(dict(file=n, start=str(df['time'].iloc[a]), duration_s=int(b_ - a),
                            processes=procs, cusum_first_alarm_s=first,
                            detected=bool(ds), delay_s=(min(ds) if ds else None),
                            per_packet_any_device_rate=float(pp[a:b_].any(1).mean())))
    p1 = [x for x in att if 'P1' in x['processes']]
    res['hai_attacks'] = dict(
        n_attacks=len(att), n_attacks_P1=len(p1),
        detected_all=int(sum(x['detected'] for x in att)),
        detected_P1=int(sum(x['detected'] for x in p1)),
        median_delay_P1_s=float(np.median([x['delay_s'] for x in p1 if x['detected']])) if any(x['detected'] for x in p1) else None,
        false_alarms_per_hour_4_devices=fa_n / fa_hours,
        false_alarms_per_hour_by_device={d: fa_dev[i] / fa_hours for i, d in enumerate(devs)},
        detected_P1_by_level_only=int(sum(x['cusum_first_alarm_s']['level_LIT01'] is not None for x in p1)),
        detected_P1_by_level_PIT01_PIT02=int(sum(any(x['cusum_first_alarm_s'][d] is not None for d in
                                                     ('level_LIT01', 'pressure_PIT01', 'pressure_PIT02')) for x in p1)),
        attacks=att)
    print('attacks', res['hai_attacks']['detected_P1'], '/', len(p1), round(time.time() - t0, 1), 's', flush=True)
    np.savez_compressed(os.path.join(outdir, 'hai_scores_for_fusion.npz'),
                        pA=pv['A'][3:], pB=pv['B'][3:], pT=pv['T'][3:],
                        rT=rT, med=med, sig=sig, calS0=calS[0], calS1=calS[1], calS2=calS[2], calS3=calS[3])
    json.dump(res, open(os.path.join(outdir, 'hai_results.json'), 'w'), indent=1)
    print('saved', round(time.time() - t0, 1), 's')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
