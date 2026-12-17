#!/usr/bin/env python3
"""
"Exposure Under Delay": sequential detection + dual-loop timeline.

Builds on xlayer/sim.py.

1. Sequential detector: CUSUM on split-conformal evidence (-2 ln p per layer; Fisher = sum).
   Under H0 the conformal p-values are ~uniform, so evidence has known mean; thresholds h are
   calibrated empirically for a target ARL0 on a long benign stream and then checked
   out-of-sample (benign scores are temporally correlated, so iid theory is only a guide).
2. Detection delay of each attack class, per detector, in seconds (1 packet = 1 s).
3. Dual-loop timeline: the fast loop alarms after `n_det` seconds; the slow agent adds latency L_s
   and a confirm/dismiss decision. Three containment policies are compared on
     * exposure = peak error injected into the level reading before containment, because the
       stealth forgery on an integrating sensor (tank level) grows by b*sigma_L every second;
     * false-containment cost = device-minutes per hour that a healthy device is wrongly contained.
   Slow-loop latencies are parameters taken from the Ghent measurements (Fontaine et al. 2026,
   Table 3 means); agent reliability is a swept parameter, not a measured one.
4. Acquisition-cadence study: detection delay when the fast loop only samples every s-th packet
   (the snapshot cadence the Ghent prototype uses) with ARL0 held fixed in seconds.

Usage: python -m xlayer.exposure [outdir]
"""
import json, os, sys, time
import numpy as np
from xlayer.sim import World, CFG, ATTACKS, pvals

DT = 1.0                 # seconds per packet
K_REF = 0.5              # CUSUM reference value (in evidence units)
ARL0 = 3600              # target mean seconds between false alarms per device
CAP = 1200               # detection horizon after onset (s)
DETS = ['csi', 'proc', 'fused']
LS_GRID = [19, 37, 77, 196, 843]        # slow-loop latency means from Ghent Table 3 (s)
T_RESET = 600.0          # operator reset time after a containment (s)
CFG_ATT = dict(CFG, n_test=3000)
CFG_LONG = dict(CFG, n_test=40000)


def evidence(w, sc, sp):
    D = w.cfg['D']
    pc = np.stack([pvals(sc[:, d], w.cA[:, d]) for d in range(D)], 1)
    pp = np.stack([pvals(sp[:, d], w.pA[:, d]) for d in range(D)], 1)
    ec, ep = -2 * np.log(pc) - 2, -2 * np.log(pp) - 2     # null mean 0 per layer
    return dict(csi=ec, proc=ep, fused=ec + ep)


def alarms(x, k, h):
    s, out = 0.0, []
    for i, v in enumerate(x):
        s += v - k
        if s < 0:
            s = 0.0
        if s > h:
            out.append(i); s = 0.0
    return out


def calibrate_h(streams, k, arl0):
    lo, hi = 0.1, 400.0
    tot = sum(len(x) for x in streams)
    for _ in range(16):
        mid = (lo + hi) / 2
        na = sum(len(alarms(x, k, mid)) for x in streams)
        if tot / max(na, 0.5) < arl0:
            lo = mid
        else:
            hi = mid
    return hi


def realized_arl(streams, k, h):
    tot = sum(len(x) for x in streams)
    na = sum(len(alarms(x, k, h)) for x in streams)
    return tot / max(na, 0.5), na


def delay_after(x, k, h, t0):
    """First alarm at or after onset t0 (alarms before t0 are false alarms and reset the state)."""
    s = 0.0
    for i in range(len(x)):
        s += x[i] - k
        if s < 0:
            s = 0.0
        if s > h:
            if i >= t0:
                return i - t0, i
            s = 0.0
    return None, None


def par_calibrate(S, arl0):
    """Parallel CUSUMs (CSI, process): alarm when EITHER fires, so each runs at 2x the target ARL0."""
    return {d: calibrate_h(S[d], K_REF, 2 * arl0) for d in ('csi', 'proc')}


def par_delay(xc, xp, H2, t0):
    """Union of two CUSUMs; returns (delay, alarm index) of the earlier alarm after onset."""
    a = delay_after(xc, K_REF, H2['csi'], t0)
    b = delay_after(xp, K_REF, H2['proc'], t0)
    c = [v for v in (a, b) if v[0] is not None]
    return min(c) if c else (None, None)


def summarize(delays):
    d = np.array([CAP if v is None else v for v in delays], float)
    det = np.array([v is not None for v in delays])
    return dict(pdet=float(det.mean()), med=float(np.median(d)), p90=float(np.percentile(d, 90)),
                mean_cens=float(d.mean()))


def long_benign(seed):
    w = World(seed, CFG_LONG)
    ev = evidence(w, w.cT, w.pT)
    return w, {d: [ev[d][:, j].tolist() for j in range(w.cfg['D'])] for d in DETS}, ev


def attack_specs():
    base = dict(csi=dict(mode='phys', d=None))
    ad = dict(mode='learned', n_obs=300, sigma_pe=0.25)
    sh = lambda b: dict(mode='shift', b=b)
    return {
        'A1 naive':              dict(csi=base['csi'], proc=dict(mode='naive')),
        'A2 replay':             dict(csi=base['csi'], proc=dict(mode='replay')),
        'A3 stealth b=1.5':      dict(csi=base['csi'], proc=sh(1.5)),
        'A4 adaptive b=1.5':     dict(csi=ad, proc=sh(1.5)),
        'A4 adaptive b=2':       dict(csi=ad, proc=sh(2.0)),
        'A4 adaptive b=3':       dict(csi=ad, proc=sh(3.0)),
        'A5 insider b=2':        dict(csi=dict(mode='genuine'), proc=sh(2.0)),
        'A5 insider b=3':        dict(csi=dict(mode='genuine'), proc=sh(3.0)),
    }


def run_attacks(R, H, H2, n_onset=8, keep=('A4 adaptive b=2',), win=30):
    """Returns delay summaries, and for the level sensor (device 3) raw samples for policies."""
    specs = attack_specs()
    delays = {a: {d: [] for d in DETS + ['par']} for a in specs}
    lvl = {a: [] for a in keep}                    # fused delays on the level sensor
    valid = {a: [] for a in keep}                  # post-alarm window persistence on level sensor
    for s in range(R):
        w = World(s, CFG_ATT)
        ben = evidence(w, w.cT, w.pT)
        for ai, (name, spec) in enumerate(specs.items()):
            rng = np.random.default_rng(100 * s + ai)
            att = evidence(w, *w.attack(spec, rng))
            for dev in range(w.cfg['D']):
                for _ in range(n_onset):
                    t0 = int(rng.integers(200, 800))
                    xs = {det: np.concatenate([ben[det][:t0, dev], att[det][t0:t0 + CAP + 10, dev]]).tolist()
                          for det in DETS}
                    for det in DETS:
                        dl, _ = delay_after(xs[det], K_REF, H[det], t0)
                        delays[name][det].append(dl)
                    dl, idx = par_delay(xs['csi'], xs['proc'], H2, t0)
                    delays[name]['par'].append(dl)
                    if dev == 3 and name in keep:
                        lvl[name].append(dl)
                        if idx is not None and idx + 1 + win <= len(xs['fused']):
                            valid[name].append(float(np.mean(xs['fused'][idx + 1: idx + 1 + win])))
    summ = {a: {d: summarize(delays[a][d]) for d in DETS + ['par']} for a in specs}
    return summ, lvl, valid


def stride_study(R, strides, n_onset=8, arl0=ARL0):
    out = {}
    cal_w, _, ev_long = long_benign(500)
    spec = attack_specs()['A4 adaptive b=3']
    for st in strides:
        Ssub = {d: [ev_long[d][::st, j].tolist() for j in range(4)] for d in ('csi', 'proc')}
        H2 = par_calibrate(Ssub, arl0 / st)
        dl = []
        for s in range(R):
            w = World(s, CFG_ATT)
            rng = np.random.default_rng(900 + s)
            ben = evidence(w, w.cT, w.pT)
            att = evidence(w, *w.attack(spec, rng))
            for dev in range(4):
                for _ in range(n_onset):
                    t0 = int(rng.integers(200, 800))
                    off = int(rng.integers(0, st))
                    xx = {l: np.concatenate([ben[l][:t0, dev], att[l][t0:t0 + CAP + 10, dev]])[off::st].tolist()
                          for l in ('csi', 'proc')}
                    t0s = int(np.ceil((t0 - off) / st))
                    d, _ = par_delay(xx['csi'], xx['proc'], H2, t0s)
                    dl.append(None if d is None or d * st > CAP else d * st)
        out[st] = summarize(dl)
    return out


def policy_table(att_delays, fa_per_hr, p_conf_att, p_conf_fa, b, sigL, a_list=(1.0, 0.67), seed=0):
    """Monte-Carlo policy comparison on the level sensor.
    P0 fast-autonomous: contain at the fast alarm.
    P1 agent-gated: contain only after the agent confirms (latency Ls, retry if dismissed).
    P3 hybrid: provisional containment at the fast alarm; agent confirms/releases after Ls."""
    rng = np.random.default_rng(seed)
    d0 = np.array([CAP if v is None else v for v in att_delays], float)
    rows = []

    def draw(n):
        return rng.choice(d0, n)
    N = 20000
    for pol in ['P0 fast-autonomous', 'P1 agent-gated', 'P3 hybrid']:
        for Ls in ([0] if pol.startswith('P0') else LS_GRID):
            for a in ([1.0] if pol.startswith('P0') else a_list):
                pc_att = a * p_conf_att + (1 - a) * (1 - p_conf_att)
                pc_fa = a * p_conf_fa + (1 - a) * (1 - p_conf_fa)
                if pol.startswith('P0'):
                    ttc = draw(N)
                    fc = fa_per_hr * T_RESET / 60.0
                elif pol.startswith('P1'):
                    ttc = np.zeros(N)
                    for i in range(N):
                        t = 0.0
                        for _ in range(50):
                            t += rng.choice(d0) + Ls
                            if rng.random() < pc_att:
                                break
                        ttc[i] = t
                    fc = fa_per_hr * pc_fa * T_RESET / 60.0
                else:
                    ttc = draw(N)
                    fc = fa_per_hr * (Ls / 60.0 + pc_fa * T_RESET / 60.0)
                err = b * sigL * ttc
                rows.append(dict(policy=pol, Ls=Ls, a=a, ttc_med=float(np.median(ttc)),
                                 ttc_p95=float(np.percentile(ttc, 95)),
                                 err_med=float(np.median(err)), err_p95=float(np.percentile(err, 95)),
                                 fc_min_per_hr=float(fc)))
    return rows


def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    res = {}
    # calibration on one long benign world, out-of-sample check on another
    _, S_cal, ev_cal = long_benign(500)
    _, S_eval, ev_eval = long_benign(600)
    H = {d: calibrate_h(S_cal[d], K_REF, ARL0) for d in DETS}
    H2 = par_calibrate(S_cal, ARL0)
    res['H'] = H
    res['H_par'] = H2
    res['arl_check'] = {}
    for d in DETS:
        arl, na = realized_arl(S_eval[d], K_REF, H[d])
        res['arl_check'][d] = dict(target=ARL0, realized=float(arl), n_alarms=int(na))
    tot = sum(len(x) for x in S_eval['csi'])
    na_par = sum(len(alarms(x, K_REF, H2['csi'])) for x in S_eval['csi']) + \
        sum(len(alarms(x, K_REF, H2['proc'])) for x in S_eval['proc'])
    res['arl_check']['par'] = dict(target=ARL0, realized=float(tot / max(na_par, 0.5)), n_alarms=int(na_par))
    print('calibrated', {k: round(v, 2) for k, v in H.items()}, res['arl_check'], round(time.time() - t0, 1), 's', flush=True)

    # ARL0 sweep (realized vs target) + fused delay vs ARL0 on A4 b=2
    sweep = {}
    spec = attack_specs()['A4 adaptive b=2']
    for tgt in (900, 3600, 14400):
        hh = par_calibrate(S_cal, tgt)
        tot_ = sum(len(x) for x in S_eval['csi'])
        na = sum(len(alarms(x, K_REF, hh['csi'])) for x in S_eval['csi']) + \
            sum(len(alarms(x, K_REF, hh['proc'])) for x in S_eval['proc'])
        arl = tot_ / max(na, 0.5)
        dl = []
        for s in range(4):
            w = World(s, CFG_ATT)
            rng = np.random.default_rng(300 + s)
            ben = evidence(w, w.cT, w.pT)
            att = evidence(w, *w.attack(spec, rng))
            for dev in range(4):
                for _ in range(8):
                    t0_ = int(rng.integers(200, 800))
                    xx = {l: np.concatenate([ben[l][:t0_, dev], att[l][t0_:t0_ + CAP + 10, dev]]).tolist()
                          for l in ('csi', 'proc')}
                    dl.append(par_delay(xx['csi'], xx['proc'], hh, t0_)[0])
        sweep[tgt] = dict(h=hh, realized=float(arl), **summarize(dl))
    res['arl_sweep'] = sweep
    print('arl sweep done', round(time.time() - t0, 1), 's', flush=True)

    # post-alarm persistence threshold from benign windows
    win = 30
    allb = np.concatenate([ev_cal['fused'][:, j] for j in range(4)])
    wm = np.convolve(allb, np.ones(win) / win, mode='valid')
    thr_w = float(np.quantile(wm, 0.99))

    # detection delays by attack
    delays, lvl, valid = run_attacks(6, H, H2, keep=('A4 adaptive b=2',), win=win)
    res['delays'] = delays
    print('delays done', round(time.time() - t0, 1), 's', flush=True)

    # validity (post-alarm persistence) on true alarms vs false alarms
    v_att = float(np.mean(np.array(valid['A4 adaptive b=2']) > thr_w)) if valid['A4 adaptive b=2'] else 0.0
    fa_idx = [(j, i) for j in range(4)
              for i in sorted(alarms(S_eval['csi'][j], K_REF, H2['csi']) + alarms(S_eval['proc'][j], K_REF, H2['proc']))]
    f_fa = []
    for j, i in fa_idx:
        seg = S_eval['fused'][j][i + 1: i + 1 + win]
        if len(seg) == win:
            f_fa.append(float(np.mean(seg)) > thr_w)
    p_conf_fa = float(np.mean(f_fa)) if f_fa else 0.0
    res['recheck'] = dict(window=win, thr=thr_w, p_valid_attack=v_att, p_valid_false_alarm=p_conf_fa,
                          n_false_alarms=len(f_fa))
    fa_per_hr = 3600.0 / res['arl_check']['par']['realized']
    res['fa_per_hr_per_device'] = fa_per_hr

    # policies on the level sensor (creeping error)
    sigL = float(World(0, CFG_ATT).sig[3])
    res['sigma_L'] = sigL
    res['policies'] = policy_table(lvl['A4 adaptive b=2'], fa_per_hr, v_att, p_conf_fa, b=2.0, sigL=sigL)
    # stride study
    res['stride'] = stride_study(4, (1, 2, 5, 10))
    print('all done', round(time.time() - t0, 1), 's')
    json.dump(res, open(os.path.join(outdir, 'exposure_results.json'), 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'results')
