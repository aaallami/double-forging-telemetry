#!/usr/bin/env python3
"""
Hit-and-run attacker vs the dual-loop containment policies.

The attacker forges the level sensor with a stealth creep (+b*sigma_L per second) for D seconds,
then ramps the bias back down at the same slope (so the ramp-down is as stealthy as the ramp-up,
total burst 2D s) and disappears. Reported-level error therefore peaks at b*sigma_L*D.

Question: does a slow loop that acts after L_s seconds contain anything, and what does it cost
when its action arrives after the burst is over ("stale")?

Policies (all use the parallel-CUSUM fast loop from xlayer/exposure.py):
  P0         contain at the fast alarm; an operator resets after T_RESET.
  P0+auto    as P0, but the fast loop re-checks persistence every 30 s and releases once the evidence is gone (no agent).
  P1         contain only after the agent acts (latency Ls); no validity re-check.
  P1+recheck as P1, but a stale action is dropped unless the post-alarm persistence check passes.
  P3         provisional containment at the fast alarm; agent confirms after Ls; no re-check.
  P3+recheck as P3, but the agent releases the device if the re-check fails.
Re-check sensitivity/false-pass rates are the measured ones from exposure_results.json.
A containment (once executed) lasts T_RESET seconds until an operator resets it.

Usage: python -m xlayer.hitandrun [outdir]
"""
import json, os, sys, time
import numpy as np
from xlayer.sim import World
from xlayer.exposure import (CFG_ATT, CAP, T_RESET, evidence, par_delay, attack_specs, K_REF)

DGRID = [10, 20, 40, 80, 160, 320, 640]
LS = [37, 196]
POLICIES = ['P0', 'P0+auto', 'P1', 'P1+recheck', 'P3', 'P3+recheck']
W_AUTO = 30          # fast-loop self-check window (s) for P0+auto
INF = 1e9


def healthy_minutes(start, end, burst_end):
    return max(0.0, end - max(start, burst_end)) / 60.0


def outcome(pol, n_det, D, Ls, v_att, f_pass, rng):
    """Returns (peak-time cap t_c or INF, healthy-minutes contained)."""
    burst_end = 2 * D
    if n_det is None:
        return INF, 0.0                                   # never alarmed: no containment, no cost
    if pol == 'P0':
        return n_det, healthy_minutes(n_det, n_det + T_RESET, burst_end)
    if pol == 'P0+auto':
        # fast loop re-checks persistence every W_AUTO s; releases at the first check whose window is
        # fully after the burst (each such check wrongly passes with probability f_pass).
        k = max(1, int(np.ceil((burst_end + W_AUTO - n_det) / W_AUTO)))
        t = n_det + k * W_AUTO
        while t < n_det + T_RESET and rng.random() < f_pass:
            t += W_AUTO
        return n_det, healthy_minutes(n_det, min(t, n_det + T_RESET), burst_end)
    ta = n_det + Ls
    stale = ta >= burst_end
    if pol == 'P1':
        return ta, healthy_minutes(ta, ta + T_RESET, burst_end)
    if pol == 'P1+recheck':
        ok = rng.random() < (f_pass if stale else v_att)
        return (ta, healthy_minutes(ta, ta + T_RESET, burst_end)) if ok else (INF, 0.0)
    if pol == 'P3':
        return n_det, healthy_minutes(n_det, n_det + T_RESET, burst_end)
    if pol == 'P3+recheck':
        confirm = rng.random() < (f_pass if stale else v_att)
        end = n_det + T_RESET if confirm else ta
        return n_det, healthy_minutes(n_det, end, burst_end)
    raise ValueError(pol)


def main(outdir, R=6, n_onset=40, b=2.0):
    t_start = time.time()
    ex = json.load(open(os.path.join(outdir, 'exposure_results.json')))
    H2 = ex['H_par']; v_att = ex['recheck']['p_valid_attack']; f_pass = ex['recheck']['p_valid_false_alarm']
    sigL = ex['sigma_L']
    spec = attack_specs()['A4 adaptive b=2']
    # collect fast-loop alarm delays (relative to onset) per burst length
    delays = {D: [] for D in DGRID}
    for s in range(R):
        w = World(s, CFG_ATT)
        rng = np.random.default_rng(4000 + s)
        ben = evidence(w, w.cT, w.pT)
        att = evidence(w, *w.attack(spec, rng))
        for D in DGRID:
            for _ in range(n_onset):
                t0 = int(rng.integers(200, 700))
                xs = {l: np.concatenate([ben[l][:t0, 3], att[l][t0:t0 + 2 * D, 3],
                                         ben[l][t0 + 2 * D:t0 + 2 * D + CAP, 3]]).tolist()
                      for l in ('csi', 'proc')}
                d, _ = par_delay(xs['csi'], xs['proc'], H2, t0)
                delays[D].append(d)
    print('alarm delays collected', round(time.time() - t_start, 1), 's', flush=True)
    rng = np.random.default_rng(1)
    rows = []
    for D in DGRID:
        und = float(np.mean([d is None for d in delays[D]]))
        for pol in POLICIES:
            for Ls in ([0] if pol.startswith('P0') else LS):
                peaks, hm, stale = [], [], []
                for d in delays[D]:
                    tc, h = outcome(pol, d, D, Ls, v_att, f_pass, rng)
                    peaks.append(b * sigL * min(tc, D)); hm.append(h)
                    stale.append(d is not None and d + Ls >= 2 * D)
                rows.append(dict(D=D, policy=pol, Ls=Ls,
                                 peak_med=float(np.median(peaks)), peak_p95=float(np.percentile(peaks, 95)),
                                 undefended_peak=b * sigL * D, healthy_min=float(np.mean(hm)),
                                 stale_frac=float(np.mean(stale)), no_alarm_frac=und,
                                 alarm_med=float(np.median([CAP if d is None else d for d in delays[D]]))))
    json.dump(dict(rows=rows, b=b, sigma_L=sigL, v_att=v_att, f_pass=f_pass,
                   n_samples=R * n_onset), open(os.path.join(outdir, 'hitandrun_results.json'), 'w'), indent=1)
    print('done', round(time.time() - t_start, 1), 's')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'results')
