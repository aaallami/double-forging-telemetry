# double-forging-telemetry

Code for the paper "Mitigating Double-Forging Attacks on Oilfield Wireless Telemetry" (A. Allami and M. S. Aljumaily, submitted to IEEE Access). It reproduces every simulation table and figure in the paper, along with the validation on public datasets.

## Overview

A wireless field device in an oilfield is authenticated at two layers:

- Physical layer: the receiver extracts a channel state information (CSI) fingerprint from each packet and scores it against the device's enrolled Gaussian model using the Mahalanobis distance.
- Process layer: physics residuals from an imperfect digital twin of a pump, pipeline and tank plant check whether the reported pressure, flow and level values are consistent with each other.

Each layer's score is turned into a split-conformal p-value. The p-values are fused per packet (Fisher and min-p) and also tracked over time with CUSUM detectors.

A double-forging attacker forges both layers at once. It mimics the victim's CSI from leaked logs (`n_obs` packets, pre-equalization error `sigma_pe`) and adds a process bias that is small enough to pass the process check. The code measures how much bias such an attacker can add without being detected and how long detection takes. It also measures how much level error builds up before containment under three containment policies, for different latencies of a slower confirmation loop.

The simulated channel is a 915 MHz, 16-subcarrier multipath model. The full list of attackers and parameters is in the module docstring of `xlayer/sim.py`.

## Layout

```
xlayer/
    sim.py          channel, plant, attackers, per-packet detection (Tables II-III)
    exposure.py     CUSUM detection and containment policies (Tables IV-V)
    hitandrun.py    hit-and-run attacker (Table VI)
validation/
    hai.py          process-layer detector on HAI 21.03
    csi.py          CSI detector on measured Intel 5300 CSI
    sim_reference.py  simulated curves for comparison
plots/              figure scripts
figures/            pre-rendered figures, numbered as in the paper
```

## Installation

Python 3.9 or later is required.

```
git clone https://github.com/aaallami/double-forging-telemetry.git
cd double-forging-telemetry
pip install -r requirements.txt
```

Run all commands from the repository root, so that `xlayer` and `validation` are importable.

## Usage

To produce the simulation results and Figs. 1-4 and 7-9 in `results/`, run:

```
make
```

This takes about one minute. To produce the same results without make, run:

```
python -m xlayer.sim results
python -m xlayer.exposure results
python -m xlayer.hitandrun results
python plots/simulation.py results
python plots/exposure.py results
python plots/hitandrun.py results
```

Run the three `xlayer` modules in this order, because `exposure` imports `sim` and `hitandrun` reads `exposure_results.json`. All seeds are fixed.

The figure scripts leave the "Fig. N" titles off, since the numbering is set by the LaTeX captions. Add `--titles` to put them back (for example, `python plots/simulation.py results --titles`).

| Output | Paper |
|---|---|
| `results.json` | Tables II, III |
| `fig01_attack_classes.png` ... `fig04_robustness.png` | Figs. 1-4 |
| `validation/hai_results.json`, `validation/csi_results.json` | Section VI-E |
| `validation/fig05_csi_measured.png`, `validation/fig06_hai_residuals.png` | Figs. 5, 6 |
| `exposure_results.json` | Tables IV, V |
| `fig07_sequential_delay.png`, `fig08_policy_tradeoff.png` | Figs. 7, 8 |
| `hitandrun_results.json` | Table VI |
| `fig09_hit_and_run.png` | Fig. 9 |

The published numbers were generated with Python 3.13, numpy 2.5 and scipy 1.18. With older scipy releases, a few values of the Bessel-function curve in `results.json` differ at about 1e-16.

## Public-data validation

```
make validation
```

This clones both datasets into `data/` (about 2 GB) and writes its results to `results/validation/`. It takes about 12 minutes, most of which is spent in `validation.csi`. The datasets are not redistributed here. See their repositories for terms of use:

- HAI 21.03, https://github.com/icsdataset/hai (only `hai-21.03/` is used)
- Zhu et al., CSI dataset for indoor localization, https://github.com/qiang5love1314/CSI-dataset-for-indoor-localization

If the datasets are already on disk, the steps are:

```
python -m validation.hai <path>/hai/hai-21.03 results/validation
python -m validation.csi <path>/csi results/validation/hai_scores_for_fusion.npz results/validation
python -m validation.sim_reference results/validation/sim_reference.json
python plots/validation.py results/validation
```

`validation.csi` pairs its CSI p-values with the HAI level residual, so `validation.hai` has to run first.

## Citation

```bibtex
@article{allami2026doubleforging,
  author  = {Allami, Ali and Aljumaily, Mustafa S.},
  title   = {Mitigating Double-Forging Attacks on Oilfield Wireless Telemetry},
  journal = {IEEE Access},
  year    = {2026},
  note    = {Submitted}
}
```

## License

MIT. See [LICENSE](LICENSE).
