# Pre-registration, v3 analyses

Written 28 Nov 2026, before any of the runs below. Results are reported whether they pass or fail.

## B1. Calibrated intervals for the floor estimate

**Problem.** In the semi-synthetic KASCADE benchmark (`analysis/kcdc/run_kcdc_floor_benchmark.py`), the
shower-bootstrap interval of the reference floor estimate (standardised features, Euclidean metric,
K = 10) covers the true floor in fewer than 95% of replicates, because the estimate reads slightly
high and the bootstrap ignores that bias.

**Procedure to be tested** (script `analysis/kcdc/run_kcdc_floor_calib.py`).

- Samples: the 12 samples of the benchmark (QGSJET-II-04, EPOS-LHC, SIBYLL-2.3d × station-level
  sample and the decades 10^14–10^15, 10^15–10^16, 10^16–10^17 eV), same events, same split, same
  semi-synthetic surface g(X) and noise level s(X) as the benchmark.
- Calibration family F0: y = g(X) + s(X)·ξ_shower, 20 replicates per sample (as in the benchmark).
- Calibration constants, per *decade group* (station sample; each of the three decades), pooled over
  the three interaction models (60 replicates per group):
  - relative bias b = mean over replicates of (estimate / true floor − 1);
  - inflation κ = the 95th percentile, over replicates, of |estimate/(1+b) − true floor| divided by
    1.96 × the shower-bootstrap standard deviation of the estimate.
- Calibrated interval: centre estimate/(1+b), half-width 1.96·κ·sd_boot/(1+b).

**Held-out validation** (never used to fit b or κ), 10 replicates per sample and family:

- F1: noise 0.6·s(X) (lower noise, so the curvature bias is relatively larger);
- F2: noise 1.5·s(X);
- F3: homoscedastic noise with the same floor as F0;
- F4: stronger heteroscedasticity, noise ∝ s(X)², rescaled to the same floor as F0.

**Control first.** Constant noise 0.10 on the same surface must be recovered within 10% (as in the
benchmark); the script aborts otherwise.

**Pass/fail criterion (gate).** For each decade group, the calibrated interval's coverage pooled over
F1–F4 (120 intervals per group, binomial SE about 2 points) lies within 92–97%. 

- All four groups pass: the paper may report the calibrated interval as an empirical procedure,
  validated on held-out noise families in this geometry. It is still not a bound and not a coverage
  theorem.
- Any group fails: report the failure, with the per-family coverage, and keep the current wording
  (the shower interval is a lower limit on the uncertainty).

**Expected failure mode, stated in advance.** The relative bias depends on the noise level (the
curvature term is roughly fixed in absolute terms), so F1 may under-cover and F2 over-cover. If so,
that is a finding about the estimator, not a reason to change the procedure after the fact.

**Not allowed after seeing results:** changing the families, the gate, the pooling, or the quantile
that defines κ. Any further variant is reported as exploratory.
