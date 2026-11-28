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

## B2. All four encoders on all three models, both windows, five seeds

**Question.** Do the four station encoders (small CNN, residual network, station transformer, graph
network) close about the same share of the oracle gap on every interaction model and in both energy
windows, and can differences between them be told apart from seed noise?

**Runs** (`analysis/kcdc/run_kcdc_cnn.py` with `OUTTAG=b2 SEEDS=42,43,44,45,46`, Slurm on debayanlab,
one GPU per job): ENCODER ∈ {small, resnet, settx, gnn} × KCDC_GEN ∈ {qgs4, epos, sibyll} × window
lgE ∈ {[5,6], [6,7]} = 24 jobs, each training image-only and residual models for five seeds. All 24
use one script version; earlier 2–3-seed results are not mixed in.

**Quantities.** For each job, the residual model's share of the oracle variance gap per seed,
(σ²_nine − σ²_enc)/(σ²_nine − σ²_oracle), with σ_nine and σ_oracle from the same sample as in the
paper's station table; its mean and standard deviation over the five seeds.

**Pre-registered statements and gates.**

1. *Encoders are distinguishable* for a pair (same model, same window) only if their mean shares differ
   by more than 2·sqrt(sd₁²/5 + sd₂²/5). Otherwise the paper says the two are indistinguishable.
2. *"About a tenth" survives* if the five-seed mean share of every encoder lies within 5–15% on every
   model and window. If any lies outside, the paper reports the range actually found and drops
   "about a tenth" as a summary.
3. *The graph network's advantage* (currently about one point on two models) is reported as real only
   if statement 1 holds for gnn against small on at least four of the six model × window cells.

Failures are reported. No encoder, seed or window is dropped after seeing results; a job that crashes
is rerun once with the same settings, and a second crash is reported as missing.

## B3. A stronger station model, or a strong negative

Written 28 Nov 2026, before the data extraction and before any B3 training.

**Question.** With everything the release offers and much more training data, how much of the oracle
gap can the station signals close on QGSJET-II-04 in lgE ∈ [5,6]?

**Model** (`ENCODER=gnnall` in `analysis/kcdc/run_kcdc_cnn.py`): the graph network of the paper,
with node inputs e/γ deposit, muon deposit, arrival time, hit flag, position relative to the
reconstructed core *and* absolute position, plus the nine summary features, trained as a
zero-initialised correction to gradient boosting on the nine features (`MODES=residual`). Early
stopping on a validation tenth of the training showers, as for the other large encoders. Three seeds
(42, 43, 44).

**Data.** A new uniform draw of 1,500,000 events from the QGSJET-II-04 release with lgE ∈ [5,6]
(`KCDC_LGE=5-6 NWIN=1500000 extract_stations.py`), about 3.7 times the paper's 410,000-event sample,
with the same shower-disjoint 75/25 split. σ_nine (gradient boosting on the nine features) and
σ_oracle (gradient boosting on true sizes) are computed on the same test events with the protocol of
`run_kcdc_floor.py`.

**Null control, first.** The same model with station images permuted across events (`SHUFFLE=1`, one
seed). It must close less than 1% of the variance gap; if not, the pipeline leaks and no B3 result
counts until that is found and fixed.

**Outcome bands (gap share of the three-seed ensemble).**

- above 20%: the summary leaves substantial information that a stronger station model can use;
- below 15%: a strong negative — with all station inputs and 3.7× the data, the station signals still
  close well under a fifth of the gap, so the totals carry most of what the array measures for this
  learner family;
- 15–20%: inconclusive; reported as such.

Either side of the bands is reported. Neither the bands nor the model are changed after seeing
results; any other model tried afterwards is reported as exploratory.
