# B2 and B3 outcomes (30 Nov 2026)

Gates are those of `PREREG_v3.md` (written 28 Nov 2026, before training). Nothing below changes them.
Numbers are produced by `analysis/kcdc/analyse_b2b3.py` (writes `analysis/kcdc/b2b3_results.json`).

## B2: four encoders x three models x two windows, five seeds (24 jobs, all completed, none rerun)

| Gate | Outcome |
|---|---|
| 1. Pairs distinguishable (|Δmean| > 2·sqrt(sd₁²/5+sd₂²/5)) | 20 of 36 pairs |
| 2. "About a tenth": every mean share within 5–15% | **met**: 5.5–11.9% |
| 3. Graph network's advantage real if distinct from small CNN in ≥ 4 of 6 cells | **met**: 4 of 6, gain 1.3–3.3 points |

Failed seeds: 3 of 120 residual trainings ended at exactly boosting's σ (EPOS resnet 5–6, EPOS gnn 5–6,
SIBYLL gnn 5–6). Counted, not dropped, as pre-registered. They make the two lower-window gnn cells
indistinguishable from the CNN.

## B3: graph network with relative + absolute positions, 1.5M QGSJET events, lgE/GeV in [5,6]

| | σ | gap share |
|---|---|---|
| null control (shuffled images) | 0.1473 | 0.0% (gate < 1%: **met**) |
| three-seed ensemble | 0.1437 | **6.9%**: strong-negative band (< 15%) |
| seed 44 (the only one that trained) | 0.1408 | 12.3% |
| boosting + engineered station features | 0.1426 | 9.0% |

σ_nine 0.1473, σ_oracle 0.0806 on the same test events.

## Deviations found after the runs

- Seeds 42 and 43 of B3 failed to train (σ exactly boosting's); the ensemble understates a trained network.
- All B2 and B3 runs used the script default of 20 epochs. The paper's earlier graph-network runs used 40,
  the residual network 30 and the transformer 12. The pre-registration did not fix the epoch budget, but B3
  said "the graph network of the paper". On QGSJET 5–6 the gnn seed-ensemble share is 11.2% at 40 epochs
  and 11.2% at 20.
- Any rerun at 40 epochs or with more seeds would be exploratory under the pre-registration.
