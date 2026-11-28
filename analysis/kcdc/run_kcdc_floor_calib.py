"""B1 of PREREG_v3.md: calibration replicates for the floor estimate's interval, one sample per run.

Same sample, split, semi-synthetic surface g(X) and noise level s(X) as run_kcdc_floor_benchmark.py.
For the reference setting (standardised, Euclidean, K = 10) and each noise family it records, per
replicate, the estimate, the shower-bootstrap standard deviation and percentile interval, and the
family's true floor:

  F0  g + s(X) xi                 calibration, 20 replicates
  F1  g + 0.6 s(X) xi             held out, 10 replicates
  F2  g + 1.5 s(X) xi             held out
  F3  g + c xi, c = floor of F0   held out (homoscedastic)
  F4  g + a s(X)^2 xi, same floor held out (stronger heteroscedasticity)

xi is standard normal, drawn once per CORSIKA shower. Calibration and validation are done by
calib_pool.py, which never uses F1-F4 to fit anything.

CONTROL FIRST: constant noise 0.10 must be recovered within 10%.
Run:  [KCDC_GEN=epos] [KCDC_DECADE=15-16] python analysis/kcdc/run_kcdc_floor_calib.py
Writes analysis/kcdc/calib/kcdc_floor_calib[_gen][_dDEC].json.
"""
import json, os, warnings
import numpy as np
warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor as GBR
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
GEN = os.environ.get('KCDC_GEN', '')
DEC = os.environ.get('KCDC_DECADE', '')
SUF = ('_' + GEN if GEN else '') + ('_d' + DEC if DEC else '')
NPZ = (os.path.join(ROOT, 'data', 'kcdc', 'kcdc_kascade_%s.npz' % (GEN or 'qgs4')) if DEC else
       os.path.join(ROOT, 'data', 'kcdc', 'kcdc_station_features%s.npz' % ('_' + GEN if GEN else '')))
os.makedirs(os.path.join(HERE, 'calib'), exist_ok=True)
OUT = os.path.join(HERE, 'calib', 'kcdc_floor_calib%s.json' % SUF)
K, KQ, NB = 10, 80, 200
REPS = {'F0': 20, 'F1': 10, 'F2': 10, 'F3': 10, 'F4': 10}

# ---- sample, shower identity and split: identical to run_kcdc_floor_benchmark.py
D = dict(np.load(NPZ))
ze = D['Ze'] if np.nanmax(D['Ze']) > 3.2 else np.degrees(D['Ze'])
y_all = D['TrEP'] - 9.0
ok = np.ones(len(y_all), bool)
for k in ('Ne', 'Nmu', 'Age', 'Xc', 'Yc', 'TrNe', 'TrNm'):
    ok &= np.isfinite(D[k])
lo, hi = ((float(DEC.split('-')[0]) - 9, float(DEC.split('-')[1]) - 9) if DEC else (5, 6))
ok &= (D['Ne'] > 1) & (D['Nmu'] > 0) & (D['TrNe'] > 1) & (D['TrNm'] > 0) & (y_all >= lo) & (y_all <= hi)
if DEC:
    ok &= y_all < hi
ids = np.where(ok)[0]
if DEC and len(ids) > 300000:
    ids = np.sort(np.random.default_rng(1).choice(ids, 300000, replace=False))
y = y_all[ids]
_, shower = np.unique(np.column_stack([D['TrEP'][ids], D['TrPP'][ids].astype(np.float32)]), axis=0, return_inverse=True)
shower = shower.ravel()
ush = np.random.default_rng(0).permutation(np.unique(shower))
is_tr = np.isin(shower, ush[:int(.75 * len(ush))])
tr, te = np.where(is_tr)[0], np.where(~is_tr)[0]
col = lambda k: D[k][ids].astype(float)
Ne, Nmu, age, xc, yc = col('Ne'), col('Nmu'), col('Age'), col('Xc'), col('Yc')
zz = ze[ids].astype(float)
NINE = np.column_stack([Ne, Nmu, Nmu - Ne, age, zz, np.cos(np.radians(zz)), xc, yc, np.hypot(xc, yc)])
print('KASCADE %s %s: %d events, %d test queries' % (GEN or 'qgs4', DEC or 'stations', len(y), len(te)), flush=True)

GB = lambda: GBR(max_iter=600, learning_rate=.06, random_state=42)
g = GB().fit(NINE[tr], y[tr]).predict(NINE)
oof = np.empty(len(tr))
for a, b in GroupKFold(3).split(NINE[tr], groups=shower[tr]):
    oof[b] = GB().fit(NINE[tr][a], y[tr][a]).predict(NINE[tr][b])
s2 = np.clip(GBR(max_iter=300, learning_rate=.06, random_state=43).fit(NINE[tr], (y[tr] - oof) ** 2).predict(NINE), 1e-6, None)
s = np.sqrt(s2)
T0 = float(np.sqrt(s2[te].mean()))
s4 = s2 * T0 / np.sqrt((s2[te] ** 2).mean())
NOISE = {'F0': s, 'F1': 0.6 * s, 'F2': 1.5 * s, 'F3': np.full_like(s, T0), 'F4': s4}
TRUE = {f: float(np.sqrt((n[te] ** 2).mean())) for f, n in NOISE.items()}
print('true floors:', {f: round(v, 5) for f, v in TRUE.items()}, flush=True)

Z = StandardScaler().fit_transform(NINE)
dist, idx = NearestNeighbors(n_neighbors=KQ).fit(Z).kneighbors(Z[te])
other = shower[idx] != shower[te][:, None]
order = np.sort(np.where(other, np.arange(KQ)[None, :], 999), 1)[:, :K]
assert (order < 999).all()
d2, I = np.take_along_axis(dist, order, 1) ** 2, np.take_along_axis(idx, order, 1)


def floor(g2, rows=slice(None)):
    return float(np.sqrt(max(np.polyfit(d2[rows].mean(0), g2[rows].mean(0), 1)[1], 0)))


ug, inv = np.unique(shower[te], return_inverse=True)
order_ = np.argsort(inv, kind='stable'); starts = np.r_[0, np.cumsum(np.bincount(inv))]
boot_rows = [np.concatenate([order_[starts[i]:starts[i + 1]] for i in np.random.default_rng(1000 + b).integers(0, len(ug), len(ug))])
             for b in range(NB)]

xi0 = np.random.default_rng(7).standard_normal(shower.max() + 1)
yc_ = g + 0.10 * xi0[shower]
ctrl = floor(0.5 * (yc_[te][:, None] - yc_[I]) ** 2)
assert abs(ctrl - 0.10) / 0.10 < 0.10, 'constant-noise control failed: %.4f' % ctrl
print('control (constant 0.10): %.4f' % ctrl, flush=True)

rec = {f: [] for f in REPS}
seed0 = {'F0': 100, 'F1': 300, 'F2': 400, 'F3': 500, 'F4': 600}   # F0 seeds = the benchmark's
for f, R in REPS.items():
    for r in range(R):
        xi = np.random.default_rng(seed0[f] + r).standard_normal(shower.max() + 1)
        ys = g + NOISE[f] * xi[shower]
        g2 = 0.5 * (ys[te][:, None] - ys[I]) ** 2
        e = floor(g2)
        bt = np.array([floor(g2, rw) for rw in boot_rows])
        rec[f].append({'est': e, 'sd_boot': float(bt.std(ddof=1)),
                       'pct_lo': float(np.percentile(bt, 2.5)), 'pct_hi': float(np.percentile(bt, 97.5))})
    m = np.mean([x['est'] for x in rec[f]])
    print('  %s: true %.5f  mean estimate %.5f (%+.2f%%)' % (f, TRUE[f], m, 100 * (m / TRUE[f] - 1)), flush=True)

json.dump({'sample': DEC or 'stations', 'generator': GEN or 'qgs4', 'n_events': int(len(y)), 'n_test': int(len(te)),
           'control_constant_0.10': round(ctrl, 4), 'true': TRUE, 'replicates': rec}, open(OUT, 'w'), indent=1)
print('wrote %s' % OUT)
