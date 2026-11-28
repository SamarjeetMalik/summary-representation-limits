"""Table and macros for B4 (revised) of PREREG_v3.md: the audit on the KASCADE-Grande COMBINED reconstruction,
for QGSJET-II-04, EPOS-LHC and SIBYLL-2.3d.

Reads analysis/kcdc/kcdc_energy_results_comb[_epos|_sibyll].json (run_kcdc_energy.py, KCDC_GEN=comb...,
DECADES=15,16,17), kcdc_floor_sens_comb[...]_d{15-16,16-17}.json (run_kcdc_floor_sens.py), the KASCADE results
kcdc_energy_results[_epos|_sibyll].json for the side-by-side shares, and the converted npz files for shower
counts. Writes tables/comb_values.tex and tables/e_comb.tex.
Run: python analysis/kcdc/make_comb_tables.py [TABLE_DIR]
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, 'data', 'kcdc')
TAB = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'tables')
GENS = [('', 'QGSJET-II-04'), ('_epos', 'EPOS-LHC'), ('_sibyll', 'SIBYLL-2.3d')]
DEC = [('15-16', 'Two'), ('16-17', 'Three')]
from decimal import Decimal, ROUND_HALF_UP
half = lambda v, q: Decimal(repr(float(v))).quantize(Decimal(q), rounding=ROUND_HALF_UP)
f4 = lambda v: str(half(v, '0.0001'))
pm = lambda v: ('%+.1f' % float(half(v, '0.1'))).replace('+-', '-')
pc0 = lambda v: '%d' % int(half(v, '1'))
cm = lambda v: '{:,}'.format(v).replace(',', '{,}')
C = {g: json.load(open(os.path.join(HERE, 'kcdc_energy_results_comb%s.json' % g))) for g, _ in GENS}
K = {g: json.load(open(os.path.join(HERE, 'kcdc_energy_results%s.json' % g))) for g, _ in GENS}
S = {(g, d): json.load(open(os.path.join(HERE, 'kcdc_floor_sens_comb%s_d%s.json' % (g, d)))) for g, _ in GENS for d, _ in DEC}


def keys(d, m=None):
    m = np.ones(len(d['TrEP']), bool) if m is None else m
    return np.unique(np.column_stack([d['TrEP'][m], d['TrPP'][m].astype(np.float32), d['TrNe'][m], d['TrNm'][m]]), axis=0)


def npz(name):
    return np.load(os.path.join(DATA, name))


mac = {}
# showers in the top decade (COMBINED, each model) and in the KASCADE QGSJET-II-04 top decade
top = []
for g, _ in GENS:
    d = npz('kcdc_kascade_comb%s.npz' % g); m = (d['TrEP'] >= 17) & (d['TrEP'] < 18)
    top.append(len(keys(d, m)))
kq = npz('kcdc_kascade_qgs4.npz'); mk = (kq['TrEP'] >= 17) & (kq['TrEP'] < 18)
mac.update({'cbTopShowers': cm(top[0]), 'cbTopShowersMin': cm(min(top)), 'cbTopShowersMax': cm(max(top)),
            'cbKaTopShowers': cm(len(keys(kq, mk)))})
# showers of each COMBINED set that also appear in the same model's KASCADE set
ov = []
for g, _ in GENS:
    a = set(map(tuple, keys(npz('kcdc_kascade_comb%s.npz' % g))))
    b = set(map(tuple, keys(npz('kcdc_kascade_%s.npz' % (g[1:] or 'qgs4')))))
    ov.append(100 * len(a & b) / len(a))
mac.update({'cbOverlapMin': '%.1f' % min(ov), 'cbOverlapMax': '%.1f' % max(ov)})
# showers in 10^16-10^17 eV per model
m16 = [len(keys(d, (d['TrEP'] >= 16) & (d['TrEP'] < 17))) for d in (npz('kcdc_kascade_comb%s.npz' % g) for g, _ in GENS)]
mac.update({'cbThreeShowersMin': cm(min(m16)), 'cbThreeShowersMax': cm(max(m16)),
            'cbThreeShowersEpos': cm(m16[1]), 'cbThreeShowersSib': cm(m16[2])})

for d, w in DEC:
    rs = [C[g][d] for g, _ in GENS]
    ex = [r['gb_excess_pct'] for r in rs]
    sh = [r['oracle_share_of_variance_pct'] for r in rs]
    ka = [K[g][d]['oracle_share_of_variance_pct'] for g, _ in GENS]
    ko = [100 * (r['kcdc_estimate']['calibrated_sigma'] / r['sigma']['GradBoost'] - 1) for r in rs]
    ksp = [r['kcdc_estimate']['by_primary_calibrated']['spread'] for r in rs]
    kka = [K[g][d]['kcdc_estimate']['by_primary_calibrated']['spread'] for g, _ in GENS]
    mlp = [abs(100 * (r['sigma']['MLP'] / r['sigma']['GradBoost'] - 1)) for r in rs]
    cilo = [r['gb_excess_ci'][0] for r in rs]; cihi = [r['gb_excess_ci'][1] for r in rs]
    sens = [S[(g, d)]['gb_excess_range_pct'] for g, _ in GENS]
    scis = [S[(g, d)]['gb_excess_ci_shower'] for g, _ in GENS]
    mac.update({
        'cb%sExMin' % w: pm(min(ex)), 'cb%sExMax' % w: pm(max(ex)),
        'cb%sShareMin' % w: pc0(min(sh)), 'cb%sShareMax' % w: pc0(max(sh)),
        'cb%sKaShareMin' % w: pc0(min(ka)), 'cb%sKaShareMax' % w: pc0(max(ka)),
        'cb%sKcalOverMin' % w: pc0(min(ko)), 'cb%sKcalOverMax' % w: pc0(max(ko)),
        'cb%sKcalSpreadMin' % w: '%.2f' % min(ksp), 'cb%sKcalSpreadMax' % w: '%.2f' % max(ksp),
        'cb%sKaKcalSpreadMax' % w: '%.2f' % max(kka),
        'cb%sMLPdiffMax' % w: '%.1f' % max(mlp),
        'cb%sSensLo' % w: pm(min(s[0] for s in sens)), 'cb%sSensHi' % w: pm(max(s[1] for s in sens)),
        'cb%sNciExclZero' % w: str(sum(lo > 0 or hi < 0 for lo, hi in zip(cilo, cihi))),
        'cb%sNsensCiExclZero' % w: str(sum(lo > 0 or hi < 0 for lo, hi in scis))})
# top decade: does the floor estimate fall below the oracle on every model?
tf = [(C[g]['17-18']['floor'], C[g]['17-18']['oracle']) for g, _ in GENS]
mac['cbTopBelowN'] = str(sum(f < o for f, o in tf))

# decomposition of the calibrated COMBINED estimate's deficit: within-primary sigma ratio to boosting, and the
# share of the variance gap carried by between-primary differences in mean bias (primaries weighted equally)
wr, bs = [], []
for g, _ in GENS:
    for d, _ in DEC:
        r = C[g][d]; kc = r['kcdc_estimate']['by_primary_calibrated']; gb = r['by_primary']['GradBoost']
        wr += [kc['sigma'][p] / gb['sigma'][p] for p in kc['sigma']]
        bk = np.array(list(kc['mean_bias'].values())); bg = np.array(list(gb['mean_bias'].values()))
        bs.append(100 * (bk.var() - bg.var()) / (r['kcdc_estimate']['calibrated_sigma'] ** 2 - r['sigma']['GradBoost'] ** 2))
mac.update({'cbWithinMin': '%.1f' % float(half(min(wr), '0.1')), 'cbWithinMax': '%.1f' % float(half(max(wr), '0.1')),
            'cbBetweenMin': pc0(min(bs)), 'cbBetweenMax': pc0(max(bs))})
# settings at which SIBYLL-2.3d, 1e16-1e17 eV, exceeds 5%
Ssib = S[('_sibyll', '16-17')]; gbs = Ssib['gb_sigma']
mac['cbSibNsettings'] = {1: 'one setting', 2: 'two settings', 3: 'three settings'}.get(
    sum(100 * (gbs / v - 1) > 5 for sc in Ssib['gamma'].values() for v in sc.values()), 'several settings')

# pre-registered criteria, per model
crit = {}
for g, name in GENS:
    r2, r3 = C[g]['15-16'], C[g]['16-17']
    s2, s3 = S[(g, '15-16')]['gb_excess_range_pct'], S[(g, '16-17')]['gb_excess_range_pct']
    crit[name] = {'R1': abs(r2['gb_excess_pct']) <= 2.2 and abs(r3['gb_excess_pct']) <= 5,
                  'R2': r3['oracle_share_of_variance_pct'] < r2['oracle_share_of_variance_pct'],
                  'R3': r2['kcdc_estimate']['calibrated_sigma'] > r2['sigma']['GradBoost'] and
                        r3['kcdc_estimate']['calibrated_sigma'] > r3['sigma']['GradBoost'],
                  'R1s': max(abs(v) for v in s2) <= 2.2 and max(abs(v) for v in s3) <= 5}
mac['cbNmodelsAllMet'] = str(sum(all(v.values()) for v in crit.values()))
# the one criterion that fails: SIBYLL-2.3d, 10^16-10^17 eV, largest excess over all settings (two decimals,
# because it misses the 5% limit by less than 0.1 point)
mac['cbSibSensThreeHi'] = '%+.2f' % S[('_sibyll', '16-17')]['gb_excess_range_pct'][1]
mac['cbNcrit'] = str(sum(len(v) for v in crit.values())); mac['cbNcritMet'] = str(sum(sum(v.values()) for v in crit.values()))

os.makedirs(TAB, exist_ok=True)
with open(os.path.join(TAB, 'comb_values.tex'), 'w') as fh:
    fh.write('%% generated by analysis/kcdc/make_comb_tables.py; do not edit\n')
    for a, b in mac.items():
        fh.write('\\newcommand{\\%s}{%s}\n' % (a, b))

rows = []
lab = {'15-16': '$10^{15}$--$10^{16}$', '16-17': '$10^{16}$--$10^{17}$'}
for d, _ in DEC:
    for i, (g, name) in enumerate(GENS):
        r = C[g][d]
        rows.append('%s & %s & %s & %s & %s & %s & $%s$ & $[%s,%s]$ & %s & %s\\%% & %s \\\\' % (
            lab[d] if i == 0 else '', name, cm(r['n_events']), f4(r['sigma']['GradBoost']), f4(r['sigma']['MLP']),
            f4(r['floor']), pm(r['gb_excess_pct']), pm(r['gb_excess_ci'][0]), pm(r['gb_excess_ci'][1]),
            f4(r['oracle']), pc0(r['oracle_share_of_variance_pct']), f4(r['kcdc_estimate']['calibrated_sigma'])))
    if d == '15-16':
        rows.append('\\midrule')
tex = r"""% generated by analysis/kcdc/make_comb_tables.py; do not edit
\begin{table*}[tb]
\caption{The audit on the KASCADE-Grande COMBINED reconstruction, by decade of true energy and interaction
model, with the decade known; a uniform random subsample of at most 300{,}000 events per decade, split by
shower. $\sigma$ of $\hat y-y$ for $y=\lgE$ for boosting and the multilayer perceptron (MLP). Boosting's
excess over the floor estimate is in per cent, with a shower-bootstrap interval (a lower limit on the
uncertainty). The share is the fraction of boosting's error variance removed by true particle numbers. The
last column is the collaboration's COMBINED energy estimate $E$, calibrated on the training events. The
decade $10^{17}$--$10^{18}$\,eV holds only $\cbTopShowersMin$ to $\cbTopShowersMax$ distinct showers per
model and is not interpreted. Pre-registered criteria: the plateau (excess within $\pm2.2\%$ and $\pm5\%$, judged on the
point estimate), the falling share and the gain over $E$ are met on all three models; the plateau under every
estimator setting is met on QGSJET-II-04 and EPOS-LHC and not on SIBYLL-2.3d, where the excess over all
settings reaches $\cbSibSensThreeHi\%$ between $10^{16}$ and $10^{17}$\,eV}
\label{tab:comb}
\centering\footnotesize\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{llrcccccccc}
\toprule
decade (eV) & model & events & boosting & MLP & floor est. & excess (\%) & interval & oracle & share & COMBINED $E$ \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open(os.path.join(TAB, 'e_comb.tex'), 'w').write(tex)
json.dump(crit, open(os.path.join(HERE, 'comb_criteria.json'), 'w'), indent=1)
print(json.dumps(crit, indent=1))
print(mac)
