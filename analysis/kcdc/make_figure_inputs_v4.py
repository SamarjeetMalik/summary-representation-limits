"""Corrected event-level inputs for the redrawn EPJ C figures.

Writes analysis/kcdc/kcdc_figure_inputs_v4.json:
  muon_equipped  which of the 252 stations carry a muon detector (the 192 labelled '2 e/');
  lateral        mean log10(1 + deposit) per annulus. Muon means use equipped stations only.
                 Standard errors are taken over events, so correlated stations are not overcounted;
  scale_errors   standard error of the measured mean log10 Nmu in each log10 Ne bin (zenith < 30 deg);
  species        knee-weighted share of each primary in the simulated "mixture", per decade.
"""
import csv, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'data', 'kcdc')
POS, det = np.zeros((252, 2)), [''] * 252
for r in csv.DictReader(open(os.path.join(HERE, 'kascade_station_coordinates.csv'))):
    i = int(r['station_id']) - 1; POS[i] = [float(r['x_m']), float(r['y_m'])]; det[i] = r['detectors']
EQ = np.array([d.startswith('2') for d in det]); assert EQ.sum() == 192
R = {'muon_equipped': EQ.astype(int).tolist()}
RB = np.arange(0, 141, 10.0); NB = len(RB) - 1
R['lateral'] = {'r_edges': RB.tolist(), 'models': {}}
MODELS = (('QGSJET-II-04', '', 'qgs4'), ('EPOS-LHC', '_epos', 'epos'), ('SIBYLL-2.3d', '_sibyll', 'sibyll'))
for name, suf, _ in MODELS:
    G = np.load(os.path.join(D, 'kcdc_station_features%s.npz' % suf)); Gd = np.load(os.path.join(D, 'kcdc_station_dense%s.npz' % suf))
    ze = G['Ze'] if np.nanmax(G['Ze']) > 3.2 else np.degrees(G['Ze'])
    w = (G['TrEP'] - 9 >= 5.4) & (G['TrEP'] - 9 < 5.6) & (ze < 30) & (np.hypot(G['Xc'], G['Yc']) < 60)
    out = {}
    for p, nm in ((14, 'proton'), (5626, 'iron')):
        idx = np.where(w & (G['TrPP'] == p))[0][:20000]
        rr = np.hypot(POS[None, :, 0] - G['Xc'][idx, None], POS[None, :, 1] - G['Yc'][idx, None])
        b = np.digitize(rr, RB) - 1; ok = (b >= 0) & (b < NB); prof = {'n': int(len(idx))}
        for key, mask in (('e', np.ones(252, bool)), ('mu', EQ)):
            v = np.log10(1 + np.maximum(Gd['dense_' + key][idx].astype(float), 0)); use = ok & mask[None, :]
            ev = np.repeat(np.arange(len(idx)), use.sum(1)); bb = b[use]; vv = v[use]
            cnt = np.zeros((len(idx), NB)); val = np.zeros((len(idx), NB))
            np.add.at(cnt, (ev, bb), 1); np.add.at(val, (ev, bb), vv)
            prof[key] = (val.sum(0) / np.maximum(cnt.sum(0), 1)).round(4).tolist()
            se = []
            for j in range(NB):
                q = cnt[:, j] > 0; m = val[q, j] / cnt[q, j]
                se.append(round(float(m.std(ddof=1) / np.sqrt(q.sum())), 5) if q.sum() > 1 else None)
            prof[key + '_se'] = se
            prof[key + '_occupancy'] = (cnt > 0).mean(0).round(4).tolist()  # share of events with a station in the bin
        out[nm] = prof
    R['lateral']['models'][name] = out

M = np.load(os.path.join(D, 'kcdc_measured.npz'))
ze = M['Ze'] if np.nanmax(M['Ze']) > 3.2 else np.degrees(M['Ze'])
ok = (M['E'] >= 14) & (M['E'] < 18) & (ze < 30) & (np.hypot(M['Xc'], M['Yc']) <= 91) & (M['Ne'] >= 4.0)
for k in ('E', 'Ne', 'Nmu', 'Age', 'Xc', 'Yc'):
    ok &= np.isfinite(M[k])
Ne, Nm = M['Ne'][ok], M['Nmu'][ok]; R['scale_errors'] = []
for a in np.arange(4.0, 6.76, .25):
    q = (Ne >= a) & (Ne < a + .25); R['scale_errors'].append({'ne': [float(a), float(a + .25)], 'n': int(q.sum()), 'mean': round(float(Nm[q].mean()), 4), 'se': round(float(Nm[q].std(ddof=1) / np.sqrt(q.sum())), 5)})


def knee(x):
    return np.where(x < 15.6, 10 ** (-0.7 * (x - 14)), 10 ** (-0.7 * 1.6 - 1.1 * (x - 15.6)))


R['species'] = {}
for name, _, tag in MODELS:
    S = np.load(os.path.join(D, 'kcdc_kascade_%s.npz' % tag))
    z = S['Ze'] if np.nanmax(S['Ze']) > 3.2 else np.degrees(S['Ze'])
    o = (S['E'] >= 14) & (S['E'] < 18) & (z < 40) & (np.hypot(S['Xc'], S['Yc']) <= 91) & (S['Ne'] >= 4.0)
    for k in ('E', 'Ne', 'Nmu', 'Age', 'Xc', 'Yc'):
        o &= np.isfinite(S[k])
    W = knee(S['TrEP']); R['species'][name] = {}
    for lo in (14, 15, 16):
        q = o & (S['E'] >= lo) & (S['E'] < lo + 1); t = W[q].sum()
        R['species'][name]['%d-%d' % (lo, lo + 1)] = {str(p): round(float(W[q & (S['TrPP'] == p)].sum() / t), 4) for p in (14, 402, 1206, 2814, 5626)}
json.dump(R, open(os.path.join(HERE, 'kcdc_figure_inputs_v4.json'), 'w'))
print('wrote kcdc_figure_inputs_v4.json')
print(json.dumps(R['species']['QGSJET-II-04']))
print('largest SE: e %.5f, mu %.5f' % (max(v for g in R['lateral']['models'].values() for p in g.values() for v in p['e_se'] if v),
                                        max(v for g in R['lateral']['models'].values() for p in g.values() for v in p['mu_se'] if v)))
print('scale SE', [x['se'] for x in R['scale_errors']])
