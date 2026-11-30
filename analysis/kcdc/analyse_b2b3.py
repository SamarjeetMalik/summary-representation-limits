"""B2 and B3 analysis against the gates fixed in PREREG_v3.md (written 28 Nov 2026, before training).

Usage: python3 analysis/kcdc/analyse_b2b3.py <tables_dir>
Reads analysis/kcdc/b2/results/kcdc_b2_*.json, analysis/kcdc/b3/kcdc_b3_gnnall_e56[_null].json and
the matching kcdc_floor_results*.json; writes b2b3_results.json here and, in <tables_dir>,
b2b3_values.tex (macros) and e_b2.tex (table).
"""
import json, math, os, sys
from itertools import combinations

K = os.path.dirname(os.path.abspath(__file__))
TAB = sys.argv[1] if len(sys.argv) > 1 else os.path.join(K, '..', '..', 'tables')
ENC = [('small', 'small CNN'), ('resnet', 'residual network'), ('settx', 'station transformer'),
       ('gnn', 'graph network')]
GENS = [('qgs4', '', 'QGSJET-II-04'), ('epos', '_epos', 'EPOS-LHC'), ('sibyll', '_sibyll', 'SIBYLL-2.3d')]
WIN = [('', '$14$--$15$'), ('_e67', '$15$--$16$')]   # true log10(E/eV); files are GeV 5-6, 6-7


def b2name(enc, g, w):
    if g == 'qgs4':
        return 'kcdc_b2_%s_%s.json' % (enc, 'e67' if w else 'qgs4')
    return 'kcdc_b2_%s_%s%s.json' % (enc, g, w)


def share(s9, so, x):
    return 100 * (s9 ** 2 - x ** 2) / (s9 ** 2 - so ** 2)


def mean(v):
    return sum(v) / len(v)


def sd(v):
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


cells, out = [], {'cells': {}}
for g, fs, glab in GENS:
    for w, wlab in WIN:
        F = json.load(open(os.path.join(K, 'kcdc_floor_results%s%s.json' % (fs, w))))
        s9, so = F['oracle']['sigma_nine'], F['oracle']['sigma_true_sizes']
        c = {'model': glab, 'window': wlab, 'sigma_nine': s9, 'sigma_oracle': so, 'enc': {}}
        for e, _ in ENC:
            R = json.load(open(os.path.join(K, 'b2', 'results', b2name(e, g, w))))
            r = R['cnn']['residual on GB(nine)']
            assert len(r['sigma_seeds']) == 5, (e, g, w)
            assert abs(R['gb_nine'] - s9) < 6e-4, ('sample mismatch', e, g, w, R['gb_nine'], s9)
            sh = [share(s9, so, x) for x in r['sigma_seeds']]
            dead = sum(1 for d in r['vs_nine_single'] if d['delta'] == 0 and d['ci'] == [0, 0]
                       or (abs(d['delta']) < 1e-9 and abs(d['ci'][0]) < 1e-9 and abs(d['ci'][1]) < 1e-9))
            c['enc'][e] = {'shares': sh, 'mean': mean(sh), 'sd': sd(sh), 'gb_nine': R['gb_nine'],
                           'sigma_ens': r['sigma_ensemble'], 'ens_share': share(s9, so, r['sigma_ensemble']),
                           'dead_seeds': dead}
        pairs = {}
        for a, b in combinations([e for e, _ in ENC], 2):
            A, B = c['enc'][a], c['enc'][b]
            thr = 2 * math.sqrt(A['sd'] ** 2 / 5 + B['sd'] ** 2 / 5)
            pairs['%s-%s' % (a, b)] = {'diff': A['mean'] - B['mean'], 'thr': thr,
                                       'distinct': abs(A['mean'] - B['mean']) > thr}
        c['pairs'] = pairs
        key = '%s%s' % (g, w)
        out['cells'][key] = c
        cells.append((key, c))

# best and worst encoder per cell
for k, c in cells:
    order = sorted(c['enc'], key=lambda e: -c['enc'][e]['mean'])
    c['best'], c['worst'] = order[0], order[-1]

allmeans = [c['enc'][e]['mean'] for _, c in cells for e, _ in ENC]
gate2 = all(5 <= m <= 15 for m in allmeans)
gnn_small = [(k, c['pairs']['small-gnn']) for k, c in cells]
gnn_better = sum(1 for _, p in gnn_small if p['distinct'] and p['diff'] < 0)
gnn_distinct = sum(1 for _, p in gnn_small if p['distinct'])
npairs = sum(len(c['pairs']) for _, c in cells)
ndistinct = sum(1 for _, c in cells for p in c['pairs'].values() if p['distinct'])
dead = sum(c['enc'][e]['dead_seeds'] for _, c in cells for e, _ in ENC)
out['gates'] = {'gate2_about_a_tenth': gate2, 'mean_min': min(allmeans), 'mean_max': max(allmeans),
                'gate3_gnn_cells_distinct_and_better': gnn_better, 'gate3_gnn_cells_distinct': gnn_distinct,
                'gate3_pass': gnn_better >= 4, 'pairs_distinct': ndistinct, 'pairs_total': npairs,
                'dead_seeds': dead}


# ------------------------------------------------------------------ B3
F3 = json.load(open(os.path.join(K, 'kcdc_floor_results_e56.json')))
s9, so = F3['oracle']['sigma_nine'], F3['oracle']['sigma_true_sizes']
M3 = json.load(open(os.path.join(K, 'b3', 'kcdc_b3_gnnall_e56.json')))
N3 = json.load(open(os.path.join(K, 'b3', 'kcdc_b3_gnnall_e56_null.json')))
for J in (M3, N3):
    assert abs(J['gb_nine'] - s9) < 6e-4, ('B3 sample mismatch', J['gb_nine'], s9)
r3, n3 = M3['cnn']['residual on GB(nine)'], N3['cnn']['residual on GB(nine)']
b3 = {'sigma_nine': s9, 'sigma_oracle': so, 'n_events': M3['n_events'], 'n_test': M3['n_test'],
      'null_share': share(s9, so, n3['sigma_ensemble']), 'ens_share': share(s9, so, r3['sigma_ensemble']),
      'seed_shares': [share(s9, so, x) for x in r3['sigma_seeds']],
      'seeds_at_base': sum(1 for x in r3['sigma_seeds'] if abs(x - s9) < 5e-5),
      'eng_share': share(s9, so, M3['gb_engineered']), 'sigma_ens': r3['sigma_ensemble'],
      'gb_engineered': M3['gb_engineered'], 'vs_eng': r3['vs_engineered']}
b3['null_pass'] = b3['null_share'] < 1
b3['band'] = 'substantial' if b3['ens_share'] > 20 else ('strong negative' if b3['ens_share'] < 15 else 'inconclusive')
out['b3'] = b3
json.dump(out, open(os.path.join(K, 'b2b3_results.json'), 'w'), indent=1)

# ------------------------------------------------------------------ macros and table
W = {}
W['btMeanMin'] = '%.1f' % min(allmeans); W['btMeanMax'] = '%.1f' % max(allmeans)
W['btPairsDistinct'] = str(ndistinct); W['btPairsTotal'] = str(npairs)
W['btGnnBetter'] = str(gnn_better); W['btGnnDistinct'] = str(gnn_distinct)
W['btDeadSeeds'] = str(dead)
W['btTrainings'] = str(sum(len(c['enc'][e]['shares']) for _, c in cells for e, _ in ENC))
gains = [-p['diff'] for _, p in gnn_small if p['distinct'] and p['diff'] < 0]
W['btGnnGainMin'] = '%.1f' % min(gains); W['btGnnGainMax'] = '%.1f' % max(gains)
W['btGnnQEns'] = '%.1f' % out['cells']['qgs4']['enc']['gnn']['ens_share']
W['btGnnQMean'] = '%.1f' % out['cells']['qgs4']['enc']['gnn']['mean']
W['btGnnBest'] = str(sum(1 for _, c in cells if c['best'] == 'gnn'))
sds = [c['enc'][e]['sd'] for _, c in cells for e, _ in ENC]
W['btSdMin'] = '%.1f' % min(sds); W['btSdMax'] = '%.1f' % max(sds)
for e, _ in ENC:
    v = [c['enc'][e]['mean'] for _, c in cells]
    W['bt%sMin' % e.capitalize()] = '%.1f' % min(v); W['bt%sMax' % e.capitalize()] = '%.1f' % max(v)
W['btThreeNull'] = '%.1f' % abs(b3['null_share']); W['btThreeEns'] = '%.1f' % b3['ens_share']
W['btThreeBest'] = '%.1f' % max(b3['seed_shares']); W['btThreeEng'] = '%.1f' % b3['eng_share']
W['btThreeAtBase'] = str(b3['seeds_at_base']); W['btThreeEvents'] = '{:,}'.format(b3['n_events']).replace(',', '{,}')
W['btThreeSigNine'] = '%.4f' % s9; W['btThreeSigOracle'] = '%.4f' % so; W['btThreeSigEns'] = '%.4f' % b3['sigma_ens']
W['btThreeSigEng'] = '%.4f' % b3['gb_engineered']
os.makedirs(TAB, exist_ok=True)
with open(os.path.join(TAB, 'b2b3_values.tex'), 'w') as f:
    f.write('% generated by analysis/kcdc/analyse_b2b3.py; do not edit\n')
    for k in sorted(W):
        f.write('\\newcommand{\\%s}{%s}\n' % (k, W[k]))

rows = []
for g, fs, glab in GENS:
    for w, wlab in WIN:
        c = out['cells'][g + w]
        best = max(round(c['enc'][e]['mean'], 1) for e, _ in ENC)
        cellstr = []
        for e, _ in ENC:
            x = c['enc'][e]
            s = '%.1f \\pm %.1f' % (x['mean'], x['sd'])
            cellstr.append('$\\mathbf{%s}$' % s if round(x['mean'], 1) == best else '$%s$' % s)
        p = c['pairs']['small-gnn']
        rows.append('%s & %s & %s & %s \\\\' % (glab, wlab, ' & '.join(cellstr),
                                                  ('yes' if p['distinct'] else 'no') + (' ($%+.1f$)' % (-p['diff']))))
with open(os.path.join(TAB, 'e_b2.tex'), 'w') as f:
    f.write('''%% generated by analysis/kcdc/analyse_b2b3.py; do not edit
\\begin{table*}[tb]
\\centering\\small
\\caption{Four station encoders on three interaction models and two energy windows, five seeds each.
Entries are the share of the variance gap to the oracle closed by each encoder (mean $\\pm$ standard
deviation over seeds, in \\%%), each trained as a correction to boosting on the nine features; the
largest mean in each row (at the printed precision) is in bold. The last column applies the pre-registered test to the graph
network against the small CNN: the two differ only if their means are more than twice the standard
error of the difference apart (in brackets, graph network minus CNN in points). Encoder means span
$\\btMeanMin$--$\\btMeanMax\\%%$; $\\btPairsDistinct$ of the $\\btPairsTotal$ encoder pairs can be told apart
from seed noise}
\\label{tab:b2}
\\footnotesize\\setlength{\\tabcolsep}{4pt}
\\begin{tabular}{llccccc}
\\toprule
model & $\\lg(E/\\mathrm{eV})$ & small CNN & residual net & transformer & graph net & graph $\\neq$ small? \\\\
\\midrule
%s
\\bottomrule
\\end{tabular}
\\end{table*}
''' % '\n'.join(rows))

print(json.dumps(out['gates'], indent=1))
for k, c in cells:
    print(k, '  '.join('%s %.1f±%.1f(dead %d)' % (e, c['enc'][e]['mean'], c['enc'][e]['sd'], c['enc'][e]['dead_seeds'])
                       for e, _ in ENC), ' distinct:', [p for p, v in c['pairs'].items() if v['distinct']])
print('B3', json.dumps({k: v for k, v in b3.items() if k != 'vs_eng'}, indent=1))
