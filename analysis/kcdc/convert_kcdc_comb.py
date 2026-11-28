"""Convert the KCDC KASCADE-Grande COMBINED simulation (QGSJET-II-04) to the npz format of convert_kcdc.py.

Input: data/kcdc/grande/COMBINED_Sim_qgs-4_5prim1.root (kcdc.iap.kit.edu/simul/qgsjet4cb/, standard
set, five primaries). Trees: `comb` (COMBINED reconstruction: Ne, Nmu, Age, Ze, Az, Xc, Yc, E, all
log10 where applicable) and `trmc` (MC truth). The file concatenates one block per primary, and
`row_map` counts rows from zero within each block; it is checked that comb and trmc carry the same
row index on every row and that each block counts 0, 1, 2, ..., so the trees are row-aligned.
Output: data/kcdc/kcdc_kascade_comb.npz, read by run_kcdc_energy.py with KCDC_GEN=comb.
Run:  python analysis/kcdc/convert_kcdc_comb.py
"""
import os
import numpy as np
import uproot

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# KCDC_GEN: unset = QGSJET-II-04; 'epos' = EPOS-LHC; 'sibyll' = SIBYLL-2.3d (KCDC's file names differ per model).
GEN = os.environ.get('KCDC_GEN', '')
SRC = os.path.join(ROOT, 'data', 'kcdc', 'grande', {'': 'COMBINED_Sim_qgs-4_5prim1.root',
                                                    'epos': 'COMBINED_Sim_epos-LHC_5prim.root',
                                                    'sibyll': 'COMBINED_Sim_sibyll-23d_5prim.root'}[GEN])
OUT = os.path.join(ROOT, 'data', 'kcdc', 'kcdc_kascade_comb%s.npz' % ('_' + GEN if GEN else ''))
COMB = ['Ne', 'Nmu', 'Age', 'Ze', 'Az', 'Xc', 'Yc', 'E']
TRMC = ['TrEP', 'TrPP', 'TrNe', 'TrNm']

f = uproot.open(SRC)
rm = f['row_map'].arrays(['comb', 'trmc'], library='np')
n = f['comb'].num_entries
assert f['trmc'].num_entries == n == len(rm['comb'])
assert np.array_equal(rm['comb'], rm['trmc']), 'row_map: comb and trmc rows differ'
starts = np.where(rm['comb'] == 0)[0]
expect = np.concatenate([np.arange(b - a) for a, b in zip(starts, np.r_[starts[1:], n])])
assert np.array_equal(rm['comb'], expect), 'row_map is not a per-block 0..n-1 count'
print('row_map: comb and trmc aligned on all %d rows, %d blocks' % (n, len(starts)))
c = f['comb'].arrays(COMB, library='np'); t = f['trmc'].arrays(TRMC, library='np')
d = {k: c[k] for k in COMB}
d.update({k: t[k] for k in TRMC})
d['TrPP'] = d['TrPP'].astype(np.int32)
for k in d:
    if k != 'TrPP':
        d[k] = d[k].astype(np.float32)

# alignment checks. Consecutive rows are copies of the same shower, so a one-row shift would still leave
# corr(Ne, TrNe) near 0.86; the decisive checks are one primary per block and the shower core, which
# differs between the ten placements of a shower.
for a_, b_ in zip(starts, np.r_[starts[1:], n]):
    assert len(np.unique(d['TrPP'][a_:b_])) == 1, 'a row_map block holds more than one primary'
tc = f['trmc'].arrays(['TrXc', 'TrYc'], library='np')
rx = np.corrcoef(d['Xc'], tc['TrXc'])[0, 1]; ry = np.corrcoef(d['Yc'], tc['TrYc'])[0, 1]
med = float(np.median(np.hypot(d['Xc'] - tc['TrXc'], d['Yc'] - tc['TrYc'])))
print('core: corr(Xc, TrXc) = %.3f, corr(Yc, TrYc) = %.3f, median offset %.1f m' % (rx, ry, med))
assert rx > 0.95 and ry > 0.95 and med < 20, 'comb and trmc cores disagree: rows misaligned'
# reconstructed and true sizes and energy of the SAME event must also agree
for a, b in (('Ne', 'TrNe'), ('Nmu', 'TrNm'), ('E', 'TrEP')):
    r = np.corrcoef(d[a], d[b])[0, 1]
    print('corr(%s, %s) = %.3f' % (a, b, r))
    assert r > 0.8, 'comb and trmc look misaligned'
u, k = np.unique(d['TrPP'], return_counts=True)
print('primaries: %s' % dict(zip(u.tolist(), k.tolist())))
print('log10(E/eV): %.2f to %.2f; zenith max %.1f' % (d['TrEP'].min(), d['TrEP'].max(), d['Ze'].max()))
np.savez_compressed(OUT, **d)
print('wrote %s (%.0f MB)' % (OUT, os.path.getsize(OUT) / 1e6))
