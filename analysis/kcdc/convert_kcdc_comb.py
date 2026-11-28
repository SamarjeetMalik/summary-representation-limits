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
SRC = os.path.join(ROOT, 'data', 'kcdc', 'grande', 'COMBINED_Sim_qgs-4_5prim1.root')
OUT = os.path.join(ROOT, 'data', 'kcdc', 'kcdc_kascade_comb.npz')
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

# alignment checks: reconstructed and true quantities of the SAME event must agree closely
for a, b in (('Ne', 'TrNe'), ('Nmu', 'TrNm'), ('E', 'TrEP')):
    r = np.corrcoef(d[a], d[b])[0, 1]
    print('corr(%s, %s) = %.3f' % (a, b, r))
    assert r > 0.8, 'comb and trmc look misaligned'
u, k = np.unique(d['TrPP'], return_counts=True)
print('primaries: %s' % dict(zip(u.tolist(), k.tolist())))
print('log10(E/eV): %.2f to %.2f; zenith max %.1f' % (d['TrEP'].min(), d['TrEP'].max(), d['Ze'].max()))
np.savez_compressed(OUT, **d)
print('wrote %s (%.0f MB)' % (OUT, os.path.getsize(OUT) / 1e6))
