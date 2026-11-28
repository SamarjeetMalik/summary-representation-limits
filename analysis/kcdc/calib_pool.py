"""B1 of PREREG_v3.md: fit the calibration on F0 only, validate on held-out F1-F4, apply the gate.

Reads analysis/kcdc/calib/*.json (from run_kcdc_floor_calib.py); writes analysis/kcdc/calib/calib_summary.json.
"""
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = sorted(glob.glob(os.path.join(HERE, 'calib', 'kcdc_floor_calib*.json')))
R = [json.load(open(f)) for f in FILES]
assert len(R) == 12, 'expected 12 samples, found %d' % len(R)
GROUPS = ['stations', '14-15', '15-16', '16-17']
HELD = ['F1', 'F2', 'F3', 'F4']
GATE = (0.92, 0.97)

out = {'gate': GATE, 'groups': {}}
for gname in GROUPS:
    rs = [r for r in R if r['sample'] == gname]
    assert len(rs) == 3, gname
    # ---- calibration: F0 only
    f0 = [(x, r['true']['F0']) for r in rs for x in r['replicates']['F0']]
    b = float(np.mean([x['est'] / t - 1 for x, t in f0]))
    z = [abs(x['est'] / (1 + b) - t) / (1.96 * x['sd_boot'] / (1 + b)) for x, t in f0]
    kappa = float(max(np.percentile(z, 95), 1.0))
    raw0 = np.mean([x['pct_lo'] <= t <= x['pct_hi'] for x, t in f0])

    def cover(fam, calibrated):
        c = []
        for r in rs:
            t = r['true'][fam]
            for x in r['replicates'][fam]:
                if calibrated:
                    m, h = x['est'] / (1 + b), 1.96 * kappa * x['sd_boot'] / (1 + b)
                    c.append(m - h <= t <= m + h)
                else:
                    c.append(x['pct_lo'] <= t <= x['pct_hi'])
        return float(np.mean(c)), len(c)

    fam = {f: {'raw': cover(f, False)[0], 'calibrated': cover(f, True)[0], 'n': cover(f, True)[1],
               'bias_pct': float(100 * np.mean([x['est'] / r['true'][f] - 1 for r in rs for x in r['replicates'][f]]))}
           for f in HELD}
    pooled = float(np.mean([fam[f]['calibrated'] for f in HELD]))
    pooled_raw = float(np.mean([fam[f]['raw'] for f in HELD]))
    out['groups'][gname] = {'bias_pct_F0': 100 * b, 'kappa': kappa, 'raw_coverage_F0': float(raw0),
                            'held_out': fam, 'pooled_calibrated': pooled, 'pooled_raw': pooled_raw,
                            'n_held_out': sum(fam[f]['n'] for f in HELD),
                            'passes': GATE[0] <= pooled <= GATE[1]}
    print('%-8s b=%+.2f%% kappa=%.2f  raw F0 %.2f | held-out raw %.2f calibrated %.3f %s | %s'
          % (gname, 100 * b, kappa, raw0, pooled_raw, pooled, 'PASS' if out['groups'][gname]['passes'] else 'FAIL',
             ' '.join('%s:%.2f(%+.1f%%)' % (f, fam[f]['calibrated'], fam[f]['bias_pct']) for f in HELD)))
out['all_pass'] = all(g['passes'] for g in out['groups'].values())
print('ALL PASS' if out['all_pass'] else 'GATE FAILED in at least one group')
json.dump(out, open(os.path.join(HERE, 'calib', 'calib_summary.json'), 'w'), indent=1)
