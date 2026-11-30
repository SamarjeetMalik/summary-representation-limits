"""Publication figures for epjc.tex, drawn at their printed size from stored results.

Run: python figures/make_figures_epjc_v6.py [OUTPUT_DIR]
Reads analysis/results.json, analysis/kcdc/*.json and, for the rendered gallery only, the GRAPES-3 ROOT files.
Run analysis/kcdc/make_figure_inputs_v4.py first. No value is fitted or typed here.
"""
import json, math, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import AutoMinorLocator, FixedLocator

HERE = os.path.dirname(os.path.abspath(__file__))
ANA = os.path.join(os.path.dirname(HERE), 'analysis')
K = os.path.join(ANA, 'kcdc')
OUT = sys.argv[1] if len(sys.argv) > 1 else HERE
W = 6.30

INK, MID, LIGHT = '#222222', '#666666', '#D9D9D9'
BLUE, VERM, GREEN, ORANGE, PURPLE, SKY = '#2166AC', '#B2182B', '#4D4D4D', '#7F7F7F', '#BDBDBD', '#92C5DE'
PROTON, MIXC, IRON = INK, '#8A8A8A', INK
GENS = [('QGSJET-II-04', '', 'o', BLUE), ('EPOS-LHC', '_epos', 's', VERM), ('SIBYLL-2.3d', '_sibyll', '^', GREEN)]
DEC = ['14-15', '15-16', '16-17', '17-18']
BOLD = 'cmr10'
STEP = 'cmb10'
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True,
    'axes.unicode_minus': False, 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5, 'legend.fontsize': 7.2, 'legend.frameon': False, 'axes.spines.top': True,
    'axes.spines.right': True, 'axes.linewidth': .6, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'xtick.major.width': .6, 'ytick.major.width': .6,
    'xtick.minor.width': .4, 'ytick.minor.width': .4, 'xtick.major.size': 2.8, 'ytick.major.size': 2.8,
    'lines.linewidth': 1.1, 'lines.markersize': 3.8, 'pdf.fonttype': 42, 'savefig.pad_inches': .015,
    'axes.titlepad': 4, 'legend.handletextpad': .45, 'legend.columnspacing': 1.1, 'legend.borderaxespad': .2,
    'legend.labelspacing': .3,
})
LGE = r'$\log_{10}(E/\mathrm{eV})$'


def load(name):
    return json.load(open(os.path.join(K, name)))


# panel letters (EPJ C: figure parts are denoted (a), (b), ...), as indices into fig.axes in reading order
LETTERS = {'fig_e0_events.pdf': [0, 2, 1, 3], 'fig_e0_lateral.pdf': [0, 1], 'fig_e1_decades.pdf': [0, 1],
           'fig_e3_resolution.pdf': [0, 1, 2], 'fig12_kcdc_audit.pdf': [0, 1], 'fig_e4_stations.pdf': [0, 1],
           'fig_e5_measured_hist.pdf': [0, 1, 2], 'fig_e2_measured.pdf': [0, 1], 'fig7_probe_map_cf.pdf': [0, 1],
           'fig14_benchmark.pdf': [0, 1]}


def save(fig, name):
    from matplotlib.transforms import ScaledTranslation
    for k, i in enumerate(LETTERS.get(name, [])):
        ax_ = fig.axes[i]
        ax_.text(0, 1, '(%s)' % 'abcd'[k], transform=ax_.transAxes + ScaledTranslation(-3 / 72, 3 / 72, fig.dpi_scale_trans),
                 ha='right', va='bottom', fontsize=8.5, fontname=STEP)
    for a in fig.axes:
        if a.get_xscale() == 'linear' and a.get_xticks().size and not isinstance(a.xaxis.get_major_locator(), FixedLocator):
            a.xaxis.set_minor_locator(AutoMinorLocator())
        if a.get_yscale() == 'linear' and a.get_yticks().size and not isinstance(a.yaxis.get_major_locator(), FixedLocator):
            a.yaxis.set_minor_locator(AutoMinorLocator())
    fig.savefig(os.path.join(OUT, name), bbox_inches='tight'); plt.close(fig); print('  ' + name)


E = {g: load('kcdc_energy_results%s.json' % s) for g, s, _, _ in GENS}
FI = load('kcdc_figure_inputs.json')
F4 = load('kcdc_figure_inputs_v4.json')
RJ = json.load(open(os.path.join(ANA, 'results.json')))


def audit_flow():
    rows = [
        ('1  Floor', 'What can $T$ support?', 'compare learners with the estimated floor', 'known-noise target', BLUE,
         [('near the floor', 'consistent with a summary limit'), ('far above, or learners disagree', 'learner-limited')]),
        ('2  Ladder', 'Which inputs carry information?', 'add one input at a time, same events', 'permute a channel', BLUE,
         [('error falls', 'helps this learner'), ('no change', 'no detectable gain')]),
        ('3  Rendering check', 'Is the input really measured?', 'trace each channel to its source', 'outcome written in advance', VERM,
         [('computed from $T$', 'no lower Bayes risk (Prop. 1)'), ('measured', 'may help: test it')]),
        ('4  Degeneracy probe', 'Did the model use more than $T$?', 'regress its output on $T$ and on $(T,M)$', 'outputs of known form', BLUE,
         [('high on $T$', 'consistent with a function of $T$'), ('low on $T$, high on $(T,M)$', 'used $M$'), ('low on both', 'noise or an unlisted input')]),
        ('5  Selection', 'Does an inherited cut still help?', 'score with and without it; retrain within it', 'separate the estimands', BLUE,
         [('kept events harder', 'counterproductive here'), ('kept events easier', 'report estimand, acceptance')]),
        ('Validation', 'Does the diagnosis hold elsewhere?', 'repeat on a second array', None, MID,
         [('compare the two arrays', 'report what replicates')]),
    ]
    fig, ax = plt.subplots(figsize=(W, 4.85)); ax.axis('off'); ax.set_xlim(0, 100); ax.set_ylim(0, 100)

    def box(x, y, w, h, c, a=.14):
        ax.add_patch(Rectangle((x, y), w, h, fc='#E8E8E8' if c == VERM else 'white', ec=INK if c != '#8A8A8A' else '#8A8A8A', lw=.55, ls='--' if c == MID else '-'))
    ax.text(25, 98.4, 'Audit step', ha='center', va='center', fontname=STEP, fontsize=8.5)
    ax.text(77, 98.4, 'Outcome and reading', ha='center', va='center', fontname=STEP, fontsize=8.5)
    y = 96
    for i, (name, q, how, ctl, col, outs) in enumerate(rows):
        H = 14.6 if ctl else 11.2; y -= H
        box(0, y, 50, H, col)
        ax.text(1.5, y + H - 2.5, name, va='center', fontname=STEP, fontsize=8.3)
        ax.text(1.5, y + H - 5.8, q, va='center', fontsize=7.8)
        ax.text(1.5, y + H - 8.9, how, va='center', fontsize=7.4, color='#333333')
        if ctl:
            ax.text(1.5, y + H - 12, ('check: ' if name.startswith('3') else 'guard: ' if name.startswith('5') else 'control: ') + ctl, va='center', fontsize=7.1, color=MID)
        n = len(outs); g = .8; h = (H - g * (n - 1)) / n
        for j, (a, b) in enumerate(outs):
            yy = y + H - (j + 1) * h - j * g
            box(54, yy, 46, h, '#8A8A8A', .1)
            ax.text(55, yy + h / 2, a, va='center', fontsize=7.3)
            ax.text(99.2, yy + h / 2, b, va='center', ha='right', fontsize=7.3, fontname=BOLD)
            ax.annotate('', xy=(53.9, yy + h / 2), xytext=(50.1, y + H / 2), arrowprops=dict(arrowstyle='-|>', color=MID, lw=.55, mutation_scale=6))
        if i < len(rows) - 1:
            ax.annotate('', xy=(25, y - 2.15), xytext=(25, y - .05), arrowprops=dict(arrowstyle='-|>', color=MID, lw=.7, mutation_scale=7))
        y -= 2.2
    ax.legend(handles=[Patch(fc='#E8E8E8', ec=INK, lw=.5, label='exact guarantee'), Patch(fc='white', ec=INK, lw=.5, label='estimate with a control or guard'),
                       Patch(fc='white', ec=INK, lw=.5, ls='--', label='replication')], loc='lower left', bbox_to_anchor=(0, -.045), ncol=3)
    save(fig, 'fig13_audit_flow.pdf')


def events():
    ev = FI['events']; sx, sy = np.array(ev['station_x']), np.array(ev['station_y']); eq = np.array(F4['muon_equipped'], bool)
    fig = plt.figure(figsize=(4.7, 4.95))
    gs = GridSpec(2, 2, hspace=.33, wspace=.08, left=.1, right=.99, top=.88, bottom=.15)
    for c, (key, lab, cmap) in enumerate((('e', r'e/$\gamma$ detectors', 'viridis'), ('mu', 'muon detectors', 'viridis'))):
        vals = np.concatenate([np.log10(1 + np.maximum(np.array(ev[n][key]), 0)) for n in ('proton', 'iron')])
        norm = Normalize(0, vals.max())
        for r, nm in enumerate(('proton', 'iron')):
            A = ev[nm]; a = fig.add_subplot(gs[r, c]); v = np.log10(1 + np.maximum(np.array(A[key]), 0)); hit = v > 0
            has = np.ones(252, bool) if key == 'e' else eq
            a.scatter(sx[has & ~hit], sy[has & ~hit], s=4.5, c='#DDDDDD', marker='s', lw=0)
            if key == 'mu':
                a.scatter(sx[~has], sy[~has], s=3.4, facecolors='none', edgecolors='#777777', marker='s', lw=.5)
            sc = a.scatter(sx[hit & has], sy[hit & has], s=10, c=v[hit & has], cmap=cmap, norm=norm, marker='s', lw=0)
            a.plot(*A['core'], marker='o', mfc='none', mec='#B2182B', ms=8, mew=.9)
            a.set_aspect('equal'); a.set_xlim(-112, 112); a.set_ylim(-112, 112); a.set_xticks([-100, 0, 100]); a.set_yticks([-100, 0, 100])
            for sp in a.spines.values():
                sp.set_visible(True); sp.set_linewidth(.5)
            a.set_ylabel('$y$ (m)') if c == 0 else a.set_yticklabels([])
            a.set_xticklabels([]) if r == 0 else a.set_xlabel('$x$ (m)', labelpad=1)
            if r == 0:
                a.text(.5, 1.25, lab, transform=a.transAxes, ha='center', fontname=BOLD, fontsize=8.5)
            if c == 0:
                t = r'%s:  $\log_{10}(E/\mathrm{eV})=%.2f$,  $\theta=%.1f^\circ$,  fit $\log_{10}N_e=%.2f$,  $\log_{10}N_\mu=%.2f$' % (nm.capitalize(), A['lgE_eV'], A['zenith'], A['Ne'], A['Nmu'])
                a.text(1.04, 1.105, t, transform=a.transAxes, ha='center', fontsize=7.3)
            if r == 1:
                cax = a.inset_axes([0, -.285, 1, .05]); cb = fig.colorbar(sc, cax=cax, orientation='horizontal'); cb.outline.set_linewidth(.4)
                cb.set_label(r'$\log_{10}(1+\mathrm{deposit})$', labelpad=1.5); cb.ax.tick_params(labelsize=7, length=2)
    save(fig, 'fig_e0_events.pdf')


def lateral():
    L = F4['lateral']; rb = np.array(L['r_edges']); rm = .5 * (rb[1:] + rb[:-1])
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw=dict(wspace=.25))
    for a, (key, lab) in zip(axs, (('e', r'e/$\gamma$'), ('mu', 'muon'))):
        for g, _, _, c in GENS:
            for nm, ls in (('proton', '-'), ('iron', '--')):
                y = np.array(L['models'][g][nm][key]); se = np.array(L['models'][g][nm][key + '_se'], float)
                occ = np.array(L['models'][g][nm][key + '_occupancy']) >= .5
                a.fill_between(rm[occ], (y - se)[occ], (y + se)[occ], color=c, alpha=.22, lw=0); a.plot(rm[occ], y[occ], ls=ls, color=c, lw=1)
                if (~occ).any():
                    last = np.where(~occ)[0][-1]; a.plot(rm[:last + 2], y[:last + 2], ls=':', color=c, lw=.7, alpha=.75)
        a.set_xlabel('distance to reconstructed core (m)'); a.set_ylabel(r'mean $\log_{10}(1+$deposit$)$'); a.set_xlim(0, 140); a.set_yscale('log')
        a.set_title('%s detectors' % lab, fontname=BOLD)
    axs[0].set_ylim(.025, 3.2); axs[1].set_ylim(.018, 1.1)
    axs[1].text(rm[0] + 2, L['models']['QGSJET-II-04']['proton']['mu'][0] * 1.13, 'proton', fontsize=7, color=INK); axs[1].annotate('iron', xy=(rm[1], L['models']['QGSJET-II-04']['iron']['mu'][1]), xytext=(5, L['models']['QGSJET-II-04']['iron']['mu'][1] * .48), fontsize=7, color=INK, arrowprops=dict(arrowstyle='-', lw=.45, color=MID))
    q = L['models']['QGSJET-II-04']
    axs[0].annotate('proton', xy=(rm[3], q['proton']['e'][3]), xytext=(rm[5], q['proton']['e'][3] * 1.75), arrowprops=dict(arrowstyle='-', lw=.45, color=MID))
    axs[0].annotate('iron', xy=(rm[3], q['iron']['e'][3]), xytext=(rm[1], q['iron']['e'][3] * .34), arrowprops=dict(arrowstyle='-', lw=.45, color=MID))
    axs[1].legend(handles=[Line2D([], [], color=c, label=g) for g, _, _, c in GENS] + [Line2D([], [], color=INK, ls='-', label='proton'), Line2D([], [], color=INK, ls='--', label='iron')], loc='upper right', ncol=2)
    save(fig, 'fig_e0_lateral.pdf')


def decades():
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw=dict(wspace=.25))
    for i, (g, s, mk, c) in enumerate(GENS):
        R = E[g]; x = [14.5 + j + (i - 1) * .11 for j in range(3)]; ex = [R[d]['gb_excess_pct'] for d in DEC[:3]]
        err = [[e - R[d]['gb_excess_ci'][0] for e, d in zip(ex, DEC)], [R[d]['gb_excess_ci'][1] - e for e, d in zip(ex, DEC)]]
        ax[0].errorbar(x, ex, yerr=err, fmt=mk, color=c, capsize=1.8, lw=.9, label=g)
        q_ = R['17-18']; ax[0].text(17.5, 3.95 - i * 1.5, '$%+.0f$\n$[{%+.0f},\\,{%+.0f}]$' % (q_['gb_excess_pct'], q_['gb_excess_ci'][0], q_['gb_excess_ci'][1]), color=c, ha='center', va='center', fontsize=6.6, linespacing=1.1)
        v = [R[d]['oracle_share_of_variance_pct'] for d in DEC]
        ax[1].plot([14.5, 15.5, 16.5], v[:3], marker=mk, color=c); ax[1].plot([16.5, 17.5], v[2:], marker=mk, color=c, ls=':', alpha=.7)
    ax[0].axhline(0, color=MID, lw=.6, ls='--'); ax[0].set_ylim(-4.2, 6.2); ax[0].text(17.5, 5.35, 'data-limited\n(off scale, %)', ha='center', va='center', fontsize=6.6, color=MID)
    ax[0].set_ylabel('boosting above floor estimate (%)'); ax[0].legend(loc='upper left')
    ax[1].set_ylabel('error variance removed by\ntrue particle numbers (%)'); ax[1].set_ylim(0, 85); ax[1].text(17.5, 37, 'data-\nlimited', ha='center', fontsize=6.6, color=MID)
    for a in ax:
        a.set_xlim(14, 18); a.set_xticks([14, 15, 16, 17, 18]); a.set_xlabel(LGE + ', true'); a.axvspan(17, 18, color='#EFEFEF', lw=0, zorder=0)
    save(fig, 'fig_e1_decades.pdf')


def floorsens():
    fig, a = plt.subplots(figsize=(W, 2.3)); k = 0; centers = []; labels = []
    for ds, lab in (('', '$10^{14}{-}10^{15}$ eV\nstation sample'), ('_d14-15', '$10^{14}{-}10^{15}$ eV\nsecond random draw'),
                    ('_d15-16', '$10^{15}{-}10^{16}$ eV\nsecond random draw'), ('_d16-17', '$10^{16}{-}10^{17}$ eV\ndecade sample')):
        start = k
        for g, s, mk, c in GENS:
            S = load('kcdc_floor_sens%s%s.json' % (s, ds)); lo, hi = S['gb_excess_range_pct']; p = S['gb_excess_pct']; ci = S['gb_excess_ci_shower']
            lo, hi = min(lo, p), max(hi, p); a.bar(k, hi - lo, .62, bottom=lo, color=c, alpha=.2, lw=0)
            a.errorbar(k, p, yerr=[[p - ci[0]], [ci[1] - p]], fmt=mk, color=c, capsize=1.8, lw=.9); k += 1
        centers.append((start + k - 1) / 2); labels.append(lab); k += .85
    a.axhline(0, color=MID, lw=.6, ls='--'); a.set_xticks(centers); a.set_xticklabels(labels); a.tick_params(axis='x', length=0)
    a.set_ylabel('boosting above floor estimate (%)'); a.set_xlim(-.7, k - .15); a.set_ylim(-9, 6.5)
    a.legend(handles=[Line2D([], [], color=c, marker=m, lw=0, label=g) for g, _, m, c in GENS] + [Line2D([], [], color=MID, marker='o', lw=.9, label='reference, shower interval'), Patch(fc=MID, alpha=.25, label='range over settings')],
             loc='lower center', bbox_to_anchor=(.5, 1.0), ncol=5)
    save(fig, 'fig_e6_floorsens.pdf')


def resolution():
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.45), gridspec_kw=dict(width_ratios=[1.3, 1, 1], wspace=.42))
    xs = [14.5, 15.5, 16.5]
    for g, s, mk, c in GENS:
        R = E[g]; fl = [R[d]['floor'] for d in DEC[:3]]
        ax[0].plot(xs, [R[d]['kcdc_estimate']['calibrated_sigma'] / f for d, f in zip(DEC, fl)], marker=mk, color=c, ls='--', mfc='white')
        ax[0].plot(xs, [R[d]['sigma']['GradBoost'] / f for d, f in zip(DEC, fl)], marker=mk, color=c)
        ax[0].plot(xs, [R[d]['oracle'] / f for d, f in zip(DEC, fl)], marker=mk, color=c, ls=':')
        B = R['15-16']; gb = B['by_primary']['GradBoost']['mean_bias']; kc = B['kcdc_estimate']['by_primary_calibrated']['mean_bias']; ks = sorted(gb, key=int)
        ax[1].plot(range(5), [gb[k] for k in ks], marker=mk, color=c); ax[2].plot(range(5), [kc[k] for k in ks], marker=mk, color=c, ls='--', mfc='white')
    ax[0].axhline(1, color=MID, lw=.6); ax[0].set_ylim(.45, 1.42); ax[0].set_xlim(14.25, 16.75); ax[0].set_xticks(xs); ax[0].set_xticklabels(['$14{-}15$', '$15{-}16$', '$16{-}17$'])
    ax[0].set_xlabel(LGE + ', true'); ax[0].set_ylabel(r'$\sigma$ / floor estimate'); ax[0].set_title('resolution', fontname=BOLD)
    ax[0].text(14.35, 1.25, 'KCDC, calibrated', fontsize=7, va='center'); ax[0].text(15.5, .925, 'boosting', fontsize=7, va='center', ha='center'); ax[0].text(15.75, .63, 'true sizes', fontsize=7, va='center')
    for a, t in zip(ax[1:], ('bias: boosting', 'bias: KCDC, calibrated')):
        a.axhline(0, color=MID, lw=.6); a.set_xticks(range(5)); a.set_xticklabels(['p', 'He', 'C', 'Si', 'Fe']); a.set_ylim(-.024, .021); a.set_title(t, fontname=BOLD); a.set_xlabel('primary')
    ax[1].set_ylabel(r'mean bias in $\log_{10}E$'); ax[2].set_yticklabels([])
    ax[1].legend(handles=[Line2D([], [], color=c, marker=m, lw=0, label=g) for g, _, m, c in GENS], loc='lower left', fontsize=7)
    save(fig, 'fig_e3_resolution.pdf')


def kcdc_audit():
    F = load('kcdc_floor_results.json'); C = load('kcdc_cnn_results.json')['cnn']
    fig = plt.figure(figsize=(W, 2.75)); g0 = GridSpec(1, 1, left=.075, right=.445, top=.91, bottom=.17)
    gs = GridSpec(1, 2, width_ratios=[.3, 1], wspace=.06, left=.665, right=.985, top=.91, bottom=.17)
    a = fig.add_subplot(g0[0]); L = F['ladder']; x = np.arange(len(L)); s = [r['sigma'] for r in L]
    a.plot(x, s, 'o-', color=BLUE); a.axhline(F['floor']['nine'], color=GREEN, ls='--', lw=.9)
    a.text(-.25, F['floor']['nine'] - .0012, 'floor estimate, nine features: %.4f' % F['floor']['nine'], color=GREEN, fontsize=7, va='top')
    for i, v in enumerate(s):
        a.text(i + (.1 if i < 2 else .04 if i == 3 else 0), v + .0026, '%.4f' % v, ha='left' if i < 2 or i == 3 else 'center', fontsize=7)
    a.set_xticks(x); a.set_xticklabels(['four fit\nparameters', '+ zenith', '+ core\ndistance', '+ muon\nsize', '+ muon\nratio'], fontsize=7)
    a.set_ylabel(r'$\sigma$ of $\log_{10}E$'); a.set_ylim(.142, .212); a.set_xlim(-.35, 4.45); a.set_title('information ladder', fontname=BOLD)
    it = F['intermediate']
    rows = [('nine features', F['oracle']['sigma_nine'], BLUE, 'o')] + [(lab, it[k]['sigma'], ORANGE, 's') for lab, k in (('+ e/$\\gamma$ profile', 'radial e/gamma profile'), ('+ muon profile', 'radial muon profile'), ('+ both profiles', 'both radial profiles'), ('+ all station features', 'profiles + counts, totals, timing'))]
    rows += [('station image only (CNN)', C['image only']['sigma_ensemble'], GREEN, '^'), ('nine + station image (CNN)', C['residual on GB(nine)']['sigma_ensemble'], GREEN, '^'), ('true particle numbers', F['oracle']['sigma_true_sizes'], MID, 'D')]
    yy = np.arange(len(rows))[::-1]; l = fig.add_subplot(gs[0]); r = fig.add_subplot(gs[1], sharey=l)
    for yi, (_, v, c, m) in zip(yy, rows):
        for ax_ in (l, r):
            ax_.axhline(yi, color='#EDEDED', lw=.5, zorder=0); ax_.plot(v, yi, m, color=c, ms=4.3, zorder=3)
        if v < .1:
            l.text(v, yi + .32, '%.4f' % v, fontsize=7, ha='center', va='bottom')
        else:
            r.text(v + (.0003 if v < .1483 else -.0003), yi + .08, '%.4f' % v, fontsize=7, ha='left' if v < .1483 else 'right', va='bottom')
    l.set_xlim(.0792, .0822); r.set_xlim(.1415, .1515); l.set_xticks([.08]); l.set_xticklabels(['0.080']); r.set_xticks([.142, .145, .148, .151]); r.set_xticklabels(['0.142', '0.145', '0.148', '0.151']); l.set_yticks(yy); l.set_yticklabels([q[0] for q in rows], fontsize=7)
    l.set_ylim(-.65, len(rows) - .35); l.spines['right'].set_visible(False); r.spines['left'].set_visible(False); l.tick_params(axis='y', right=False); r.tick_params(axis='y', left=False, labelleft=False)
    d = dict(transform=l.transAxes, color=INK, clip_on=False, lw=.6); l.plot([1 - .08, 1 + .08], [-.025, .025], **d); l.plot([1 - .08, 1 + .08], [.975, 1.025], **d)
    d['transform'] = r.transAxes; r.plot([-.024, .024], [-.025, .025], **d); r.plot([-.024, .024], [.975, 1.025], **d); r.axvline(F['oracle']['sigma_nine'], color=BLUE, lw=.6, ls='--', zorder=1)
    fig.text(.825, .025, r'$\sigma$ of $\log_{10}E$ (axis broken, same scale)', ha='center'); r.set_title('station signals against true sizes', fontname=BOLD, x=.38, pad=7)
    save(fig, 'fig12_kcdc_audit.pdf')


def stations():
    """Share of the oracle gap closed by four encoders (B2 of PREREG_v3.md, five seeds each) and by
    hand-built station features, one panel per energy window. Bars: mean over seeds; dots: single seeds."""
    B = json.load(open(os.path.join(K, 'b2b3_results.json')))['cells']
    def gap(g9, o, x):
        return 100 * (g9 ** 2 - x ** 2) / (g9 ** 2 - o ** 2)
    reps = [('hand-built station features', 'eng', '#C6DBEF'), ('small CNN', 'small', '#9ECAE1'),
            ('residual network', 'resnet', '#4292C6'), ('station transformer', 'settx', '#2171B5'),
            ('graph network', 'gnn', '#08306B')]
    gk = {'QGSJET-II-04': 'qgs4', 'EPOS-LHC': 'epos', 'SIBYLL-2.3d': 'sibyll'}
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.55), sharex=True, gridspec_kw=dict(wspace=.06))
    for ax, (wsuf, head) in zip(axes, (('', r'$10^{14}{-}10^{15}$ eV'), ('_e67', r'$10^{15}{-}10^{16}$ eV'))):
        yt = []; yl = []
        for gi, (g, s_, _, _) in enumerate(GENS):
            c = B[gk[g] + wsuf]; g9, o = c['sigma_nine'], c['sigma_oracle']
            fn = 'kcdc_b2_small_%s.json' % ('e67' if wsuf else 'qgs4') if gk[g] == 'qgs4' else 'kcdc_b2_small_%s%s.json' % (gk[g], wsuf)
            eng = gap(g9, o, json.load(open(os.path.join(K, 'b2', 'results', fn)))['gb_engineered'])
            base = -gi * 6.0
            for j, (lab, key, col) in enumerate(reps):
                y = base - j
                v, seeds = (eng, []) if key == 'eng' else (c['enc'][key]['mean'], c['enc'][key]['shares'])
                ax.barh(y, v, height=.78, color=col, edgecolor='none', label=lab if gi == 0 else None)
                for k_, q in enumerate(seeds):
                    yj = y + (k_ - 2) * .13                      # small vertical offset: equal shares would overprint
                    if q < .05:                                  # collapsed to boosting: share 0
                        ax.plot(.18, yj, 'x', ms=3.0, mew=.9, color=VERM, zorder=5)
                    else:
                        ax.plot(q, yj, 'o', ms=2.4, mew=.4, mfc=INK, mec='white', zorder=4)
                ax.text(max(v, max(seeds) if seeds else v) + .45, y, '%.1f' % v, va='center', fontsize=6.8)
            yt.append(base - 2); yl.append(g)
        ax.set_yticks(yt); ax.set_yticklabels(yl if ax is axes[0] else []); ax.tick_params(axis='y', length=0)
        ax.set_title(head, fontname=BOLD); ax.set_xlim(-.45, 14.5); ax.set_ylim(-16.7, .8)
        ax.axvline(10, color=LIGHT, lw=.6, zorder=0); ax.set_xlabel('share of the gap to true sizes closed (%)')
    h, l = axes[0].get_legend_handles_labels()
    h += [Line2D([], [], marker='o', ms=2.6, mew=.45, mfc=INK, mec='white', lw=0), Line2D([], [], marker='x', ms=3.2, mew=.9, color=VERM, lw=0)]
    l += ['single seed', 'seed whose correction stayed at zero']
    fig.legend(h, l, loc='lower center', ncol=4, bbox_to_anchor=(.5, .945))
    save(fig, 'fig_e4_stations.pdf')


def measured_hist():
    H = FI['measured']; b = np.array(H['bins']); step = 3; edges = b[::step]; centers = .5 * (edges[1:] + edges[:-1]); n = len(edges) - 1

    def reb(v):
        v = np.asarray(v); return np.array([v[i * step:(i + 1) * step].sum() for i in range(n)])
    fig, axes = plt.subplots(2, 3, figsize=(W, 3.35), sharex='col', gridspec_kw=dict(height_ratios=[2.5, 1], hspace=.08, wspace=.09))
    for j, (d, row) in enumerate(H['decades'].items()):
        a, r = axes[0, j], axes[1, j]; D = reb(row['data']); N = row['n_data']; err = np.sqrt(np.maximum(D, 0) / N); ok = D > 5e-4
        curves = [reb(row['EPOS-LHC'][nm]) for nm in ('proton', 'mixture', 'iron')]
        use = ok | np.any([c > 5e-4 for c in curves], axis=0); xl = (edges[:-1][use][0], edges[1:][use][-1])
        for cv, c, l, st in zip(curves, (PROTON, MIXC, IRON), ('proton', 'five-species mixture', 'iron'), ('--', '-', ':')):
            a.stairs(np.maximum(cv, 1e-9), edges, color=c, lw=1, ls=st, label='EPOS-LHC, ' + l)
        a.errorbar(centers[ok], D[ok], yerr=err[ok], fmt='o', color='k', ms=2.5, lw=.6, label='measured', zorder=4)
        a.set_yscale('log'); a.set_ylim(5e-4, .6); a.set_xlim(*xl)
        lo, hi = d.split('-'); a.set_title(r'$\log_{10}(E_{\mathrm{rec}}/\mathrm{eV})\in[%s,%s)$' % (lo, hi))
        r.axhline(1, color=INK, lw=.6); q = D > 2e-3
        r.fill_between(centers[q], 1 - err[q] / D[q], 1 + err[q] / D[q], color='#BBBBBB', alpha=.7, lw=0)
        for g, _, m, c in GENS:
            mx = reb(row[g]['mixture']); r.plot(centers[q], mx[q] / D[q], color=c, lw=.95, marker=m, ms=2)
        r.set_ylim(.25, 2.35); r.set_xlabel(r'$\log_{10}N_\mu$')
        if j:
            a.tick_params(axis='y', which='both', labelleft=False); r.set_yticklabels([])
    axes[0, 0].set_ylabel('fraction per 0.15 bin'); axes[1, 0].set_ylabel('mixture / data')
    h_, l_ = axes[0, 0].get_legend_handles_labels(); fig.legend(h_, l_, loc='upper center', ncol=4, bbox_to_anchor=(.5, 1.03))
    axes[1, 2].legend(handles=[Line2D([], [], color=c, marker=m, ms=2, lw=1, label=g.split('-')[0]) for g, _, m, c in GENS], loc='upper right', ncol=3, fontsize=7, columnspacing=.5, handlelength=.9, borderaxespad=.1)
    save(fig, 'fig_e5_measured_hist.pdf')


def measured_scale():
    M = load('kcdc_measured_results.json')['muon_scale']['models']; SE = {tuple(x['ne']): x for x in F4['scale_errors']}
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw=dict(wspace=.24))
    for i, (g, _, mk, c) in enumerate(GENS):
        r = M[g]; x = np.array([.5 * sum(q['ne']) for q in r]) + (i - 1) * .012; se = np.array([SE[tuple(q['ne'])]['se'] for q in r])
        ax[0].plot(x, [q['Fe'] - q['p'] for q in r], color=c, marker=mk, ls='--', mfc='white')
        ax[0].errorbar(x, [q['data'] - q['p'] for q in r], yerr=se, color=c, marker=mk, capsize=1.2, elinewidth=.6)
        ax[1].errorbar(x, [q['z_data'] for q in r], yerr=se / np.array([q['Fe'] - q['p'] for q in r]), color=c, marker=mk, capsize=1.2, elinewidth=.6, label=g)
    ax[0].axhline(0, color=MID, lw=.6); ax[0].set_ylabel(r'$\langle\log_{10}N_\mu\rangle$ above proton'); ax[0].set_ylim(-.04, .56)
    ax[0].text(4.05, .315, 'iron (simulation)', ha='left', fontsize=7); ax[0].text(4.05, .105, 'measured data', ha='left', fontsize=7); ax[0].text(5.6, -.022, 'proton (simulation)', ha='center', va='center', fontsize=7, color=MID)
    ax[0].set_title('distance from the proton line', fontname=BOLD)
    ax[1].axhline(0, color=MID, lw=.6, ls='--'); ax[1].axhline(1, color=MID, lw=.6, ls='--'); ax[1].set_ylim(-.05, 1.08); ax[1].text(4.03, .94, 'iron', color=MID, fontsize=7); ax[1].text(5.55, .025, 'proton', color=MID, fontsize=7)
    ax[1].set_ylabel('position between proton and iron'); ax[1].legend(loc='upper right', bbox_to_anchor=(1, .9)); ax[1].set_title('data on the proton-to-iron scale', fontname=BOLD)
    cut = min(k[0] for k, v in SE.items() if v['n'] < 1000)
    for a in ax:
        a.set_xlim(4, 7); a.set_xlabel(r'$\log_{10}N_e$'); a.axvspan(cut, 7, color='#EFEFEF', lw=0, zorder=0)
    ax[0].text(.5 * (cut + 7), .03, '$<1000$\nevents', ha='center', fontsize=7, color=MID); ax[1].text(.5 * (cut + 7), .06, '$<1000$\nevents', ha='center', fontsize=7, color=MID)
    save(fig, 'fig_e2_measured.pdf')


def pipeline():
    fig, ax = plt.subplots(figsize=(W, 3.3)); ax.axis('off'); ax.set_xlim(0, 100); ax.set_ylim(2, 73)

    def box(x, y, t, c, w=21.5, h=13):
        ax.add_patch(Rectangle((x, y), w, h, fc='#E8E8E8' if c in (ORANGE, VERM) else 'white', ec=INK, lw=.55))
        ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=7.3, linespacing=1.25)

    def arr(a, b, c=MID):
        ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle='-|>', color=c, lw=.85, mutation_scale=8))
    xs = [0, 26.2, 52.4, 78.5]; T, MM, B = 45, 25, 5
    box(52.4, 63.5, 'zenith angle\n(from arrival times)', MID, h=9); arr((63.15, 63.4), (63.15, T + 13.1))
    for x, t, c in zip(xs, ('about 400 scintillator\ndensities and times', 'fitted parameters\n$\\phi=(\\log N_e,s,X_c,Y_c)$', 'nine-feature summary:\n$\\phi$, zenith, muon total\nand derived quantities', 'learned estimator:\nplateau at the floor'), (MID, BLUE, BLUE, GREEN)):
        box(x, T, t, c)
    box(52.4, MM, '16 measured muon-\nmodule counts $M$', MID, h=11)
    arr((63.15, MM + 11.1), (63.15, T - .1)); ax.text(64.2, MM + 14.5, 'muon total = sum of $M$', fontsize=7.1, color=MID, va='center')
    arr((63.15, MM - .1), (63.15, B + 13.1)); ax.text(64.2, B + 16.2, 'optional second channel', fontsize=7.1, color=MID, va='center')
    for x, t, c in zip(xs[1:], ('rendered image $g(\\phi)$:\nnothing beyond $\\phi$', 'CNN or ViT on $g(\\phi)$,\nwith or without $M$', 'limited by the floor\nof $\\phi$ or $(\\phi,M)$\n(Proposition 1)'), (ORANGE, ORANGE, VERM)):
        box(x, B, t, c)
    for i in range(3):
        arr((xs[i] + 21.6, T + 6.5), (xs[i + 1] - .1, T + 6.5))
    for i in (1, 2):
        arr((xs[i] + 21.6, B + 6.5), (xs[i + 1] - .1, B + 6.5))
    ax.text(23.85, T + 14.6, 'NKG fit to densities (lossy)', ha='center', fontsize=7.2, color=MID); ax.plot([23.85, 23.85], [T + 14.2, T + 7.1], color=MID, lw=.4)
    arr((36.95, T - .1), (36.95, B + 13.1), ORANGE); ax.text(35.9, 31.5, 'deterministic\nrendering', fontsize=7.2, color=INK, va='center', ha='right')
    save(fig, 'fig0_pipeline.pdf')


def gallery():
    sys.path.insert(0, ANA); import common as C
    from scipy.special import gammaln
    NROW, NCOL, P, RM = 16, 25, 8.0, 103.0
    gx = (np.arange(NCOL) - (NCOL - 1) / 2.) * P; gy = (np.arange(NROW) - (NROW - 1) / 2.) * P; GX, GY = np.meshgrid(gx, gy)
    d = C.load_root(); age = d['Age']; pick = np.array([np.argmin(np.abs(age - q)) for q in (.85, 1., 1.15, 1.3, 1.45)])
    Ne, s, xc, yc = d['NKGSize'][pick], age[pick], d['NKGX'][pick], d['NKGY'][pick]
    r = np.maximum(np.sqrt((GX[None] - xc[:, None, None]) ** 2 + (GY[None] - yc[:, None, None]) ** 2), 1.)
    lc = gammaln(4.5 - s) - math.log(2 * math.pi) - gammaln(s) - gammaln(4.5 - 2 * s); x = r / RM
    ln = np.log(Ne)[:, None, None] - 2 * math.log(RM) + lc[:, None, None] + (s[:, None, None] - 2) * np.log(x) + (s[:, None, None] - 4.5) * np.log1p(x)
    im = np.log10(1 + np.exp(ln))
    VMAX = float(np.percentile(im, 99.0))                 # cap: the core pixels would otherwise darken the rest
    fig, ax = plt.subplots(1, 5, figsize=(W - .42, 1.32), gridspec_kw=dict(wspace=.05))
    for k, a in enumerate(ax):
        h = a.imshow(im[k], cmap='viridis', vmin=0, vmax=VMAX, extent=[gx[0] - 4, gx[-1] + 4, gy[0] - 4, gy[-1] + 4], origin='lower')
        a.set_title('$s=%.2f$\n$\\log_{10}N_e=%.2f$' % (s[k], np.log10(Ne[k])), fontsize=7.2, linespacing=1.15); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
    ax[0].plot([-88, -38], [-52, -52], color='white', lw=1.2); ax[0].text(-63, -46, '50 m', color='white', ha='center', va='bottom', fontsize=7)
    cax = ax[-1].inset_axes([1.05, 0, .06, 1]); cb = fig.colorbar(h, cax=cax, extend='max'); cb.set_label(r'$\log_{10}(1+\rho)$', fontsize=7); cb.set_ticks([t for t in (0, .5, 1, 1.5, 2) if t <= VMAX]); cb.ax.tick_params(labelsize=6.8, length=2); cb.outline.set_linewidth(.4)
    save(fig, 'fig4_gallery.pdf')


def probe():
    P = RJ['crossfit_secondary']['probe_calibration']; Q = P['rows']; KR = load('kcdc_results.json')['probe']
    ctrl = [KR[k] for k in KR if 'N(0' in k] + [KR[k] for k in KR if 'u(M)' in k]
    fig, (a, z) = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw=dict(wspace=.25))

    def draw(ax_, ms=1.):
        ax_.plot([.55, 1.01], [.55, 1.01], color=MID, lw=.6, ls=':')
        ax_.plot([v['phi'] for v in ctrl], [v['phi_M'] for v in ctrl], '.', color='#777777', ms=3.2 * ms, zorder=6)
        for k in ('gb_phi', 'linear_Ne_s', 'cnn_rendered', 'vit_rendered'):
            ax_.plot(Q[k]['phi'], Q[k]['phi_M'], 'o', mfc='none', mec=BLUE, mew=.8, ms=4.2 * ms, zorder=4)
        for k in ('cnn_rendered_muon', 'gb_nine'):
            ax_.plot(Q[k]['phi'], Q[k]['phi_M'], '^', mfc='none', mec=GREEN, mew=.8, ms=4.8 * ms, zorder=4)
        for v in P['noise'].values():
            ax_.plot(v['phi'], v['phi_M'], 'D', color=ORANGE, ms=3.4 * ms, zorder=3)
        for v in P['mix'].values():
            ax_.plot(v['phi'], v['phi_M'], 'P', mfc='none', mec='#4D4D4D', mew=.7, ms=4.6 * ms, zorder=3)
        ax_.plot(Q['archived']['phi'], Q['archived']['phi_M'], 'x', color=VERM, mew=1.25, ms=5.8 * ms, zorder=5)
        ax_.plot(Q['true_energy']['phi'], Q['true_energy']['phi_M'], '*', color=INK, ms=6.5 * ms, zorder=4)
    draw(a); a.set_xlim(.58, 1.012); a.set_ylim(.68, 1.012); a.set_xlabel(r'$R^2_{\mathrm{deg}}(\phi)$: fitted parameters only'); a.set_ylabel(r'$R^2_{\mathrm{deg}}(\phi,M)$: with muons and zenith')
    a.add_patch(Rectangle((.83, .986), .174, .0145, fill=False, ec=MID, lw=.5, ls='-'))
    a.text(.86, .966, 'enlarged in (b)', ha='center', fontsize=7, color=MID)
    a.text(.79, .815, 'noise-like', fontsize=7, color=MID, rotation=45, rotation_mode='anchor', transform_rotates_text=True, ha='center', va='bottom')
    a.annotate('true energy', xy=(Q['true_energy']['phi'], Q['true_energy']['phi_M']), xytext=(.615, .77), fontsize=7, color=INK, arrowprops=dict(arrowstyle='-', lw=.4, color=MID))
    draw(z, 1.1); z.set_xlim(.83, 1.004); z.set_ylim(.986, 1.0006); z.set_xticks([.85, .9, .95, 1]); z.set_yticks([.99, .995, 1]); z.set_xlabel(r'$R^2_{\mathrm{deg}}(\phi)$'); z.set_ylabel(r'$R^2_{\mathrm{deg}}(\phi,M)$')
    z.set_title('region near one', fontname=BOLD); a.set_title('full map', fontname=BOLD)
    z.text(.862, .9896, 'used a measured\nchannel', ha='center', va='top', fontsize=7, color=GREEN)
    z.text(.985, .9975, 'function\nof $\\phi$', ha='right', va='top', fontsize=7, color=BLUE)
    h = [Line2D([], [], mfc='none', mec=BLUE, marker='o', lw=0, label='function of $\\phi$ (4 models)'), Line2D([], [], mfc='none', mec=GREEN, marker='^', lw=0, label='uses muons (2 models)'),
         Line2D([], [], color=VERM, marker='x', mew=1.25, ms=5.5, lw=0, label='archived CNN-ViT hybrid'), Line2D([], [], color=INK, marker='*', ms=6.5, lw=0, label='true energy'),
         Line2D([], [], color=ORANGE, marker='D', ms=3.4, lw=0, label='control: added noise'), Line2D([], [], mec='#4D4D4D', mfc='none', mew=.7, marker='P', ms=4.6, lw=0, label='control: muon mixture'), Line2D([], [], color='#777777', marker='.', lw=0, label='KASCADE controls')]
    fig.legend(handles=h, loc='lower center', bbox_to_anchor=(.5, -.13), ncol=4)
    save(fig, 'fig7_probe_map_cf.pdf')


def benchmark():
    S = RJ['synthetic']['rows']
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.45), gridspec_kw=dict(width_ratios=[1, 1.22], wspace=.26))
    keys = ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T+M', 'T+M+V', 'X']; xs = list(range(8)) + [9]
    a.axhspan(-2, 2, color=GREEN, alpha=.13, lw=0); a.axhline(0, color=INK, lw=.6)
    v = [S[k]['gamma_err_pct'] for k in keys]; lo = []; hi = []
    for k, e in zip(keys, v):
        ci = S[k].get('gamma_ci'); t = S[k]['true_floor']
        lo.append(e - 100 * (ci[0] / t - 1) if ci else 0); hi.append(100 * (ci[1] / t - 1) - e if ci else 0)
    a.plot(xs[:8], v[:8], '-', color=BLUE, lw=.9); a.errorbar(xs, v, yerr=[lo, hi], fmt='o', color=BLUE, capsize=1.6, lw=.8)
    a.set_xticks(xs); a.set_xticklabels([str(i) for i in range(1, 9)] + ['32']); a.set_xlim(-.4, 9.6); a.set_ylim(-6, 46)
    t = a.get_xaxis_transform(); a.plot([8.32, 8.5], [-.025, .025], transform=t, color=INK, lw=.6, clip_on=False); a.plot([8.5, 8.68], [-.025, .025], transform=t, color=INK, lw=.6, clip_on=False)
    a.text(8.75, v[-1], '%+.0f%%' % v[-1], ha='right', va='center', color=BLUE); a.text(0, 3.0, r'$\pm 2\%$ band', color=GREEN, fontsize=7)
    a.set_xlabel('dimension of the representation (axis broken)'); a.set_ylabel('floor estimate $-$ truth (%)'); a.set_title('floor estimate against the truth', fontname=BOLD)
    reps = [('T6', 'summary $T$'), ('T+M', '$T$ and $M$'), ('X', 'measurement $X$')]; x = np.arange(3); w = .3
    for off, key, c, lab in ((-w, 'true_floor', INK, 'true floor'), (0, 'gb', BLUE, 'gradient boosting'), (w, 'mlp', PURPLE, 'MLP')):
        vals = [S[k][key] for k, _ in reps]; b.bar(x + off, vals, w * .93, color=c, label=lab)
        for xp, q in zip(x + off, vals):
            b.text(xp, q + .018, '%.3f' % q, ha='center', fontsize=7, rotation=90, va='bottom')
    b.set_xticks(x); b.set_xticklabels([l for _, l in reps]); b.tick_params(axis='x', length=0); b.set_ylabel('root-mean-square error'); b.set_ylim(0, 1.52); b.legend(loc='upper center', ncol=3, columnspacing=.8, handlelength=1.2)
    b.annotate('learner-limited', xy=(2, S['X']['gb'] + .2), xytext=(1.72, 1.03), ha='center', color=BLUE, fontsize=7.2, arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=.6, mutation_scale=6))
    b.set_title('learners against the true floor', fontname=BOLD)
    save(fig, 'fig14_benchmark.pdf')


def toy():
    """Introduction figure: two learning curves that both flatten; only the floor tells them apart."""
    T = json.load(open(os.path.join(ANA, 'toy_floor.json')))
    n = np.array(T['sizes']); lo, hi = T['gamma_ci']; lin = T['curves']['linear']; gb = T['curves']['boosting']
    fig, a = plt.subplots(figsize=(3.2, 2.1))
    a.axhspan(lo, hi, color=LIGHT, lw=0, zorder=0)
    a.axhline(T['noise'], color=MID, lw=.7, ls=':', zorder=1)
    a.plot(n, lin, color=VERM, marker='s', ms=3, ls='--')
    a.plot(n, gb, color=BLUE, marker='o', ms=3)
    a.set_xscale('log'); a.set_xlabel('training events'); a.set_ylabel('test error (RMSE)')
    a.set_ylim(.24, .6)
    a.text(n[0], lin[0] + .018, 'linear regression: plateau above the floor,\nlimited by the learner', fontsize=7, color=VERM, va='bottom')
    a.text(n[-1], gb[-1] + .11, 'gradient boosting: plateau\nat the floor, limited by the inputs', fontsize=7, color=BLUE, ha='right', va='bottom')
    a.text(n[0], T['noise'] - .012, 'true floor; band: floor estimate', fontsize=7, color=MID, va='top')
    save(fig, 'fig_toy_floor.pdf')


ALL = (toy, audit_flow, events, lateral, decades, floorsens, resolution, kcdc_audit, stations, measured_hist, measured_scale, pipeline, probe, benchmark, gallery)
ONLY = os.environ.get('FIGS', '').split(',') if os.environ.get('FIGS') else None
for f in ALL:
    if ONLY is None or f.__name__ in ONLY:
        f()
