"""Draws the figures on alignment levels, broad groups, field coverage and groups of graduates, from saved outputs only.
Usage: python make_results.py <results folder> <output folder> [levels] [groups] [coverage] [fair]"""
import sys, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
def one(size): f = plt.figure(figsize=size); return f, f.add_axes([.125, .11, .775, .77])  # one plot per file; LaTeX combines them
from matplotlib.colors import LinearSegmentedColormap as LSC
from scipy.stats import spearmanr
R, O = sys.argv[1:3]; DO = sys.argv[3:] or ['levels', 'groups', 'coverage', 'fair']; T = np.load(R + '/trees.npz'); XC = list(T['xcols']); XV = T['xval']; X = lambda n: XV[:, XC.index(n)]; y = T['y']; s = X('sim_cur_job'); OUT = {}
INK, MUT, GRID, BLUE, ORG = '#191919', '#666666', '#e4e4e4', '#257de0', '#f47230'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 7.5, 'pdf.fonttype': 42, 'text.color': INK, 'axes.edgecolor': '#b5b5b5', 'axes.labelcolor': INK, 'xtick.color': MUT, 'ytick.color': MUT, 'axes.linewidth': .7, 'legend.fontsize': 7, 'legend.frameon': False})
def fig(a, b): f, x = one((a, b)); x.set_axisbelow(True); [x.spines[q].set_visible(False) for q in ('top', 'right')]; return f, x
def save(f, n): f.savefig(f'{O}/{n}.pdf', bbox_inches='tight', pad_inches=.02); f.savefig(f'{O}/{n}.png', dpi=200, bbox_inches='tight', pad_inches=.02); plt.close(f)
U, INV = np.unique(T['F'], return_inverse=True); IX = [np.where(INV == i)[0] for i in range(len(U))]
def boots(B=300):  # whole fields are resampled, as in the main analysis
    r = np.random.default_rng(0)
    for _ in range(B): yield np.concatenate([IX[k] for k in r.integers(0, len(U), len(U))])
if 'levels' in DO:
    g = np.digitize(s, np.quantile(s, np.arange(.1, 1, .1))); sal = T['salary'].astype(float); ft = (sal >= 10000) & (sal <= 2e6) & (T['hours'] >= 35) & (T['hours'] <= 100); sat = (T['satis'] <= 2).astype(float)
    ST = {'mismatch': lambda i: [100 * y[i][g[i] == k].mean() for k in range(10)], 'pay': lambda i: [np.median(sal[i][(g[i] == k) & ft[i]]) / 1000 for k in range(10)], 'satisfied': lambda i: [100 * sat[i][g[i] == k].mean() for k in range(10)]}
    BB = {k: [] for k in ST}
    for i in boots(): [BB[k].append(f(i)) for k, f in ST.items()]
    for k, lab, lim in (('mismatch', 'Reported mismatch (%)', (0, 60)), ('pay', 'Median annual pay (US$1,000)', (0, 160)), ('satisfied', 'Satisfied with the job (%)', (0, 100))):
        v = np.array(ST[k](np.arange(len(y)))); lo, hi = np.percentile(BB[k], [2.5, 97.5], axis=0); OUT[k] = dict(value=v.round(2).tolist(), low=lo.round(2).tolist(), high=hi.round(2).tolist()); assert hi.max() <= lim[1], (k, hi.max())
        f, a = fig(2.15, 2.1); a.grid(axis='y', color=GRID, lw=.6); x = np.arange(1, 11); a.plot(x, v, color=BLUE, lw=1.3, zorder=2); a.vlines(x, lo, hi, color=BLUE, lw=1.1, zorder=2); a.scatter(x, v, s=20, color=BLUE, edgecolor='white', lw=.7, zorder=3)
        for q in (0, 9): a.text(x[q], hi[q] + .035 * lim[1], f'{v[q]:.0f}', ha='center', fontsize=7.5)
        a.set_ylim(*lim); a.set_xticks([1, 4, 7, 10], ['1\nlowest', '4', '7', '10\nhighest']); a.set_xlabel('Alignment group', labelpad=1); a.set_ylabel(lab); a.tick_params(length=0); save(f, 'panel_level_' + k)
    OUT['level_n'] = np.bincount(g).tolist()
if 'groups' in DO:
    # Survey codes 1 to 7 are stored as 0 to 6
    lf = dict(enumerate(['Computer, mathematics', 'Life sciences', 'Physical sciences', 'Social sciences', 'Engineering', 'Science-related', 'Other fields'])); lo_ = dict(enumerate(['Computer, mathematics', 'Life scientists', 'Physical scientists', 'Social scientists', 'Engineers', 'Science-related', 'Other occupations']))
    fg, og = X('NDGMEMG').astype(int), X('N2OCPRMG').astype(int); N = np.array([[((fg == a) & (og == b)).sum() for b in lo_] for a in lf]); OUT['cells'] = N.tolist(); OUT['cell_corr'] = None; V = {}
    for tag, z, cm in (('score', s, LSC.from_list('b', ['#f3f8fe', '#257de0'])), ('mismatch', 100. * y, LSC.from_list('o', ['#fef6f1', '#f47230']))):
        M = np.array([[z[(fg == a) & (og == b)].mean() if N[i, j] >= 50 else np.nan for j, b in enumerate(lo_)] for i, a in enumerate(lf)]); V[tag] = M; f, a = one((3.3 if tag == 'score' else 2.55, 2.5)); a.imshow(M, cmap=cm, aspect='auto', vmin=np.nanmin(M), vmax=np.nanmax(M)); c = np.nanmin(M) + .62 * (np.nanmax(M) - np.nanmin(M))
        for i in range(len(lf)):
            for j in range(len(lo_)): a.text(j, i, '\u2013' if np.isnan(M[i, j]) else (f'{M[i, j]:.2f}' if tag == 'score' else f'{M[i, j]:.0f}'), ha='center', va='center', color='white' if M[i, j] > c and tag == 'score' else INK, fontsize=7)
        a.set_xticks(range(len(lo_)), lo_.values(), rotation=45, ha='right', rotation_mode='anchor'); a.set_yticks(range(len(lf)), lf.values() if tag == 'score' else [''] * len(lf)); a.tick_params(length=0, colors=INK); a.set_xlabel('Occupation'); a.set_ylabel('Field of study' if tag == 'score' else ''); [q.set_visible(False) for q in a.spines.values()]; a.set_xticks(np.arange(.5, len(lo_) - 1), minor=True); a.set_yticks(np.arange(.5, len(lf) - 1), minor=True); a.grid(which='minor', color='white', lw=1.5); a.tick_params(which='minor', length=0); save(f, 'panel_group_' + tag)
    k = ~np.isnan(V['score']); OUT['cell_corr'] = [int(k.sum()), round(float(spearmanr(V['score'][k], V['mismatch'][k])[0]), 3)]; OUT['score_cells'] = V['score'].round(3).tolist(); OUT['mismatch_cells'] = V['mismatch'].round(1).tolist()
if 'coverage' in DO:
    C = pd.read_csv(R + '/field_coverage.csv'); J = json.load(open(R + '/results_cur.json'))
    for c in ('nus', 'usc', 'mit'):
        q = C[(C.encoder == 'all-MiniL') & (C.catalogue == c)]; r = spearmanr(q.coverage, q.mismatch_2023)[0]; pub = J[f'coverage_mismatch_all-MiniL_{c}']['spearman']; assert abs(r - pub[0]) < .0015 and len(q) == 88, (r, pub); OUT['cov_' + c] = round(float(r), 3)
        f, a = fig(2.15, 2.1); a.grid(color=GRID, lw=.6); a.scatter(100 * q.coverage, 100 * q.mismatch_2023, s=5 + q.graduates_2023 / 14, color=BLUE, alpha=.55, edgecolor='white', lw=.6, zorder=3); a.set_xlim(10, 100); a.set_ylim(0, 75); assert 100 * q.coverage.min() > 12 and 100 * q.coverage.max() < 98 and 100 * q.mismatch_2023.max() < 73; a.set_xlabel('Coverage of job tasks (percentile)'); a.set_ylabel('Mismatch in 2023 (%)' if c == 'nus' else ''); a.tick_params(length=0); a.text(.98, .97, f'\u03c1 = \u2212{abs(r):.2f}', transform=a.transAxes, ha='right', va='top', fontsize=8.5); OUT['range_' + c] = [float(q.coverage.min()), float(q.coverage.max()), float(q.mismatch_2023.max())]; save(f, 'panel_cov_' + c)
if 'fair' in DO:
    J = json.load(open(R + '/results_mini.json')); Z = np.load(R + '/pred_mini.npz'); assert (Z['y'] == y).all(); p = Z['field_content']; fl = p >= np.quantile(p, .8); neg = y == 0
    G = [('SEX_F', 'Female'), ('SEX_M', 'Male'), ('RACETHM_1', 'Asian'), ('RACETHM_3', 'Black'), ('RACETHM_4', 'Hispanic'), ('RACETHM_5', 'White'), ('RACETHM_7', 'Multiple race'), ('HCAPIN_Y', 'Disability'), ('HCAPIN_N', 'No disability')]; D = [J['rq4_full_' + k] for k, _ in G]; pos = np.array([0, 1, 2.6, 3.6, 4.6, 5.6, 6.6, 8.2, 9.2]); MK = []
    for k, _ in G:
        c, v = k.split('_'); z = T['race'] if c == 'RACETHM' else X(c); m = z == v if c == 'RACETHM' else None
        if m is None: m = next(z == u for u in np.unique(z) if (z == u).sum() == J['rq4_full_' + k]['n'])
        MK.append(m); assert m.sum() == J['rq4_full_' + k]['n'] and abs(fl[m & neg].mean() - J['rq4_full_' + k]['false_flag']) < 2e-4, (k, fl[m & neg].mean())
    B = np.array([[fl[i][MK[k][i] & neg[i]].mean() for k in range(9)] for i in boots()]); lo, hi = np.percentile(B, [2.5, 97.5], axis=0); OUT['false_flag'] = {n: [round(float(d['false_flag']), 4), round(float(l), 4), round(float(h), 4)] for (_, n), d, l, h in zip(G, D, lo, hi)}
    def base(xl, lim, names): f, a = fig(2.9 if names else 2.35, 2.15); a.grid(axis='x', color=GRID, lw=.6); a.set_yticks(pos, [n for _, n in G] if names else [''] * 9); a.set_ylim(9.8, -.6); a.set_xlim(*lim); a.set_xlabel(xl); a.tick_params(length=0); a.tick_params(axis='y', colors=INK); a.spines['left'].set_visible(False); return f, a
    for tag, xl, lim, nm, V in (('auc', 'AUC', (.8, .92), 1, [d['auc'] for d in D]), ('false', 'Wrongly flagged (%)', (0, 25), 0, [[100 * q for q in v] for v in OUT['false_flag'].values()]), ('found', 'Mismatches found (%)', (50, 90), 1, [[100 * q for q in d['recall']] for d in D])):
        f, a = base(xl, lim, nm); V = np.array(V); assert V.min() >= lim[0] and V.max() <= lim[1]; a.hlines(pos, V[:, 1], V[:, 2], color=BLUE, lw=1.3, zorder=2); a.scatter(V[:, 0], pos, s=24, color=BLUE, edgecolor='white', lw=.7, zorder=3); save(f, 'panel_fair_' + tag)
    f, a = base('Mismatch rate (%)', (0, 25), 0); ob, pr = [np.array([100 * d[k] for d in D]) for k in ('true', 'pred')]; a.hlines(pos, ob, pr, color='#cfcfcf', lw=2, zorder=1); a.scatter(ob, pos, s=30, facecolor='white', edgecolor=INK, lw=1.1, zorder=3, label='Observed'); a.scatter(pr, pos, s=12, color=ORG, zorder=4, label='Predicted'); a.legend(loc='lower left', handletextpad=.1, borderaxespad=.1); save(f, 'panel_fair_rate')
json.dump(OUT, open(O + '/result_figure_numbers.json', 'w'), indent=1); print(json.dumps(OUT)[:2500])
