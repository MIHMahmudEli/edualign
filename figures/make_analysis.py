"""Draws the panels on content gain, calibration, learning curves of all models, unknown jobs and corrections, from saved outputs only.
Usage: python make_analysis.py <results folder> <output folder>"""
import sys, re, json, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
R, O = sys.argv[1:3]; L = lambda n: json.load(open(f'{R}/results_{n}.json')); m, s, b, tm, fa, tr, cd = (L(k) for k in ('mini', 'split', 'base', 'time', 'fair', 'figtrees', 'codes'))
INK, MUT, GRID, BLUE, ORG, AQ = '#191919', '#666666', '#e4e4e4', '#257de0', '#f47230', '#00b894'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 7.5, 'pdf.fonttype': 42, 'text.color': INK, 'axes.edgecolor': '#b5b5b5', 'axes.labelcolor': INK, 'xtick.color': MUT, 'ytick.color': MUT, 'axes.linewidth': .7, 'legend.fontsize': 6.8, 'legend.frameon': False})
def fig(w, h): f = plt.figure(figsize=(w, h)); a = f.add_axes([.125, .11, .775, .77]); a.set_axisbelow(True); [a.spines[q].set_visible(False) for q in ('top', 'right')]; a.tick_params(length=0); return f, a
def save(f, n): f.savefig(f'{O}/{n}.pdf', bbox_inches='tight', pad_inches=.02); f.savefig(f'{O}/{n}.png', dpi=300, bbox_inches='tight', pad_inches=.02); plt.close(f)
D = lambda t: [float(x) for x in re.findall(r'[+-]\d\.\d+', t)]; OUT = {}
def names(a, y, n, show): a.set_yticks(y, n if show else [''] * len(n)); a.tick_params(axis='y', colors=INK); a.spines['left'].set_visible(False)
# AUC and gain from content by familiarity
E5 = [('Random split', s, 'split_T2_random', 'random'), ('Unseen combinations', s, 'split_T2_pair', 'pair'), ('Unseen fields', m, 'rq2_field', None), ('Unseen occupations', m, 'rq2_job', None), ('Both unseen', s, 'split_T2_both', 'both')]
f, a = fig(2.35, 2.35); a.grid(axis='x', color=GRID, lw=.6)
for i, (n, q, k, _) in enumerate(E5):
    v = {c: np.mean([q[f'{k}_rep{r}'][c][0] for r in range(3)]) for c in ('none', 'codes', 'content') if c in q[k + '_rep0']}
    if 'codes' not in v: v['codes'] = np.mean([cd[f'codes_{k[4:]}_rep{r}']['codes'][0] for r in range(3)])  # codes alone for unseen fields or occupations: separate run
    a.plot([min(v.values()), max(v.values())], [i, i], color='#cfcfcf', lw=1.8, zorder=1)
    for c, col, mk, lb in (('none', AQ, 's', 'No content'), ('codes', ORG, 'D', 'Exact codes'), ('content', BLUE, 'o', 'Content')):
        if c in v: a.scatter(v[c], i, s=26, color=col, marker=mk, edgecolor='white', lw=.7, zorder=3, label=lb if i == 0 else None); OUT[f'auc_{n}_{c}'] = round(v[c], 4)
a.set_xlim(.73, .91); names(a, range(5), [e[0] for e in E5], True); a.set_ylim(4.5, -1.1); a.set_xlabel('AUC'); a.legend(ncol=3, loc='upper left', bbox_to_anchor=(-.08, 1.04), handletextpad=.05, columnspacing=.6); save(f, 'panel_unseen')
f, a = fig(2.35, 2.35); a.grid(axis='x', color=GRID, lw=.6); a.axvline(0, ymax=.9, color=MUT, lw=.8)
for j, (c, col, mk, lb) in enumerate((('none', AQ, 's', 'No content'), ('knowledge', '#8a63d2', '^', 'Knowledge'), ('names', INK, 'o', 'Names'))):
    for i, (n, q, k, bk) in enumerate(E5):
        d = D(b[bk + '_content-names'] if c == 'names' and bk else q[f'{k}_diff_content-{c}']); y = i + (j - 1) * .24; a.hlines(y, d[1], d[2], color=col, lw=1.3); a.scatter(d[0], y, s=20, color=col, marker=mk, edgecolor='white', lw=.6, zorder=3, label=lb if i == 0 else None); OUT[f'gain_{n}_{c}'] = d
names(a, range(5), [e[0] for e in E5], False); a.set_ylim(4.5, -1.1); a.set_xlim(-.01, .09); a.set_xlabel('AUC gained by content over ...'); a.legend(ncol=3, loc='upper left', bbox_to_anchor=(-.08, 1.04), handletextpad=.05, columnspacing=.6); save(f, 'panel_gain')
# Calibration of six models: ten groups of equal size
T = np.load(R + '/trees.npz'); y = T['y'].astype(int); N = {}
for q in ('neta', 'netb', 'netc'):
    z = np.load(f'{R}/nets_{q}.npz')
    for k in z.files:
        if not k.startswith('ix'): N.setdefault(k.split('_')[0], np.full(len(y), np.nan))[z['ix_' + k.split('_')[1]]] = z[k]
M = [('logistic', 'Logistic regression', '#ee7fac', ':'), ('lightgbm', 'LightGBM (main)', BLUE, '-'), ('lightgbm_large', 'LightGBM, larger', AQ, '--'), ('catboost', 'CatBoost', '#f2a600', '-.'), ('concat', 'Averaged-text network', '#008a17', (0, (5, 1, 1, 1, 1, 1))), ('c2t', 'Course-to-task network', ORG, (0, (3, 1)))]
f, a = fig(2.5, 2.5); a.grid(color=GRID, lw=.6); a.plot([0, 70], [0, 70], color=MUT, lw=.8, ls=(0, (2, 2)), label='Perfect calibration')
for k, n, c, ls in M:
    p = (T['p_' + k] if 'p_' + k in T.files else N[k]).astype(float); g = np.array_split(np.argsort(p, kind='stable'), 10); x = [100 * p[i].mean() for i in g]; v = [100 * y[i].mean() for i in g]; a.plot(x, v, color=c, ls=ls, lw=1.8 if k == 'lightgbm' else 1.1, marker='o', ms=2.6, label=n); OUT['cal_' + k] = [round(float(max(abs(np.subtract(x, v)))), 2), round(x[-1], 1), round(v[-1], 1)]; assert max(x + v) < 70
a.set_xlim(0, 70); a.set_ylim(0, 70); a.set_xlabel('Predicted mismatch (%)'); a.set_ylabel('Observed mismatch (%)'); save(f, 'panel_calibration')
# Learning curves of the five models that are trained step by step
Q = {}; [Q.update(L('fig' + q)) for q in ('neta', 'netb', 'netc')]; C = {k: np.array(tr['curves'][k]) for k in ('lightgbm', 'lightgbm_large', 'catboost')}
for kd in ('concat', 'c2t'): C[kd] = np.array([np.mean([Q[f'{kd}_fold{k}_seed{r}']['curve'] for r in range(3)], 0) for k in range(5)])
for i, (k, A) in enumerate(C.items()):
    x = A[0, :, 0]; OUT['curve_' + k] = dict(steps=[x[0], x[-1]], val_loss_min_at=float(x[A[:, :, 7].mean(0).argmin()]), val_loss=[round(float(A[:, j, 7].mean()), 4) for j in (0, -1)], val_loss_min=round(float(A[:, :, 7].mean(0).min()), 4), val_auc=[round(float(A[:, j, 8].mean()), 4) for j in (0, -1)], val_auc_max=round(float(A[:, :, 8].mean(0).max()), 4), train_auc=round(float(A[:, -1, 2].mean()), 4))
    for tag, o, yl, lim in (('loss', 1, 'Log loss', (.15, .50)), ('auc', 2, 'AUC', (.75, 1))):
        f, a = fig(1.3, 1.25); a.grid(color=GRID, lw=.6)
        for q, c, lb, ls in ((o, BLUE, 'Training', '--'), (o + 6, ORG, 'Validation', '-')): v = A[:, :, q]; assert v.min() > lim[0] and v.max() < lim[1], (k, tag, v.min(), v.max()); a.fill_between(x, v.min(0), v.max(0), color=c, alpha=.15, lw=0); a.plot(x, v.mean(0), color=c, ls=ls, lw=1.2, label=lb)
        a.set_ylim(*lim); a.set_xlabel('Epoch' if k in ('concat', 'c2t') else 'Trees', labelpad=3.5); a.set_ylabel(yl if i == 0 else '', labelpad=2); a.margins(x=.02)
        if i: a.set_yticklabels([])
        if i == 0: a.legend(loc='upper right' if tag == 'loss' else 'upper left', handlelength=1.6, borderaxespad=.05, labelspacing=.15)
        save(f, f'panel_all_{tag}_{k}')
# Job known or not known
W = [('Known fields', s, 'split_T2_random', s, 'split_T1_random'), ('Unseen fields', m, 'rq2_field', s, 'split_T1_field'), ('Later graduates', tm, 'time_T2_all-MiniLM-L6-v2', tm, 'time_T1_all-MiniLM-L6-v2')]
av = lambda q, k: q[k]['content'][0] if k in q else np.mean([q[f'{k}_rep{r}']['content'][0] for r in range(3)])
f, a = fig(2.35, 1.5); g, h = fig(2.35, 1.5); [z.grid(axis='x', color=GRID, lw=.6) for z in (a, h)]; h.axvline(0, ymax=.86, color=MUT, lw=.8)
for i, (n, q, k, q1, k1) in enumerate(W):
    v = av(q, k), av(q1, k1); a.plot(v, [i, i], color='#cfcfcf', lw=1.8, zorder=1); OUT['job_' + n] = [round(float(x), 4) for x in v]
    for x, c, mk, lb in ((v[1], ORG, 'D', 'Job not known'), (v[0], BLUE, 'o', 'Job known')): a.scatter(x, i, s=28, color=c, marker=mk, edgecolor='white', lw=.7, zorder=3, label=lb if i == 0 else None)
    for j, (qq, kk, c, mk, lb) in enumerate(((q1, k1, ORG, 'D', 'Job not known'), (q, k, BLUE, 'o', 'Job known'))): d = D(qq[kk + '_diff_content-none']); yy = i + (j - .5) * .28; h.hlines(yy, d[1], d[2], color=c, lw=1.4); h.scatter(d[0], yy, s=24, color=c, marker=mk, edgecolor='white', lw=.6, zorder=3, label=lb if i == 0 else None); OUT[f'jobgain_{n}_{lb}'] = d
for z, sh in ((a, True), (h, False)): names(z, range(3), [e[0] for e in W], sh); z.set_ylim(2.5, -1); z.legend(ncol=2, loc='upper left', bbox_to_anchor=(-.04, 1.06), handletextpad=.05, columnspacing=.8)
a.set_xlim(.7, .92); a.set_xlabel('AUC with content'); h.set_xlim(-.005, .09); h.set_xlabel('AUC gained over no content'); save(f, 'panel_job_auc'); save(g, 'panel_job_gain')
# Corrections
K = [('base', 'None'), ('noprot', 'Characteristics removed'), ('reweigh', 'Reweighting'), ('equal_false', 'Equal wrong flags'), ('equal_recall', 'Equal share found')]; ST = ['o', 's', 'D', '^', 'v']; CO = [INK, '#8a63d2', BLUE, ORG, AQ]
for tag, gk, grp, code, xl, yl in (('race', 'black_white_false', 'race', '3', 'Black\u2013White gap in wrong flags (points)', 'Black graduates found (%)'), ('disability', 'disability_false', 'disability', 'Y', 'Disability gap in wrong flags (points)', 'Graduates with disability found (%)')):
    f, a = fig(2.5, 2.1); a.grid(color=GRID, lw=.6); a.axvline(0, color=MUT, lw=.8, ls=(0, (4, 3)))
    for (k, n), mk, c in zip(K, ST, CO):
        d = fa['field_' + k]; v = [100 * x for x in d['values'][gk]]; yy = 100 * d['groups'][grp][code][2]; a.hlines(yy, v[1], v[2], color=c, lw=1, alpha=.6); a.scatter(v[0], yy, s=34, color=c, marker=mk, edgecolor='white', lw=.7, zorder=3, label=n); OUT[f'fix_{tag}_{k}'] = [round(v[0], 1), round(yy, 1)]
    a.set_xlim(-4, 12); a.set_ylim(50, 78); a.set_xlabel(xl); a.set_ylabel(yl)
    if tag == 'race': a.legend(loc='lower right', handletextpad=.1, labelspacing=.15, borderaxespad=.1)
    save(f, 'panel_fix_' + tag)
json.dump(OUT, open(O + '/analysis_numbers.json', 'w'), indent=1); print(json.dumps(OUT, indent=0)[:6000])
