"""Draws one file per panel for the subfigures, from saved outputs only. Usage: python make_panels.py <results folder> <output folder>"""
import sys, json, glob, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
def one(size): f = plt.figure(figsize=size); return f, f.add_axes([.125, .11, .775, .77])  # one plot per file; LaTeX combines them
from matplotlib.colors import LinearSegmentedColormap as LSC
R, O = sys.argv[1:3]; T = np.load(R + '/trees.npz'); y = T['y']; w = T['w']; J = json.load(open(R + '/results_figtrees.json')); N = {}; Q = {}
for q in ('neta', 'netb', 'netc'):
    Q.update(json.load(open(f'{R}/results_fig{q}.json'))); z = np.load(f'{R}/nets_{q}.npz')
    for k in z.files:
        if not k.startswith('ix'): N.setdefault(k.split('_')[0], np.full(len(y), np.nan))[z['ix_' + k.split('_')[1]]] = z[k]
assert all(np.isfinite(v).all() for v in N.values())
M = [('logistic', 'Logistic regression', '#ee7fac', ':'), ('lightgbm', 'LightGBM (main)', '#257de0', '-'), ('lightgbm_large', 'LightGBM, larger', '#00b894', '--'), ('catboost', 'CatBoost', '#f2a600', '-.'), ('concat', 'Averaged-text network', '#008a17', (0, (5, 1, 1, 1, 1, 1))), ('c2t', 'Course-to-task network', '#f47230', (0, (3, 1)))]
P = {k: (T['p_' + k] if 'p_' + k in T.files else N[k]).astype(float) for k, *_ in M}
INK, MUT, GRID, BLUE, ORG = '#191919', '#666666', '#e4e4e4', '#257de0', '#f47230'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 7.5, 'pdf.fonttype': 42, 'text.color': INK, 'axes.edgecolor': '#b5b5b5', 'axes.labelcolor': INK, 'xtick.color': MUT, 'ytick.color': MUT, 'axes.linewidth': .7, 'legend.fontsize': 6.8, 'legend.frameon': False, 'lines.linewidth': 1.3})
def fig(a, b): f, x = one((a, b)); x.set_axisbelow(True); [x.spines[s].set_visible(False) for s in ('top', 'right')]; return f, x
def save(f, n): f.savefig(f'{O}/{n}.pdf', bbox_inches='tight', pad_inches=.02); f.savefig(f'{O}/{n}.png', dpi=170, bbox_inches='tight', pad_inches=.02); plt.close(f)
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score as auc, average_precision_score as ap
F = T['F']; u, inv = np.unique(F, return_inverse=True); ix = [np.where(inv == i)[0] for i in range(len(u))]; res = {}
# ROC and precision-recall
SN = dict(logistic='Logistic', lightgbm='LightGBM', lightgbm_large='LightGBM, larger', catboost='CatBoost', concat='Averaged-text', c2t='Course-to-task')
for tag in ('roc', 'pr'):
    f, a = fig(2.75, 2.65); a.grid(color=GRID, lw=.6)
    for k, n, c, ls in M:
        if tag == 'roc': p, q, _ = roc_curve(y, P[k]); v = auc(y, P[k])
        else: q, p, _ = precision_recall_curve(y, P[k]); q, p = q[::20], p[::20]; v = ap(y, P[k])
        a.plot(p, q, color=c, ls=ls, label=f'{n if tag == "roc" else SN[k]}  {v:.3f}', lw=1.8 if k == 'lightgbm' else 1.2, zorder=4 if k == 'lightgbm' else 3)
    a.plot([0, 1], [0, 1] if tag == 'roc' else [y.mean()] * 2, color=MUT, lw=.8, ls=(0, (2, 2)), label='Chance  0.500' if tag == 'roc' else None); a.set_xlim(0, 1); a.set_ylim(0, 1.005)
    a.set_xlabel('False positive rate' if tag == 'roc' else 'Recall'); a.set_ylabel('True positive rate' if tag == 'roc' else 'Precision'); a.legend(loc='lower right' if tag == 'roc' else 'lower left', bbox_to_anchor=(1, 0) if tag == 'roc' else (0, .11), handlelength=2.2, labelspacing=.25, borderaxespad=.2, title='AUC' if tag == 'roc' else 'Average precision', title_fontsize=6.8); save(f, 'panel_' + tag)
# Confusion matrices: the 20% with the highest predicted risk are flagged, as in the fairness analysis
bl = LSC.from_list('b', ['#f3f8fe', '#257de0'])
for k, n, *_ in M:
    c = P[k] >= np.quantile(P[k], .8); C = np.array([[((y == i) & (c == j)).sum() for j in (0, 1)] for i in (0, 1)]); S = C / C.sum(1, keepdims=True); res['cm_' + k] = C.tolist()
    f, a = one((1.72, 1.5)); a.imshow(S, cmap=bl, vmin=0, vmax=1)
    for i in (0, 1):
        for j in (0, 1): a.text(j, i, f'{C[i, j]:,}\n{100 * S[i, j]:.1f}%', ha='center', va='center', color='white' if S[i, j] > .55 else INK, fontsize=7.5)
    a.set_xticks([0, 1], ['Not flagged', 'Flagged']); a.set_yticks([0, 1], ['Match', 'Mismatch'], rotation=90, va='center'); a.tick_params(length=0); a.set_ylabel('Reported'); a.set_xlabel('Predicted'); [s.set_visible(False) for s in a.spines.values()]; a.axhline(.5, color='white', lw=2); a.axvline(.5, color='white', lw=2); save(f, 'panel_cm_' + k)
# Learning curves
ME = ['Log loss', 'AUC', 'Average precision', 'Brier score', 'Calibration error', 'F1 score']
def curves(tag, A, xl, stop):
    x = A[0, :, 0]
    for m, nm in enumerate(ME):
        f, a = fig(1.95, 1.6); a.grid(color=GRID, lw=.6)
        for o, c, l, ls in ((1, BLUE, 'Training', '--'), (7, ORG, 'Validation', '-')):
            v = A[:, :, o + m]; a.fill_between(x, v.min(0), v.max(0), color=c, alpha=.15, lw=0); a.plot(x, v.mean(0), color=c, ls=ls, label=l)
        if stop: a.axvline(stop, color=MUT, lw=.8, ls=(0, (2, 2)))
        a.set_ylabel(nm); a.set_xlabel(xl); a.margins(x=.02)
        if m == 0: a.legend(loc='upper right', handlelength=1.8, borderaxespad=.1)
        save(f, f'panel_curve_{tag}_{m}')
curves('lgbm', np.array(J['curves']['lightgbm']), 'Trees', 350)
for kd in ('c2t', 'concat'):
    r = [Q[f'{kd}_fold{k}_seed{s}'] for k in range(5) for s in range(3)]; curves(kd, np.array([np.mean([q['curve'] for q in r[3 * k:3 * k + 3]], 0) for k in range(5)]), 'Epoch', None); res['epoch_' + kd] = [q['best_epoch'] for q in r]; res['params_' + kd] = r[0]['params']; res['sec_' + kd] = float(np.mean([q['seconds'] for q in r]))
# Model size against accuracy
rng = np.random.default_rng(0); D = [np.concatenate([ix[i] for i in rng.integers(0, len(u), len(u))]) for _ in range(300)]
for k, *_ in M:
    b = [auc(y[i], P[k][i]) for i in D]; res['auc_' + k] = [auc(y, P[k]), *np.percentile(b, [2.5, 97.5])]; res['ap_' + k] = ap(y, P[k])
    if k not in N: res['params_' + k] = float(np.mean(J['model_' + k]['params'])); res['sec_' + k] = float(np.mean(J['model_' + k]['seconds']))
f, a = fig(3.0, 2.5); a.grid(color=GRID, lw=.6); a.set_xscale('log')
OFF = {'logistic': (7, 0, 'left'), 'lightgbm': (-7, 2, 'right'), 'lightgbm_large': (-7, 3, 'right'), 'catboost': (7, -1, 'left'), 'concat': (-7, -2, 'right'), 'c2t': (-7, 0, 'right')}
for k, n, c, _ in M: a.scatter(res['params_' + k], res['auc_' + k][0], s=46, color=c, edgecolor='white', zorder=3); d = OFF[k]; a.annotate(n, (res['params_' + k], res['auc_' + k][0]), d[:2], textcoords='offset points', ha=d[2], va='center', fontsize=6.8)
v = [res['auc_' + k][0] for k, *_ in M]; a.set_ylim(min(v) - .003, max(v) + .003); a.set_xlim(90, 5e5); a.set_xlabel('Fitted parameters (log scale)'); a.set_ylabel('AUC, unseen fields'); save(f, 'panel_size')
f, a = fig(2.3, 2.5); a.grid(axis='x', color=GRID, lw=.6)
for i, (k, n, c, _) in enumerate(M): v = res['auc_' + k]; a.plot(v[1:], [i, i], color=c, lw=1.6); a.scatter(v[0], i, s=34, color=c, edgecolor='white', zorder=3); a.text(v[0], i - .2, f'{v[0]:.3f}', ha='center', va='bottom', fontsize=6.6, color=MUT)
a.set_yticks(range(6), [n.replace(' network', '\nnetwork').replace('Logistic ', 'Logistic\n') for _, n, *_ in M]); a.tick_params(axis='y', colors=INK, length=0); a.set_ylim(5.5, -.6); a.set_xlabel('AUC [95% CI]'); save(f, 'panel_ci')
# Correlations
from scipy.stats import spearmanr
L = np.load(R + '/llm.npz', allow_pickle=False); print('llm', {k: L[k].shape for k in L.files})
dv = LSC.from_list('d', ['#f47230', '#f7f7f7', '#257de0'])
def heat(V, names, n, sz):
    k = len(V); C = np.eye(k)
    for i in range(k):
        for j in range(i): m = np.isfinite(V[i]) & np.isfinite(V[j]); C[i, j] = C[j, i] = spearmanr(V[i][m], V[j][m])[0]
    f, a = one(sz); a.imshow(np.ma.masked_where(np.triu(np.ones((k, k)), 0) > 0, C)[1:, :-1], cmap=dv, vmin=-1, vmax=1, aspect='auto')
    for i in range(1, k):
        for j in range(i): a.text(j, i - 1, f'{C[i, j]:.2f}'.replace('-0.00', '0.00').replace('-', '\u2212'), ha='center', va='center', fontsize=6.4, color='white' if abs(C[i, j]) > .62 else INK)
    a.set_xticks(range(k - 1), names[:-1], rotation=45, ha='right', rotation_mode='anchor'); a.set_yticks(range(k - 1), names[1:]); a.tick_params(length=0, colors=INK); [s.set_visible(False) for s in a.spines.values()]; res[n] = C.round(3).tolist(); save(f, n)
ft = (T['salary'] >= 1e4) & (T['salary'] <= 2e6) & (T['hours'] >= 35) & (T['hours'] <= 100); sal = np.where(ft, T['salary'], np.nan); sat = np.where((T['satis'] >= 1) & (T['satis'] <= 4), 5 - T['satis'], np.nan)
heat([T['s_course_task'], T['s_best'], T['s_names'], T['s_knowledge'], 4 - T['match'], sal, sat, T['since']], ['Course\u2013task score', 'Best-course score', 'Name score', 'Knowledge score', 'Reported match', 'Annual pay', 'Job satisfaction', 'Years since degree'], 'panel_corr', (3.0, 2.5))
heat([P[k] for k, *_ in M], ['Logistic', 'LightGBM', 'LightGBM, larger', 'CatBoost', 'Averaged-text net.', 'Course-to-task net.'], 'panel_agree', (2.3, 2.0))
# SHAP
X = [str(c) for c in T['xcols']]; H = T['shap'].astype('float32')[:, :-1]; XV = T['xval']; NM = {'ft': 'Field name (24 comp.)', 'ot': 'Occupation name (24 comp.)', 'cu': 'Course content (24 comp.)', 'jb': 'Task content (24 comp.)', 'sim_title': 'Name score', 'sim_cur_job': 'Course\u2013task score', 'sim_f_job': 'Field name with tasks', 'sim_cur_o': 'Courses with occ. name', 'kn': 'Knowledge score', 'best': 'Best-course score', 'since': 'Years since degree', 'age_at': 'Age at graduation', 'DGRDG': 'Degree level', 'HDRGN': 'Region of degree', 'SEX': 'Sex', 'RACETHM': 'Race and ethnicity', 'EDDAD': "Father's education", 'EDMOM': "Mother's education", 'CTZN': 'Citizenship', 'HCAPIN': 'Disability', 'COMCOLI': 'Community college', 'BTHUS': 'Born in the US', 'HDDGRUS': 'Degree from the US', 'NDGMEMG': 'Broad field group', 'N2OCPRMG': 'Broad occupation group'}
key = [c if c in NM else c[:2] for c in X]; G = {k: H[:, [i for i, q in enumerate(key) if q == k]].sum(1) for k in dict.fromkeys(key)}; imp = {k: float(np.abs(v).mean()) for k, v in G.items()}; od = sorted(imp, key=imp.get)[::-1]; res['shap'] = {NM[k]: round(imp[k], 4) for k in od}
top = od[:12]; f, a = fig(2.1, 2.8); a.barh(range(12), [imp[k] for k in top], color=[ORG if k in ('since', 'age_at', 'DGRDG', 'HDRGN', 'SEX', 'RACETHM', 'EDDAD', 'EDMOM', 'CTZN', 'HCAPIN', 'COMCOLI', 'BTHUS', 'HDDGRUS') else ('#8a8a8a' if k in ('NDGMEMG', 'N2OCPRMG') else BLUE) for k in top], height=.62)
for i, k in enumerate(top): a.text(imp[k] + .01 * imp[top[0]], i, f'{imp[k]:.2f}', va='center', fontsize=6.5, color=MUT)
a.set_yticks(range(12), [NM[k] for k in top]); a.tick_params(axis='y', colors=INK, length=0); a.invert_yaxis(); a.set_xlabel('Mean |SHAP value| (log-odds)'); a.set_xlim(0, imp[top[0]] * 1.17); save(f, 'panel_shap_bar')
num = [k for k in od if k in X and k in ('sim_title', 'sim_cur_job', 'sim_f_job', 'sim_cur_o', 'kn', 'best', 'since', 'age_at')]; f, a = fig(2.35, 2.8); r = np.random.default_rng(1); s = r.choice(len(y), 4000, replace=False); cm = LSC.from_list('s', [BLUE, '#d9d9d9', ORG])
for i, k in enumerate(num):
    v = XV[s, X.index(k)]; h = G[k][s]; m = np.isfinite(v); rk = np.zeros(m.sum()); rk[np.argsort(v[m])] = np.linspace(0, 1, m.sum()); hh = np.histogram(h[m], 60); dn = hh[0][np.clip(np.digitize(h[m], hh[1]) - 1, 0, 59)]; sc = a.scatter(h[m], i + r.uniform(-.38, .38, m.sum()) * dn / dn.max(), c=rk, cmap=cm, s=1.6, lw=0, rasterized=True)
a.axvline(0, color=MUT, lw=.7); a.set_yticks(range(len(num)), [NM[k] for k in num]); a.tick_params(axis='y', colors=INK, length=0); a.invert_yaxis(); a.set_xlabel('SHAP value (right: more mismatch)'); b = f.colorbar(sc, ax=a, ticks=[0, 1], pad=.02, aspect=28); b.ax.set_yticklabels(['Low', 'High']); b.outline.set_visible(False); b.set_label('Feature value', labelpad=-12, fontsize=6.8); save(f, 'panel_shap_bee')
json.dump(res, open(R + '/figure_numbers.json', 'w'), indent=1); print(json.dumps({k: v for k, v in res.items() if not k.startswith('panel')}, default=float))
