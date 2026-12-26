"""Recomputes model metrics and paired differences from the saved predictions. Usage: python make_statistics.py <results folder>
Whole fields are resampled (300 samples). A paired difference uses the same sample for both quantities."""
import sys, json, numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score as ap
R = sys.argv[1]; T = np.load(R + '/trees.npz'); y = T['y'].astype(int); w = T['w']; N = {}
for q in ('neta', 'netb', 'netc'):
    z = np.load(f'{R}/nets_{q}.npz')
    for k in z.files:
        if not k.startswith('ix'): N.setdefault(k.split('_')[0], np.full(len(y), np.nan))[z['ix_' + k.split('_')[1]]] = z[k]
P = {k: T['p_' + k].astype(float) for k in ('logistic', 'lightgbm', 'lightgbm_large', 'catboost')}; P.update(concat=N['concat'], c2t=N['c2t'])
def auc(y, s): r = rankdata(s); n = y.sum(); return (r[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
def wauc(y, s, w):
    o = np.argsort(s); y, s, w = y[o], s[o], w[o]; g = np.r_[0, np.cumsum(np.diff(s) > 0)]; p = np.bincount(g, w * y); n = np.bincount(g, w * (1 - y)); return (p * (np.cumsum(n) - n / 2)).sum() / (p.sum() * n.sum())
def ece(y, p, k=15): b = np.minimum((p * k).astype(int), k - 1); c = np.bincount(b, minlength=k); return np.abs(np.bincount(b, p, k) - np.bincount(b, y, k)).sum() / len(y)
U, V = np.unique(T['F'], return_inverse=True); IX = [np.where(V == i)[0] for i in range(len(U))]; r = np.random.default_rng(0); BS = [np.concatenate([IX[i] for i in r.integers(0, len(U), len(U))]) for _ in range(300)]
ci = lambda f: [round(float(x), 7) for x in (f(np.arange(len(y))), *np.percentile([f(i) for i in BS], [2.5, 97.5]))]
OUT = {}
for k, p in P.items():
    f = p >= np.quantile(p, .8); tp = (f & (y == 1)).sum(); pr, rc = tp / f.sum(), tp / y.sum()
    OUT[k] = dict(auc=ci(lambda i: auc(y[i], p[i])), weighted=wauc(y, p, w), ap=ap(y, p), brier=np.mean((p - y) ** 2), ece=ece(y, p), precision=pr, recall=rc, f1=2 * pr * rc / (pr + rc), false=(f & (y == 0)).sum() / (y == 0).sum(), confusion=[[int(((y == a) & (f == b)).sum()) for b in (0, 1)] for a in (0, 1)])
    if k != 'lightgbm': OUT[k]['minus_main'] = ci(lambda i: auc(y[i], p[i]) - auc(y[i], P['lightgbm'][i]))
S = {k: -T['s_' + k].astype(float) for k in ('course_task', 'best', 'names', 'knowledge')}
for k in ('best', 'names', 'knowledge'): OUT['course_task-' + k] = ci(lambda i: auc(y[i], S['course_task'][i]) - auc(y[i], S[k][i]))
Q = np.load(R + '/pred_mini.npz'); p = Q['field_content']; assert (Q['y'] == y).all(); race = T['race']; X = T['xval']; XC = list(T['xcols']); hc = X[:, XC.index('HCAPIN')]; sx = X[:, XC.index('SEX')]; dis = hc == min(np.unique(hc), key=lambda v: (hc == v).sum()); fem = sx == min(np.unique(sx), key=lambda v: (sx == v).sum()); assert dis.sum() == 8929 and fem.sum() == 36463
def gap(a, b): return lambda i: auc(y[i][a[i]], p[i][a[i]]) - auc(y[i][b[i]], p[i][b[i]])
for n, a, b in (('black-white', race == '3', race == '5'), ('hispanic-white', race == '4', race == '5'), ('asian-white', race == '1', race == '5'), ('disability-none', dis, ~dis), ('female-male', fem, ~fem)): OUT['auc_gap_' + n] = ci(gap(a, b))
json.dump(OUT, open(R + '/statistics.json', 'w'), indent=1, default=float)
for k, v in OUT.items(): print(k, json.dumps(v, default=lambda x: round(float(x), 4))[:420])
