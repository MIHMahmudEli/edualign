"""Paired differences between the course-task score and the ratings of the generative models.
Usage: python make_statistics_llm.py <results folder>"""
import sys, json, numpy as np
from scipy.stats import rankdata
R = sys.argv[1]; T = np.load(R + '/trees.npz'); L = np.load(R + '/llm.npz'); y = T['y'].astype(int); K = {(str(a), str(b)): i for i, (a, b) in enumerate(zip(L['f'], L['o']))}
ix = np.array([K[str(a), str(b)] for a, b in zip(T['F'], T['O'])])
def auc(y, s): r = rankdata(s); n = y.sum(); return (r[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
J = json.load(open(R + '/results_llm.json')); U, V = np.unique(T['F'], return_inverse=True); I = [np.where(V == i)[0] for i in range(len(U))]; r = np.random.default_rng(0); B = [np.concatenate([I[i] for i in r.integers(0, len(U), len(U))]) for _ in range(300)]; c = -T['s_course_task'].astype(float); bc = [auc(y[i], c[i]) for i in B]; O = {}
for k in L.files[2:]:
    s = -L[k][ix].astype(float); a = auc(y, s); assert abs(a - J['llm_' + k]['auc'][0]) < 6e-4, (k, a); d = [x - auc(y[i], s[i]) for x, i in zip(bc, B)]; O['course_task-' + k] = [round(float(q), 7) for q in (auc(y, c) - a, *np.percentile(d, [2.5, 97.5]))]
json.dump(O, open(R + '/statistics_llm.json', 'w'), indent=1); print(O)
