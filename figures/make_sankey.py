"""Figure 2: flows of employed graduates in the 2023 NSCG from broad field of study to broad occupation group and to the reported relation between job and degree.
Usage: python make_sankey.py <college_grads_2023.zip> <output folder>
Band widths are numbers of graduates in the analysed sample (unweighted, as in Figure 6). Writes Figure_2.pdf, Figure_2.png and sankey_numbers.json (unweighted and survey-weighted numbers)."""
import sys, json, zipfile, re
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Patch

Z, O = sys.argv[1:3]
INK, MUT = '#191919', '#666666'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 7.5, 'pdf.fonttype': 42, 'text.color': INK})

# Survey file and its own value labels
z = zipfile.ZipFile(Z); sps = z.read('pcg23Public/Ldpcg23.sps').decode('latin-1'); v = sps[sps.upper().find('VALUE LABELS'):]
def labels(c):
    m = re.search(r'(?:^|\n|/)\s*' + c + r'\s*\n?\s*((?:\s*"[^"]*"\s+"[^"]*")+)', v)
    return {a: b.split(':', 1)[-1].strip() for a, b in re.findall(r'"([^"]*)"\s+"([^"]*)"', m.group(1))}
head = pd.read_csv(z.open('pcg23Public/epcg23.csv'), nrows=0).columns; up = {c.upper(): c for c in head}
d = pd.read_csv(z.open('pcg23Public/epcg23.csv'), usecols=[up[c] for c in ('OCEDRLP', 'WTSURVY', 'NDGMEMG', 'N2OCPRMG')], dtype=str, keep_default_na=False)
d.columns = d.columns.str.upper(); d = d[d.OCEDRLP.isin(['1', '2', '3'])].copy(); d['w'] = pd.to_numeric(d.WTSURVY)
assert len(d) == 79800 and set(d.NDGMEMG) == set('1234567') and set(d.N2OCPRMG) == set('1234567'), 'unexpected sample'

# Short names used in the manuscript (Figure 6), checked against the survey's labels
LF = ['Computer, mathematics', 'Life sciences', 'Physical sciences', 'Social sciences', 'Engineering', 'Science-related', 'Other fields']
LO = ['Computer, mathematics', 'Life scientists', 'Physical scientists', 'Social scientists', 'Engineers', 'Science-related', 'Other occupations']
LR = ['Closely related', 'Somewhat related', 'Not related']
KF, KO = labels('NDGMEMG'), labels('N2OCPRMG')
for k, a, b in zip('1234567', LF, LO): print(k, a, '=', KF[k], '|', b, '=', KO[k])
assert [labels('OCEDRLP')[k] for k in '123'] == LR

codes = list('1234567')
F1 = np.array([[d.w[(d.NDGMEMG == a) & (d.N2OCPRMG == b)].sum() for b in codes] for a in codes])        # field x occupation
F2 = np.array([[d.w[(d.N2OCPRMG == b) & (d.OCEDRLP == r)].sum() for r in '123'] for b in codes])          # occupation x answer
N1 = np.array([[((d.NDGMEMG == a) & (d.N2OCPRMG == b)).sum() for b in codes] for a in codes])
N2 = np.array([[((d.N2OCPRMG == b) & (d.OCEDRLP == r)).sum() for r in '123'] for b in codes])
T = F1.sum(); F1, F2 = F1 / T, F2 / T
same = d.NDGMEMG == d.N2OCPRMG; mis = d.OCEDRLP == '3'
wr = lambda m: float(d.w[m].sum() / T)
out = dict(n=len(d), weighted=dict(field=F1.sum(1).round(4).tolist(), occupation=F1.sum(0).round(4).tolist(), answer=F2.sum(0).round(4).tolist(),
                                   field_occupation=F1.round(4).tolist(), occupation_answer=F2.round(4).tolist(), same_group=round(wr(same), 4),
                                   mismatch_same_group=round(float(d.w[same & mis].sum() / d.w[same].sum()), 4), mismatch_other_group=round(float(d.w[~same & mis].sum() / d.w[~same].sum()), 4),
                                   share_of_mismatch_from_other_group=round(float(d.w[~same & mis].sum() / d.w[mis].sum()), 4),
                                   same_group_by_field=(np.diag(F1) / F1.sum(1)).round(4).tolist()),
           unweighted=dict(field_occupation=N1.tolist(), same_group=round(float(same.mean()), 4), mismatch_same_group=round(float(mis[same].mean()), 4),
                           mismatch_other_group=round(float(mis[~same].mean()), 4), mismatch=round(float(mis.mean()), 4), share_of_mismatch_from_other_group=round(float((mis & ~same).sum() / mis.sum()), 4),
                           field=(N1.sum(1) / len(d)).round(4).tolist(), occupation=(N1.sum(0) / len(d)).round(4).tolist(), answer=(N2.sum(0) / len(d)).round(4).tolist(), occupation_answer=N2.tolist(),
                           same_group_by_field=(np.diag(N1) / N1.sum(1)).round(4).tolist()))
F1, F2 = N1 / len(d), N2 / len(d)   # the figure shows the sample
json.dump(out, open(f'{O}/sankey_numbers.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out['weighted'].items() if not isinstance(v, list)}), out['unweighted']['same_group'], out['unweighted']['mismatch_same_group'], out['unweighted']['mismatch_other_group'])

# Layout: y runs downwards; every column has total height 1 plus its gaps and is centred
GAP, BW, X, W = .03, .014, (0.0, .36, 1.0), .37   # W: width of the middle column, which holds its labels so that no band runs under them
def stack(h):
    H = h.sum() + GAP * (len(h) - 1); top = (1 + GAP * 6 - H) / 2; y = top + np.concatenate([[0], np.cumsum(h + GAP)[:-1]]); return y
hf, ho, hr = F1.sum(1), F1.sum(0), F2.sum(0)
yf, yo, yr = stack(hf), stack(ho), stack(hr)
def band(a, x0, t0, b0, x1, t1, b1, c, al):
    xm = (x0 + x1) / 2; P = [(x0, t0), (xm, t0), (xm, t1), (x1, t1), (x1, b1), (xm, b1), (xm, b0), (x0, b0), (x0, t0)]
    a.add_patch(PathPatch(Path(P, [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]), fc=c, ec='none', alpha=al, lw=0))

# One colour per broad group, shared by a field and its corresponding occupation group: reference categorical slots 3-8 in fixed order
# (slots 1-2, blue and orange, already mean the answers) and plum for the residual group; no grey. Validated in node order (dataviz validator).
GC = ['#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647', '#b03fa8']
A_SAME, A_OTHER, BF = .72, .28, .022   # band opacity: solid = same broad group, faint = another group; BF: width of the field bars
tint = lambda c, k=.2: tuple(1 - k * (1 - v) for v in matplotlib.colors.to_rgb(c))
RC = ['#1a4fa3', '#4c97ec', '#f47230']     # validated: lightness, chroma, colour-blind separation (dataviz validator)
f, a = plt.subplots(figsize=(7.0, 3.7)); a.set_xlim(-.3, 1.24); a.set_ylim(1 + GAP * 6 + .02, -.07); a.axis('off')
# stage 1: field -> occupation; sources ordered by target, targets by source, so bands do not cross within a node
so, to = yf.copy(), yo.copy()
for i in range(7):
    for j in range(7):
        h = F1[i, j]
        if h <= 0: continue
        band(a, X[0] + BF, so[i], so[i] + h, X[1], to[j], to[j] + h, GC[i], A_SAME if i == j else A_OTHER); so[i] += h; to[j] += h
# stage 2: occupation -> answer
so, to = yo.copy(), yr.copy()
for j in range(7):
    for r in range(3):
        h = F2[j, r]; band(a, X[1] + W, so[j], so[j] + h, X[2], to[r], to[r] + h, RC[r], .55); so[j] += h; to[r] += h
# nodes and labels
pc = lambda x: f'{100 * x:.1f}%'
def spread(c, hh):  # label centres far enough apart for label heights hh, as close as possible to the node centres
    y = np.array(c, float)
    for _ in range(200):
        for k in range(1, len(y)):
            m = (hh[k] + hh[k - 1]) / 2 + .006
            if y[k] - y[k - 1] < m: q = (y[k] + y[k - 1]) / 2; y[k - 1], y[k] = q - m / 2, q + m / 2
    return y
for i in range(7):
    a.add_patch(plt.Rectangle((X[0], yf[i]), BF, hf[i], fc=GC[i], ec='none'))
    c = yf[i] + hf[i] / 2; a.text(X[0] - .015, c, f'{LF[i]} ({pc(hf[i])})', ha='right', va='center', fontsize=7.2)
two = ho > .08   # tall nodes: name and share on two lines
ly = spread(yo + ho / 2, np.where(two, .08, .042))
for j in range(7):
    a.add_patch(plt.Rectangle((X[1], yo[j]), W, ho[j], fc=tint(GC[j]), ec='none'))
    for x in (X[1], X[1] + W - BF): a.add_patch(plt.Rectangle((x, yo[j]), BF, ho[j], fc=GC[j], ec='none'))
    a.text(X[1] + W / 2, ly[j], f'{LO[j]}\n{pc(ho[j])}' if two[j] else f'{LO[j]} ({pc(ho[j])})', ha='center', va='center', fontsize=7.0, linespacing=1.2)
for r in range(3):
    a.add_patch(plt.Rectangle((X[2], yr[r]), BW, hr[r], fc=RC[r], ec='none'))
    a.text(X[2] + BW + .012, yr[r] + hr[r] / 2, f'{LR[r]}\n{pc(hr[r])}', ha='left', va='center', fontsize=7.2, linespacing=1.25)
for x, t, ha in ((X[0] + BF / 2, 'Field of study', 'center'), (X[1] + W / 2, 'Occupation', 'center'), (X[2] + BW / 2, 'Job related to degree', 'center')):
    a.text(x, -.045, t, ha=ha, va='center', fontsize=7.8, fontweight='bold')
a.legend(handles=[Patch(fc=GC[4], alpha=A_SAME, label='Solid: occupation in the same broad group as the field'), Patch(fc=GC[4], alpha=A_OTHER, label='Faint: occupation in another group')],
         loc='upper left', bbox_to_anchor=(.02, -.0), bbox_transform=a.transAxes, ncol=2, frameon=False, fontsize=6.8, handlelength=1.4, columnspacing=1.6)
for e in ('pdf', 'png'): f.savefig(f'{O}/Figure_2.{e}', dpi=200, bbox_inches='tight', pad_inches=.02)
print('saved')
