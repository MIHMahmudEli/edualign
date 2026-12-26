"""Figure 17: the curriculum report for economics graduates who work as financial specialists, with each of the three catalogues.
Usage: python make_report_example.py <folder with curriculum_report_{nus,usc,mit}.csv> <output folder>
Diagram: catalogues (left) link to the tasks they list among the four best or four least covered (middle); the number on each link is the
coverage percentile; covered tasks link on to the closest course of that catalogue (right). The script stops if the example described in Section 5.4 no longer holds."""
import sys, textwrap
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, PathPatch
from matplotlib.path import Path

R, O = sys.argv[1:3]
INK, MUT, BLUE, ORG = '#191919', '#555555', '#257de0', '#f47230'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 7.5, 'pdf.fonttype': 42, 'text.color': INK})
CAT = [('nus', 'NUS'), ('usc', 'USC'), ('mit', 'MIT')]
FIELD, OCC = 'Economics', 'Financial specialists (e.g., accountants, auditors)'
rep = {}
for c, _ in CAT:
    d = pd.read_csv(f'{R}/curriculum_report_{c}.csv'); e = d[(d.field == FIELD) & (d.occupation == OCC)]
    assert len(e) == 8 and (e.status == 'covered').sum() == 4, (c, len(e)); rep[c] = e.set_index('task')
share = float(rep['nus'].share_of_graduates.iloc[0])

# the example in the text
has = lambda c, w, s: any(w in t for t in rep[c][rep[c].status == s].index)
assert all(has(c, 'Recommend financial products', 'covered') for c, _ in CAT)
assert all(has(c, 'Code documents', 'not covered') and has(c, 'Oversee training programs', 'not covered') for c, _ in CAT)

rows = []
for s in ('covered', 'not covered'):
    ts = sorted({t for c, _ in CAT for t in rep[c][rep[c].status == s].index},
                key=lambda t: (-sum(t in rep[c][rep[c].status == s].index for c, _ in CAT), -np.mean([rep[c].percentile.get(t, np.nan) for c, _ in CAT if t in rep[c].index]) if s == 'covered' else np.mean([rep[c].percentile.get(t, np.nan) for c, _ in CAT if t in rep[c].index])))
    rows += [(s, t) for t in ts]
print(len(rows), 'rows')

# ---- diagram (inches) ----
CC = {'nus': '#6a4ce2', 'usc': '#008a17', 'mit': '#d63a8f'}   # catalogues; validated as a set (dataviz validator)
PITCH, BH, XT0, XT1, XK0, XK1 = .375, .33, 1.95, 4.45, 5.25, 6.82   # course column ends .16 in inside the band
GAPG = .46                                               # space for a band heading
ys, y = {}, .28
for gi, s_ in enumerate(('covered', 'not covered')):
    y += GAPG if gi == 0 else GAPG + .14
    for s2, t in rows:
        if s2 == s_: ys[t] = y + BH / 2; y += PITCH
HT = y + .12
f = plt.figure(figsize=(7.0, HT)); a = f.add_axes([0, 0, 1, 1]); a.set_xlim(0, 7.0); a.set_ylim(HT, 0); a.axis('off')
def curve(x0, y0, x1, y1, c, lw=1.1, al=.75, ls='-'):
    xm = (x0 + x1) / 2; a.add_patch(PathPatch(Path([(x0, y0), (xm, y0), (xm, y1), (x1, y1)], [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]), fc='none', ec=c, lw=lw, alpha=al, capstyle='round', ls=ls))
# bands
for s_, col, lab in (('covered', BLUE, 'Four best covered tasks in each catalogue'), ('not covered', ORG, 'Four least covered tasks in each catalogue')):
    t_ = [t for s2, t in rows if s2 == s_]; top, bot = ys[t_[0]] - BH / 2 - .33, ys[t_[-1]] + BH / 2 + .06
    a.add_patch(FancyBboxPatch((XT0 - .3, top), 7.0 - XT0 + .28, bot - top, boxstyle='round,pad=0,rounding_size=.08', fc=matplotlib.colors.to_rgba(col, .07), ec=matplotlib.colors.to_rgba(col, .55), lw=.8))
    a.text(XT0 - .2, top + .16, lab, fontsize=7.4, fontweight='bold', va='center')
# headings
for x, t_, ha in ((.5, 'Catalogue', 'center'), ((XT0 + XT1) / 2, 'Task of financial specialists', 'center'), ((XK0 + XK1) / 2, 'Closest course', 'center')):
    a.text(x, .2, t_, fontsize=8, fontweight='bold', ha=ha, va='center')
# catalogue hubs, spread over the task span
t_all = [t for _, t in rows]; y0, y1 = ys[t_all[0]], ys[t_all[-1]]
hub = {c: y0 + (y1 - y0) * k for k, c in zip((.12, .5, .88), CC)}
# course nodes: unique (catalogue, course) of covered tasks, ordered by the tasks they serve
cov = [t for s2, t in rows if s2 == 'covered']
crs = {}
for c, _ in CAT:
    for t in cov:
        if t in rep[c].index and isinstance(rep[c].closest_course[t], str): crs.setdefault((c, rep[c].closest_course[t]), []).append(t)
order = sorted(crs, key=lambda k: (np.mean([ys[t] for t in crs[k]]), [c for c, _ in CAT].index(k[0])))
span0, span1 = ys[cov[0]] - BH / 2, ys[cov[-1]] + BH / 2; ch = (span1 - span0) / len(order)
cy = {k: span0 + ch * (i + .5) for i, k in enumerate(order)}
# links: catalogue -> task (numbered end), task -> course
for c, n in CAT:
    for t in t_all:
        if t not in rep[c].index: continue
        k = [cc for cc, _ in CAT if t in rep[cc].index].index(c); m = sum(t in rep[cc].index for cc, _ in CAT)
        ye = ys[t] + (k - (m - 1) / 2) * .118
        curve(.98, hub[c], XT0 - .19, ye, CC[c])
        a.add_patch(Circle((XT0 - .1, ye), .066, fc=CC[c], ec='white', lw=.6, zorder=5))
        a.text(XT0 - .1, ye, f'{100 * rep[c].percentile[t]:.0f}', fontsize=4.9, color='white', fontweight='bold', ha='center', va='center', zorder=6)
        if t in cov: curve(XT1, ys[t], XK0, cy[(c, rep[c].closest_course[t])], CC[c], lw=.9, al=.6)
# task boxes
for s2, t in rows:
    m = sum(t in rep[cc].index for cc, _ in CAT); col = BLUE if s2 == 'covered' else ORG
    a.add_patch(FancyBboxPatch((XT0, ys[t] - BH / 2), XT1 - XT0, BH, boxstyle='round,pad=0,rounding_size=.05', fc='white', ec=col, lw=1.4 if m == 3 else .7, zorder=3))
    a.text(XT0 + .07, ys[t], textwrap.fill(t.rstrip('.'), 50), fontsize=6.1, va='center', linespacing=1.05, fontweight='bold' if m == 3 else 'normal', zorder=4)
# catalogue hubs
for c, n in CAT:
    a.add_patch(FancyBboxPatch((.08, hub[c] - .2), .9, .4, boxstyle='round,pad=0,rounding_size=.12', fc=CC[c], ec='none', zorder=5))
    a.text(.53, hub[c], n, color='white', fontsize=8.5, fontweight='bold', ha='center', va='center', zorder=6)
# course nodes
for k in order:
    c, nm = k; hh = min(ch - .05, .34)
    a.add_patch(FancyBboxPatch((XK0, cy[k] - hh / 2), XK1 - XK0, hh, boxstyle='round,pad=0,rounding_size=.05', fc=matplotlib.colors.to_rgba(CC[c], .1), ec=CC[c], lw=.8, zorder=3))
    a.text(XK0 + .07, cy[k], textwrap.fill(nm, 32), fontsize=5.9, va='center', linespacing=1.0, zorder=4)
# least covered: no close course
lc = [t for s2, t in rows if s2 == 'not covered']; mx = max(rep[c].percentile[t] for c, _ in CAT for t in lc if t in rep[c].index)
# least covered tasks: the same task -> course step, ending in one node, because no course of the catalogue comes close
nh = .64; ny = (ys[lc[0]] + ys[lc[-1]]) / 2
for i, t in enumerate(lc):   # one link per task: the destination is the same for every catalogue that lists it
    curve(XT1, ys[t], XK0, ny - nh / 2 + .07 + (nh - .14) * i / (len(lc) - 1), ORG, lw=1.0, al=.8, ls=(0, (3, 2)))
a.add_patch(FancyBboxPatch((XK0, ny - nh / 2), XK1 - XK0, nh, boxstyle='round,pad=0,rounding_size=.05', fc=matplotlib.colors.to_rgba(ORG, .1), ec=ORG, lw=.9, ls=(0, (4, 2)), zorder=3))
a.text(XK0 + .07, ny - .14, 'No close course in the catalogue', fontsize=6.4, fontweight='bold', va='center', zorder=4)
a.text(XK0 + .07, ny + .1, f'coverage at or below\nthe {100 * mx:.0f}th percentile', fontsize=5.9, va='center', linespacing=1.15, zorder=4)
for e in ('pdf', 'png'): f.savefig(f'{O}/Figure_17.{e}', dpi=200, bbox_inches='tight', pad_inches=.03)
print('saved', round(HT, 2))
