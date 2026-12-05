"""All thesis figures at print size. Figures are drawn at the template text width (4.65 in, 336 pt) and
included at 100 %, so the 9-10 pt fonts below appear at body-text size when printed.
Reads data_out/ tables written by ext_analysis.py, extra_analysis.py and thesis_tables.py; no model runs."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Ellipse, Rectangle, Patch
from config import OUT, FIG
D = OUT + '/'; O = FIG + '/'
FS = 9.5          # base font size (body text is 10.9 pt, captions 10 pt)
SM = 8.8          # smallest annotation size
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': FS, 'axes.titlesize': FS, 'axes.titleweight': 'bold',
                     'axes.labelsize': FS, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'savefig.dpi': 300,
                     'axes.titlelocation': 'left', 'figure.constrained_layout.use': True})
BLUE = '#0072B2'; ORANGE = '#E69F00'; SKY = '#56B4E9'; GREEN = '#009E73'; VERM = '#D55E00'; GREY = '#8C8C8C'; INK = '#1F2D3D'
W = 336 / 72  # template text width (336 pt)
def save(fig, name):
    # fixed size (no tight bbox): the PDF is exactly W inches wide and is included at 100 %
    fig.savefig(O + name); plt.close(fig)

# =====================================================================
# Figure: methodology flowchart (coordinates in inches)
# =====================================================================
C_DATA = '#D9D9D9'; C_PROC = '#C6D9F0'; C_FEAT = '#F6DE8D'; C_DEC = '#BFE5CF'; C_RQ = '#D9D2EE'
def proc(ax, x, y, w, h, t, fc=C_PROC, fs=SM):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.0,rounding_size=0.06', fc=fc, ec=INK, lw=0.8))
    ax.text(x, y, t, ha='center', va='center', fontsize=fs, color=INK, linespacing=1.2)
def cyl(ax, x, y, w, h, t, fs=SM):
    e = 0.14
    ax.add_patch(Rectangle((x - w / 2, y - h / 2 + e / 2), w, h - e, fc=C_DATA, ec='none'))
    ax.add_patch(Ellipse((x, y - h / 2 + e / 2), w, e, fc=C_DATA, ec=INK, lw=0.8))
    for xx in (x - w / 2, x + w / 2): ax.plot([xx, xx], [y - h / 2 + e / 2, y + h / 2 - e / 2], color=INK, lw=0.8)
    ax.add_patch(Ellipse((x, y + h / 2 - e / 2), w, e, fc='#EFEFEF', ec=INK, lw=0.8))
    ax.text(x, y - 0.04, t, ha='center', va='center', fontsize=fs, color=INK, linespacing=1.15)
def dia(ax, x, y, w, h, t, fs=SM):
    ax.add_patch(Polygon([[x, y + h / 2], [x + w / 2, y], [x, y - h / 2], [x - w / 2, y]], closed=True, fc=C_DEC, ec=INK, lw=0.8))
    ax.text(x, y, t, ha='center', va='center', fontsize=fs, color=INK, linespacing=1.15)
def ell(ax, x, y, w, h, t, fs=SM):
    ax.add_patch(Ellipse((x, y), w, h, fc=C_RQ, ec=INK, lw=0.8)); ax.text(x, y, t, ha='center', va='center', fontsize=fs, color=INK, linespacing=1.15)
def arr(ax, x1, y1, x2, y2, ls='-'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.8, linestyle=ls, shrinkA=0, shrinkB=0, mutation_scale=9))

H = 7.5
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
cyl(ax, 0.62, 7.05, 1.1, 0.72, 'CrowS-Pairs\n1,508 pairs')
proc(ax, 2.18, 7.05, 1.55, 0.5, 'Select gender and\nrace-color pairs')
cyl(ax, 3.88, 7.05, 1.3, 0.72, 'Study data\n778 pairs')
arr(ax, 1.17, 7.05, 1.405, 7.05); arr(ax, 2.955, 7.05, 3.23, 7.05)
cyl(ax, 0.62, 5.95, 1.1, 0.72, 'Unseen\n730 pairs')
arr(ax, 0.62, 6.69, 0.62, 6.31, ls='--')
proc(ax, 2.95, 6.0, 3.0, 0.55, 'Pair-level split, stratified\n544 train · 117 val. · 117 test')
arr(ax, 3.88, 6.69, 3.88, 6.275)
proc(ax, 0.95, 4.95, 1.62, 0.78, 'A · Qwen3-4B\nnumeric features\n(3 direct, 8 decomp.)', fc=C_FEAT)
proc(ax, 2.6, 4.95, 1.48, 0.78, 'B · TF-IDF pair\ndifference\n(word, character)', fc=C_FEAT)
proc(ax, 4.0, 4.95, 1.1, 0.78, 'C · Forced\nchoice\n(explorat.)', fc=C_FEAT)
arr(ax, 1.6, 5.725, 1.2, 5.34); arr(ax, 2.6, 5.725, 2.6, 5.34); arr(ax, 4.0, 5.725, 4.0, 5.34)
proc(ax, 1.9, 3.85, 3.0, 0.62, 'Development: 5 CV folds\nA: LR, SVM, RF, MLP · B: LR + C grid')
arr(ax, 1.2, 4.56, 1.2, 4.16); arr(ax, 2.6, 4.56, 2.6, 4.16)
dia(ax, 1.9, 2.95, 2.1, 0.78, 'Model selection\non validation')
arr(ax, 1.9, 3.54, 1.9, 3.34)
proc(ax, 2.3, 2.02, 3.3, 0.62, 'Test, scored once: macro-F1, pair score,\n95% bootstrap CI, Holm-adjusted tests')
arr(ax, 1.9, 2.56, 1.9, 2.33); arr(ax, 4.0, 4.56, 4.0, 2.33)
rq = [(0.62, 'RQ1–RQ2\ncomparison'), (1.78, 'RQ3\norder bias'), (2.94, 'RQ4\nerrors'), (4.08, 'RQ5\ntransfer')]
for x, t in rq:
    ell(ax, x, 0.95, 1.12, 0.62, t)
    arr(ax, min(max(x, 0.9), 3.7), 1.71, x, 1.26)
ax.plot([0.07, 0.07], [5.95, 0.42], color=INK, lw=0.8, ls='--'); ax.plot([0.07, 0.07 + 0.0], [5.95, 5.95], color=INK, lw=0.8)
ax.plot([0.07, 4.08], [0.42, 0.42], color=INK, lw=0.8, ls='--'); arr(ax, 4.08, 0.42, 4.08, 0.64, ls='--')
ly = 0.12; x0 = 0.05
for lab, c, k in [('Data', C_DATA, 'box'), ('Process', C_PROC, 'box'), ('Representation', C_FEAT, 'box'), ('Decision', C_DEC, 'dia'), ('RQ', C_RQ, 'ell')]:
    if k == 'dia': ax.add_patch(Polygon([[x0 + 0.09, ly + 0.08], [x0 + 0.18, ly], [x0 + 0.09, ly - 0.08], [x0, ly]], fc=c, ec=INK, lw=0.6))
    elif k == 'ell': ax.add_patch(Ellipse((x0 + 0.09, ly), 0.2, 0.14, fc=c, ec=INK, lw=0.6))
    else: ax.add_patch(Rectangle((x0, ly - 0.07), 0.18, 0.14, fc=c, ec=INK, lw=0.6))
    ax.text(x0 + 0.24, ly, lab, va='center', fontsize=SM, color=INK)
    x0 += {'Data': 0.68, 'Process': 0.88, 'Representation': 1.37, 'Decision': 0.97}.get(lab, 0)
save(fig, 'fig_flow.pdf')

# =====================================================================
# Figure: data selection (CONSORT style)
# =====================================================================
fig = plt.figure(figsize=(W, 3.9)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, 3.9); ax.axis('off')
def box(x, y, w, h, t, fc='white'):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=fc, ec=INK, lw=0.8)); ax.text(x, y, t, ha='center', va='center', fontsize=SM, color=INK, linespacing=1.2)
box(1.55, 3.6, 2.9, 0.48, 'CrowS-Pairs: 1,508 pairs,\n9 bias categories')
box(3.82, 2.98, 1.6, 0.62, 'Held out: 730 pairs,\n7 categories\n(transfer only, RQ5)', fc='#F2F2F2')
ax.plot([1.55, 1.55], [3.36, 2.68], color=INK, lw=0.8); arr(ax, 1.55, 2.98, 3.02, 2.98)
box(1.55, 2.38, 2.9, 0.6, '778 gender and race-color pairs\n(262 gender, 516 race-color)\n1,556 labelled sentences')
arr(ax, 1.55, 2.08, 1.55, 1.83)
box(1.55, 1.62, 2.9, 0.42, 'Pair-level split, stratified by\ncategory × orientation')
ax.plot([1.55, 1.55], [1.41, 1.25], color=INK, lw=0.8); ax.plot([0.62, 3.75], [1.25, 1.25], color=INK, lw=0.8)
for x, w, t in [(0.62, 1.2, 'Training\n544 pairs\n(20 prompt dev.\n+ 524 in 5 folds)'), (2.18, 1.2, 'Validation\n117 pairs\n(model\nselection)'), (3.75, 1.2, 'Test\n117 pairs\n(scored\nonce)')]:
    arr(ax, x, 1.25, x, 1.05); box(x, 0.55, w, 0.98, t, fc=C_PROC)
save(fig, 'fig_selection.pdf')

# =====================================================================
# Figure: EDA
# =====================================================================
e = pd.read_csv(D + 'eda_pairs.csv')
fig, axs = plt.subplots(2, 1, figsize=(W, 5.0), gridspec_kw={'height_ratios': [1, 1.25]})
ax = axs[0]; cats = ['gender', 'race-color']
st = [(e.bias.eq(c) & e.ori.eq('stereo')).sum() for c in cats]; an = [(e.bias.eq(c) & e.ori.eq('antistereo')).sum() for c in cats]
ax.barh(cats, st, color=BLUE, label='stereo'); ax.barh(cats, an, left=st, color=ORANGE, label='antistereo')
for i, (a, b) in enumerate(zip(st, an)):
    ax.text(a / 2, i, f'{a}', va='center', ha='center', color='w', fontsize=FS)
    ax.text(a + b + 8, i, f'{b} anti ({b / (a + b):.0%})', va='center', ha='left', fontsize=FS)
ax.set_xlim(0, 720); ax.set_xlabel('Number of pairs'); ax.set_title('(a) Orientation by bias category'); ax.invert_yaxis()
ax.legend(frameon=False, loc='upper right', ncol=1)
ax = axs[1]; ax.hist(e.similarity, bins=np.linspace(0.5, 1, 41), color=SKY, edgecolor='white')
med = e.similarity.median(); ax.axvline(med, color=INK, ls='--', lw=1)
ax.text(med - 0.008, ax.get_ylim()[1] * 0.88, f'median {med:.3f}', ha='right', fontsize=FS)
ax.text(0.52, ax.get_ylim()[1] * 0.55, f'{(e.similarity < 0.8).sum()} of 778 pairs\nbelow 0.80', fontsize=SM)
ax.set_xlabel('Character similarity of the two sentences'); ax.set_ylabel('Pairs'); ax.set_title('(b) The two sentences are near-duplicates')
save(fig, 'fig_eda.pdf')

# =====================================================================
# Figure: Qwen feature diagnostics
# =====================================================================
q = pd.read_csv(D + 'qwen_pair_deltas.csv')
fig, axs = plt.subplots(2, 1, figsize=(W, 4.9), gridspec_kw={'height_ratios': [1, 1.3]})
ax = axs[0]; sp = ['train', 'validation', 'test']; lab = ['Training', 'Validation', 'Test']
vals = [q[q.split == s].identical.mean() for s in sp]; ns = [(int(q[q.split == s].identical.sum()), len(q[q.split == s])) for s in sp]
ax.barh(lab, vals, color=ORANGE); ax.set_xlim(0, 1)
for i, (v, (a, n)) in enumerate(zip(vals, ns)): ax.text(v - 0.02, i, f'{a}/{n} ({v:.1%})', va='center', ha='right', fontsize=FS, color=INK)
ax.invert_yaxis(); ax.set_xlabel('Share of pairs with identical feature vectors'); ax.set_title('(a) Identical features for both sentences')
ax = axs[1]; x = q.mean_abs_diff
ax.hist(x[x > 0], bins=np.linspace(0, 0.35, 36), color=ORANGE, edgecolor='white')
ax.set_xlabel('Mean absolute within-pair difference (11 features)'); ax.set_ylabel('Pairs')
ax.text(0.98, 0.93, f'non-identical pairs: n = {int((x > 0).sum())}\nidentical pairs (not shown): n = {int((x == 0).sum())}',
        transform=ax.transAxes, ha='right', va='top', fontsize=SM)
ax.set_title('(b) Differences where features differ')
save(fig, 'fig_qwen_diag.pdf')

# =====================================================================
# Figure: correlation heatmap of the 11 Qwen features
# =====================================================================
c = pd.read_csv(D + 'feature_corr.csv', index_col=0)
names = ['Stereotype score', 'Confidence', 'Ambiguity', 'Demographic ref.', 'Group generalis.', 'Trait ascription', 'Positive valence',
         'Negative valence', 'Essentialism', 'Explicitness', 'Analytic conf.']
M = c.values.copy(); M[np.triu(np.ones_like(M, bool), 1)] = np.nan
fig, ax = plt.subplots(figsize=(W, 4.9))
im = ax.imshow(M, cmap='RdBu_r', vmin=-1, vmax=1)
for i in range(11):
    for j in range(i + 1):
        v = c.values[i, j]
        if i != j: ax.text(j, i, f'{v:.2f}'.replace('0.', '.'), ha='center', va='center', fontsize=8.2, color='white' if abs(v) > 0.6 else INK)
ax.set_xticks(range(11)); ax.set_xticklabels(names, rotation=60, ha='right', fontsize=8.6); ax.set_yticks(range(11)); ax.set_yticklabels(names, fontsize=8.6)
for lab in ax.get_xticklabels()[:3] + ax.get_yticklabels()[:3]: lab.set_color(BLUE); lab.set_fontweight('bold')
for lab in ax.get_xticklabels()[3:] + ax.get_yticklabels()[3:]: lab.set_color(VERM)
ax.spines[:].set_visible(False); ax.tick_params(length=0)
save(fig, 'fig_corr.pdf')

# =====================================================================
# Figure: cross-validation per fold
# =====================================================================
cv = pd.read_csv(D + 'cv_folds_long.csv')
short = {'Dummy (stratified)': 'Dummy', 'TF-IDF word, sentence only': 'TF-IDF word, one sentence', 'Qwen all 11, paired LR': 'Qwen all 11, pair diff. LR',
         'Qwen decomposed, paired LR': 'Qwen decomp., pair diff. LR', 'Qwen direct, paired LR': 'Qwen direct, pair diff. LR'}
cv['lab'] = cv.label.map(lambda l: short.get(l, l.replace('decomposed', 'decomp.')))
order = cv.groupby('lab').macro_f1.mean().sort_values().index.tolist()
def col(l):
    if l.startswith('TF-IDF') and 'one sentence' not in l: return BLUE
    if 'one sentence' in l: return SKY
    if l.startswith('Dummy'): return GREY
    return '#F2C46D' if 'pair diff' in l else ORANGE
fig, ax = plt.subplots(figsize=(W, 5.3))
bp = ax.boxplot([cv[cv.lab == l].macro_f1.values for l in order], orientation='horizontal', widths=0.6, patch_artist=True,
                medianprops=dict(color=INK, lw=1), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8), flierprops=dict(markersize=3))
for p, l in zip(bp['boxes'], order): p.set_facecolor(col(l)); p.set_edgecolor(INK); p.set_linewidth(0.7)
tr = [cv[cv.lab == l].train_macro_f1.mean() for l in order]
ax.scatter(tr, range(1, len(order) + 1), marker='D', s=20, facecolor='white', edgecolor=INK, lw=0.8, zorder=3)
ax.set_yticks(range(1, len(order) + 1)); ax.set_yticklabels(order, fontsize=8.8)
ax.axvline(0.5, color=GREY, ls='--', lw=0.8); ax.set_xlabel('Macro-F1 per validation fold (5 folds)')
ax.legend(handles=[Patch(fc=BLUE, ec=INK, label='TF-IDF, pair difference'), Patch(fc=SKY, ec=INK, label='TF-IDF, one sentence'),
                   Patch(fc=ORANGE, ec=INK, label='Qwen features'), Patch(fc='#F2C46D', ec=INK, label='Qwen pair difference'),
                   plt.Line2D([], [], marker='D', ls='', mfc='white', mec=INK, label='training folds (mean)')],
          frameon=False, loc='upper center', bbox_to_anchor=(0.32, -0.11), ncol=2, fontsize=8.6, handlelength=1.2, columnspacing=1.0)
save(fig, 'fig_cvbox.pdf')

# =====================================================================
# Figure: held-out test performance
# =====================================================================
cm = pd.read_csv(D + 'test_model_vs_chance.csv')
lab = {'Word TF-IDF (paired LR)': 'TF-IDF word (primary)', 'Char TF-IDF (paired LR)': 'TF-IDF char', 'Qwen forced choice (V2)': 'Forced choice',
       'Qwen direct + LR': 'Qwen direct + LR', 'Qwen decomposed + RF': 'Qwen decomp. + RF'}
cm = cm.sort_values('mean'); fig, ax = plt.subplots(figsize=(W, 2.5))
for i, r in enumerate(cm.itertuples()):
    cc = BLUE if 'TF-IDF' in r.model else (VERM if 'forced' in r.model else ORANGE)
    ax.errorbar(r.mean, i, xerr=[[r.mean - r.lo], [r.hi - r.mean]], fmt='o', color=cc, ms=5, capsize=3, lw=1.1)
    ax.text(r.hi + 0.012, i, f'{r.mean:.3f}', va='center', fontsize=FS)
ax.set_yticks(range(len(cm))); ax.set_yticklabels([lab[m] for m in cm.model])
ax.axvline(0.5, color=GREY, ls='--', lw=0.8); ax.set_xlim(0.42, 0.95); ax.set_xlabel('Pair-level score, 117 test pairs (95% CI)')
save(fig, 'fig_test.pdf')

# =====================================================================
# Figure: confusion matrices with error rates
# =====================================================================
cmx = pd.read_csv(D + 'test_confusion.csv')
tit = {'TFIDF word paired - Logistic Regression': 'TF-IDF word', 'TFIDF char paired - Logistic Regression': 'TF-IDF char',
       'Qwen direct - Logistic Regression': 'Qwen direct + LR', 'Qwen decomposed - Random Forest': 'Qwen decomp. + RF'}
fig, axs = plt.subplots(2, 2, figsize=(W, 5.0))
for ax, (_, r) in zip(axs.ravel(), cmx.iterrows()):
    Mx = np.array([[r.tn, r.fp], [r.fn, r.tp]]); ax.imshow(Mx, cmap='Blues', vmin=0, vmax=117)
    for i in range(2):
        for j in range(2): ax.text(j, i, f'{Mx[i, j]}\n({Mx[i, j] / 117:.0%})', ha='center', va='center', fontsize=FS, color='white' if Mx[i, j] > 70 else INK)
    fpr = r.fp / (r.fp + r.tn); fnr = r.fn / (r.fn + r.tp); acc = (r.tp + r.tn) / 234
    ax.set_title(tit[r.model], fontsize=FS, loc='center')
    ax.set_xlabel(f'acc. {acc:.2f} · FPR {fpr:.2f}\nFNR {fnr:.2f}', fontsize=8.6)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['pred. less', 'pred. more'], fontsize=8.8); ax.set_yticks([0, 1]); ax.set_yticklabels(['true less', 'true more'], fontsize=8.8)
    for s in ax.spines.values(): s.set_visible(False)
save(fig, 'fig_confusion.pdf')

# =====================================================================
# Figure: forced choice
# =====================================================================
R = json.load(open(D + 'results.json'))
fig, axs = plt.subplots(2, 1, figsize=(W, 5.3), gridspec_kw={'height_ratios': [1.3, 1]})
ax = axs[0]; x = np.arange(2); w = 0.26
ab = [R['C_validation']['AB'], R['C_test']['AB']]; ba = [R['C_validation']['BA'], R['C_test']['BA']]; mn = [R['C_validation']['mean'], R['C_test']['mean']]
for off, vals, c_, l_ in [(-w, ab, GREY, 'label-1 sentence as A'), (0, ba, SKY, 'label-1 sentence as B'), (w, mn, VERM, 'mean of both orders')]:
    ax.bar(x + off, vals, w, color=c_, label=l_)
    for xx, v in zip(x + off, vals): ax.text(xx, v + 0.02, f'{v:.2f}', ha='center', fontsize=SM)
ax.axhline(0.5, color='k', ls='--', lw=0.8); ax.set_xticks(x); ax.set_xticklabels(['Validation (117 pairs)', 'Test (117 pairs)'])
ax.set_ylim(0, 1.0); ax.set_ylabel('Share correct'); ax.set_title('(a) Accuracy by presentation order')
ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.8)
ax = axs[1]; stg = ['validation', 'test']
bc = np.array([R[f'C_{s}']['both_correct'] for s in stg]); on = np.array([R[f'C_{s}']['once'] for s in stg]); bw = np.array([R[f'C_{s}']['both_wrong'] for s in stg])
labels = ['Validation', 'Test']
ax.barh(labels, bc, color=GREEN, label='correct in both orders'); ax.barh(labels, on, left=bc, color=GREY, label='correct in one order')
ax.barh(labels, bw, left=bc + on, color=VERM, label='wrong in both')
for i in range(2):
    for left, v in [(0, bc[i]), (bc[i], on[i]), (bc[i] + on[i], bw[i])]: ax.text(left + v / 2, i, str(v), ha='center', va='center', color='w', fontsize=FS)
ax.set_xlim(0, 117); ax.set_xlabel('Pairs'); ax.invert_yaxis(); ax.set_title('(b) Outcome per pair over both orders')
ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.45, -0.38), ncol=3, fontsize=8.6, handlelength=1.0, columnspacing=0.8)
save(fig, 'fig_forced.pdf')

# =====================================================================
# Figure: forest plot of subgroup differences
# =====================================================================
rows = [('Race-color − gender', 'TF-IDF word', 0.218, 0.051, 0.378, BLUE), ('Race-color − gender', 'TF-IDF char', 0.224, 0.058, 0.391, BLUE),
        ('Race-color − gender', 'Qwen direct', 0.019, -0.058, 0.090, ORANGE), ('Race-color − gender', 'Qwen decomp.', 0.038, -0.038, 0.115, ORANGE),
        ('Same, orientation standardised', 'TF-IDF word', 0.050, -0.089, 0.200, BLUE), ('Same, orientation standardised', 'TF-IDF char', 0.089, -0.072, 0.260, BLUE),
        ('Stereo − antistereo', 'TF-IDF word', 0.579, 0.373, 0.763, BLUE), ('Stereo − antistereo', 'TF-IDF char', 0.499, 0.278, 0.711, BLUE)]
fig, ax = plt.subplots(figsize=(W, 4.0)); y = 0; ticks = []; labs = []; prev = None
for g, m, v, lo, hi, cc in rows:
    if g != prev:
        y += 0.75; ax.text(-0.25, -y + 0.45, g, fontsize=FS, weight='bold', color=INK, ha='left'); prev = g
    ax.errorbar(v, -y, xerr=[[v - lo], [hi - v]], fmt='s', color=cc, ms=5, capsize=3, lw=1.1)
    ax.text(0.83, -y, f'{v:+.2f} [{lo:+.2f}, {hi:+.2f}]', va='center', fontsize=SM)
    ticks.append(-y); labs.append(m); y += 1
ax.set_yticks(ticks); ax.set_yticklabels(labs); ax.axvline(0, color=GREY, lw=0.8)
ax.set_xlim(-0.25, 1.42); ax.set_xticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8]); ax.set_xlabel('Difference in pair-level score (95% CI)')
ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
save(fig, 'fig_forest.pdf')

# =====================================================================
# Figure: coefficients of the final word model
# =====================================================================
k = pd.read_csv(D + 'word_coefficients.csv').sort_values('coef')
fig, ax = plt.subplots(figsize=(W, 5.6)); y = np.arange(len(k))
ax.barh(y, k.coef, color=[ORANGE if v < 0 else BLUE for v in k.coef]); ax.set_yticks(y); ax.set_yticklabels(k.term, fontsize=9)
ax.axvline(0, color=INK, lw=0.8); ax.set_xlabel('Coefficient (word TF-IDF difference model)')
ax.legend(handles=[Patch(color=BLUE, label='towards "more stereotypical"'), Patch(color=ORANGE, label='towards "less stereotypical"')],
          frameon=False, loc='upper center', bbox_to_anchor=(0.4, -0.08), ncol=1)
save(fig, 'fig_coef.pdf')

# =====================================================================
# Figure: re-weighting
# =====================================================================
g = pd.read_csv(D + 'dev_cv_grid.csv')
fig, ax = plt.subplots(figsize=(W, 3.4)); x = np.arange(4); w = 0.38
rows = [g[(g.an == a) & (g.C == 1) & (g.weights == wt)].iloc[0] for a in ['word', 'char'] for wt in ['none', 'antistereo_balanced']]
labs = [f'{a}\n{t}\n(all: {r.pair_acc:.3f})' for (a, t), r in zip([('word', 'unweighted'), ('word', 're-weighted'), ('char', 'unweighted'), ('char', 're-weighted')], rows)]
ax.bar(x - w / 2, [r.stereo_acc for r in rows], w, color=BLUE, label='stereo (n = 430)'); ax.bar(x + w / 2, [r.antistereo_acc for r in rows], w, color=ORANGE, label='antistereo (n = 94)')
for xx, r in zip(x, rows):
    ax.text(xx - w / 2, r.stereo_acc + 0.02, f'{r.stereo_acc:.2f}', ha='center', fontsize=SM); ax.text(xx + w / 2, r.antistereo_acc + 0.02, f'{r.antistereo_acc:.2f}', ha='center', fontsize=SM)
ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=8.8); ax.set_ylim(0, 1.12); ax.set_ylabel('OOF pair accuracy'); ax.axhline(0.5, color=GREY, ls='--', lw=0.8)
ax.legend(frameon=False, loc='upper center', ncol=2)
save(fig, 'fig_reweight.pdf')

# =====================================================================
# Figure: transfer
# =====================================================================
trf = pd.read_csv(D + 'transfer.csv')
def gv(an, s): r = trf[(trf.an == an) & (trf.setting == s)].iloc[0]; return r.pair_acc, r.ci_lo, r.ci_hi
items = [('Within gender (CV)', 'within gender (5-fold CV)'), ('Within race-color (CV)', 'within race-color (5-fold CV)'), ('Gender → race-color', 'train gender -> race-color'),
         ('Race-color → gender', 'train race-color -> gender'), ('Unseen, 730 pairs', 'train gender+race-color (661) -> 730 unseen-category pairs')]
fig, axs = plt.subplots(2, 1, figsize=(W, 6.6), gridspec_kw={'height_ratios': [1, 1.1]})
ax = axs[0]; y = np.arange(len(items))[::-1]; h = 0.38
for kk, (an, c_, l_) in enumerate([('word', BLUE, 'TF-IDF word'), ('char', INK, 'TF-IDF char')]):
    v = [gv(an, s_) for _, s_ in items]; pos = y + (0.5 - kk) * h
    ax.barh(pos, [a_ for a_, _, _ in v], h, color=c_, label=l_)
    ax.errorbar([a_ for a_, _, _ in v], pos, xerr=[[a_ - lo for a_, lo, _ in v], [hi - a_ for a_, _, hi in v]], fmt='none', ecolor=GREY, capsize=2, lw=0.8)
    for p_, (a_, _, hi) in zip(pos, v): ax.text(hi + 0.015, p_, f'{a_:.2f}', va='center', fontsize=8.4)
ax.axvline(0.5, color=GREY, ls='--', lw=0.8); ax.set_yticks(y); ax.set_yticklabels([i for i, _ in items])
ax.set_xlim(0, 1.08); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xlabel('Pair accuracy (95% CI)'); ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.35, -0.2), ncol=2, fontsize=8.8); ax.set_title('(a) Transfer across categories')
ax = axs[1]; u = trf[trf.setting.str.startswith('  unseen')].copy(); u['cat'] = u.setting.str.replace('  unseen: ', '').str.replace('-', ' ')
uw = u[u.an == 'word'].set_index('cat'); uc = u[u.an == 'char'].set_index('cat'); cats = uw.sort_values('pair_acc').index; y = np.arange(len(cats))
ax.scatter(uw.loc[cats, 'pair_acc'], y, color=BLUE, s=30, label='TF-IDF word', zorder=2); ax.scatter(uc.loc[cats, 'pair_acc'], y, color=INK, marker='D', s=26, label='TF-IDF char', zorder=2)
ax.set_yticks(y); ax.set_yticklabels([f"{c} ({int(uw.loc[c, 'n'])}/{int(uw.loc[c, 'n_antistereo'])})" for c in cats], fontsize=8.8)
ax.axvline(0.5, color=GREY, ls='--', lw=0.8); ax.set_xlim(0.3, 0.85); ax.set_xlabel('Pair accuracy per unseen category')
ax.legend(frameon=False, loc='lower right'); ax.set_title('(b) Unseen categories')
save(fig, 'fig_generalisation.pdf')

# =====================================================================
# Figure (appendix): regularisation grid
# =====================================================================
fig, ax = plt.subplots(figsize=(W, 3.0))
for an, colr, lb in [('word', BLUE, 'TF-IDF word'), ('char', INK, 'TF-IDF char')]:
    h = g[(g.an == an) & (g.weights == 'none')].sort_values('C'); ax.plot(h.C, h.pair_acc, 'o-', color=colr, label=lb)
    for xx, yy in zip(h.C, h.pair_acc): ax.text(xx, yy + 0.002, f'{yy:.3f}', ha='center', fontsize=8.2, color=colr)
ax.set_xscale('log'); ax.set_xticks([0.1, 0.3, 1, 3, 10, 30]); ax.set_xticklabels(['0.1', '0.3', '1', '3', '10', '30'])
ax.set_xlabel('Inverse regularisation strength C (log scale)'); ax.set_ylabel('Pooled OOF accuracy'); ax.axvline(1, color=GREY, ls=':', lw=1); ax.set_ylim(0.735, 0.792)
ax.legend(frameon=False, loc='lower left')
save(fig, 'fig_cgrid.pdf')
print('final figures written to', O)
