"""Fig. 1 (shift boxplot) and Fig. 2 (ablation heatmap) at 300 dpi.  Usage: python make_figures.py --results ../results"""
import argparse, os, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
ap = argparse.ArgumentParser(); ap.add_argument('--results', default='../results'); res = ap.parse_args().results
plt.rcParams.update({'font.family': 'Liberation Sans' if any('Liberation Sans' in f.name for f in fm.fontManager.ttflist) else 'DejaVu Sans',
                     'font.size': 8, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8})
D = pd.read_csv(os.path.join(res, 'study1_results.csv'))
FE = ['hr','hrv_rmssd','eda_level','eda_slope','eda_peak','rr','rt','pupil','perf_score']
GT = dict(hr='P', hrv_rmssd='P', eda_level='P', eda_slope='P', eda_peak='A', rr='F', rt='A', pupil='F', perf_score='A')
CF = ['control','A1','A2','A3','A4','all']
A = D[D.config=='all'].pivot(index='seed', columns='feature', values='shift')[FE]; N0 = D[D.config=='control'].pivot(index='seed', columns='feature', values='shift')[FE]
fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=300); pos = np.arange(len(FE)); w = .38
b1 = ax.boxplot([N0[f] for f in FE], positions=pos-w/2, widths=w*.9, patch_artist=True, showfliers=False)
b2 = ax.boxplot([A[f] for f in FE], positions=pos+w/2, widths=w*.9, patch_artist=True, showfliers=False)
for b, c, h in ((b1,'#9bb7d4',''), (b2,'#e8a45c','///')):
    for p in b['boxes']: p.set_facecolor(c); p.set_hatch(h); p.set_edgecolor('black')
    for m in b['medians']: m.set_color('black')
ax.axhline(0, color='k', lw=.8); ax.set_xticks(pos); ax.set_xticklabels([f'{f}\n[{GT[f]}]' for f in FE]); ax.set_ylabel('SHAP shift (R-test minus S-test)')
ax.legend([b1['boxes'][0], b2['boxes'][0]], ['Control (no artefacts)', 'Original simulator (four artefacts)'], loc='upper left', frameon=False)
ax.spines[['top','right']].set_visible(False); plt.tight_layout(); plt.savefig(os.path.join(res, 'Fig1_shift_boxplot.png')); plt.close()
abl = D.groupby(['feature','config'])['shift'].mean().unstack()[CF].loc[FE]
fig, ax = plt.subplots(figsize=(5.4, 4.3), dpi=300); v = abl.abs().values.max()
im = ax.imshow(abl.values, cmap='RdBu_r', vmin=-v, vmax=v, aspect='auto')
ax.set_xticks(range(6)); ax.set_xticklabels(CF); ax.set_yticks(range(9)); ax.set_yticklabels(FE)
for i in range(9):
    for j in range(6): ax.text(j, i, f'{abl.values[i,j]:+.2f}', ha='center', va='center', fontsize=7)
plt.colorbar(im, label='Mean SHAP shift'); plt.tight_layout(); plt.savefig(os.path.join(res, 'Fig2_ablation_heatmap.png')); plt.close()
