"""Tables A-E from the per-seed CSVs.  Usage: python analyze_study1.py --results ../results"""
import argparse, os, numpy as np, pandas as pd
from scipy import stats
FEATS = ['hr','hrv_rmssd','eda_level','eda_slope','eda_peak','rr','rt','pupil','perf_score']
GT = dict(hr='P', hrv_rmssd='P', eda_level='P', eda_slope='P', eda_peak='A', rr='F', rt='A', pupil='F', perf_score='A')  # P partial, A artefact, F full
CONFIGS = {k: None for k in ['control','A1','A2','A3','A4','all']}
ap = argparse.ArgumentParser(); ap.add_argument('--results', default='../results'); os.chdir(ap.parse_args().results)
OUT_CSV, PERF_CSV = 'study1_results.csv', 'study1_perf.csv'
# ---- Tables ----
D = pd.read_csv(OUT_CSV); P = pd.read_csv(PERF_CSV); ns = D.seed.nunique(); print('seeds:', ns)
ms = lambda x: f'{x.mean():.3f} ± {x.std():.3f}'
print('\n=== TABLE A. Model performance (mean ± SD over seeds) ===')
tA = P.groupby('config')[['acc_SS','acc_SR','acc_RR','f1SR_0','f1SR_1','f1SR_2']].agg(ms).loc[list(CONFIGS)]; print(tA.to_string()); tA.to_csv('tableA_performance.csv')

print('\n=== TABLE B. SHAP shift, original simulator (all four artefacts) vs NULL control (no artefacts) ===')
def ci(x): h=stats.t.ppf(.975,len(x)-1)*x.std()/np.sqrt(len(x)); return f'[{x.mean()-h:.3f}, {x.mean()+h:.3f}]'
A = D[D.config=='all'].pivot(index='seed',columns='feature',values='shift')[FEATS]
N0= D[D.config=='control'].pivot(index='seed',columns='feature',values='shift')[FEATS]
def holm(p):
    p=np.asarray(p,float); o=np.argsort(p); m=len(p); adj=np.ones(m); run=0.0
    for r,i in enumerate(o): run=max(run,(m-r)*p[i]); adj[i]=min(1.0,run)
    return adj
tb = pd.DataFrame({'GT':pd.Series(GT),'shift_all':A.mean(),'CI95_all':[ci(A[f]) for f in FEATS],'%seeds_shift<0':(A<0).mean()*100,
                   'shift_null':N0.mean(),'CI95_null':[ci(N0[f]) for f in FEATS],
                   'paired_diff':(A-N0).mean(),
                   'p_paired_t':[stats.ttest_rel(A[f],N0[f]).pvalue if (A[f]-N0[f]).std()>0 and A[f].std()>0 else 1.0 for f in FEATS],  # constant feature (eda_peak in S) -> p = 1 by convention
                   'p_wilcoxon':[stats.wilcoxon(A[f],N0[f]).pvalue if (A[f]-N0[f]).abs().sum()>0 else np.nan for f in FEATS]})
tb['p_holm']=holm(tb['p_paired_t'].values)   # Holm correction across the nine features (Table 4)
print(tb.round(4).to_string())

print('\n=== TABLE C. Ablation: mean shift per feature, one artefact at a time ===')
abl = D.groupby(['feature','config'])['shift'].mean().unstack()[list(CONFIGS)].loc[FEATS]; print(abl.round(3).to_string())

print('\n=== TABLE D. Classification accuracy per seed (original simulator, design labels) ===')
def cl(x,d): return 'A' if x<-d else ('F' if abs(x)<=d/2 else 'P')
q = N0.quantile(.025)   # null-calibrated lower bound per feature
def cl_null(f,x): return 'A' if x<q[f] else 'P'   # (F/P not separable with a null band alone; see note)
res = {}
for dlt in [.001,.005,.01,.02,.05,.1]:
    acc = [(np.array([cl(A.loc[s,f],dlt)==GT[f] for f in FEATS])).mean() for s in A.index]
    flag = {f:np.mean([cl(A.loc[s,f],dlt)=='A' for s in A.index]) for f in ['eda_peak','rt','perf_score']}
    res[dlt]=dict(acc_mean=np.mean(acc),acc_sd=np.std(acc,ddof=1),acc_min=np.min(acc),acc_max=np.max(acc),
                  **{f'artefact_recall_{k}':v for k,v in flag.items()})
tD = pd.DataFrame(res).T.round(3); print(tD.to_string()); tD.to_csv('tableD_rule_accuracy.csv')
print('\nNull-calibrated detection (flag artefact if shift < 2.5th percentile of the NULL shifts):')
print({f: round(float(np.mean([A.loc[s,f] < q[f] for s in A.index])),2) for f in FEATS})
print('false-flag rate in the null runs themselves:', {f: round(float(np.mean(N0[f] < q[f])),2) for f in FEATS})

print('\n=== TABLE E. Direction/shape diagnostic: normalised SHAP-curve distance (High-stress class), mean over seeds ===')
E = D.groupby(['feature','config'])['curve_dist'].mean().unstack()[list(CONFIGS)].loc[FEATS]; print(E.round(3).to_string())
D['d_rho'] = D.rho_R - D.rho_S
print('\nSigned change in feature-SHAP rank correlation (rho_R - rho_S), mean over seeds:')
dr = D.groupby(['feature','config'])['d_rho'].mean().unstack()[list(CONFIGS)].loc[FEATS]; print(dr.round(3).to_string())
thr = D[D.config=='control'].groupby('feature')['curve_dist'].quantile(.95)
print('\nShare of seeds in which curve_dist exceeds the control 95th percentile (control column = false-alarm rate):')
det = D.assign(hit=lambda x: x.curve_dist > x.feature.map(thr)).groupby(['feature','config']).hit.mean().unstack()[list(CONFIGS)].loc[FEATS]; print(det.round(2).to_string())
tb.to_csv('tableB_shift_vs_null.csv'); abl.to_csv('tableC_ablation.csv'); E.to_csv('tableE_curve_dist.csv'); dr.to_csv('tableE_drho.csv'); det.to_csv('tableE_detection.csv')
