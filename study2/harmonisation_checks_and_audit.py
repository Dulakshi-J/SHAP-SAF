"""Converted from the Study 2 notebook (the notebook is the reference implementation). Requires user-downloaded WESAD data; no data are shipped with this repository."""
import numpy as np, pandas as pd
import glob, kagglehub
# Re-use earlier SWELL folder if it is still in this session, otherwise download from Kaggle.
if glob.glob('./SWELL_processed/**/train.csv', recursive=True):
    SWELL_ROOT = './SWELL_processed'
else:
    SWELL_ROOT = kagglehub.dataset_download('qiriro/swell-heart-rate-variability-hrv')
print('SWELL root:', SWELL_ROOT); print(glob.glob(f'{SWELL_ROOT}/**/*.csv', recursive=True))

# ---------- Map SWELL's 'no stress' condition ----------
FEATS = ['mean_hr','hrv_rmssd','hrv_sdnn','hrv_pnn50','hrv_lf','hrv_hf','hrv_lf_hf']
MAP = {'HR':'mean_hr','RMSSD':'hrv_rmssd','SDRR':'hrv_sdnn','pNN50':'hrv_pnn50','LF':'hrv_lf','HF':'hrv_hf','LF_HF':'hrv_lf_hf'}
tr = glob.glob(f'{SWELL_ROOT}/**/train.csv', recursive=True)[0]; te = glob.glob(f'{SWELL_ROOT}/**/test.csv', recursive=True)[0]
raw = pd.concat([pd.read_csv(tr), pd.read_csv(te)], ignore_index=True); raw.columns = raw.columns.str.strip()
cond = raw['condition'].astype(str).str.lower().str.strip()
print('SWELL condition values in the file:'); print(cond.value_counts(dropna=False))        # <-- paste this output to me
NEUTRAL = {'no stress','neutral','nostress','no_stress'}; STRESS = {'interruption','time pressure','time_pressure'}
lab = cond.map(lambda c: 0 if c in NEUTRAL else (1 if c in STRESS else np.nan))
assert lab.notna().all(), f'Unmapped SWELL conditions: {sorted(set(cond[lab.isna()]))}  -> add them to NEUTRAL or STRESS above'
sw = raw[list(MAP)].rename(columns=MAP); sw['label'] = lab.astype(int); subj_col = next((c for c in ['PP','pp','subject','participant','Subject','ID','id'] if c in raw.columns), None)
if subj_col: sw['subject'] = raw[subj_col]
else:
    print("Note: no subject ID column in the SWELL HRV file. Columns present:", raw.columns.tolist())
    sw['subject'] = 'swell_unknown'   # placeholder: the within-SWELL control split is therefore undefined (NaN) in this version
sw = sw.dropna(subset=FEATS).reset_index(drop=True)
we = pd.read_csv('wesad_features.csv').dropna(subset=FEATS).reset_index(drop=True)
print('\nWESAD', we.shape, we.label.value_counts().to_dict(), '| subjects', we.subject.nunique())
print('SWELL', sw.shape, sw.label.value_counts().to_dict(), '| subjects', sw.subject.nunique())
assert sw.label.nunique() == 2, 'SWELL still has a single class - stop and send me the output above'

from scipy.stats import ks_2samp
swk = sw.sample(min(len(sw),20000), random_state=0)
dist = pd.DataFrame({f: {'WESAD_median':we[f].median(),'SWELL_median':sw[f].median(),
    'WESAD_IQR':we[f].quantile(.75)-we[f].quantile(.25),'SWELL_IQR':sw[f].quantile(.75)-sw[f].quantile(.25),
    'WESAD_p1':we[f].quantile(.01),'WESAD_p99':we[f].quantile(.99),'SWELL_p1':sw[f].quantile(.01),'SWELL_p99':sw[f].quantile(.99),
    'KS_stat':ks_2samp(we[f],swk[f]).statistic} for f in FEATS}).T
print('=== Are the two datasets even on the same scale? (large KS / very different medians = feature-computation mismatch) ===')
print(dist.round(3).to_string())

import xgboost as xgb, shap, warnings
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
warnings.filterwarnings('ignore')
SW_N = 60000                                   # SWELL rows used for SHAP/metrics (None = all rows; slower)
swS = sw.sample(min(SW_N,len(sw)), random_state=0).reset_index(drop=True) if SW_N else sw
subs = np.random.default_rng(0).permutation(swS.subject.unique()); half = np.isin(swS.subject, subs[:len(subs)//2])   # within-SWELL control split

def mas(v): v = np.abs(v); return v.mean(0) if v.ndim==2 else v.mean(axis=(0,2))
def run(zscore):
    Xw, yw, gw = we[FEATS].values, we.label.values, we.subject.values
    Xs, ys = swS[FEATS].values, swS.label.values
    if zscore: Xs = (Xs - Xs.mean(0)) / Xs.std(0)
    accs, aucs, bals, shW, shS, shA, shB = [], [], [], [], [], [], []
    for tr_i, te_i in LeaveOneGroupOut().split(Xw, yw, gw):
        Xtr, Xte = Xw[tr_i], Xw[te_i]
        if zscore: mu, sd = Xtr.mean(0), Xtr.std(0); Xtr, Xte = (Xtr-mu)/sd, (Xte-mu)/sd
        m = xgb.XGBClassifier(n_estimators=200,max_depth=4,learning_rate=.05,subsample=.8,colsample_bytree=.8,
                              eval_metric='logloss',random_state=42,n_jobs=-1).fit(Xtr, yw[tr_i])
        accs.append(accuracy_score(yw[te_i], m.predict(Xte)))
        p = m.predict_proba(Xs)[:,1]; aucs.append(roc_auc_score(ys,p)); bals.append(balanced_accuracy_score(ys,(p>.5).astype(int)))
        ex = shap.TreeExplainer(m)
        shW.append(mas(ex.shap_values(Xte))); sv = ex.shap_values(Xs); shS.append(mas(sv))
        shA.append(mas(sv[half])); shB.append(mas(sv[~half]))
    shW, shS, shA, shB = map(np.array, (shW, shS, shA, shB)); d = shS - shW
    out = pd.DataFrame({'feature':FEATS,'MAS_WESAD':shW.mean(0),'MAS_SWELL':shS.mean(0),'shift':d.mean(0),'shift_SD_folds':d.std(0),
        'rel_shift_%':100*d.mean(0)/shW.mean(0),'folds_shift<0':(d<0).sum(0),
        'CONTROL_within_SWELL_halfB-halfA':(shB-shA).mean(0)})
    perf = dict(WESAD_LOSO_acc=(np.mean(accs),np.std(accs)), SWELL_AUC=(np.mean(aucs),np.std(aucs)), SWELL_balanced_acc=(np.mean(bals),np.std(bals)))
    return out.sort_values('MAS_WESAD', ascending=False), perf

RES = {}
for name, z in [('RAW FEATURES', False), ('WITHIN-DATASET Z-SCORED', True)]:
    RES[name], perf = run(z)
    print(f'\n=== SHAP-SAF audit: {name} ===\n', RES[name].round(3).to_string(index=False))
    print({k:(round(a,3), round(b,3)) for k,(a,b) in perf.items()}, '(mean, SD over 15 LOSO folds)')
print('\nNOTE: Study 2 has no ground-truth artefact labels -> report shifts descriptively; do not report classification accuracy.')
