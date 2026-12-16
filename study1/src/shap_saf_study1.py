"""SHAP-SAF Study 1: synthetic stress-response generator, 20-seed experiment, SHAP audit and shape diagnostic.
Usage: python shap_saf_study1.py --n-seeds 20 --out ../results_rerun"""
import numpy as np, pandas as pd, os, time, warnings, shap, xgboost
from scipy.special import expit
from scipy.ndimage import gaussian_filter1d
from scipy import stats
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight
warnings.filterwarnings('ignore')
print('shap', shap.__version__, '| xgboost', xgboost.__version__)

# ---------------- CONFIG ----------------
N_SEEDS   = 20          # 20 seeds is enough (SE of shifts ~0.02-0.07); use a T4 GPU runtime if you can
SEED_LIST = list(range(1, N_SEEDS + 1))
N_PART, T, BASE, STRESS_D = 200, 1200, 300, 600
ONSETS    = [350, 450, 550, 650, 750]
N_SHAP    = 5000        # SHAP sample size per test set
OUT_CSV   = 'study1_results.csv'      # per-feature results (appended per seed)
PERF_CSV  = 'study1_perf.csv'         # per-model performance
FEATS = ['hr','hrv_rmssd','eda_level','eda_slope','eda_peak','rr','rt','pupil','perf_score']
GT = dict(hr='P', hrv_rmssd='P', eda_level='P', eda_slope='P', eda_peak='A', rr='F', rt='A', pupil='F', perf_score='A')
# P = partially transferable, A = simulator artefact, F = fully transferable  (Table 1 design labels)
CONFIGS = {  # smooth, linear, nostartle, homog
 'control': (0,0,0,0), 'A1': (1,0,0,0), 'A2': (0,1,0,0), 'A3': (0,0,1,0), 'A4': (0,0,0,1), 'all': (1,1,1,1)}

# Use the GPU if the Colab runtime has one (Runtime > Change runtime type > T4 GPU): much faster, same results up to float noise
import subprocess; DEV = dict(device='cuda') if subprocess.run('nvidia-smi',shell=True,capture_output=True).returncode==0 else {}
print('XGBoost device:', DEV.get('device','cpu'))

# stressor trajectory
s_t = np.zeros(T)
for t in range(T):
    if t < BASE: s_t[t] = 0
    elif t < BASE + STRESS_D: s_t[t] = expit(10*((t-BASE)/STRESS_D - 0.5))
    else: s_t[t] = np.exp(-(t-BASE-STRESS_D)/60)
LAB = np.where(s_t < .33, 0, np.where(s_t < .67, 1, 2))
PEAK = np.zeros(T); PEAK[ONSETS] = 1

def gen(rng, smooth=0, linear=0, nostartle=0, homog=0):
    """All-zero flags = the 'real-world' dataset R. Flags add simulator artefacts to the same process.
    Noise reduction is bundled with the artefact it belongs to (smooth: hr/hrv/eda noise; linear: rt/perf noise)."""
    n = N_PART; s = s_t[None, :]
    if homog:
        hb=rng.normal(70,3,n); hm=rng.normal(115,5,n); vb=rng.normal(55,5,n)
        eb=rng.normal(2,.2,n); rb=rng.normal(350,15,n); pb=rng.normal(4,.1,n)
    else:
        hb=np.clip(rng.normal(70,12,n),45,100); hm=np.clip(rng.normal(115,15,n),100,160)
        vb=np.clip(rng.normal(55,20,n),10,120); eb=np.clip(rng.normal(2,.8,n),.5,6)
        rb=np.clip(rng.normal(350,60,n),200,600); pb=np.clip(rng.normal(4,.5,n),2.5,6)
    opt=np.clip(rng.normal(.5,.1,n),.2,.8); k=rng.normal(.8,.2,n)
    pm = np.full(n,.85) if linear else rng.normal(.85,.1,n)
    c = lambda a: a[:,None]
    hr_c = c(hb)+c(hm-hb)*(s if linear else expit(4*(s-.5)))
    hv_c = c(vb)*(1-.6*(s if linear else s**.8))
    ed_c = c(eb)*(1+2.5*s)
    if smooth:
        hr_c=gaussian_filter1d(hr_c,3,axis=1); hv_c=gaussian_filter1d(hv_c,3,axis=1); ed_c=gaussian_filter1d(ed_c,3,axis=1)
    nh,nv,ne = (.5,.5,.05) if smooth else (3,5,.1)
    nr,npf   = (5,.02) if linear else (20,.05)
    sh=(n,T)
    hr  = hr_c + rng.normal(0,nh,sh)
    hrv = np.maximum(hv_c + rng.normal(0,nv,sh), 1)
    eda = np.maximum(ed_c + rng.normal(0,ne,sh), .1)
    slope = np.diff(eda, axis=1, prepend=eda[:,:1])
    rr  = 15+8*s + rng.normal(0,1.5,sh)
    pu  = c(pb)+1.5*s + rng.normal(0,.1,sh)
    if linear:
        rt = np.maximum(c(rb)*(1+.5*s) + rng.normal(0,nr,sh), 100)
        pf = np.clip(c(pm)*(1-.7*s) + rng.normal(0,npf,sh), 0, 1)
    else:
        rt = np.maximum(c(rb)*(1+c(k)*(s-c(opt))**2) + rng.normal(0,nr,sh), 100)
        pf = np.clip(c(pm)*(1-np.abs(s-c(opt))/np.maximum(1-c(opt),.01)) + rng.normal(0,npf,sh), 0, 1)
    pk = np.zeros(sh) if nostartle else np.broadcast_to(PEAK,sh)
    X = np.stack([a.reshape(-1) for a in (hr,hrv,eda,slope,pk,rr,rt,pu,pf)],1).astype(np.float32)
    y = np.broadcast_to(LAB,sh).reshape(-1)
    pid = np.repeat(np.arange(n), T)
    return X, y, pid

def split(X,y,pid,tr_ids,te_ids):
    m=np.isin(pid,tr_ids); n=np.isin(pid,te_ids); return X[m],y[m],X[n],y[n]

def fit(X,y,seed):
    return XGBClassifier(n_estimators=300,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.8,
        eval_metric='mlogloss',random_state=seed,n_jobs=-1,**DEV).fit(X,y,sample_weight=compute_sample_weight('balanced',y))

def contribs(model,X):
    # exact TreeSHAP via XGBoost native pred_contribs -> (n, classes, features)
    v = model.get_booster().predict(xgboost.DMatrix(X), pred_contribs=True)[..., :-1]
    return v if v.ndim==3 else v[:,None,:]
def mas(model,X): return np.abs(contribs(model,X)).mean(0).mean(0)

def dir_metrics(cS, cR, XS, XR):
    # Direction / shape diagnostic on the High-stress class (class 2): does the feature -> SHAP curve keep its shape across domains?
    out=[]
    for j in range(XS.shape[1]):
        xs,xr,ss,sr = XS[:,j],XR[:,j],cS[:,2,j],cR[:,2,j]
        if np.std(xs)<1e-9 or np.std(xr)<1e-9 or np.abs(ss).mean()<1e-9: out.append((np.nan,np.nan,np.nan)); continue
        rs,rr = stats.spearmanr(xs,ss)[0], stats.spearmanr(xr,sr)[0]
        edges=np.quantile(xs,np.linspace(0,1,11)[1:-1]); bs,br=np.digitize(xs,edges),np.digitize(xr,edges)
        cs=np.array([ss[bs==k].mean() if (bs==k).any() else np.nan for k in range(10)])
        cr=np.array([sr[br==k].mean() if (br==k).any() else np.nan for k in range(10)])
        out.append((rs,rr,np.sqrt(np.nanmean((cr-cs)**2))/np.abs(ss).mean()))
    return out

def run_seed(seed):
    rng = np.random.default_rng(seed)
    XR,yR,pR = gen(rng)                                   # real-world dataset
    tr,te = train_test_split(np.arange(N_PART),test_size=.2,random_state=seed)
    XRt,yRt,XRe,yRe = split(XR,yR,pR,tr,te)
    iR = rng.choice(len(XRe),N_SHAP,replace=False)
    mR = fit(XRt,yRt,seed); accRR = accuracy_score(yRe,mR.predict(XRe)); ref = mas(mR,XRe[iR])
    rows, perf = [], []
    for name,flags in CONFIGS.items():
        XS,yS,pS = gen(rng,*flags)
        XSt,ySt,XSe,ySe = split(XS,yS,pS,tr,te)
        m = fit(XSt,ySt,seed)
        pSS,pSR = m.predict(XSe), m.predict(XRe)
        iS = rng.choice(len(XSe),N_SHAP,replace=False)
        cS, cR = contribs(m,XSe[iS]), contribs(m,XRe[iR]); aS, aR = np.abs(cS).mean(0).mean(0), np.abs(cR).mean(0).mean(0); dm = dir_metrics(cS,cR,XSe[iS],XRe[iR])
        f1SR = f1_score(yRe,pSR,average=None); f1SS = f1_score(ySe,pSS,average=None)
        perf.append(dict(seed=seed,config=name,acc_SS=accuracy_score(ySe,pSS),acc_SR=accuracy_score(yRe,pSR),acc_RR=accRR,
                         **{f'f1SR_{i}':f1SR[i] for i in range(3)},**{f'f1SS_{i}':f1SS[i] for i in range(3)}))
        for f,a,b,r,(rs,rr_,cd) in zip(FEATS,aS,aR,ref,dm):
            rows.append(dict(seed=seed,config=name,feature=f,mas_S=a,mas_R=b,shift=b-a,mas_Rmodel=r,rho_S=rs,rho_R=rr_,curve_dist=cd))
    return rows, perf

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--n-seeds', type=int, default=20); ap.add_argument('--out', default='results_rerun')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    OUT_CSV = os.path.join(a.out, 'study1_results.csv'); PERF_CSV = os.path.join(a.out, 'study1_perf.csv')
    done = set(pd.read_csv(PERF_CSV).seed) if os.path.exists(PERF_CSV) else set()
    for sd in range(1, a.n_seeds + 1):
        if sd in done: continue
        t0 = time.time(); r, p = run_seed(sd)
        pd.DataFrame(r).to_csv(OUT_CSV, mode='a', header=not os.path.exists(OUT_CSV), index=False)
        pd.DataFrame(p).to_csv(PERF_CSV, mode='a', header=not os.path.exists(PERF_CSV), index=False)
        print(f'seed {sd} done in {time.time()-t0:.0f}s')
