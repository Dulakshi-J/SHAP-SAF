"""Converted from the Study 2 notebook (the notebook is the reference implementation). Requires user-downloaded WESAD data; no data are shipped with this repository."""
import os
import pickle, numpy as np, pandas as pd, neurokit2 as nk

def load_wesad_subject(filepath):
    with open(filepath,'rb') as f: return pickle.load(f, encoding='latin1')

def extract_features_from_window(ecg_window, eda_window, fs=700):
    try:
        ecg_signals, ecg_info = nk.ecg_process(ecg_window, sampling_rate=fs)
        r_peaks = ecg_info['ECG_R_Peaks']
        if len(r_peaks) < 4: return None
        peaks_dict = {'ECG_R_Peaks': r_peaks}
        hrv_time = nk.hrv_time(peaks_dict, sampling_rate=fs, show=False)
        hrv_freq = None
        if len(r_peaks) >= 8:
            try: hrv_freq = nk.hrv_frequency(peaks_dict, sampling_rate=fs, show=False)
            except: pass
        eda_signals, eda_info = nk.eda_process(eda_window, sampling_rate=fs)
        return {
            'mean_hr':   float(60/np.mean(np.diff(r_peaks)/fs)),
            'hrv_rmssd': float(hrv_time['HRV_RMSSD'].values[0]),
            'hrv_sdnn':  float(hrv_time['HRV_SDNN'].values[0]),
            'hrv_pnn50': float(hrv_time['HRV_pNN50'].values[0]),
            'hrv_mean_rr': float(hrv_time['HRV_MeanNN'].values[0]),
            'hrv_lf':    float(hrv_freq['HRV_LF'].values[0])   if hrv_freq is not None else np.nan,
            'hrv_hf':    float(hrv_freq['HRV_HF'].values[0])   if hrv_freq is not None else np.nan,
            'hrv_lf_hf': float(hrv_freq['HRV_LFHF'].values[0]) if hrv_freq is not None else np.nan,
            'eda_mean':  float(eda_signals['EDA_Tonic'].mean()),
            'eda_std':   float(eda_signals['EDA_Tonic'].std()),
            'eda_slope': float(np.polyfit(np.arange(len(eda_signals['EDA_Tonic'])), eda_signals['EDA_Tonic'].to_numpy().flatten(),1)[0]),
            'eda_scr_count': int(eda_signals['SCR_Peaks'].sum())}
    except Exception as e:
        print(f'Window failed: {e}'); return None

def build_wesad_dataset(wesad_dir, subject_ids, window_sec=60, step_sec=30, fs=700):
    W, S = window_sec*fs, step_sec*fs; rows = []
    for subj in subject_ids:
        fp = os.path.join(wesad_dir, f'S{subj}', f'S{subj}.pkl')
        if not os.path.exists(fp): print(f'  S{subj}: not found'); continue
        d = load_wesad_subject(fp); ecg = d['signal']['chest']['ECG'].flatten(); eda = d['signal']['chest']['EDA'].flatten(); lab = d['label'].flatten()
        n = 0; start = 0
        while start + W <= len(ecg):
            end = start + W; u, c = np.unique(lab[start:end], return_counts=True); cm = dict(zip(u,c))
            b, s = cm.get(1,0), cm.get(2,0)
            if b > s and b/W >= .95: y = 0
            elif s > b and s/W >= .95: y = 1
            else: start += S; continue
            f = extract_features_from_window(ecg[start:end], eda[start:end], fs=fs)
            if f is not None: f.update(subject=subj, label=y, dataset='WESAD'); rows.append(f); n += 1
            start += S
        print(f'  S{subj}: {n} clean windows')
    df = pd.DataFrame(rows); print(len(df), 'windows | labels', df.label.value_counts().to_dict()); return df

if os.path.exists('wesad_features.csv'):
    print('wesad_features.csv exists - skipping extraction.')
else:
    df_w = build_wesad_dataset('./wesad_data/WESAD', [2,3,4,5,6,7,8,9,10,11,13,14,15,16,17])
    df_w.to_csv('wesad_features.csv', index=False)
