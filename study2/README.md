# Study 2: exploratory WESAD -> SWELL-KW attempt (unsuccessful)

**Status.** This attempt failed a precondition of the SHAP-SAF audit and is *not* used to support any claim in the paper
other than the applicability note in Section 6.5. It is documented for transparency.

## What was done
A classifier trained on WESAD (15 subjects, 865 sixty-second windows) was audited on the SWELL-KW heart-rate-variability features
(410,322 windows; 222,240 no stress, 188,082 stress), with leave-one-subject-out folds, on raw and within-dataset standardised features.

## Why it failed
- The two feature sets are computed differently (window length, units, sensors): Kolmogorov-Smirnov statistic 0.78 for RMSSD, 0.77 for pNN50, 0.90-1.00 for the frequency-domain features (e.g. median LF 0.034 vs 783).
- Transfer AUC was 0.36 (below chance), 0.37 after standardisation; several attribution shifts changed sign between raw and standardised features.
- The Kaggle SWELL HRV file has no subject identifier, so the planned within-SWELL control split is undefined (a placeholder subject is used and the control columns are NaN).

## Files
- `notebooks/SHAP_SAF_Study2_Colab.ipynb`: the full pipeline (reference implementation).
- `src/`: the same code converted to scripts (not run standalone; the notebook is authoritative).
- `results/`: aggregate outputs only (`study2_distribution_check.csv`, `study2_raw.csv`, `study2_zscored.csv`, `study2_audit.png`).

Data are not included; see `docs/data_provenance.md`.

**Status:** exploratory and unsuccessful. Study 2 is not part of the primary evaluation: no number from it appears in Tables 1-6 or Figures 1-2 of the manuscript; it is reported only as a short discussion paragraph (a failed precondition for applying SHAP-SAF across these two datasets).
