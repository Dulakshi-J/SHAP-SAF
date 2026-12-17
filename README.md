# SHAP-SAF

Code, results and documentation for the paper

> **Can SHAP Attribution Shifts Reveal Simulator Artefacts? A Controlled Multi-Seed Evaluation of SHAP-SAF**
> Dulakshi Maheshika Jayamaha. Submitted to the *International Journal of Data Science and Analytics*.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25309809.svg)](https://doi.org/10.5281/zenodo.25309809)

## What this is

SHAP-SAF (SHAP-based Simulation Audit Framework) compares the SHAP attributions of a simulation-trained model on simulated
and on real-world-like data and labels each feature as fully transferable, partially transferable or a simulator artefact
from the sign and size of its attribution shift. This repository evaluates that idea in a controlled synthetic study of
physiological stress response (Study 1) and documents a failed cross-dataset attempt (Study 2).

## Main findings (Study 1, 20 seeds)

- Linear stress scaling (artefact A2) alone cut accuracy on real-world-like data from 93.2% to 27.3%; the full simulator reached 68.5 ± 7.3%.
- The shift rule classified 47.8% of features correctly, versus 44.4% for labelling every feature "partially transferable".
- Shifts were mostly positive, including for unaltered control features; for the dominant artefact (`perf_score`) they were indistinguishable from an artefact-free control.
- A shape-based diagnostic tracked the accuracy gap better (Spearman 0.70, AUC 0.88) but did not locate the faulty feature.

## Repository layout

```
study1/notebooks/   SHAP_SAF_Study1_Colab_v2.ipynb  (main 20-seed experiment, run in Google Colab)
study1/src/         shap_saf_study1.py  (generator + experiment), analyze_study1.py (Tables A-E), make_figures.py (Figs 1-2)
study1/results/     per-seed CSVs, Tables A-E, Figs 1-2 exactly as used in the manuscript
study2/             exploratory WESAD -> SWELL-KW attempt (see study2/README.md); aggregate outputs only, no third-party data
docs/               experimental design, reproduction instructions, data provenance
```

## Quick start

```bash
pip install -r requirements.txt            # or: conda env create -f environment.yml
cd study1/src
python shap_saf_study1.py --n-seeds 20 --out ../results_rerun    # ~6-7 min per seed on a Colab CPU
python analyze_study1.py --results ../results_rerun
python make_figures.py   --results ../results_rerun
```

Or open `study1/notebooks/SHAP_SAF_Study1_Colab_v2.ipynb` in Google Colab (a T4 GPU runtime is optional and untested).
To only regenerate the tables and figures from the archived per-seed results, point `--results` at `../results`.
See `docs/reproduction.md` for details.

## Data

Study 1 uses only synthetic data, generated in full by the code (seeds 1-20). Study 2 uses the public WESAD and SWELL-KW datasets,
which are **not** redistributed here; see `docs/data_provenance.md` for sources, identifiers and licence notes.

## Licence

Code: MIT (`LICENSE`). Results and documentation: CC BY 4.0 (`LICENSE-RESULTS.md`).

## Citation

See `CITATION.cff` (GitHub shows a "Cite this repository" button) or cite the Zenodo record above.

## Note on AI assistance

Generative AI (Claude, Anthropic) was used occasionally to assist with code debugging and the refinement of documentation and manuscript wording (see Section 4.9 of the paper).
