# NAFLD Thesis

B.Sc. CSE thesis, Khulna University (supervisor: Aminul Islam).
Authors: GM Aman Ullah (220225), Sidratul Muntaha (210208).

**Title:** A Deep Learning Framework for Multi-Class Severity Grading of Nonalcoholic Fatty Liver Disease from Ultrasound Images with Explainability.

**Goal:** 4-class steatosis grading (Normal / Mild / Moderate / Severe) from B-mode liver ultrasound, radiologist ultrasound steatosis grade (0-3, `us_grade` in `metadata.csv`) as ground truth; no MRI-PDFF is available. CNN + transfer learning in Python (PyTorch + timm (run with `.venv/Scripts/python.exe`; see `requirements.txt`)), Grad-CAM for explainability. Target ~90% accuracy on a held-out external test set, benchmarked against the Tahmasebi 2023 AutoML baseline (~83%, binary).

**Metrics:** accuracy, sensitivity, specificity, per-class precision/recall/F1, Cohen's kappa, confusion matrix.

## Layout

- `papers/` baseline PDFs
- `notes/` paper summaries, comparison table
- `proposal/` proposal (.md, .docx, .pptx)
- `data/` de-identified images only. Never commit (gitignored). New dataset goes in `data/new/` with `metadata.csv` (template: `configs/metadata_template.csv`; check it with `python src/check_data.py data/new/metadata.csv`). The Byra public dataset (`.mat`) is kept but not used.
- `src/` dataset.py, models.py, train.py, evaluate.py, gradcam.py; also the earlier exploration notebook
- `configs/` training/experiment configs
- `results/` metrics, confusion matrices, Grad-CAM figures
- `thesis/` chapters

## Rules
- All splits by patient, never by image. The external test cohort is touched once, at the end (`train.py --final`).
- Binary comparison with the baseline is Normal vs Mild+Moderate+Severe.
- Thesis numbers come from `results/*/metrics.json` only.
