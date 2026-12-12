# Thesis report + presentation plan

Deadlines: report submission **23 Dec 2026**, presentation **24 Dec 2026**. Today: 9 Dec, so 14 days.

## Where things stand (checked 9 Dec)

| Item | State |
|---|---|
| `thesis/main.tex` | Plain `report` class: title + TOC only. No KU front matter. |
| Ch1 Introduction | Drafted, but **written around MRI-PDFF**: needs rewriting (see "Must fix" below). |
| Ch2 Literature | Drafted, 7 studies + PDFF cutoff table. Same PDFF problem. |
| Ch3 Dataset | Empty. |
| Ch4 Methodology | Drafted, labels section uses PDFF. |
| Ch5-7, Abstract | Empty (they depend on results). |
| `refs.bib` | 16 entries. Last year's report had ~70. |
| Data | `data/new/metadata.csv`: 346 liver images, 123 Gazi patients, **0 graded** (`us_grade` empty). 593 auto-sort "unsure" images not yet sorted by hand. 7 Khulna Medical patients not yet added. |
| Results | `results/` does not exist. No real training run yet. |

### Must fix in the drafted chapters
`CLAUDE.md` says ground truth is the radiologist's ultrasound grade (0-3); there is no MRI-PDFF. Ch1 (objectives say "same-day MRI-PDFF"), Ch2 (Table 2.1 PDFF cutoffs) and Ch4 (labels section) still say PDFF. Replace with the standard sonographic grading criteria (echogenicity, portal-vein wall and diaphragm visibility) and say plainly that the comparison with Tahmasebi is indirect, since their reference was MRI-PDFF.

## Report structure (KU format, from last year's report)

Front matter (roman page numbers), matching last year's report:
1. Title page (title, discipline, KU, date)
2. Inner title page (names, IDs, e-mails)
3. Approval page (supervisor, second examiner, head of discipline)
4. Declaration
5. Acknowledgment
6. Dedication (optional)
7. Abstract (~250 words, written last)
8. Table of contents, list of figures, list of tables, list of abbreviations

Body (target ~50 pages; last year's was 52):

| Ch | Title | Content | Pages | Needs results? |
|---|---|---|---|---|
| 1 | Introduction | Background on NAFLD/MASLD and burden (global + Bangladesh), why ultrasound, problem statement, motivation, objectives, research questions, contributions, organization | 6-7 | No |
| 2 | Literature Review | Ultrasound grading criteria and inter-observer variability; classical texture + ML; deep learning for liver ultrasound; the Tahmasebi baseline; transfer learning + XAI; summary table; research gap | 8-10 | No |
| 3 | Dataset | Sites (Gazi Medical, Khulna Medical), scanner, ethics + consent, de-identification, image selection (liver/not-liver sorter), radiologist grading protocol, class distribution, patient-level split, sample image per grade | 5-6 | Counts only |
| 4 | Methodology | Pipeline figure, preprocessing (cone crop, resize, augmentation), backbones, two-phase fine-tuning, class weighting, CV protocol, patient-level aggregation, metrics with formulas, Grad-CAM, implementation | 10-12 | No |
| 5 | Results | Backbone comparison (5-fold CV), final model on external cohort, confusion matrix, per-class table, kappa, binary comparison with baseline, Grad-CAM figures, error analysis | 10-12 | **Yes** |
| 6 | Discussion | Answer each research question; Mild-vs-Normal difficulty; label noise from the radiologist reference; limitations (single centre, sample size, no PDFF/biopsy) | 3-4 | Yes |
| 7 | Conclusion and Future Work | Summary of contributions; PDFF/elastography reference, multi-centre data, deployment | 2 | Yes |
| - | References, Appendix (consent form, hospital permission letter, config files) | | | |

Ch1, Ch2 and Ch4 can be written now. Ch3 can be written except the numbers. Ch5-7 and the abstract wait for results.

## What I need from you, and how to get it

### Blocking (no results without these)
1. **Radiologist grades for the 123 Gazi patients** (`us_grade` 0-3 in `data/new/metadata.csv`), plus the radiologist's name or ID in the `radiologist` column. Source: the Gazi ultrasound reports, or have the radiologist grade them from the images. Ideally by **14 Dec**. A second radiologist grading 20-30 of the same patients would give inter-observer agreement, which is a strong extra result.
2. **Finish image sorting**: the 593 "unsure" images (`python src/sort_liver.py` without `--auto`), then re-check with `python src/check_data.py data/new/metadata.csv`.
3. **Khulna Medical patients** (7 so far): convert and add them to the metadata with their grades. Decide whether they are the external test set (a different centre makes a better external test, but 7 patients is too few to report on alone) or are pooled with Gazi.
4. **GPU access**: Kaggle or Colab account to run `train.py` (5 backbones x 5 folds, then `--final` once).

### Needed for the report text
5. Ethics: hospital permission status, approval/reference number and date, consent procedure actually used (forms are in `forms/`).
6. Scanner model and probe (e.g. Samsung model name, convex probe MHz), acquisition protocol (which views, patient fasting?).
7. Patient demographics, if available: age, sex, BMI (for the dataset table).
8. Approval page names: second examiner, head of discipline (last year: Dr. S. M. Rafizul Haque), supervisor designation. E-mails of both authors for the inner title page.
9. Ask the supervisor whether the department has a LaTeX template, or whether last year's group can share their source. Otherwise I rebuild the layout from their PDF (Chapter I style headings, roman front matter).

### I can do these without you
- Rewrite Ch1, Ch2, Ch4 for radiologist labels; write Ch3 skeleton with `\todo` placeholders for counts.
- KU front matter in `main.tex` (title, approval, declaration, lists, abbreviations).
- Extend `refs.bib` to ~35-45 verified references: MASLD nomenclature (Rinella 2023), global prevalence update, Bangladesh prevalence, ultrasound grading criteria and inter-observer variability, DenseNet, ImageNet, AdamW, Cohen's kappa, recent DL steatosis papers. Each one checked against the publisher page before adding.
- Figures that need no data: pipeline diagram, model/training diagram.
- A script that turns `results/*/metrics.json` into the LaTeX tables, so Ch5 numbers are never typed by hand.
- Presentation deck (24 Dec), reusing the proposal deck style: problem, gap, dataset, method, results, Grad-CAM, limitations, conclusion. ~15 slides, 10-12 min.

## Fallback if grades arrive late
If the grades are not in by about **17 Dec**, there is not enough time to train, evaluate and write Ch5 carefully. Two options:
- **A.** Run the full pipeline on the public Byra dataset (`data/dataset_liver_bmodes_steatosis_assessment_IJCARS.mat`, 55 patients, biopsy fat %), report those as the results, and describe the local dataset as collected and pending grading. `CLAUDE.md` currently says the Byra data is not used, so this needs your and the supervisor's OK.
- **B.** Report the Gazi results on whatever subset is graded, with the small sample size stated clearly as a limitation.

Never put numbers from `src/synthetic.py` (smoke-test data) in the report.

## Schedule

| Dates | Writing | Data / experiments |
|---|---|---|
| 9-11 Dec | Fix Ch1/2/4, front matter, references | You: chase grades, sort unsure images |
| 12-14 Dec | Ch3 (with placeholders), figures, results-to-table script | Grades in; `check_data.py` passes |
| 15-18 Dec | Draft Ch5 structure | CV runs for all backbones; pick one; `--final` once; Grad-CAM |
| 19-21 Dec | Ch5, Ch6, Ch7, abstract from `metrics.json` | Radiologist reviews Grad-CAM |
| 22 Dec | Full proofread, supervisor check, PDF | |
| 23 Dec | **Submit** | |
| 23-24 Dec | Slides, rehearsal | |
