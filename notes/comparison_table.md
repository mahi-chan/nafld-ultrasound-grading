# Comparison of baseline papers (source for thesis Table 2.1)

Figures are copied from the per-paper summaries in this folder. Re-check against the PDFs in `papers/` before citing.

| Study | Task | Data | Reference standard | Method | Validation | Headline result |
|---|---|---|---|---|---|---|
| Tahmasebi 2023 (the baseline) | NAFLD vs non-NAFLD (binary) | 120 suspected + 10 healthy, 1,435 images, 10 views/patient | MRI-PDFF > 6.4% | Google AutoML Vision (no-code) | Patient-level 80/20; external set of 24 patients / 244 images | Acc 83.4%, sens 72.2%, spec 94.6% |
| Byra 2018 | Steatosis, binary (>5%) + % regression | 55 obese patients, 550 images (10 frames/patient) | Liver biopsy | Inception-ResNet-v2 features + SVM | Leave-one-patient-out CV | AUC 0.977, acc 96.3% |
| Hassan 2017 | Focal lesions: cyst / hemangioma / HCC / normal | 110 images | Not stated in the summary | Stacked sparse autoencoder + softmax | 10-fold CV (image level, no patient grouping stated) | Acc 97.2% |
| Kalyan 2014 | Normal vs abnormal liver (fatty, cirrhosis, hepatomegaly) | 60 images + 40 test | Not stated in the summary | Texture features + 2-layer ANN | 80/10/10 split + 40 independent images | Acc 92.5% (mixed), 95.0% (GLRLM) |

## Gaps this thesis targets
- Only Tahmasebi uses MRI-PDFF; none of the four grade severity into four classes.
- Byra, Hassan and Kalyan use small cohorts and none report an external test set from a separate cohort.
- Tahmasebi's tool is closed-source AutoML; no explainability.
- Hassan's and Kalyan's high accuracies are on small, non-severity tasks and are not comparable to ours.
