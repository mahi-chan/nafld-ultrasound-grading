# Transfer Learning With Deep CNN for Liver Steatosis Assessment

## Study Overview
- **Reference Standard**: Wedge liver biopsy of the left lobe during laparoscopic sleeve gastrectomy, histopathologically graded by a single pathologist[cite: 25, 26]. Steatosis threshold: >5% hepatocytes with steatosis defines fatty liver[cite: 25, 26].
- **Objective**: Evaluate pre-trained deep CNN representations for automated binary classification and continuous regression of hepatic steatosis without manual region-of-interest (ROI) delineation[cite: 25, 26].
- **Cohort**: 55 severely obese patients (mean age $40.1\pm9.1$ years; mean BMI $45.9\pm5.6\text{ kg/m}^2$; 20% male; 38 fatty liver, 17 normal)[cite: 26].
- **Acoustic Dataset**: 550 B-mode images (10 consecutive frames per patient cardiac cycle loop) recorded with a GE Vivid E9 sector probe (2.5 MHz)[cite: 27]. Dataset published openly on Zenodo[cite: 27].

## Methodological Comparison
1. **Hepatorenal Sonographic Index (HI)**: Manual circular ROI (radius 5 mm) placed in liver parenchyma and renal cortex at matched depth; computed as mean brightness ratio[cite: 27].
2. **GLCM Texture Analysis**: Square ROI ($10\times10\text{ mm}$); 9 GLCMs per ROI (angles 0°, 45°, 135°; distances 1, 2, 3); 8 Haralick texture features extracted[cite: 27].
3. **Deep Transfer Learning (Inception-ResNet-v2)**: Keras implementation pre-trained on ImageNet (1.2M images); minimal preprocessing; entire B-mode images resized via bicubic interpolation; feature vector extracted from average pooling layer; zero-variance features eliminated[cite: 27, 28].

## Machine Learning Framework
- **Cross-Validation**: Patient-specific Leave-One-Out Cross-Validation (LOOCV; 54 training patients / 1 test patient)[cite: 28, 29].
- **Model Tuning**: Internal 5-fold cross-validation grid search on training splits[cite: 28, 29]. Inverse class weighting applied to SVM parameter $C$[cite: 28].
- **Classification**: Support Vector Machine (SVM); individual frame posterior probabilities averaged per patient[cite: 28, 29].
- **Continuous Steatosis Estimation**: Lasso regression model[cite: 25, 29].

## Quantitative Results
### Binary Classification (>5% Steatosis)
| Method | AUC (mean ± SD) | Sensitivity | Specificity | Accuracy |
| :--- | :--- | :--- | :--- | :--- |
| **Inception-ResNet-v2 + SVM**[cite: 30] | **$0.977\pm0.021$** | **1.000** | 0.882 | **0.963** |
| **Hepatorenal Index (HI)**[cite: 30] | $0.959\pm0.044$ | 0.895 | **0.941** | 0.909 |
| **GLCM + SVM**[cite: 30] | $0.893\pm0.059$ | 0.842 | 0.882 | 0.854 |

- CNN AUC was significantly higher than GLCM ($p<0.05$, DeLong test), and numerically exceeded HI ($p>0.05$)[cite: 29].

### Steatosis Grade Regression
- **Spearman Correlation Coefficients (SCC) vs. Biopsy Steatosis %**:
  - Hepatorenal Index: $\text{SCC} = 0.80$ ($p<0.05$)[cite: 25, 30]
  - CNN (Lasso): $\text{SCC} = 0.78$ ($p<0.001$)[cite: 25, 30]
  - GLCM (Lasso): $\text{SCC} = 0.39$ ($p<0.05$)[cite: 25, 30]
- Correlation between CNN estimates and HI: $\text{SCC} = 0.78$ ($p<0.05$) with low average bias on Bland-Altman analysis[cite: 30, 31].
- **Primary Operational Advantage**: CNN eliminates operator-dependent ROI selection required by HI and GLCM pipelines[cite: 25, 31].