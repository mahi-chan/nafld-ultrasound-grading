# Ultrasound-Based Machine Learning Approach for Detection of NAFLD

## Study Overview
- **Reference Standard**: MRI proton density fat fraction (PDFF) with >6.4% indicating nonalcoholic fatty liver disease (NAFLD)[cite: 1, 3].
- **Objective**: Prospectively evaluate a code-free deep learning system (Google Cloud AutoML Vision) for binary NAFLD detection using B-mode ultrasound (US)[cite: 1, 3].
- **Clinical Cohort**: 120 clinically suspected NAFLD patients (50 men, 70 women; mean age $56.4\pm12.8$ years) plus 10 healthy controls[cite: 1, 4].
  - NAFLD cohort ($n=70$): Mean BMI $34.7\pm7.4\text{ kg/m}^2$, mean PDFF $16.1\%\pm0.07$[cite: 4, 6].
  - Non-NAFLD cohort ($n=50$): Mean BMI $29.9\pm7.8\text{ kg/m}^2$, mean PDFF $3.8\%\pm0.02$[cite: 4, 6].
  - Group BMI difference is statistically significant ($P=.0008$)[cite: 6].

## Imaging & Data Pipeline
- **Ultrasound Protocol**: Acquired with a LOGIQ E10 scanner and C1-6 convex probe (GE HealthCare) across 10 standardized hepatic sections (subxiphoid, intercostal, subcostal covering left and right lobes)[cite: 1, 3]. Images were de-identified and cropped using MATLAB[cite: 3].
- **MRI PDFF Protocol**: 1.5 T MRI (GE Signa Artist / Optima 450W) using confounder-corrected chemical-shift encoded multi-echo spoiled GRE sequences; minimum 4 regions of interest (ROIs) placed across hepatic segments[cite: 3].
- **Dataset Partitioning**:
  - Model Development Cohort (80% of subjects): 106 participants (58 NAFLD, 38 non-NAFLD, 10 healthy volunteers; 1119 images total; 643 NAFLD, 548 non-NAFLD)[cite: 1, 4, 6]. Internal split: 80% training, 10% tuning/validation, 10% internal test[cite: 4].
  - External Testing Cohort (20% of subjects): 24 balanced subjects (12 NAFLD, 12 non-NAFLD; 244 images)[cite: 1, 4, 6].
- **Training Budget**: 16 node hours on Google AutoML Vision[cite: 3].

## Diagnostic Performance
- **Internal Validation**: Average Precision = 0.941, Recall = 88.2%, Precision = 89.0%, F1 Score = 0.88[cite: 1, 6].
- **External Testing Set Results (244 images; 227 predicted, 17 returned as "No object" [7%])**:
  - Sensitivity: 72.2% (95% CI: 63.1%–80.1%)[cite: 1, 6]
  - Specificity: 94.6% (95% CI: 88.7%–98.0%)[cite: 1, 6]
  - Positive Predictive Value (PPV): 93.1% (95% CI: 86.0%–96.7%)[cite: 1, 6]
  - Negative Predictive Value (NPV): 77.3% (95% CI: 71.6%–82.1%)[cite: 1, 6]
  - Overall Accuracy: 83.4% (95% CI: 77.9%–88.0%)[cite: 1, 6]
  - External F1 Score: 81.3%[cite: 6]
  - Mean Intra-Subject Agreement (across 10 views): 92%[cite: 1, 6]
- **Sub-analysis**: Right-lobe images only ($n=6$ views) yielded 60.0% sensitivity, 96.8% specificity, 95.0% PPV, 70.8% NPV, and 78.1% accuracy[cite: 6]. Cirrhotic cases ($n=3$, MRE >5 kPa) showed 100% classification accuracy and 100% intra-case agreement[cite: 7].

## Limitations
- Cutoff boundary cases (11 subjects at 6% PDFF and 4 subjects at 7% PDFF) introduce subclinical ambiguity[cite: 7].
- Proprietary AutoML architecture acts as a black box[cite: 7].
- Small sample size prevented steatosis grading[cite: 7].