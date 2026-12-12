# Artificial Neural Network Application in the Diagnosis of Liver Disease Conditions

## Study Overview
- **Objective**: Comparative evaluation of statistical and textural feature extraction methods coupled with an artificial neural network (ANN) to classify normal vs. abnormal liver conditions (fatty liver, cirrhosis, hepatomegaly) on B-mode US[cite: 11, 13].
- **Dataset**: 60 clinical B-mode sonograms (Jaslok Hospital, Mumbai; mean age $53\pm15$ years): 30 normal and 30 abnormal (10 cirrhosis, 10 fatty liver, 10 hepatomegaly)[cite: 13].
- **Independent Testing Set**: 40 additional ultrasound samples (20 normal, 20 abnormal)[cite: 19, 20].

## Image Preprocessing Pipeline
1. **Cropping**: Rectangular liver parenchyma isolation in MATLAB[cite: 13].
2. **Edge Detection**: Boundary segmentation using the Active Snake Contour model implemented via the ImageJ `Absnake` plugin[cite: 13].
3. **Background Subtraction**: Zeroing non-parenchymal background pixels in MATLAB to isolate the pyramidal liver shape[cite: 13, 15].

## Feature Extraction & WEKA Attribute Selection
- **Feature Sets Extracted (46 texture metrics + 1 anatomical metric)**:
  - Intensity Histogram (IH): 6 initial $\to$ 4 selected via WEKA v3.6.9 (Variance, Skewness, Kurtosis, Entropy)[cite: 15, 19].
  - Gray-Level Co-occurrence Matrix (GLCM): 22 initial $\to$ 11 selected (Contrast, Correlation-1, Correlation-2, Cluster Shade, Homogeneity, Maximum Probability, Sum of Squares: Variance, Sum Variance, Difference Entropy, Information Measure of Correlation-1 & 2)[cite: 15, 16, 17, 19].
  - Gray-Level Run-Length Matrix (GLRLM): 11 initial $\to$ 6 selected (Short Run Emphasis [SRE], Gray-Level Nonuniformity [GLN], Low Gray-Level Run Emphasis [LGRE], High Gray-Level Run Emphasis [HGRE], Short Run High Gray-Level Emphasis [SRHGE], Long Run High Gray-Level Emphasis [LRHGE])[cite: 15, 18, 19].
  - Invariant Moments: 7 Hu invariants $\to$ 4 selected ($I_2, I_3, I_4, I_6$)[cite: 15, 18, 19].
  - Mixed Feature Set: 47 total $\to$ 9 selected (Homogeneity, Sum of Average, Difference Variance, IMC-1, IMC-2, Inverse Difference Normalized, SRE, SRHGE, Liver Length)[cite: 17, 19].
- **Selection Algorithms**: RandomSearch and GeneticSearch in WEKA[cite: 17].

## ANN Architecture & Classifier Setup
- **Topology**: Two-layer feed-forward back-propagation neural network (sigmoid hidden and output neurons) using MATLAB `nprtool`[cite: 19].
- **Optimizer**: Scaled conjugate gradient back-propagation[cite: 19].
- **Training Partition**: 80% training, 10% validation, 10% internal test[cite: 19].

## Comparative Classification Results
| Feature Classifier | Training Accuracy | Training TPR | Training TNR | Testing Accuracy | Testing TPR | Testing TNR | Testing FNR |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Intensity Histogram**[cite: 23] | 80.0% | 73.3% | 86.7% | 77.5% | 75.0% | 80.0% | 25.0% |
| **GLCM**[cite: 23] | 86.7% | 80.0% | 93.3% | 90.0% | 80.0% | 100.0% | 20.0% |
| **GLRLM**[cite: 23] | 90.0% | 86.7% | 93.3% | **95.0%** | 95.0% | 95.0% | **5.0%** |
| **Invariant Moments**[cite: 23] | 65.0% | 86.7% | 43.3% | 72.5% | 90.0% | 55.0% | 10.0% |
| **Mixed Features**[cite: 23] | **91.7%** | 93.3% | 90.0% | 92.5% | 95.0% | 90.0% | **5.0%** |

- Mixed features demonstrated superior performance on the training cohort (91.7%)[cite: 21, 23].
- GLRLM features demonstrated superior generalization on unseen testing data (95.0% accuracy, 5.0% misclassification rate)[cite: 11, 20, 23].