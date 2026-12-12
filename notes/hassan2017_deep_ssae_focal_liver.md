# Diagnosis of Focal Liver Diseases Based on SSAE Deep Learning

## Study Overview
- **Objective**: Develop an unsupervised deep feature learning framework using Stacked Sparse Auto-Encoders (SSAE) and Softmax classification to differentiate focal liver lesions and normal tissue on ultrasound[cite: 34, 35].
- **Target Classes**: Cyst, Hemangioma (Hem), Hepatocellular Carcinoma (HCC), and Normal liver (Nor)[cite: 34, 39].
- **Dataset**: 110 B-mode ultrasound images (Egyptian Liver Research Institute & Sherbin Central Hospital; age range 30–80 years)[cite: 42]:
  - Cyst: 44 images (30 male, 14 female)[cite: 42]
  - Hemangioma: 18 images (12 male, 6 female)[cite: 42]
  - HCC: 32 images (18 male, 14 female)[cite: 42]
  - Normal: 16 images (10 male, 6 female)[cite: 42]

## CAD System Architecture
1. **Preprocessing**: Anisotropic diffusion filtering to suppress speckle noise while preserving liver lesion boundaries and texture integrity[cite: 34, 39].
2. **Segmentation**: Lesion boundary initialized via level set method and segmented using Fuzzy C-Means (FCM) clustering[cite: 34, 39]. Segmented lesion patches normalized to $28\times28=784$ input pixels[cite: 43].
3. **Unsupervised Pretraining (SSAE)**:
   - 2-layer stacked autoencoder architecture: Input (784 units) $\to$ Hidden Layer 1 (100 units) $\to$ Hidden Layer 2 (50 units)[cite: 43].
   - Greedy layer-wise unsupervised training using reconstruction cost, weight decay $\lambda$, and Kullback-Leibler (KL) divergence sparsity penalty:
     $$\beta \sum_{j=1}^{k} \text{KL}(\rho \parallel \hat{\rho}_j) = \beta \sum_{j=1}^{k} \left[ \rho \log \frac{\rho}{\hat{\rho}_j} + (1-\rho)\log \frac{1-\rho}{1-\hat{\rho}_j} \right]$$[cite: 40, 41]
4. **Classification & Fine-Tuning**: 4-unit Softmax output layer stacked atop hidden representations; entire deep network fine-tuned end-to-end using backpropagation and gradient descent[cite: 41, 42, 43].

## Experimental Validation & Benchmarks
- **Validation**: 10-fold cross-validation scheme[cite: 43].
- **Impact of Fine-Tuning**:
  - Before fine-tuning: Accuracy 90.50%, Sensitivity 91.60%, Specificity 88.50%[cite: 44].
  - After fine-tuning: Accuracy 97.20%, Sensitivity 98.00%, Specificity 95.70%[cite: 44].

### Per-Class Performance (Proposed System)
| Class | Accuracy | Sensitivity | Specificity |
| :--- | :--- | :--- | :--- |
| **Cyst**[cite: 44] | 97.50% | 98.10% | 92.60% |
| **Hemangioma**[cite: 44] | 94.20% | 95.70% | 94.10% |
| **HCC**[cite: 44] | 97.90% | 98.30% | 98.90% |
| **Normal**[cite: 44] | 98.10% | 100.0% | 97.50% |

### Benchmark Against Conventional Classifiers
| Classifier Architecture | Accuracy (mean ± SD) | Sensitivity (mean ± SD) | Specificity (mean ± SD) |
| :--- | :--- | :--- | :--- |
| **Proposed SSAE + Softmax**[cite: 45] | **$97.2\%\pm0.023$** | **$98.0\%\pm0.018$** | **$95.7\%\pm0.029$** |
| **Multi-SVM (One-vs-All)**[cite: 44, 45] | $96.5\%\pm0.019$ | $97.6\%\pm0.021$ | $92.5\%\pm0.057$ |
| **Naïve Bayes**[cite: 45] | $95.2\%\pm0.016$ | $96.4\%\pm0.031$ | $93.5\%\pm0.044$ |
| **K-Nearest Neighbor (KNN)**[cite: 45] | $93.6\%\pm0.022$ | $96.1\%\pm0.050$ | $91.8\%\pm0.141$ |