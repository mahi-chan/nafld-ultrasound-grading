# **Thesis Proposal Report** 



### **A Deep Learning Framework for Multi-Class Severity Grading of Nonalcoholic Fatty Liver Disease from Ultrasound Images with Explainability** 

#### **GM Aman Ullah** 

Student ID: 220225 E-mail: gmamanullah21@gmail.com 

#### **Sidratul Muntaha** 

Student ID: 210208 E-mail: drik2108@cseku.ac.bd 

#### **Computer Science and Engineering Discipline Khulna University Khulna – 9280, Bangladesh** 

**13 July, 2026** 

1 

## **Computer Science and Engineering Discipline Khulna University** 

The undersigned hereby recommends to the Computer Science and Engineering Discipline for the acceptance of the thesis proposal entitled “A Deep Learning Framework for Multi-Class Severity Grading of Nonalcoholic Fatty Liver Disease from Ultrasound Images with Explainability” by   GM Aman Ullah (ID: 220225) and Sidratul Muntaha (ID: 210208) in partial fulfillment of the requirements for the degree of Bachelor of Science in Computer Science and Engineering. 

#### **Thesis Supervisor** 

Aminul Islam Assistant Professor 

Computer Science and Engineering Discipline Khulna University, Khulna 

#### **Head of the Discipline** 

S M Rafizul Islam 

Professor 

Computer Science and Engineering Discipline Khulna University, Khulna 

2 

## **Abstract** 

Nonalcoholic fatty liver disease (NAFLD) is the most common chronic liver condition worldwide, and its early, low-cost, and reliable detection remains an open clinical problem. A recent prospective study demonstrated that a code-free AutoML model applied to standardized B-mode ultrasound images could distinguish NAFLD from non-NAFLD subjects, using MRIbased proton density fat fraction (PDFF) as the reference standard, achieving an overall accuracy of approximately 83% on an external testing set. While encouraging, that work was limited by a binary output (NAFLD versus non-NAFLD) that does not reflect clinical severity, a relatively small cohort of 120 patients and 10 healthy volunteers, reliance on a proprietary no-code AutoML platform that limits architectural control and interpretability, moderate diagnostic accuracy. This proposal outlines a research plan to design, train, and evaluate a custom, code-based deep learning pipeline that addresses each of these limitations. First, the diagnostic task is reformulated as a four-class severity grading problem, classifying liver ultrasound images into Normal, Mild, Moderate, and Severe steatosis categories, using MRIPDFF derived cutoffs as ground truth. Second, the dataset will be expanded to approximately 200–250 patients with suspected NAFLD and 20–50 healthy volunteers, collected under the same standardized multi-section scanning protocol used in prior work, to improve statistical power and generalizability. Third, rather than a proprietary AutoML service, the framework will be implemented in Python using open deep learning libraries (TensorFlow/Keras or PyTorch), employing convolutional neural network (CNN) architectures with transfer learning, targeted data augmentation, and systematic hyperparameter tuning, allowing full control over model design, training, and interpretability (e.g., Grad-CAM visualization). Fourth, the study targets an overall classification accuracy around 90% on a held-out external test set, an improvement of roughly seven percentage points over the AutoML baseline. The proposed pipeline will be evaluated using accuracy, sensitivity, specificity, per-class precision/recall/F1 score, Cohen’s kappa for multi-class agreement, and confusion-matrix analysis, and will be benchmarked against the AutoML baseline. The expected outcome is a clinically informative, accurate, and transparent ultrasound-based screening tool for NAFLD severity that can support risk stratification and monitoring in resource-limited settings where MRI and biopsy are not readily accessible. 

**Keywords:** Nonalcoholic Fatty Liver Disease, Hepatic Steatosis, Severity Classification, Convolutional Neural Network, Transfer Learning, Ultrasound Imaging, MRI Proton Density Fat Fraction, Deep Learning, Medical Image Analysis. 

3 

|Contents|
|---|
|Abstract...................................................................................................................................... 3|
|Chapter I: Background............................................................................................................... 5|
|1.1 Introduction......................................................................................................................5|
|1.2 Motivation........................................................................................................................7|
|1.3 Objectives.........................................................................................................................7|
|1.4 Research Questions.......................................................................................................... 7|
|Chapter II: Literature Review....................................................................................................8|
|2.1 Literature Review.............................................................................................................8|
|Table 2.1: Summary of Related Work...............................................................................9|
|Chapter III: Dataset..................................................................................................................10|
|3.1 Proposed Dataset............................................................................................................10|
|Table 3.1: Baseline Dataset vs. Proposed Dataset...........................................................11|
|3.1.1 Proposed Severity Labeling Scheme.......................................................................11|
|Table 3.2: Proposed PDFF-Based Severity Classes.........................................................12|
|Chapter IV: Proposed Methodology........................................................................................13|
|4.1 Overview........................................................................................................................13|
|4.2 Image Pre-processing.....................................................................................................13|
|4.3 Data Augmentation........................................................................................................13|
|4.4 Model Architecture: Custom CNN with Transfer Learning..........................................13|
|4.5 Explainability................................................................................................................. 14|
|4.6 Justification of Model Selection.....................................................................................14|
|Chapter V: Evaluation Plan and Expected Results..................................................................15|
|5.1 Evaluation Metrics.........................................................................................................15|
|5.2 Baseline Comparison.....................................................................................................15|
|5.3 Expected Outcomes........................................................................................................15|
|Chapter VI: Conclusion and Discussion..................................................................................16|
|6.1 Conclusion......................................................................................................................16|
|Bibliography.............................................................................................................................17|



4 

## **Chapter I: Background** 

### **1.1 Introduction** 

Nonalcoholic fatty liver disease (NAFLD) affects an estimated one quarter of the global adult population [10], [11] and is projected to keep rising alongside obesity and type 2 diabetes. Left undiagnosed, NAFLD can progress to nonalcoholic steatohepatitis (NASH), cirrhosis, and hepatocellular carcinoma. Liver biopsy remains the histopathological reference standard but is invasive, prone to sampling error, and impractical for repeated monitoring. MRI proton density fat fraction (PDFF) offers a noninvasive, quantitative, and repeatable alternative that correlates strongly with histology [9], but its high cost and limited availability restrict its use as a population-level screening tool. 



<!-- Start of picture text -->
Non-Alcoholic Fatty Liver Disease<br>Liver Cells<br>=<br>PR<br>bz9OSS.o))<br>Healthy Liver CUSOS<br>Fat Cells<br>)<br>SP<br>[NAH<br>Oe,<br>Fatty Liver ior<br><!-- End of picture text -->

Fig-1 : Normal and Fatty Liver. 

Conventional B-mode ultrasound is inexpensive, widely available, and radiation-free, making it the recommended first-line examination for suspected NAFLD. However, ultrasound is operator-dependent, qualitative, and its sensitivity drops sharply for milder degrees of steatosis. Recent work has shown that artificial intelligence, and specifically code-free AutoML platforms, can be applied to standardized ultrasound images to distinguish NAFLD from nonNAFLD subjects with clinically useful specificity. This is an important proof of concept, but it stops short of what clinicians actually need: a graded assessment of disease severity, an efficient and interpretable model, which is the strongest predictor of long-term liver-related outcomes. 

This proposal builds directly on that prior prospective study and re-engineers its pipeline around five concrete improvements: (1) reformulating the problem as four-class severity grading (Normal, Mild, Moderate, Severe) instead of binary classification; (2) roughly doubling the dataset size to about 200–250 patients and 20–50 healthy controls; (3) replacing the proprietary no-code AutoML platform with a fully custom Python-based deep learning pipeline; (4) targeting a meaningful accuracy improvement, from about 83% to at least 90%; 

5 

Table 1.1 summarizes how each limitation of the baseline study maps to a corresponding improvement proposed in this work. 



<!-- Start of picture text -->
uss eet \ care<br>Wera ~ SOS“ Seato -<br>—~_ ‘ K C<br>Sa Fe Sy tia i Xh<br>= > ~ a e,<br>8a=<br>] - Gay<br>~ Jt<br>dt Z arsa ~. : —_ eZ<br>c * _ audi<br>‘<br>*” Sica ee<br>ms oe” 4 4<br><!-- End of picture text -->

#### **Fig-2 : Conventional ultrasound images of patients with different degrees of hepatic steatosis in subcostal view (left), intercostal view (middle), and longitudinal view with right kidney (right).** 

A. A 37-year-old female patient without hepatic steatosis. Echogenicity of the liver (L) is similar to that of the right kidney (K). Hepatic veins (arrowheads), wall of portal veins (thinarrows), and diaphragm (thick arrows) are all clearly visualized.   B. A 20-year-old female patient with mild hepatic steatosis. Echogenicity of the liver (L) is higher than that of the right kidney (K). However, hepatic veins (arrowheads), wall of portal veins (thin arrows), and diaphragm (thick arrows) are all visualized.  C. A 60-year-old female patient with moderate hepatic steatosis. Echogenicity of the liver (L) is higher than that of the right kidney (K). Hepatic veins (arrowheads) and wall of portal veins (thin arrows) are partly blurred due to ultrasound beam attenuation, but the diaphragm (thick arrows) is still visualized.  D. A 49-year-old male patient with severe hepatic steatosis. Echogenicity of the liver (L) is markedly higher than that of the right kidney (K). The wall of the portal vein (thin arrows), as well as the diaphragm (thick arrows), are blurred due to ultrasound beam attenuation 

6 

### **1.2 Motivation** 

The motivation for this research stems from a straightforward clinical need: a screening tool that is not only accurate but also clinically actionable. A binary NAFLD/non-NAFLD label tells a clinician very little about how urgently a patient needs further work-up, whereas a severity grade (Normal, Mild, Moderate, Severe) maps far more naturally onto existing treatment and monitoring pathways. Similarly, a black-box, no-code AutoML model is difficult to audit, retrain, or adapt to new scanners, whereas an open, code-based pipeline can be inspected, extended, and made explainable through techniques such as Grad-CAM [14], which is important for clinician trust and regulatory scrutiny. 

Finally, a larger and more heterogeneous dataset is expected to reduce variance in the reported metrics and to provide enough examples per severity class to train a deep model rather than a shallow, low-capacity classifier. 

### **1.3 Objectives** 

- To develop a custom deep learning model using transfer learning and CNN architectures to achieve around 90% accuracy on four-class NAFLD severity classification. 

- To create a labeled dataset of 200–250 patients with ultrasound and MRI-PDFF measurements classified into four severity grades: Normal, Mild, Moderate, and Severe. 

- To improve model interpretability and clinical utility, and provide transparent, reproducible results that outperform the baseline AutoML approach. 

### **1.4 Research Questions** 

- Can a custom convolutional neural network outperform a AutoML baseline on the same class of ultrasound liver images? 

- Does reformulating NAFLD detection as a four-class severity grading task (Normal, Mild, Moderate, Severe) preserve or improve diagnostic accuracy compared to binary classification? 

- How much does expanding the dataset from 130 to roughly 220–300 total subjects improve model accuracy, generalizability, and per-class reliability, particularly for the minority severity classes? 

- Can the proposed pipeline reach or exceed 90% overall classification accuracy on an external, held-out test set while maintaining balanced sensitivity and specificity across all four severity classes? 

7 

## **Chapter II: Literature Review** 

### **2.1 Literature Review** 

Ultrasound-based artificial intelligence for liver disease assessment has been explored from several angles: binary disease detection, quantitative severity scoring. Tahmasebi et al. [1] conducted a prospective study using a code-free AutoML Vision platform on standardized B- mode ultrasound images from 120 NAFLD-suspected subjects and 10 healthy volunteers, using MRI-PDFF (>6.4%) as the reference standard for NAFLD. Their model achieved an average precision of 0.941 on internal validation and, on an external testing set of 244 images, a sensitivity of 72.2%, specificity of 94.6%, and overall accuracy of 83.4%. The study demonstrated that a no-code AI tool can approach the diagnostic behavior of trained radiologists, but it was explicitly limited to a binary classification, a small and single-center cohort, an opaque AutoML training process. 

Several earlier works targeted related but narrower tasks. Byra et al. [2] applied transfer learning with a deep convolutional neural network to biopsy-proven B-mode ultrasound sequences for liver steatosis assessment, outperforming classical hepatorenal-index and graylevel co-occurrence matrix features. Biswas et al. [3] proposed Symtosis, a deep-learning-based tissue characterization and risk-stratification framework for fatty liver disease, reporting higher accuracy than support vector machine and extreme learning machine baselines. Cao et al. [4] compared envelope-signal, grayscale-signal, and deep-learning indices for grading NAFLD severity into healthy, mild, moderate, and severe categories from clinical and ultrasoundscoring ground truth, finding that the deep-learning index achieved the best diagnostic ability across severity grades. Kuppili et al. [5] used an artificial neural network with tissue characterization features and reported that extreme learning machines outperformed support vector machines for NAFLD risk stratification. These studies collectively suggest that severityaware, multi-class grading from ultrasound is both clinically meaningful and computationally feasible, but few of them combine a modern CNN pipeline with a rigorously graded, PDFFanchored ground truth at the scale proposed here. 

Separately, radiological literature has established quantitative PDFF thresholds for grading steatosis severity: healthy liver is typically defined as PDFF below about 5% [8], with mild, moderate, and severe steatosis corresponding to progressively higher fat fractions, and multicenter ultrasound-derived fat-fraction studies have validated cutoffs near 5%, 15%, and 25% PDFF [7] as reference points for distinguishing mild, moderate, and severe steatosis. These thresholds provide a principled way to convert a continuous PDFF measurement into the discrete four-class label scheme proposed in this study, in contrast to the single >6.4% cutoff used for binary classification in the baseline work. 

Beyond liver-specific work, general advances in convolutional architectures and transfer learning are directly relevant to the proposed methodology. Deep residual networks [12] and efficiently scaled convolutional networks [13] have repeatedly demonstrated strong transfer performance on medical image classification tasks with modest dataset sizes, when combined with data augmentation and fine-tuning. Explainability techniques such as class activation mapping [14] have also become standard practice for auditing what a CNN attends to in a medical image, addressing the black-box criticism leveled at AutoML-based approaches. Taken together, the literature indicates that multi-class severity grading of NAFLD from ultrasound is achievable, transfer-learning CNNs implemented in code offer both higher potential accuracy and greater transparency than no-code AutoML tools.. No single prior study, 

8 

however, combines all these elements, severity grading, a larger dedicated dataset, in one pipeline; this is the gap the present proposal addresses. 

**Table 2.1: Summary of Related Work** 

|**Study**|**Task**|**Method**|**Reported Result**|
|---|---|---|---|
|Tahmasebi et al.<br>(baseline) [1]|Binary NAFLD vs. non-<br>NAFLD detection|AutoML Vision (no-<br>code)|Accuracy 83.4%,<br>Sensitivity 72.2%,<br>Specificity 94.6%|
|Byra et al. [2]|Liver steatosis assessment|Transfer learning<br>CNN|AUC 0.977 (CNN)<br>vs. 0.959/0.893<br>(classical indices)|
|Biswas et al.<br>(Symtosis) [3]|Fatty liver risk stratification|Deep learning tissue<br>characterization|Accuracy 100%<br>(deep learning) vs.<br>82–92%<br>(SVM/ELM)|
|Cao et al. [4]|NAFLD severity grading<br>(healthy/mild/moderate/severe)|Deep-learning index<br>vs. signal-based<br>indices|AUC 0.958 (deep<br>learning index)|
|Kuppili et al. [5]|Fatty liver risk stratification|Extreme learning<br>machine|Outperformed SVM<br>on tissue<br>characterization<br>features|



9 

## **Chapter III: Dataset** 

### **3.1 Proposed Dataset** 

The Tahmasebi et al 2023 dataset is a collection of liver ultrasound image gathered from different hospitals. It’s popular because it includes several types of ultrasound images for each patient showing different details of fatty liver. 



<!-- Start of picture text -->
A<br>B 6 > > 5<br> Fig 3 : Example of 5 standardized images from (A) a nonalcoholic fatty liver disease (NAFLD)  4444&<br><!-- End of picture text -->

Fig 3 : Example of 5 standardized images from (A) a nonalcoholic fatty liver disease (NAFLD) subject with proton density fat fraction (PDFF) of 8%  and (B) a non-NAFLD subject with PDFF of 3%. 

The baseline study collected ultrasound images from 120 subjects with clinical suspicion of NAFLD and 10 additional healthy volunteers, following a standardized ten-section scanning protocol covering the right and left hepatic lobes (subxiphoid and intercostal views at the level of the aorta, caudate lobe, portal vein, inferior vena cava, gallbladder, right kidney, and hepatic veins). MRI-PDFF, obtained on the same day as the ultrasound examination, served as the reference standard, with a value above 6.4% indicating NAFLD. This protocol produced 1,191 training images and 244 external testing images, which, while sufficient to demonstrate feasibility, is a relatively small sample for training a high-capacity deep learning model from scratch or for reliably estimating performance separately within four severity classes. 

Example of 10 standardized images from (A) a nonalcoholic fatty liver disease (NAFLD) subject with proton density fat fraction (PDFF) of 8% 

This proposal retains the same standardized ten-section acquisition protocol, since it has already been clinically validated and ensures comparability with the baseline study, but expands the recruitment target to approximately 200–250 patients with clinical suspicion of NAFLD and 20–50 healthy volunteers as non-NAFLD controls. At ten images per subject, this corresponds to roughly 2,000–2,800 ultrasound images before augmentation, more than double the original dataset, which is expected to provide enough examples per severity class for transfer-learning-based CNN training and for statistically meaningful per-class evaluation. Each subject will also undergo the same same-day MRI-PDFF acquisition used previously. 

10 

**Table 3.1: Baseline Dataset vs. Proposed Dataset** 

|**Attribute**|**Baseline Study**|**Proposed Study**|
|---|---|---|
|NAFLD-suspected patients|120|≈200–250|
|Healthy control volunteers|10|≈20–50|
|Images per subject|10 (standardized sections)|10 (same standardized<br>sections)|
|Approx. total images|1,435|≈2,200–2,800 (pre-<br>augmentation)|
|Ground-truth label type|Binary (NAFLD / non-<br>NAFLD, PDFF > 6.4%)|Four-class severity (Normal /<br>Mild / Moderate / Severe,<br>PDFF-based cutoffs)|





<!-- Start of picture text -->
Subject Counts Total Image Count<br>250-1 mmm Baseline study pues o came<br>‘mm Proposed (min) 3<br>mm Proposed (max) 2500<br>y 200 a £ 2.200<br>323a 150 120 z£g 20001500 1,435<br>5 3<br>E 100 z$ 1000<br>52<br>=50 50 3<br>20 500<br>10 <<br>° NAFLD-suspected Healthy ° Baseline Proposed Proposed<br>patients volunteers study (min) (max)<br><!-- End of picture text -->

Figure 3.1: The proposed study roughly doubles the number of subjects and images compared to the baseline study. 

#### **3.1.1 Proposed Severity Labeling Scheme** 

To convert the continuous MRI-PDFF measurement into four clinically interpretable classes, this study proposes adopting cutoffs consistent with established radiological literature on steatosis grading, summarized in Table 3.2 and Figure 3.2. In plain terms, PDFF is simply the percentage of the liver that is made up of fat; a higher percentage means more severe fatty liver disease. These thresholds are broadly consistent with the reference ranges used in prior multicenter ultrasound and MRI-PDFF grading studies and will be refined in consultation with the collaborating radiologist and adjusted, if necessary, to match the specific PDFF sequence and scanner used for data collection. 

11 



<!-- Start of picture text -->
Normal Mild Moderate Severe<br>(<5%) (5%-15%) (15%-25%) (225%)<br>0% 5% 15% 25% 2<br><!-- End of picture text -->

Figure 3.2: Proposed PDFF cutoffs used to assign each ultrasound image to one of four severity classes. 

**_Table 3.2: Proposed PDFF-Based Severity Classes_** 

|**Class**|**Approx. MRI-PDFF Range**|**Clinical Interpretation**|
|---|---|---|
|Normal|< 5%|No significant hepatic steatosis|
|Mild|5% – <15%|Early/low-grade steatosis|
|Moderate|15% – <25%|Established, clinically significant<br>steatosis|
|Severe|≥ 25%|Advanced steatosis, higher risk of<br>progression|



As in the baseline protocol, all images will be de-identified and automatically cropped to remove scanner overlays and identifying information, and subjects will be split into model development (approximately 80%) and external validation (approximately 20%) cohorts at the subject level (not the image level) to avoid information leakage between images of the same patient. 

12 

## **Chapter IV: Proposed Methodology** 

### **4.1 Overview** 

The proposed pipeline consists of four stages (1) image pre-processing and augmentation; (2) a custom, code-based deep learning model for four-class severity classification, built with transfer learning; (3) systematic evaluation against the AutoML baseline; (4) Explainability Unlike the baseline study, every stage of this pipeline will be implemented in Python using open-source libraries (TensorFlow/Keras or PyTorch), giving full control over architecture selection, training schedule, loss design, and interpretability analysis. 

### **4.2 Image Pre-processing** 

Ultrasound images will be de-identified and cropped to the imaging cone using an automated script, resized to a fixed input resolution (e.g., 224×224 pixels, matching common transferlearning backbones), and normalized to zero mean and unit variance based on the training set statistics. Speckle noise reduction (e.g., a light Gaussian or median filter) will be evaluated as an optional pre-processing step, since excessive smoothing can remove texture information relevant to steatosis grading. Images will be organized and split at the subject level into training, validation, and external test sets, mirroring the 80%/10%/10% style split used for internal development in the baseline study, with an additional held-out external test cohort reserved exclusively for final evaluation. 

### **4.3 Data Augmentation** 

Given the moderate dataset size, data augmentation will be used to increase effective training diversity and to reduce overfitting. Planned augmentations include random horizontal flipping (consistent with the left/right symmetry of hepatic lobe views), small-angle rotations, minor brightness and contrast jittering to emulate scanner and gain variability, and slight zoom/crop variations to emulate probe distance changes. Augmentations will be applied only to the training set, never to validation or test images, to avoid inflating reported performance. 

### **4.4 Model Architecture: Custom CNN with Transfer Learning** 

In place of the proprietary AutoML Vision service used in the baseline study, this proposal will implement and compare several convolutional neural network architectures in Python, all initialized with ImageNet-pretrained weights and fine-tuned on the liver ultrasound dataset. Candidate backbones include ResNet-50 [12], EfficientNet-B0/B3 [13], and DenseNet-121, chosen because they represent a range of depths and computational costs and have shown strong transfer performance on medical image classification tasks with moderate dataset sizes in prior ultrasound-based studies. Each backbone will be fine-tuned with a custom classification head (global average pooling, dropout, and a four-unit softmax output layer corresponding to Normal, Mild, Moderate, and Severe) and trained with a class-weighted categorical cross-entropy loss to account for class imbalance across severity groups. 

Training will proceed in two phases: first, the pretrained backbone will be frozen and only the new classification head trained; second, the top layers of the backbone will be unfrozen and fine-tuned at a lower learning rate. In simple terms, the model first learns using knowledge it already has from millions of everyday photos, and only afterward starts carefully adjusting that knowledge using our liver ultrasound images, so it does not need to learn to “see” from zero. Model selection will use k-fold cross-validation (e.g., 5-fold) on the development cohort, with 

13 

the best-performing architecture and hyperparameter configuration (learning rate, batch size, dropout rate, unfreezing depth) selected via grid or random search before final training and external evaluation. 

### **4.5 Explainability** 

To address the interpretability gap left by the AutoML black box, gradient-based class activation mapping (Grad-CAM) [14] will be applied to the trained CNN. In plain terms, GradCAM produces a heatmap over each ultrasound image showing which regions the model “looked at” most when making its decision, similar to how a radiologist might point to the specific part of an image that changed their diagnosis. These heatmaps will be reviewed together with the collaborating radiologist to sanity-check that the model is attending to liver parenchyma rather than artifacts, scanner overlays, or irrelevant background structures. 

### **4.6 Justification of Model Selection** 

Transfer learning is selected over training a CNN from scratch because the expanded dataset of roughly 200–300 subjects, while larger than the baseline cohort, is still modest relative to the millions of images typically required for training deep networks from random initialization. Pretrained backbones such as ResNet [12] and EfficientNet [13] provide general-purpose visual features that have repeatedly been shown to transfer well to medical ultrasound classification with fine-tuning, and a code-based implementation allows exact control over the train/validation/test split at the subject level, the loss function, none of which is straightforward to configure inside a no-code AutoML interface. This directly targets the baseline study's stated limitations of low accuracy, binary-only output, and an opaque, non-customizable training process. 

14 

## **Chapter V: Evaluation Plan and Expected Results** 

### **5.1 Evaluation Metrics** 

Following the evaluation style of the baseline study, model performance will be reported on a held-out external test set that is never used during training or hyperparameter selection. Because the task is now a four-class problem rather than binary, evaluation will include overall accuracy, per-class sensitivity (recall), specificity, positive predictive value, negative predictive value, and F1 score, together with a full 4×4 confusion matrix. Cohen's kappa will additionally be reported to summarize multi-class agreement between predicted and PDFFderived ground-truth severity; in simple terms, kappa checks how much better the model does than random guessing would, which is especially informative given the expected class imbalance between, for example, Normal/Mild and Severe cases. 

### **5.2 Baseline Comparison** 

The primary benchmark for this study is the original AutoML pipeline, which achieved 83.4% overall accuracy, 72.2% sensitivity, and 94.6% specificity on binary NAFLD detection.[1] Because the proposed model performs four-class grading rather than binary classification, a binary-collapsed version of its predictions (Normal/Mild vs. Moderate/Severe, approximating non-NAFLD vs. NAFLD) will also be reported so that a fair, like-for-like comparison against the baseline's binary metrics is possible, in addition to the native four-class metrics. 

### **5.3 Expected Outcomes** 

- An overall four-class classification accuracy around 90% on the external test set, exceeding the 83.4% baseline accuracy. 

- Balanced sensitivity and specificity across all four severity classes, with particular attention to the Mild class, which is clinically the hardest to distinguish from Normal on ultrasound. 

- A fully reproducible, code-based training pipeline (in contrast to the proprietary AutoML baseline) that can be retrained, audited, and extended to additional scanners or sites. 

- A larger, better-documented dataset (approximately 200–250 patients and 20–50 healthy controls) that can support future work on NAFLD. 

15 

## **Chapter VI: Conclusion and Discussion** 

### **6.1 Conclusion** 

This proposal presents a concrete plan to extend a prior prospective AutoML-based NAFLD detection study into a clinically informative, accurate, and transparent severity-grading system. By reformulating the task as four-class severity classification (Normal, Mild, Moderate, Severe), expanding the dataset to roughly 200–250 patients and 20–50 healthy volunteers, replacing the no-code AutoML platform with a custom deep learning pipeline built on transfer learning, targeting an accuracy improvement from about 83% to around 90%, this work directly addresses each limitation identified in the baseline study. If successful, the resulting pipeline would provide a reproducible, interpretable, and more clinically actionable ultrasound-based screening tool for NAFLD severity, with particular value in resource-constrained settings where MRI-PDFF and biopsy are not readily accessible. Future work beyond this proposal could extend the framework to longitudinal monitoring of treatment response, multi-center validation across different ultrasound scanners and operators. 

16 

## **Bibliography** 

- [1] A. Tahmasebi, S. Wang, C. E. Wessner, T. Vu, J.-B. Liu, F. Forsberg, J. Civan, F. F. Guglielmo, and J. R. Eisenbrey, “Ultrasound-Based Machine Learning Approach for Detection of Nonalcoholic Fatty Liver Disease,” Journal of Ultrasound in Medicine, 2023. 

- [2] M. Byra, G. Styczynski, C. Szmigielski, et al., “Transfer learning with deep convolutional neural network for liver steatosis assessment in ultrasound images,” International Journal of Computer Assisted Radiology and Surgery, vol. 13, pp. 1895–1903, 2018. 

- [3] M. Biswas, V. Kuppili, D. R. Edla, et al., “Symtosis: A liver ultrasound tissue characterization and risk stratification in optimized deep learning paradigm,” Computer Methods and Programs in Biomedicine, vol. 155, pp. 165–177, 2018. 

- [4] W. Cao, X. An, L. Cong, C. Lyu, Q. Zhou, and R. Guo, “Application of deep learning in quantitative analysis of 2-dimensional ultrasound imaging of nonalcoholic fatty liver disease,” Journal of Ultrasound in Medicine, vol. 39, pp. 51–59, 2020. 

- [5] V. Kuppili, M. Biswas, A. Sreekumar, et al., “Extreme learning machine framework for risk stratification of fatty liver disease using ultrasound tissue characterization,” Journal of Medical Systems, vol. 41, p. 152, 2017. 

- [6] D. Meng, L. Zhang, G. Cao, W. Cao, G. Zhang, and B. Hu, “Liver fibrosis classification based on transfer learning and FCNet for ultrasound images,” IEEE Access, vol. 5, pp. 5804–5810, 2017. 

- [7] CHESS2303 Study Group, “Noninvasive Quantification of Hepatic Steatosis Using Ultrasound-Derived Fat Fraction (CHESS2303): A Prospective Multicenter Study,” (reporting UDFF cutoffs corresponding to MRI-PDFF thresholds of 5%, 15%, and 25% for mild, moderate, and severe steatosis). 

- [8] Cutoff Values for Diagnosing Hepatic Steatosis Using Contemporary MRI-Proton Density Fat Fraction Measuring Methods, describing steatosis grade categorization by hepatocyte fat percentage (healthy, mild, moderate, severe). 

- [9] A. Tang, J. Tan, M. Sun, et al., “Nonalcoholic fatty liver disease: MR imaging of liver proton density fat fraction to assess hepatic steatosis,” Radiology, vol. 267, pp. 422–431, 2013. 

- [10] European Association for the Study of the Liver, European Association for the Study of Diabetes, European Association for the Study of Obesity, “EASL-EASD-EASO clinical practice guidelines for the management of non-alcoholic fatty liver disease,” Journal of Hepatology, vol. 64, pp. 1388–1402, 2016. 

- [11] Z. M. Younossi, A. B. Koenig, D. Abdelatif, Y. Fazel, L. Henry, and M. Wymer, “Global epidemiology of nonalcoholic fatty liver disease—meta-analytic assessment of prevalence, incidence, and outcomes,” Hepatology, vol. 64, pp. 73–84, 2016. 

- [12] K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image Recognition,” in Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2016. 

17 

- [13] M. Tan and Q. V. Le, “EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks,” in Proceedings of the International Conference on Machine Learning (ICML), 2019. 

- [14] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, “GradCAM: Visual Explanations from Deep Networks via Gradient-Based Localization,” in Proceedings of the IEEE International Conference on Computer Vision (ICCV), 2017. 

18 

