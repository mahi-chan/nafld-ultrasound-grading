# Run details: own hospital data (`data/own_drive`)

All numbers are patient-level (a patient's prediction is the mean of its images' class probabilities) and come from `results/<run>/{cv,final}/metrics.json`. 95% CIs are bootstrap intervals over patients (1000 resamples). Every run uses one seed (0).

## Data

- `data/own_drive/metadata.csv`: 204 patient folders, 410 images, columns `patient_id, image_file, us_grade, source, group`. Codes only, no names. Grades (radiologist ultrasound grade) per folder: Normal 104, Mild 89, Moderate 11; no Severe.
- Sources: G = Gazi Medical College Hospital (Samsung V5), 136 folders; A = A-series, 54; M = dk mg (GE Voluson), 14.
- **Cleaned images: yes.** Training reads `data/own_drive/img/`, the cleaned copy made by `src/build_own.py`: dk mg calipers, dotted lines and typed labels removed, everything outside the scan sector blacked out, and only the top 75% of each scan kept (the bottom band held inpainted overlay boxes). Small leftovers remain on a few scans (depth-scale digits such as "1" or "10", a few "+" marks on dk mg).
- **The 8 non-liver images were NOT removed** in any run listed here: G042/1662_full, G123/34_full, G121/116_full, G058/1348_full, G021/2107_full, G060/1280_right (fetal head), G086/834_full, G075/1016_full. No config sets `drop_images`. Three of them (G123, G021, G060) belong to external-test patients; each of those patients has other liver images, and its prediction is the mean over all its images.
- **Folders of one liver stay together: yes.** `group` = the real patient; 8 livers have more than one folder (186 groups for 204 folders; 6 of them have different grades in different folders). Both the external split and the CV folds use `StratifiedGroupKFold` on `group` (`src/dataset.py: split_patients`), so all folders of a liver sit in the same fold and on the same side of the external split. Metrics and the bootstrap count each folder as one patient.

## Split

- `external_frac: 0.2`, seed 0 → 166 development / 38 external patients on the cluster (scikit-learn there splits differently from the local machine, which gives 160 / 44; `own_resnet50` is the only run here made locally, on the 160/44 split). The split is saved in each run's `splits.csv`; all cluster runs except `bal11_*`, `byra3_pre_*` and `lo14_*` use the identical 166/38 split.
- External patients (38): Normal 16, Mild 20, Moderate 2 (G 24, A 13, M 1).
- CV: 5-fold `StratifiedGroupKFold` on the 166 development patients (10-fold in `cv10`). No checkpoint selection: fixed epochs, the model after the last epoch is used.
- **External test (`--final`)**: run once each, for `fullft_resnet50` and `bin2byra_biomedclip` (cluster job 1450), trained on all 166 development patients. `lo14_fullft_resnet50` has its own one-time test on its own 13 held-out folders (see below).

## Common training settings (`src/train.py`)

- ImageNet-pretrained backbone + new linear classifier (3 outputs, also in binary runs, where the third output is never a target).
- Two phases: (1) backbone frozen, only the classifier trained: 5 epochs, lr 1e-3; (2) the last `unfreeze_tensors` parameter tensors unfrozen and fine-tuned: `epochs_ft` epochs at `lr_ft`. AdamW, weight decay 1e-4, no LR schedule, no early stopping.
- Loss: cross-entropy with class weights `n / (K * n_class)` computed on each training set (Byra rows included when Byra is added).
- Input: 224×224, ImageNet normalisation. Default training augmentation: horizontal flip, rotation ±10°, RandomResizedCrop scale 0.85–1.0, brightness/contrast ±5%, Gaussian blur (3 px) with p 0.2. No vertical flip. Validation/test: resize only.

| | ResNet-50 plain (`own3_resnet50`) | ResNet-50 full fine-tune (`fullft_resnet50`) | BiomedCLIP (`own3_biomedclip`, `bin2byra_biomedclip`) |
|---|---|---|---|
| Weights | timm `resnet50.a1_in1k` (23.5 M params) | same | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`, image tower only (ViT-B/16, 512-d output) |
| Classifier | dropout 0.3 + linear | same | dropout 0.3 + linear 512→3 |
| Batch size | 32 | 32 | 16 |
| Phase 1 (head only) | 5 epochs, lr 1e-3 | 5 epochs, lr 1e-3 | 5 epochs, lr 1e-3 |
| Phase 2 (fine-tune) | 20 epochs, lr 1e-4 | 40 epochs, lr 3e-5 | 20 epochs, lr 2e-5 |
| Unfrozen in phase 2 | last 40 of 161 tensors: end of layer3 block 6, all of layer4, classifier (15.8 M params) | all 161 tensors (whole network) | last 40 of 153 tensors: transformer blocks 9–11 (block 9 without its first LayerNorm weight), final LayerNorm, the image projection and the classifier (21.7 of 86.2 M params) |
| Loss | class-weighted CE | same | same |

So BiomedCLIP is **fine-tuned**, not frozen: frozen with a trained classifier for 5 epochs, then its last three transformer blocks are fine-tuned for 20 epochs at lr 2e-5.

## Variants

- **Stronger augmentation (`robust_aug: true`, `aug_resnet50`)** replaces the default training augmentation with: resample to 50–100% size and back (coarser speckle grain); with p 0.5 multiplicative speckle (Gamma noise, looks L 8–30); resize to 224; horizontal flip; rotation ±15°; RandomResizedCrop scale 0.6–1.0, aspect 0.8–1.25; brightness ±5%, contrast ±10%; Gaussian blur (3 px) with p 0.3. Test images: resize only.
- **Mixup/CutMix (`mixup: 0.4`, `mixup_resnet50`, `mixbyra_resnet50`)**: in both training phases, each batch is mixup or CutMix with probability 0.5 each. λ ~ Beta(0.4, 0.4); partner = random permutation of the batch. Mixup: x = λx + (1−λ)x_perm. CutMix: a box of side √(1−λ) × image side at a random centre (clipped at the border) is pasted from the partner, and λ is reset to the kept area. Loss = λ·CE(y) + (1−λ)·CE(y_perm), class-weighted.
- **Byra 2018 data (`data/own_drive/byra3.csv`)**: 55 patients, 550 frames (10 per patient), GE Vivid E9, biopsy fat % graded S0 <5%, S1 5–33%, S2 34–66%, S3 >66%; S3 merged into Moderate → Normal 17, Mild 20, Moderate 18 patients. Images are the cleaned Byra frames (ECG trace, markers and text removed).
  - **Extra training data (`extra_train_csv`, `byraextra_*`, `allcomb_*`, `mixbyra_*`, `bin2byra_*`)**: all 550 Byra frames are appended to every training set (each CV training fold, and the full development set in `--final`); never used for validation or testing. In binary runs Byra labels are relabelled the same way (grade > 0 → fatty).
  - **Pretraining (`byra3_pre_*` then `byrainit_*`, `allcomb_*`)**: `train.py --fit` on `byra3.csv` with the plain settings; `--fit` keeps its own 20% split of Byra, so it trained on 43 Byra patients (12 held out, unused) and saved the weights. The own-data run then loads those weights (`init:`), classifier included, instead of ImageNet, and trains with the normal two-phase schedule.
  - `allcomb_*` = robust_aug + Byra extra data + Byra pretraining.
- **Binary (`binary: true`, `own2_*`, `bin2byra_*`)**: Normal vs Mild+Moderate, relabelled after the external split (split unchanged). In `metrics.json` of binary runs the class "Mild" means fatty and "Moderate" is empty.
- **Learning curve (`train_frac`, `lc25/50/75`)**: each CV training fold keeps that share of its patients, sampled per grade; validation folds unchanged.
- **10-fold CV (`cv10_resnet50`)**, **40 epochs (`ep40_resnet50`)**: plain settings with that one change.
- **Balanced 11/11/11 (`bal11_*`)**: `metadata_bal11.csv` = 11 random patients per grade drawn from all 204 (seed 0), 33 patients / 57 images, with its own 20% split (25 dev / 8 held out, the held-out part never evaluated). **It did include external-test patients: 7 of its 25 development patients are among the 38 external patients.** This was a separate, discarded CV run; neither final model saw those patients in training, so the one-time external test is not affected.
- **Gazi only (`gazi_fullft_resnet50`)**: full fine-tune settings on G folders only, the same development/external split as the main runs (`split_from: results/own3_resnet50/splits.csv`) → 112 development / 24 external G patients. CV only; the external patients were not tested again.
- **190/14 (`lo14_fullft_resnet50`)**: full fine-tune settings, `external_frac 0.0667` (1/15 of the livers held out) → a fresh split, unrelated to the 38-patient one: 191 development / 13 held-out folders. CV on the development part, then one test on the held-out folders.

## Results

3 grades, 5-fold CV on 166 development patients. (`own_resnet50` and `own_biomedclip` are earlier 4-class-code runs, 0.550 and 0.554; `own_resnet50` used the local 160-patient split.)

| Run | Accuracy (95% CI) | Kappa (quadratic) | Normal-vs-fatty AUC |
|---|---|---|---|
| own3_resnet50 | 0.590 (0.52–0.66) | 0.25 | 0.65 |
| own3_biomedclip | 0.578 (0.50–0.64) | 0.27 | 0.63 |
| aug_resnet50 | 0.542 (0.47–0.61) | 0.21 | 0.62 |
| byraextra_resnet50 | 0.590 (0.51–0.66) | 0.19 | 0.68 |
| byrainit_resnet50 | 0.542 (0.46–0.61) | 0.26 | 0.64 |
| allcomb_resnet50 | 0.584 (0.51–0.65) | 0.21 | 0.63 |
| allcomb_biomedclip | 0.530 (0.45–0.60) | 0.08 | 0.63 |
| mixup_resnet50 | 0.530 (0.45–0.60) | 0.17 | 0.66 |
| mixbyra_resnet50 | 0.608 (0.53–0.67) | 0.19 | 0.66 |
| lc25 / lc50 / lc75 | 0.572 / 0.566 / 0.584 | 0.09 / 0.11 / 0.20 | |
| cv10_resnet50 | 0.566 | 0.25 | |
| ep40_resnet50 | 0.548 | 0.20 | |
| fullft_resnet50 | 0.602 | 0.26 | |
| own3_vits16 (ViT-S/16, ImageNet-21k) | 0.548 (0.47–0.63) | 0.19 | 0.67 |
| own3_vitb16 (ViT-B/16, ImageNet-21k) | 0.596 (0.52–0.66) | 0.17 | 0.63 |
| own3_deitb16 (DeiT-B/16, ImageNet-1k) | 0.608 (0.54–0.67) | 0.32 | 0.67 |
| own3_swint (Swin-T, ImageNet-1k) | 0.596 (0.52–0.66) | 0.26 | 0.71 |
| own3_dinov3b (DINOv3 ViT-B/16, self-supervised) | 0.572 (0.49–0.64) | 0.26 | 0.70 |
| own3_eva02b (EVA-02 B/14, MIM ImageNet-22k) | 0.476 (0.40–0.55) | 0.20 | 0.62 |
| own3_convnextv2b (ConvNeXt-V2 B, FCMAE + ImageNet-22k) | 0.524 (0.45–0.60) | 0.19 | 0.66 |
| own3_siglip2b (SigLIP 2 B/16, WebLI) | 0.530 (0.46–0.60) | 0.15 | 0.65 |
| own3_caformers36 (CAFormer-S36, ImageNet-22k) | 0.572 (0.50–0.64) | 0.27 | 0.69 |
| own3_mambaoutb (MambaOut-B, ImageNet-1k) | 0.584 (0.52–0.65) | 0.21 | 0.66 |
| fullft_eva02b | 0.506 (0.43–0.58) | 0.12 | 0.58 |
| fullft_convnextv2b | 0.608 (0.53–0.67) | 0.28 | 0.63 |
| fullft_siglip2b | 0.428 (0.36–0.50) | 0.12 | 0.63 |
| fullft_caformers36 | 0.633 (0.57–0.70) | 0.33 | 0.70 |
| fullft_mambaoutb | 0.590 (0.51–0.66) | 0.27 | 0.68 |
| bal11_resnet50 / bal11_biomedclip (25 patients) | 0.44 / 0.24 | 0.32 / −0.39 | |

Binary (Normal vs fatty), 5-fold CV on 166 development patients:

| Run | Accuracy (95% CI) | AUC | Sensitivity | Specificity |
|---|---|---|---|---|
| own2_resnet50 | 0.596 (0.52–0.67) | 0.65 | 0.73 | 0.48 |
| own2_biomedclip | 0.614 (0.54–0.69) | 0.65 | 0.59 | 0.64 |
| bin2byra_resnet50 | 0.584 (0.51–0.66) | 0.67 | 0.31 | 0.83 |
| bin2byra_biomedclip | 0.645 (0.57–0.72) | 0.67 | 0.68 | 0.61 |

External test, 38 patients, each model tested once (cluster job 1450):

| Model | Accuracy (95% CI) | Kappa (95% CI) | Normal-vs-fatty | Confusion matrix (rows true N/Mi/Mo) |
|---|---|---|---|---|
| (a) fullft_resnet50, 3 grades | 0.579 (0.42–0.71) | 0.22 (−0.08–0.48) | acc 0.63, AUC 0.59, sens 0.64, spec 0.63 | [[10,6,0],[7,12,1],[1,1,0]] |
| (b) bin2byra_biomedclip, binary | 0.579 (0.42–0.74) | | AUC 0.67, sens 0.27, spec 1.00 | [[16,0],[16,6]] |

By source, from the saved predictions (no retraining; accuracy / Normal-vs-fatty AUC):

| Run | G | A | M |
|---|---|---|---|
| fullft_resnet50 CV (112 / 41 / 13) | 0.64 / 0.67 | 0.44 / 0.53 | 0.77 / 0.77 |
| own3_resnet50 CV | 0.59 / 0.66 | 0.54 / 0.58 | 0.77 / 0.91 |
| bin2byra_biomedclip CV | 0.59 / 0.62 | 0.71 / 0.69 | 0.92 / 0.91 |
| fullft_resnet50 external (24 / 13 / 1) | 0.71 / 0.71 | 0.31 / 0.45 | 1 of 1 |
| bin2byra_biomedclip external | 0.58 / 0.71 | 0.54 / 0.57 | 1 of 1 |

M has 14 folders, almost all graded Mild, so its numbers mean little.

Gazi only and 190/14 (cluster job 1451, full fine-tune settings):

| Run | Patients | Accuracy (95% CI) | Kappa (95% CI) | Normal-vs-fatty AUC | Confusion matrix (rows true N/Mi/Mo) |
|---|---|---|---|---|---|
| gazi_fullft_resnet50, 5-fold CV | 112 G development | 0.64 (0.55–0.72) | 0.32 (0.14–0.48) | 0.65 | [[47,20,0],[16,25,0],[1,3,0]] |
| same G patients inside the mixed fullft_resnet50 CV | 112 | 0.64 | | 0.67 | |
| lo14_fullft_resnet50, 5-fold CV | 191 development | 0.55 (0.49–0.63) | 0.20 (0.07–0.32) | 0.63 | [[54,45,0],[29,52,1],[3,7,0]] |
| lo14_fullft_resnet50, held-out test (once) | 13 | 0.62 (0.31–0.85) | 0.42 (−0.02–0.76) | 0.70 | [[4,1,0],[3,4,0],[0,1,0]] |

Training on Gazi alone gives the same Gazi accuracy as training on all sources (0.64 both), so mixing machines is not what holds accuracy down; the A-series patients are harder in every run. The 190/14 setting held out 1/15 of the 186 livers, which came to 13 folders (191 development); its test interval spans 0.31–0.85, so it cannot separate this model from the 38-patient result.

### Other vision transformers

Five more transformers from timm, each trained exactly like `own3_biomedclip` (same split, folds, two-phase schedule, last 40 parameter tensors fine-tuned; only `model:` changes). Job 1452. Moderate patients found (of 9): ViT-S 0, ViT-B 0, DeiT-B 1, Swin-T 0, DINOv3 1. DeiT-B has the highest accuracy and kappa of all 3-grade runs, but every interval overlaps ResNet-50 and BiomedCLIP, so no backbone is clearly better.

### Recent backbones

Five recent timm backbones under the same protocol (job 1453). Moderate patients found (of 9): EVA-02 1, ConvNeXt-V2 1, SigLIP 2 1, CAFormer 2, MambaOut 0. None beats ResNet-50 or DeiT-B; EVA-02 is the weakest run of all. The shared protocol only fine-tunes the last 40 parameter tensors at 2e-5, which is a shallower slice of ConvNeXt-V2, CAFormer and EVA-02 (many small tensors per block) than of ResNet-50, and SigLIP 2 / EVA-02 expect CLIP-style normalisation while the loader uses ImageNet statistics, so these models may be under-tuned rather than worse.

The same five backbones were then fully fine-tuned with the `fullft_resnet50` settings (all layers, 40 epochs, lr 3e-5, batch 32; job 1454). ConvNeXt-V2 (0.524 → 0.608) and CAFormer-S36 (0.572 → 0.633, kappa 0.33 (0.18–0.47), AUC 0.70) gained clearly; CAFormer-S36 is the best 3-grade run so far, though its interval still overlaps ResNet-50 full fine-tune (0.602). MambaOut barely changed (0.590). The two image–text / masked-modelling ViTs got worse: SigLIP 2 dropped to 0.428 and called 33 patients Moderate (1 correct), EVA-02 stayed near chance; both would likely need layer-wise learning-rate decay and their own normalisation, which `train.py` does not have. Moderate found (of 9): EVA-02 0, ConvNeXt-V2 1, SigLIP 2 1, CAFormer 1, MambaOut 0.

## Grad-CAM

`src/gradcam.py configs/fullft_resnet50.yaml` on the final 3-grade model (a): the first image of the first 3 external patients of each grade (only 2 Moderate patients exist in the external set, so 8 images). Each PNG is the resized scan (224×224) beside its Grad-CAM overlay (last ResNet-50 block, predicted class); file name `true<grade>_pred<grade>_<patient code>.png`; `results/fullft_resnet50/final/gradcam/index.csv` lists file, patient code, source image, true and predicted grade. Nothing is drawn on the images; two scans show a tiny leftover depth-scale digit at the sector edge. The PNGs are not in git (patient images).

## Compute

KU AI HPC Cluster (Khulna University), Open OnDemand Job Composer + Slurm, partition `gpu`, one NVIDIA GeForce RTX 4090 (24 GB) per job (node08 for job 1450). Python 3.9, torch 2.8.0+cu128, timm 1.0.30, open_clip 4.3.0, scikit-learn 1.6.1 (1.10.0 locally). A 5-fold ResNet-50 CV run takes 1–5 minutes.
