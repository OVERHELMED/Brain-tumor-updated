# Research Materials — Multi-Feature Brain MRI Ensemble

## 1. Project Overview
- **Objective:** Build a reproducible ensemble system that fuses features from six pretrained CNN backbones and trains calibrated classical classifiers for brain tumor MRI classification (glioma, meningioma, pituitary, no tumor).
- **Pipeline Phases:**
  1. Feature extraction (frozen ImageNet weights; MobileNetV2, EfficientNet-B0/B3, ResNet-18/50, DenseNet-121)
  2. Feature combination (horizontal concatenation, optional handcrafted stats, fusion metadata)
  3. Multi-classifier training (Logistic Regression, Linear/RBF SVM, Random Forest, optional XGBoost) with calibration and runtime profiling
  4. Ensemble prediction (probability averaging with optional learned weights, uncertainty reporting)
  5. Evaluation & comparison (calibration, uncertainty, internal vs external splits, literature benchmarking)
  6. Integration & deployment (API/Gradio updates, explainability endpoints, reproducibility manifests)

## 2. Dataset & Splits
- **Training:** 17,865 MRI slices (balanced across four classes)
- **Testing:** 2,311 MRI slices
- **External:** 3,160 MRI slices (independent hold-out for generalization)
- **Integrity:** MD5 hashing for deduplication; deterministic random seeds; documented class distributions.

## 3. Key Differentiators (vs. recent literature)
- Six-backbone feature fusion with optional handcrafted descriptors
- Classical ensemble with calibration (temperature/Platt) and uncertainty metrics (entropy, variance)
- External validation set mandatory in evaluation pipeline
- Runtime & memory profiling tailored for standard laptop hardware
- Grad-CAM++ & SHAP explainability artifacts integrated into backend/UI
- Reproducibility package: `run_manifest.json`, `data_integrity_report.json`, deterministic scripts, literature comparison tracker

## 4. Planned Outputs
- `features/<model_name>/*.npy` for each backbone & split
- `features/combined/*.npy` for concatenated features (+ metadata JSON)
- `experiments/models/ensemble/*.pkl` for trained classifiers and scaler/calibration params
- Evaluation artifacts: confusion matrices, ROC curves, calibration plots, uncertainty histograms, runtime logs
- Documentation: `ensemble_summary.md`, `external_validation.md`, `literature_gap_summary.md`

## 5. Literature Benchmarks to Surpass

| Dataset | Paper / Identifier | Link | Reported Metrics | Observed Gaps | Our Differentiator |
|---------|-------------------|------|------------------|---------------|--------------------|
| Kaggle Brain MRI 4-Class | Ensembling MobileNetV2 and DenseNet121 with Soft Voting (arXiv:2508.06891, 2025) | https://arxiv.org/abs/2508.06891 | Acc 91.7%, no external split | Two backbones only, no feature fusion, no calibration or explainability | Six-backbone fusion, calibrated ensemble, Grad-CAM++/SHAP, mandatory external evaluation |
| Kaggle Brain MRI 4-Class | Dual ViT Feature Fusion with Classical Ensemble (arXiv:2506.12363, 2025) | https://arxiv.org/abs/2506.12363 | Acc 93–94%, ViT-only | Limited augmentation, no efficiency profiling, small validation | Heterogeneous CNN mix, runtime profiling, uncertainty reporting, wider data coverage |
| BraTS subset + Kaggle | Hierarchical Deep Feature Fusion and Ensemble Learning (Mathematics, 2023) | https://www.mdpi.com/article/10.3390/math11102377 | Acc 95.6% (cross-val) | No held-out external data, limited calibration, sparse reproducibility artifacts | Stratified train/test/external splits, calibration pipeline, reproducibility manifest |
| Kaggle Brain MRI 4-Class | Lightweight Brain Tumor Classification via MobileNet Blending (arXiv:2508.18294, 2025) | https://arxiv.org/abs/2508.18294 | Acc 94.2%, soft vote | MobileNet-only ensemble, no handcrafted features, no uncertainty | Multi-family fusion + optional handcrafted stats, uncertainty metrics, domain adaptation hooks |

## 6. Planned Publications & Reporting
- Draft a research manuscript highlighting:
  - Ensemble architecture and calibration strategy
  - External validation performance and uncertainty analysis
  - Efficiency benchmarks (feature extraction + inference latency) on consumer hardware
  - Explainability case studies (Grad-CAM++, SHAP)
  - Comparison table versus the benchmarks above
- Prepare auxiliary materials: slide deck, Gradio demo, reproducibility appendix.
