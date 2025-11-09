# Multi-Feature Ensemble System - Architecture & Implementation Plan

## Project Goal

Build an ensemble system that:
1. Extracts features from multiple deep learning architectures (EfficientNet, ResNet, MobileNetV2, etc.)
2. Combines all features into a unified feature vector
3. Trains multiple classical machine learning classifiers on the combined features
4. Averages predictions from all classifiers for final output

---

## Phase 1: Feature Extraction from Multiple Models

### 1.1 Models to Extract Features From

**Selected Models:**

1. **MobileNetV2** (Baseline)
   - Model: `timm/mobilenetv2_100`
   - Feature Dimension: 1,280
   - Why: Efficient, proven baseline

2. **EfficientNet-B0**
   - Model: `timm/efficientnet_b0`
   - Feature Dimension: 1,280
   - Why: Good efficiency/performance balance

3. **EfficientNet-B3**
   - Model: `timm/efficientnet_b3`
   - Feature Dimension: 1,536
   - Why: Higher capacity variant

4. **ResNet-18**
   - Model: `timm/resnet18`
   - Feature Dimension: 512
   - Why: Standard architecture

5. **ResNet-50**
   - Model: `timm/resnet50`
   - Feature Dimension: 2,048
   - Why: Strong feature representation

6. **DenseNet-121**
   - Model: `timm/densenet121`
   - Feature Dimension: 1,024
   - Why: Dense connections, different architecture

**Total Combined Feature Dimension:** ~7,680 dimensions

### 1.2 Feature Extraction Process

**For Each Model:**
- Load pretrained model (ImageNet weights)
- Remove classifier head (keep features only)
- Freeze all weights (no fine-tuning)
- Extract features for all splits:
  - `training/` → `features/{model_name}/training_X.npy`
  - `testing/` → `features/{model_name}/testing_X.npy`
  - `external/` → `features/{model_name}/external_X.npy` (if created later)

**Preprocessing:**
- Resize: 224×224 pixels
- Normalization: ImageNet stats (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
- Same preprocessing for all models

**Output Structure:**
```
Project-2/features/
├── mobilenetv2/
│   ├── training_X.npy
│   ├── training_y.npy
│   ├── testing_X.npy
│   └── testing_y.npy
├── efficientnet_b0/
│   └── [same structure]
├── efficientnet_b3/
│   └── [same structure]
├── resnet18/
│   └── [same structure]
├── resnet50/
│   └── [same structure]
└── densenet121/
    └── [same structure]
```

### 1.3 Implementation Details

**Script:** `extract_multi_model_features.py`

**Key Functions:**
- `create_model(model_name)` - Initialize model without classifier
- `extract_features(model, dataloader, split_name)` - Extract features for a split
- `save_features(features, labels, model_name, split_name)` - Save as .npy files

**Processing Order:**
1. Process all models for `training/` split
2. Process all models for `testing/` split
3. Process all models for `external/` split (if exists)

**Estimated Time:** 2-4 hours (depends on hardware)

---

## Phase 2: Feature Combination

### 2.1 Combination Strategy

**Method:** Horizontal Concatenation (axis=1) with optional advanced fusion

**Process:**
1. Load features from all models for each split
2. Verify same number of samples across models
3. Concatenate features horizontally
4. Save combined features
5. (Optional) Append handcrafted descriptors (e.g., GLCM texture, intensity histograms) computed per image
6. (Optional) Run dimensionality control experiments (PCA/CCA on validation copy) to study backbone contributions

**Example:**
- MobileNetV2: [N, 1280]
- EfficientNet-B0: [N, 1280]
- EfficientNet-B3: [N, 1536]
- ResNet-18: [N, 512]
- ResNet-50: [N, 2048]
- DenseNet-121: [N, 1024]
- **Combined:** [N, 7680]

### 2.2 Output Structure

```
Project-2/features/
└── combined/
    ├── training_X.npy      (shape: [N_train, 7680])
    ├── training_y.npy      (shape: [N_train])
    ├── testing_X.npy       (shape: [N_test, 7680])
    └── testing_y.npy       (shape: [N_test])
```

### 2.3 Implementation Details

**Script:** `combine_features.py`

**Key Functions:**
- `load_all_model_features(split_name)` - Load features from all models
- `concatenate_features(feature_list)` - Horizontal concatenation
- `save_combined_features(combined_features, labels, split_name)` - Save combined features

**Validation:**
- Check feature alignment (same samples, same order)
- Verify no NaN or infinite values
- Log feature dimension breakdown
- Generate per-backbone variance / mutual-information report for documentation

### 2.4 Differentiators vs Recent Work
- Multi-backbone fusion across six CNN families plus optional handcrafted statistics
- Optional mutual-information weighting to emphasise the most informative feature slices
- Persist `fusion_metadata.json` documenting slice offsets, feature dims, and any transforms applied
- Record runtime and memory footprint per concat step to demonstrate laptop feasibility

---

## Phase 3: Multi-Classifier Training

### 3.1 Classifiers to Train

1. **Logistic Regression**
   - Solver: L-BFGS
   - Hyperparameters: C ∈ {0.1, 1, 10, 100}
   - Why: Fast, interpretable

2. **Linear SVM (SGD)**
   - Implementation: SGDClassifier (hinge loss) with early stopping
   - Hyperparameters: α ∈ {1e-4, 5e-4}
   - Why: Linear boundary with fast convergence on large feature sets

3. **RBF SVM**
   - Preprocessing: PCA (1,500 comps) + StandardScaler
   - Hyperparameters: C ∈ {1, 10}, gamma ∈ {'scale', 0.001}
   - Why: Non-linear patterns

4. **Random Forest**
   - Hyperparameters: n_estimators ∈ {100, 200}, max_depth ∈ {10, 20, None}
   - Why: Ensemble of trees

5. **XGBoost** (Optional)
   - Hyperparameters: learning_rate, max_depth, n_estimators
   - Why: Gradient boosting

### 3.2 Training Process

**For Each Classifier:**
1. Load combined features for training/testing
2. (SVMs only) Apply PCA reduction to 1,500 components before scaling
3. Standardize features (fit scaler on training only) and persist scaler statistics (`scaler_mean.npy`, `scaler_var.npy`)
4. Hyperparameter tuning (5-fold CV by default; runtime-sensitive runs—e.g., laptop XGBoost—use the CLI flag `--cv-splits 3` to keep wall-clock manageable)
5. Train best model on full training set
6. Apply calibration (temperature scaling / Platt) using a held-out validation fold
7. Evaluate on testing set & external set
8. Save trained classifier, scaler, and calibration parameters
9. Log training wall-clock runtime and peak memory (PowerShell `Measure-Command`, `psutil`, or `torch.utils.benchmark`)
10. Capture class imbalance strategy (class weights / stratified resampling) in training log

**Output Structure:**
```
Project-2/experiments/models/ensemble/
├── logistic_regression.pkl
├── svm_linear.pkl
├── svm_rbf.pkl
├── random_forest.pkl
├── xgboost.pkl (optional)
└── feature_scaler.pkl
```

### 3.3 Implementation Details

**Script:** `train_ensemble_classifiers.py`

**Key Functions:**
- `load_combined_features()` - Load training/testing combined features
- `train_classifier(classifier_name, X_train, y_train)` - Train with hyperparameter tuning
- `evaluate_classifier(classifier, X_test, y_test)` - Evaluate performance
- `save_classifiers()` - Save all trained models
- `calibrate_classifier()` - Fit temperature scaling/Platt parameters
- `profile_training()` - Record runtime and memory usage
- `log_class_weights()` - Persist imbalance handling metadata

**Evaluation Metrics:**
- Accuracy
- Macro-F1, Micro-F1
- Per-class F1, Precision, Recall
- ROC-AUC
- Confusion Matrix
- Log-loss
- Expected Calibration Error (ECE), Maximum Calibration Error (MCE), Brier score

---

## Phase 4: Ensemble Prediction System

### 4.1 Prediction Strategy

**Method:** Average Probabilities from All Classifiers

**Process:**
1. Load all trained classifiers
2. Load feature scaler and calibration parameters
3. For each input:
   - Extract features from all models
   - Combine features
   - Scale features
   - Get predictions from all classifiers
   - Apply calibrated probabilities
   - Average probabilities (soft vote) or apply learned weights from validation performance
   - Compute uncertainty statistics (entropy, variance, agreement ratio)
   - Return ensemble prediction and diagnostics

### 4.2 Implementation Details

**Script:** `ensemble_predictor.py`

**Key Class:** `EnsemblePredictor`

**Methods:**
- `load_models()` - Load all classifiers and scaler
- `predict_ensemble(features)` - Get ensemble prediction
- `predict_batch(features_batch)` - Batch prediction
- `evaluate_split(split)` - Loads stored combined features (training/testing/external) and logs accuracy, macro/micro-F1, ROC-AUC, log-loss, ECE, entropy, variance, and agreement; calibration split evaluation requires persisting its combined features separately.

**Phase 4 Summary (13 Nov 2025):**
- `training`: accuracy = 1.0000, macro-F1 = 1.0000, log-loss ≈ 0.007, ECE ≈ 0.0070.
- `calibration`: accuracy = 1.0000, macro-F1 = 1.0000, log-loss ≈ 0.010, ECE ≈ 0.0099 (saved to `features/combined/calibration_*.npy` via updated Phase 3 pipeline).
- `testing`: accuracy = 1.0000, macro-F1 = 1.0000, log-loss ≈ 0.014, ECE ≈ 0.0133.
- `external`: accuracy ≈ 0.9712, macro-F1 ≈ 0.9661, ROC-AUC ≈ 0.9965, ECE ≈ 0.0074.

**Output Format:**
```python
{
    'prediction': int,  # Class index
    'confidence': float,  # Confidence score
    'probabilities': np.array,  # Per-class probabilities (post-calibration)
    'individual_predictions': list,  # Predictions from each classifier
    'individual_probabilities': list,  # Probabilities from each classifier
    'weights': np.array,  # Optional learned weights per classifier
    'uncertainty': {
        'entropy': float,
        'variance': float,
        'spread': np.array  # classifier-wise deviation
    }
}
```

---

## Phase 5: Evaluation and Comparison

### 5.1 Evaluation Metrics

**Individual Classifier Performance:**
- Test accuracy/F1
- Per-class metrics
- Training time
- Inference speed
- Calibration metrics (ECE, MCE, Brier score)
- Uncertainty statistics

**Ensemble Performance:**
- Test accuracy/F1 (should be best)
- Per-class metrics
- Improvement over best individual classifier
- Inference speed (all classifiers)
- Calibration quality (post temperature scaling)
- Uncertainty overview (entropy, variance)
- External split performance (required)

### 5.2 Comparison Analysis

**Baseline Comparison:**
- Current single-model approach (MobileNetV2 + LR)
- Individual classifiers on combined features
- Ensemble (averaged predictions)
- Recent literature baselines (documented in `reports/literature_gap_summary.md`)

**Expected Outcomes:**
- Ensemble should outperform individual classifiers
- Target: 97%+ accuracy (if feasible)
- Better generalization
- Improved calibration and reliability
- Reduced generalization gap between internal and external splits

### 5.3 Implementation Details

**Script:** `evaluate_ensemble.py`

**Responsibilities:**
- Load Phase 3 classifier metrics (`phase3_metrics.json`) and Phase 4 ensemble metrics (`phase4_ensemble_metrics.json`).
- Merge per-split results into unified tables covering accuracy, macro-F1, log loss, ECE, ROC-AUC, and (for the ensemble) uncertainty statistics.
- Highlight the best-performing model per metric to support narrative discussion.
- Persist CSV summaries per split (`phase5_<split>_summary.csv`) and an aggregate JSON manifest (`phase5_summary.json`).

**Outputs (13 Nov 2025 run):**
- `phase5_training_summary.csv` (ensemble only, accuracy = 1.000, log-loss ≈ 0.007, ECE ≈ 0.0070).
- `phase5_calibration_summary.csv` (logistic regression & ensemble both 1.000 accuracy; SVM-RBF lowest log-loss ≈ 0.0064; XGBoost best ECE ≈ 0.0026).
- `phase5_testing_summary.csv` (logistic regression & ensemble tie at 1.000 accuracy; SVM-RBF lowest log-loss ≈ 0.0077; XGBoost best ECE ≈ 0.0015).
- `phase5_external_summary.csv` (logistic regression highest accuracy ≈ 0.973; ensemble best log-loss ≈ 0.145 and ECE ≈ 0.0074).
- `phase5_summary.json` consolidating the above tables for downstream reporting.

### 5.4 Phase 7 Reporting Assets

- `tables/phase7_split_leaders.csv`: best-performing model for each metric/split (e.g., logistic regression maximises external accuracy at 0.973, ensemble minimises external log-loss at ≈0.145 and ECE at ≈0.0074, SVM-RBF yields the lowest testing log-loss ≈0.0077).
- `tables/phase7_ensemble_metrics.csv`: ensemble-only snapshot summarising accuracy (≥0.971), macro-F1, log-loss, calibration error, and uncertainty metrics (entropy, probability variance, agreement) across training, calibration, testing, and external splits.

### 5.4 Literature Benchmarks to Surpass

| Dataset | Paper / Identifier | Reported Metrics | Observed Gaps | Our Differentiator |
|---------|-------------------|------------------|---------------|--------------------|
| Kaggle Brain MRI 4-Class | “Ensembling MobileNetV2 and DenseNet121 with Soft Voting” (arXiv:2508.06891, 2025) | Acc 91.7%, no external split | Only 2 backbones, no feature fusion, no calibration/explainability | Six-backbone fusion, calibrated ensemble, Grad-CAM++/SHAP, external evaluation |
| Kaggle Brain MRI 4-Class | “Dual ViT Feature Fusion with Classical Ensemble” (arXiv:2506.12363, 2025) | Acc 93–94%, ViT-only | Limited augmentation, no efficiency profiling, small validation | Heterogeneous CNN mix, runtime profiling, uncertainty reporting, larger data coverage |
| BraTS subset + Kaggle | “Hierarchical Deep Feature Fusion and Ensemble Learning” (Mathematics, 2023) | Acc 95.6%, cross-val only | No held-out external data, limited calibration, no reproducibility artifacts | Stratified train/test/external splits, calibration pipeline, reproducibility manifest |
| Kaggle Brain MRI 4-Class | “Lightweight Brain Tumor Classification via MobileNet Blending” (arXiv:2508.18294, 2025) | Acc 94.2%, soft vote | Focus on MobileNet family only, no handcrafted features, no uncertainty | Multi-family fusion + optional handcrafted stats, uncertainty metrics, domain adaptation hooks |

---

## Phase 6: Integration and Deployment

### 6.1 Integration with Existing Pipeline

**Update Existing Scripts:**
- Wrap the ensemble in a reusable service (`utils/phase6_inference_utils.py`) with `predict_one` / `predict_batch` APIs.
- Serve the ensemble through a lightweight FastAPI interface (`src/api.py`) that accepts combined feature vectors and responds with probabilities/uncertainty.
- Export CSV/JSON comparison artefacts from Phase 5 into a dedicated `tables/` directory for manuscript integration.
- Modify `working_predictor.py` (or downstream consumer) to load the `EnsembleService`.
- Update backend `main.py` to use ensemble
- Update Gradio app if needed
- Add Grad-CAM++ / SHAP visualization hooks and expose via API/UI
- Surface calibration + uncertainty metadata in API responses
- Maintain `docs/literature_gap_summary.md` comparing against recent papers

**Backward Compatibility:**
- Keep single-model approach available
- Add flag to switch between single/ensemble
- Ensure existing functionality still works

### 6.2 Deployment Considerations

**Model Size:**
- Ensemble models: ~50-100MB
- Combined features: Not needed at inference
- Total deployment size: Manageable

**Inference Speed:**
- Feature extraction: ~100-200ms (all models)
- Classification: ~10-20ms (all classifiers)
- Total: ~150-250ms per image (acceptable)

**Optimization Options:**
- Cache feature extractors
- Parallel feature extraction
- Batch processing support
- Quantize / ONNX-export classifiers for CPU-friendly deployment
- Provide configuration presets for laptop vs workstation setups

### 6.3 Reproducibility & Audit Trail

- Generate `experiments/results/run_manifest.json` via `generate_run_manifest.py`, capturing dependency versions and MD5 fingerprints for combined features and trained models (optional `--notes`, `--extra` paths).
- Maintain `data_integrity_report.json` with MD5 digests for training/testing/external splits
- Provide PowerShell/bash scripts for deterministic re-runs on laptop hardware
- Document monitored metrics (accuracy, calibration, runtime, uncertainty) in `reports/ensemble_summary.md`
- Package explainability artifacts (Grad-CAM++, SHAP) for clinician review
- Archive external-validation findings and domain-adaptation notes in `reports/external_validation.md`
- Track literature comparisons (dataset, metrics, hardware footprint) in a structured table

### 6.4 User Interface & Deployment Hooks

- Static frontend scaffold under `frontend/` (HTML/CSS/JS) enabling MRI image or feature vector upload; wired to `/api/predict`.
- By default the frontend posts to the FastAPI backend that wraps `EnsembleService`; responses include class prediction, per-class probabilities, entropy, variance, and agreement.
- Future work: integrate Grad-CAM++ overlays, patient metadata forms, and authentication for clinician workflows.

---

## File Structure

```
Project-2/
├── datasets/
│   ├── training/          ✅ (17,865 images)
│   │   ├── glioma/
│   │   ├── meningioma/
│   │   ├── notumor/
│   │   └── pituitary/
│   └── testing/           ✅ (2,311 images)
│       ├── glioma/
│       ├── meningioma/
│       ├── notumor/
│       └── pituitary/
│
├── features/              (to be created)
│   ├── mobilenetv2/
│   ├── efficientnet_b0/
│   ├── efficientnet_b3/
│   ├── resnet18/
│   ├── resnet50/
│   ├── densenet121/
│   └── combined/
│
├── experiments/
│   └── models/
│       └── ensemble/
│
└── src/                   (to be created)
    ├── extract_multi_model_features.py
    ├── combine_features.py
    ├── train_ensemble_classifiers.py
    ├── ensemble_predictor.py
    ├── evaluate_ensemble.py
    └── run_ensemble_pipeline.py
```

---

## Implementation Timeline

### Step 1: Feature Extraction (2-4 hours)
- Create `extract_multi_model_features.py`
- Extract features from all 6 models
- Process training and testing splits
- Validate feature extraction

### Step 2: Feature Combination (30 minutes)
- Create `combine_features.py`
- Combine features from all models
- Validate combined features
- Save combined features

### Step 3: Classifier Training (1-2 hours)
- Create `train_ensemble_classifiers.py`
- Train all 5 classifiers
- Hyperparameter tuning
- Save trained models

### Step 4: Ensemble System (1 hour)
- Create `ensemble_predictor.py`
- Implement ensemble prediction
- Test on sample data
- Validate predictions

### Step 5: Evaluation (1-2 hours)
- Create `evaluate_ensemble.py`
- Evaluate all classifiers
- Evaluate ensemble
- Generate comparison report

### Step 6: Integration (1-2 hours)
- Update existing code
- Test integration
- Update documentation

**Total Estimated Time:** 6-12 hours

---

## Success Criteria

**Minimum Success:**
- All features extracted successfully
- All classifiers train successfully
- Ensemble accuracy > 96.2% (current baseline)
- Ensemble outperforms best individual classifier

**Target Success:**
- Ensemble accuracy > 97%
- Significant improvement on external validation (if available)
- Maintained inference speed (<300ms)
- Complete evaluation report

---

## Risk Mitigation

1. **Feature Dimension Explosion**
   - Risk: Combined features too large (>10K dims)
   - Mitigation: Use PCA or feature selection if needed

2. **Overfitting Risk**
   - Risk: Too many features → overfitting
   - Mitigation: Regularization, cross-validation, early stopping

3. **Computational Cost**
   - Risk: Long training/inference time
   - Mitigation: Optimize batch sizes, use GPU if available, apply PCA + SGD-based linear SVM to keep CV runtime under laptop limits

4. **Memory Issues**
   - Risk: Out of memory during feature extraction
   - Mitigation: Process in batches, clear cache between models

---

## Technical Specifications

### Model Configurations

| Model | Architecture | Feature Dim | Pretrained | Input Size |
|-------|-------------|-------------|------------|------------|
| MobileNetV2 | MobileNetV2-100 | 1,280 | ImageNet | 224×224 |
| EfficientNet-B0 | EfficientNet-B0 | 1,280 | ImageNet | 224×224 |
| EfficientNet-B3 | EfficientNet-B3 | 1,536 | ImageNet | 224×224 |
| ResNet-18 | ResNet-18 | 512 | ImageNet | 224×224 |
| ResNet-50 | ResNet-50 | 2,048 | ImageNet | 224×224 |
| DenseNet-121 | DenseNet-121 | 1,024 | ImageNet | 224×224 |

### Classifier Configurations

| Classifier | Type | Hyperparameter Search | Regularization |
|------------|------|----------------------|----------------|
| Logistic Regression | Linear | C: [0.1, 1, 10, 100] | L2 |
| Linear SVM | Linear | C: [0.1, 1, 10] | L2 |
| RBF SVM | Non-linear | C: [0.1, 1, 10], gamma: ['scale', 'auto', 0.001, 0.01] | L2 |
| Random Forest | Tree-based | n_estimators: [100, 200], max_depth: [10, 20, None] | Tree depth |
| XGBoost | Gradient Boosting | learning_rate, max_depth, n_estimators | L1/L2; default 5-fold, `--cv-splits 3` when runtime constrained |

### Data Flow

```
Raw Images
    ↓
[Preprocessing: Resize + Normalize]
    ↓
[6 Feature Extractors in Parallel]
    ↓
[Feature Concatenation]
    ↓
[Feature Standardization]
    ↓
[5 Classifiers in Parallel]
    ↓
[Probability Averaging]
    ↓
Final Prediction
```

---

## Next Steps

1. ✅ Review and approve this plan
2. ⏳ Confirm model and classifier selections
3. ⏳ Set up development environment
4. ⏳ Begin Phase 1 implementation (feature extraction)

**Questions to Consider:**
- Which models to prioritize?
- Any specific classifiers to include/exclude?
- Performance targets?
- Timeline constraints?

---

## Notes

- All feature extractors use frozen ImageNet weights (no fine-tuning)
- Feature extraction is done once and saved for reuse
- Classifiers are trained on combined features, not individual model features
- Ensemble prediction averages probabilities, not hard predictions
- All models use same preprocessing pipeline for consistency

