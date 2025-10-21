# Glaucoma Detection Project - Workflow Diagram

## Complete Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    GLAUCOMA DETECTION & CLASSIFICATION                   │
│                         End-to-End Pipeline                              │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│ PHASE 1: DATA ACQUISITION & PREPROCESSING                               │
└─────────────────────────────────────────────────────────────────────────┘

    ┌─────────────────────┐         ┌─────────────────────┐
    │   SM-13 Dataset     │         │   Pahud Dataset     │
    │    (Kaggle)         │         │    (GitHub)         │
    │  Training Data      │         │  Cross-Validation   │
    └──────────┬──────────┘         └──────────┬──────────┘
               │                               │
               ├───────────────────────────────┤
               │                               │
               ▼                               ▼
    ┌─────────────────────┐         ┌─────────────────────┐
    │  Preprocessing      │         │  Preprocessing      │
    │  • Resize: 640×640  │         │  • Resize: 640×640  │
    │  • Normalize        │         │  • Normalize        │
    │  • Format: JPG      │         │  • Format: JPG      │
    └──────────┬──────────┘         └──────────┬──────────┘
               │                               │
               ▼                               │
    ┌─────────────────────┐                   │
    │  Dataset Split      │                   │
    │  • Train:  84%      │                   │
    │  • Val:     8%      │                   │
    │  • Test:    8%      │                   │
    │  (Stratified)       │                   │
    └──────────┬──────────┘                   │
               │                               │
               ▼                               ▼


┌─────────────────────────────────────────────────────────────────────────┐
│ PHASE 2: OBJECT DETECTION (RT-DETR v2)                                  │
└─────────────────────────────────────────────────────────────────────────┘

    ┌─────────────────────┐
    │  Training Set       │
    │  + Annotations      │
    └──────────┬──────────┘
               │
               ▼
    ┌─────────────────────────────────────┐
    │   Data Augmentation (Train Only)    │
    │   • Horizontal/Vertical Flip        │
    │   • Rotation (±15°)                 │
    │   • Scale (0.8-1.2)                 │
    │   • Color Jitter                    │
    │   • Gaussian Blur                   │
    │   • Mosaic                          │
    └──────────┬──────────────────────────┘
               │
               ▼
    ┌─────────────────────────────────────┐
    │       RT-DETR v2 Training           │
    │   ┌─────────────────────────────┐   │
    │   │  ResNet-50 Backbone         │   │
    │   │  (Pretrained on ImageNet)   │   │
    │   └──────────┬──────────────────┘   │
    │              │                       │
    │   ┌──────────▼──────────────────┐   │
    │   │  Hybrid Encoder             │   │
    │   │  (Transformer Layers)       │   │
    │   └──────────┬──────────────────┘   │
    │              │                       │
    │   ┌──────────▼──────────────────┐   │
    │   │  Detection Head             │   │
    │   │  (Bounding Box Prediction)  │   │
    │   └──────────┬──────────────────┘   │
    │              │                       │
    │   ┌──────────▼──────────────────┐   │
    │   │  Output:                    │   │
    │   │  • Optic Disc BBox          │   │
    │   │  • Optic Cup BBox           │   │
    │   │  • Confidence Scores        │   │
    │   └─────────────────────────────┘   │
    └──────────┬──────────────────────────┘
               │
               ▼
    ┌─────────────────────┐
    │  Validation Loop    │
    │  • mAP, mAP@50      │
    │  • Precision/Recall │
    └──────────┬──────────┘
               │
               ▼
    ┌─────────────────────┐
    │  Best Model         │
    │  Checkpoint         │
    └──────────┬──────────┘
               │


┌─────────────────────────────────────────────────────────────────────────┐
│ PHASE 3: FEATURE EXTRACTION & CLASSIFICATION (EfficientNet)             │
└─────────────────────────────────────────────────────────────────────────┘

    ┌─────────────────────┐
    │  Training Images    │
    └──────────┬──────────┘
               │
               ▼
    ┌─────────────────────────────────────┐
    │   RT-DETR v2 Inference              │
    │   (Detect & Crop ROI)               │
    └──────────┬──────────────────────────┘
               │
               ▼
    ┌─────────────────────────────────────┐
    │   Cropped Regions                   │
    │   (Optic Disc/Cup)                  │
    │   Resized to 300×300                │
    └──────────┬──────────────────────────┘
               │
               ▼
    ┌─────────────────────────────────────┐
    │   Data Augmentation (Train Only)    │
    │   • Horizontal/Vertical Flip        │
    │   • Rotation (±20°)                 │
    │   • Color Augmentation              │
    │   • Gaussian Noise/Blur             │
    │   • Cutout                          │
    │   • Mixup/CutMix                    │
    └──────────┬──────────────────────────┘
               │
               ▼
    ┌─────────────────────────────────────┐
    │    EfficientNet-B3 Training         │
    │   ┌─────────────────────────────┐   │
    │   │  EfficientNet-B3 Backbone   │   │
    │   │  (Pretrained on ImageNet)   │   │
    │   │  [Initially Frozen]         │   │
    │   └──────────┬──────────────────┘   │
    │              │                       │
    │   ┌──────────▼──────────────────┐   │
    │   │  Global Average Pooling     │   │
    │   └──────────┬──────────────────┘   │
    │              │                       │
    │   ┌──────────▼──────────────────┐   │
    │   │  Dropout (0.3)              │   │
    │   └──────────┬──────────────────┘   │
    │              │                       │
    │   ┌──────────▼──────────────────┐   │
    │   │  Classification Head        │   │
    │   │  (3 classes)                │   │
    │   └──────────┬──────────────────┘   │
    │              │                       │
    │   ┌──────────▼──────────────────┐   │
    │   │  Output:                    │   │
    │   │  • Normal                   │   │
    │   │  • Glaucoma                 │   │
    │   │  • Suspect                  │   │
    │   │  (+ Probabilities)          │   │
    │   └─────────────────────────────┘   │
    └──────────┬──────────────────────────┘
               │
               ▼
    ┌─────────────────────┐
    │  Validation Loop    │
    │  • Accuracy         │
    │  • F1 Score (macro) │
    │  • ROC AUC          │
    └──────────┬──────────┘
               │
               ▼
    ┌─────────────────────┐
    │  Best Model         │
    │  Checkpoint         │
    └──────────┬──────────┘
               │


┌─────────────────────────────────────────────────────────────────────────┐
│ PHASE 4: EVALUATION & TESTING                                           │
└─────────────────────────────────────────────────────────────────────────┘

    ┌─────────────────────┐         ┌─────────────────────┐
    │  Test Set (SM-13)   │         │  Pahud Dataset      │
    │  (8% held-out)      │         │  (Cross-Val)        │
    └──────────┬──────────┘         └──────────┬──────────┘
               │                               │
               ├───────────────────────────────┤
               │                               │
               ▼                               ▼
    ┌─────────────────────────────────────────────────────┐
    │         Complete Pipeline Inference                 │
    │  RT-DETR v2 (Detection) → EfficientNet (Class.)    │
    └──────────┬──────────────────────────────────────────┘
               │
               ▼
    ┌─────────────────────────────────────────────────────┐
    │              Evaluation Metrics                     │
    │  ┌───────────────────────────────────────────────┐  │
    │  │  Classification Metrics:                      │  │
    │  │  • Accuracy                                   │  │
    │  │  • Precision (macro)                          │  │
    │  │  • Recall (macro)                             │  │
    │  │  • F1 Score (macro & per-class)               │  │
    │  │  • ROC AUC (one-vs-rest)                      │  │
    │  │  • MCC (Matthews Correlation Coefficient)     │  │
    │  │  • Confusion Matrix                           │  │
    │  └───────────────────────────────────────────────┘  │
    │  ┌───────────────────────────────────────────────┐  │
    │  │  Detection Metrics:                           │  │
    │  │  • mAP (Mean Average Precision)               │  │
    │  │  • mAP@50, mAP@75                             │  │
    │  │  • Precision, Recall                          │  │
    │  └───────────────────────────────────────────────┘  │
    └──────────┬──────────────────────────────────────────┘
               │
               ▼
    ┌─────────────────────────────────────────────────────┐
    │              Results Comparison                     │
    │  ┌──────────────────┐   ┌──────────────────┐       │
    │  │  Test Set        │   │  Cross-Val       │       │
    │  │  Performance     │   │  Performance     │       │
    │  │  (SM-13)         │   │  (Pahud)         │       │
    │  └──────────────────┘   └──────────────────┘       │
    │                                                     │
    │  → Assess Generalization                           │
    │  → Identify Overfitting                            │
    │  → Real-world Applicability                        │
    └─────────────────────────────────────────────────────┘


┌─────────────────────────────────────────────────────────────────────────┐
│ PHASE 5: MODEL INTERPRETABILITY & VISUALIZATION                         │
└─────────────────────────────────────────────────────────────────────────┘

    ┌─────────────────────────────────────────────────────┐
    │            Trained EfficientNet Model               │
    └──────────┬──────────────────────────────────────────┘
               │
               ├───────────────┬────────────────┬─────────────────┐
               │               │                │                 │
               ▼               ▼                ▼                 ▼
    ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
    │   Grad-CAM   │  │     SHAP     │  │    t-SNE     │  │     UMAP     │
    └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘
           │                 │                 │                 │
           ▼                 ▼                 ▼                 ▼
    ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
    │  Heatmaps    │  │  Feature     │  │  2D          │  │  2D          │
    │  Overlay on  │  │  Importance  │  │  Embeddings  │  │  Embeddings  │
    │  Fundus      │  │  Analysis    │  │  (30-50D)    │  │  (15-20D)    │
    │  Images      │  │              │  │              │  │              │
    └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘
           │                 │                 │                 │
           └─────────────────┴─────────────────┴─────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────┐
                    │  Interpretability Visualizations│
                    │  • Where model looks           │
                    │  • What features matter        │
                    │  • Class separability          │
                    └─────────────────────────────────┘


┌─────────────────────────────────────────────────────────────────────────┐
│ FINAL OUTPUT: PUBLICATION-READY RESULTS                                 │
└─────────────────────────────────────────────────────────────────────────┘

    ┌─────────────────────────────────────────────────────┐
    │              Generated Artifacts                     │
    │                                                      │
    │  📊 Metrics Reports                                  │
    │     • JSON, CSV formats                             │
    │     • Per-class performance                         │
    │     • Confusion matrices                            │
    │                                                      │
    │  📈 Visualizations                                   │
    │     • ROC curves                                    │
    │     • Precision-Recall curves                       │
    │     • Grad-CAM heatmaps                             │
    │     • SHAP explanations                             │
    │     • t-SNE/UMAP plots                              │
    │                                                      │
    │  💾 Model Checkpoints                                │
    │     • RT-DETR v2 weights (.pth)                     │
    │     • EfficientNet weights (.pth)                   │
    │     • Optimizer states                              │
    │                                                      │
    │  📝 Logs & Tracking                                  │
    │     • Weights & Biases dashboard                    │
    │     • TensorBoard logs                              │
    │     • Training histories                            │
    │                                                      │
    │  📄 Documentation                                    │
    │     • Experiment reports                            │
    │     • Performance comparisons                       │
    │     • Reproducibility information                   │
    └─────────────────────────────────────────────────────┘
```

## Key Performance Indicators (KPIs)

### Detection Phase (RT-DETR v2)
- **Target mAP**: > 85%
- **Target mAP@50**: > 90%
- **Inference Speed**: 30-50 FPS

### Classification Phase (EfficientNet)
- **Target Accuracy**: > 90%
- **Target F1 Score (macro)**: > 88%
- **Target ROC AUC**: > 0.95

### Generalization (Cross-validation)
- **Acceptable Drop**: < 10% on Pahud dataset
- **Robustness**: Consistent performance across datasets

## Timeline Overview

```
Week 1-2:  Data Preparation ✅
Week 3-4:  RT-DETR v2 Implementation & Training
Week 5-6:  EfficientNet Implementation & Training
Week 7-8:  Evaluation & Interpretability
Week 9-10: Analysis & Documentation
```

## Success Criteria

✅ **Technical Success**
- Model trained and validated
- Metrics meet or exceed baselines
- Cross-validation successful

✅ **Scientific Success**
- Results reproducible
- Model interpretable
- Generalization demonstrated

✅ **Publication Success**
- Clear methodology
- Comprehensive evaluation
- Comparative analysis
