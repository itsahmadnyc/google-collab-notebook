# Glaucoma Detection and Classification Project

## Overview
This project implements a comprehensive glaucoma detection and classification system using deep learning. It combines **RT-DETR v2** for object detection (optic disc/cup localization) and **EfficientNet** for multi-class classification (Normal, Glaucoma, Suspect).

## Project Architecture

```
Dataset (SM-13) → Preprocessing → RT-DETR v2 (Detection) → EfficientNet (Classification) → Evaluation
                                                                                           ↓
                                                                            Cross-Validation (Pahud)
```

## Features
- **Object Detection**: RT-DETR v2 for optic disc/cup localization
- **Multi-Class Classification**: EfficientNet (Normal, Glaucoma, Suspect)
- **Robust Evaluation**: Multiple metrics (Accuracy, F1, Precision, Recall, ROC AUC, MCC, Macro Avg)
- **Cross-Dataset Validation**: Generalization testing on Pahud/ProfMKD dataset
- **Model Interpretability**: Grad-CAM, SHAP, t-SNE/UMAP visualizations

## Dataset Information

### Primary Dataset (SM-13)
- **Source**: [Kaggle - Multichannel Glaucoma Benchmark](https://www.kaggle.com/datasets/deathtrooper/multichannel-glaucoma-benchmark-dataset)
- **Split**: 84% Training, 8% Validation, 8% Testing

### Cross-Validation Dataset (Pahud/ProfMKD)
- **Source**: [GitHub - Glaucoma Dataset](https://github.com/ProfMKD/Glaucoma-dataset)
- **Purpose**: Independent validation for generalization testing

## Installation

### Prerequisites
- Python 3.8 or 3.9
- CUDA-capable GPU (recommended)
- 16GB+ RAM

### Setup Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

## Project Structure

```
Ai Models/
├── config/
│   ├── detection_config.yaml      # RT-DETR v2 configuration
│   ├── classification_config.yaml  # EfficientNet configuration
│   └── training_config.yaml        # Training hyperparameters
├── data/
│   ├── raw/                        # Raw datasets
│   ├── processed/                  # Preprocessed images
│   └── annotations/                # Bounding box annotations
├── src/
│   ├── data/
│   │   ├── download.py             # Dataset download utilities
│   │   ├── preprocessing.py        # Image preprocessing
│   │   └── dataset.py              # PyTorch Dataset classes
│   ├── models/
│   │   ├── rtdetr.py              # RT-DETR v2 wrapper
│   │   ├── efficientnet.py        # EfficientNet classifier
│   │   └── pipeline.py            # End-to-end pipeline
│   ├── training/
│   │   ├── train_detector.py      # Detection training
│   │   ├── train_classifier.py    # Classification training
│   │   └── augmentation.py        # Data augmentation
│   ├── evaluation/
│   │   ├── metrics.py             # Evaluation metrics
│   │   └── cross_validation.py    # Cross-dataset validation
│   └── visualization/
│       ├── gradcam.py             # Grad-CAM implementation
│       ├── shap_analysis.py       # SHAP explanations
│       └── embedding_viz.py       # t-SNE/UMAP visualization
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_results_analysis.ipynb
├── experiments/                    # Experiment logs and results
├── checkpoints/                    # Model checkpoints
├── results/                        # Evaluation results
├── requirements.txt
└── README.md
```

## Usage

### 1. Download Datasets

```bash
python src/data/download.py --dataset sm13 --output data/raw/sm13
python src/data/download.py --dataset pahud --output data/raw/pahud
```

### 2. Preprocess Data

```bash
python src/data/preprocessing.py \
    --input data/raw/sm13 \
    --output data/processed/sm13 \
    --resize 640
```

### 3. Train RT-DETR v2 (Detection)

```bash
python src/training/train_detector.py \
    --config config/detection_config.yaml \
    --data data/processed/sm13 \
    --output checkpoints/rtdetr
```

### 4. Train EfficientNet (Classification)

```bash
python src/training/train_classifier.py \
    --config config/classification_config.yaml \
    --detector checkpoints/rtdetr/best.pth \
    --data data/processed/sm13 \
    --output checkpoints/efficientnet
```

### 5. Evaluate Classifier on Test Set

```bash
python evaluate_classifier.py \
    --checkpoint experiments/run_1/best.pth \
    --test-path data/split/pahud/test \
    --output results/evaluation
```

This generates:
- Comprehensive metrics (accuracy, precision, recall, F1, ROC-AUC, MCC, Cohen's Kappa)
- Confusion matrix visualizations
- ROC curves for all classes
- Per-class performance bar charts
- Detailed text report with interpretation guidelines

See [EVALUATION_GUIDE.md](EVALUATION_GUIDE.md) for detailed usage.

### 6. Cross-Dataset Validation

```bash
python src/evaluation/cross_validation.py \
    --detector checkpoints/rtdetr/best.pth \
    --classifier checkpoints/efficientnet/best.pth \
    --data data/processed/pahud \
    --output results/cross_validation_metrics.json
```

### 7. Generate Visualizations

```bash
# Grad-CAM visualizations
python src/visualization/gradcam.py \
    --model checkpoints/efficientnet/best.pth \
    --images data/processed/sm13/test \
    --output results/gradcam

# SHAP analysis
python src/visualization/shap_analysis.py \
    --model checkpoints/efficientnet/best.pth \
    --images data/processed/sm13/test \
    --output results/shap

# t-SNE/UMAP embeddings
python src/visualization/embedding_viz.py \
    --model checkpoints/efficientnet/best.pth \
    --data data/processed/sm13/test \
    --output results/embeddings
```

## Evaluation Metrics

The evaluation module calculates comprehensive metrics for multi-class classification:

### Overall Metrics
- **Accuracy**: Overall classification accuracy
- **Balanced Accuracy**: Average of per-class recalls (better for imbalanced data)
- **Matthews Correlation Coefficient (MCC)**: Balanced measure (-1 to +1)
- **Cohen's Kappa**: Agreement accounting for chance

### Per-Class Metrics
- **Precision**: Of predictions made, how many were correct?
- **Recall (Sensitivity)**: Of actual samples, how many were identified?
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under ROC curve (one-vs-rest)

### Averaged Metrics
- **Macro Average**: Unweighted mean (treats all classes equally)
- **Weighted Average**: Weighted by class frequency

### Visualizations
- Confusion matrices (raw counts and normalized percentages)
- ROC curves for all classes
- Per-class metrics bar charts

See [EVALUATION_GUIDE.md](EVALUATION_GUIDE.md) for detailed metric interpretation.

## Model Interpretability

### Grad-CAM
Visualizes which regions of the fundus image the model focuses on for classification decisions.

### SHAP
Provides pixel-level contribution analysis to understand feature importance.

### t-SNE/UMAP
Projects high-dimensional feature embeddings into 2D space to visualize class separability.

## Results

Results will be saved in the `results/` directory with:
- Confusion matrices
- ROC curves
- Metric reports (JSON and CSV)
- Visualization outputs

## Citation

If you use this code or datasets, please cite:

```bibtex
@article{glaucoma_detection_2025,
  title={Glaucoma Detection and Classification using RT-DETR v2 and EfficientNet},
  author={Your Name},
  year={2025}
}
```

## License

MIT License

## Acknowledgments

- SM-13 Dataset: [Kaggle](https://www.kaggle.com/datasets/deathtrooper/multichannel-glaucoma-benchmark-dataset)
- Pahud Dataset: [GitHub](https://github.com/ProfMKD/Glaucoma-dataset)
- RT-DETR v2: [Official Repository]
- EfficientNet: [Official Paper]
