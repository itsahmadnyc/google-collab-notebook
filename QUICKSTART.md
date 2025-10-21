# Glaucoma Detection Project - Quick Start Guide

This guide will help you get started with the glaucoma detection and classification project.

## Step-by-Step Setup

### 1. Environment Setup

```bash
# Navigate to project directory
cd "/Users/muhammadahmad/Developer/Ai Models"

# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On macOS/Linux

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Kaggle API Setup (for SM-13 Dataset)

Before downloading the SM-13 dataset, you need to set up Kaggle API credentials:

1. Go to https://www.kaggle.com/account
2. Scroll to "API" section
3. Click "Create New API Token"
4. This downloads `kaggle.json`
5. Move it to the correct location:

```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### 3. Download Datasets

```bash
# Download SM-13 dataset (primary training dataset)
python src/data/download.py --dataset sm13 --output data/raw

# Download Pahud dataset (cross-validation dataset)
python src/data/download.py --dataset pahud --output data/raw

# Or download both at once
python src/data/download.py --dataset all --output data/raw
```

### 4. Preprocess Images

```bash
# Preprocess SM-13 dataset
python src/data/preprocessing.py \
    --input data/raw/sm13 \
    --output data/processed/sm13 \
    --resize 640 640 \
    --format jpg \
    --compute-stats

# Preprocess Pahud dataset
python src/data/preprocessing.py \
    --input data/raw/pahud \
    --output data/processed/pahud \
    --resize 640 640 \
    --format jpg
```

### 5. Split Dataset

```bash
# Split SM-13 into train (84%), validation (8%), test (8%)
python src/data/split_dataset.py \
    --input data/processed/sm13 \
    --output data/split/sm13 \
    --train-ratio 0.84 \
    --val-ratio 0.08 \
    --test-ratio 0.08 \
    --seed 42
```

### 6. Train Models

#### Stage 1: Train RT-DETR v2 (Detection)

```bash
# Train object detection model
python src/training/train_detector.py \
    --config config/detection_config.yaml \
    --data data/split/sm13 \
    --output checkpoints/rtdetr
```

#### Stage 2: Train EfficientNet (Classification)

```bash
# Train classification model
python src/training/train_classifier.py \
    --config config/classification_config.yaml \
    --detector checkpoints/rtdetr/best.pth \
    --data data/split/sm13 \
    --output checkpoints/efficientnet
```

### 7. Evaluate Models

```bash
# Evaluate on test set
python src/evaluation/metrics.py \
    --detector checkpoints/rtdetr/best.pth \
    --classifier checkpoints/efficientnet/best.pth \
    --data data/split/sm13/test \
    --output results/test_metrics.json

# Cross-validation on Pahud dataset
python src/evaluation/cross_validation.py \
    --detector checkpoints/rtdetr/best.pth \
    --classifier checkpoints/efficientnet/best.pth \
    --data data/processed/pahud \
    --output results/cross_validation.json
```

### 8. Generate Visualizations

```bash
# Grad-CAM visualizations
python src/visualization/gradcam.py \
    --model checkpoints/efficientnet/best.pth \
    --images data/split/sm13/test \
    --output results/gradcam

# SHAP analysis
python src/visualization/shap_analysis.py \
    --model checkpoints/efficientnet/best.pth \
    --images data/split/sm13/test \
    --output results/shap

# t-SNE/UMAP embeddings
python src/visualization/embedding_viz.py \
    --model checkpoints/efficientnet/best.pth \
    --data data/split/sm13/test \
    --output results/embeddings
```

## Project Structure Overview

```
Ai Models/
├── config/                         # Configuration files
│   ├── detection_config.yaml       # RT-DETR v2 settings
│   ├── classification_config.yaml  # EfficientNet settings
│   └── training_config.yaml        # Overall training config
│
├── data/
│   ├── raw/                        # Downloaded datasets
│   │   ├── sm13/                   # SM-13 dataset
│   │   └── pahud/                  # Pahud dataset
│   ├── processed/                  # Preprocessed images
│   └── split/                      # Train/val/test splits
│
├── src/
│   ├── data/                       # Data handling
│   │   ├── download.py             # Dataset download
│   │   ├── preprocessing.py        # Image preprocessing
│   │   └── split_dataset.py        # Dataset splitting
│   ├── models/                     # Model definitions
│   ├── training/                   # Training scripts
│   ├── evaluation/                 # Evaluation metrics
│   └── visualization/              # Visualization tools
│
├── checkpoints/                    # Saved model weights
├── results/                        # Evaluation results
└── experiments/                    # Experiment logs
```

## Key Configuration Files

### Detection Config (`config/detection_config.yaml`)
- RT-DETR v2 model settings
- Input size: 640x640
- Training epochs, batch size, learning rate
- Data augmentation parameters

### Classification Config (`config/classification_config.yaml`)
- EfficientNet model settings
- 3 classes: Normal, Glaucoma, Suspect
- Input size: 300x300
- Transfer learning strategy

### Training Config (`config/training_config.yaml`)
- Overall pipeline configuration
- Dataset split ratios
- Experiment tracking settings
- Interpretability options

## Monitoring Training

### Using Weights & Biases (wandb)

```bash
# Login to wandb (first time only)
wandb login

# Training will automatically log to wandb
# View at: https://wandb.ai/your-username/glaucoma-pipeline
```

### Using TensorBoard

```bash
# Start TensorBoard server
tensorboard --logdir experiments/tensorboard

# Open browser to: http://localhost:6006
```

## Expected Output Metrics

After training and evaluation, you'll get:

### Detection Metrics (RT-DETR v2)
- mAP (Mean Average Precision)
- mAP@50, mAP@75
- Precision, Recall

### Classification Metrics (EfficientNet)
- **Accuracy**: Overall classification accuracy
- **Precision** (macro): Average precision across classes
- **Recall** (macro): Average recall across classes
- **F1 Score** (macro): Harmonic mean of precision/recall
- **ROC AUC**: Area under ROC curve (one-vs-rest)
- **MCC**: Matthews Correlation Coefficient
- **Confusion Matrix**: Class-wise predictions

### Visualization Outputs
- **Grad-CAM**: Heatmaps showing model focus areas
- **SHAP**: Feature importance analysis
- **t-SNE/UMAP**: 2D embeddings showing class separation

## Troubleshooting

### CUDA Out of Memory
Reduce batch size in config files:
```yaml
training:
  batch_size: 16  # Reduce to 8 or 4
```

### Dataset Not Found
Ensure datasets are properly downloaded and paths are correct:
```bash
ls -la data/raw/sm13
ls -la data/raw/pahud
```

### Import Errors
Reinstall dependencies:
```bash
pip install -r requirements.txt --force-reinstall
```

## Next Steps

1. ✅ Set up environment
2. ✅ Download datasets
3. ✅ Preprocess images
4. ✅ Split dataset
5. ⏳ Train RT-DETR v2 (detection)
6. ⏳ Train EfficientNet (classification)
7. ⏳ Evaluate on test set
8. ⏳ Cross-validate on Pahud
9. ⏳ Generate interpretability visualizations
10. ⏳ Analyze results and write paper

## Useful Commands

```bash
# Check GPU availability
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# Monitor GPU usage
watch -n 1 nvidia-smi

# Count images in a directory
find data/split/sm13/train -type f -name "*.jpg" | wc -l

# View training logs
tail -f experiments/rtdetr/train.log
```

## Support

For issues or questions:
1. Check the README.md for detailed documentation
2. Review configuration files in `config/`
3. Check the Jupyter notebooks in `notebooks/`
4. Refer to the original papers and repositories

## Citation

Dataset citations:
- **SM-13**: [Kaggle Dataset Link](https://www.kaggle.com/datasets/deathtrooper/multichannel-glaucoma-benchmark-dataset)
- **Pahud**: [GitHub Repository](https://github.com/ProfMKD/Glaucoma-dataset)

Model citations:
- **RT-DETR**: [Paper and Code]
- **EfficientNet**: [Paper and Code]
