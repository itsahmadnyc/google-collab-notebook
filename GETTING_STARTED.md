# 🚀 Getting Started with the Glaucoma Detection Project

## Welcome!

This guide will walk you through **everything you need** to start working on your glaucoma detection and classification project. Follow these steps in order.

---

## 📋 Prerequisites

Before you begin, make sure you have:

- ✅ **macOS** (you're already on it!)
- ✅ **Python 3.8 or 3.9** installed
- ✅ **Git** installed (`git --version` to check)
- ✅ **16GB+ RAM** (recommended)
- ✅ **CUDA-capable GPU** (optional but highly recommended)
- ✅ **Kaggle account** (for downloading SM-13 dataset)
- ✅ **GitHub account** (for version control)

---

## 🏗️ Phase 1: Initial Setup (15 minutes)

### Step 1: Run the Setup Script

Open Terminal and run:

```bash
cd "/Users/muhammadahmad/Developer/Ai Models"
./setup.sh
```

This will:
- ✅ Create a Python virtual environment
- ✅ Install all required packages
- ✅ Create necessary directories
- ✅ Check system requirements
- ✅ Create a `.env` template file

### Step 2: Activate the Virtual Environment

After setup completes:

```bash
source venv/bin/activate
```

You should see `(venv)` at the beginning of your terminal prompt.

### Step 3: Verify Installation

```bash
# Check PyTorch installation
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

# Check other key packages
python -c "import cv2, numpy, pandas; print('All packages imported successfully!')"
```

---

## 📦 Phase 2: Download Datasets (30-60 minutes)

### Step 1: Set Up Kaggle API

1. Go to https://www.kaggle.com/account
2. Scroll to the "API" section
3. Click "Create New API Token"
4. This downloads `kaggle.json` to your Downloads folder

```bash
# Move kaggle.json to the correct location
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### Step 2: Download SM-13 Dataset (Primary Dataset)

```bash
python src/data/download.py --dataset sm13 --output data/raw
```

**Expected:** ~5-10 GB download, may take 20-40 minutes depending on internet speed.

### Step 3: Download Pahud Dataset (Cross-Validation)

```bash
python src/data/download.py --dataset pahud --output data/raw
```

**Expected:** Smaller dataset, ~5-10 minutes.

### Verify Downloads

```bash
# Check SM-13
ls -lh data/raw/sm13

# Check Pahud
ls -lh data/raw/pahud
```

---

## 🔧 Phase 3: Preprocess Data (30-60 minutes)

### Step 1: Preprocess SM-13 Dataset

```bash
python src/data/preprocessing.py \
    --input data/raw/sm13 \
    --output data/processed/sm13 \
    --resize 640 640 \
    --format jpg \
    --compute-stats
```

**What this does:**
- ✅ Resizes all images to 640×640 pixels
- ✅ Converts to JPG format
- ✅ Computes dataset statistics (mean, std)
- ✅ Saves preprocessing metadata

### Step 2: Preprocess Pahud Dataset

```bash
python src/data/preprocessing.py \
    --input data/raw/pahud \
    --output data/processed/pahud \
    --resize 640 640 \
    --format jpg
```

### Step 3: Split SM-13 into Train/Val/Test

```bash
python src/data/split_dataset.py \
    --input data/processed/sm13 \
    --output data/split/sm13 \
    --train-ratio 0.84 \
    --val-ratio 0.08 \
    --test-ratio 0.08 \
    --seed 42
```

**What this does:**
- ✅ Splits dataset: 84% training, 8% validation, 8% testing
- ✅ Maintains class distribution (stratified)
- ✅ Reproducible with seed=42

### Verify Splits

```bash
# Count images in each split
echo "Training images:"
find data/split/sm13/train -type f -name "*.jpg" | wc -l

echo "Validation images:"
find data/split/sm13/val -type f -name "*.jpg" | wc -l

echo "Test images:"
find data/split/sm13/test -type f -name "*.jpg" | wc -l
```

---

## 🎯 Phase 4: What to Do Next

At this point, you have:
- ✅ A complete project structure
- ✅ All dependencies installed
- ✅ Datasets downloaded and preprocessed
- ✅ Data split into train/val/test sets
- ✅ Configuration files ready

### The Project Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│                     GLAUCOMA DETECTION PIPELINE              │
└─────────────────────────────────────────────────────────────┘

Phase 1: Data Preparation (COMPLETED ✅)
├─ Download datasets
├─ Preprocess images
└─ Split into train/val/test

Phase 2: Object Detection (TO DO 🔧)
├─ Train RT-DETR v2
├─ Detect optic disc/cup
└─ Extract bounding boxes

Phase 3: Classification (TO DO 🔧)
├─ Train EfficientNet
├─ Classify: Normal/Glaucoma/Suspect
└─ Fine-tune on detected regions

Phase 4: Evaluation (TO DO 🔧)
├─ Test on test set
├─ Cross-validate on Pahud
└─ Compute all metrics

Phase 5: Interpretability (TO DO 🔧)
├─ Generate Grad-CAM visualizations
├─ Perform SHAP analysis
└─ Create t-SNE/UMAP embeddings
```

### Next Implementation Steps

You need to implement:

1. **RT-DETR v2 Detection Module** (`src/models/rtdetr.py`)
   - Wrapper for RT-DETR v2 model
   - Optic disc/cup detection
   - Bounding box extraction

2. **EfficientNet Classification Module** (`src/models/efficientnet.py`)
   - Wrapper for EfficientNet model
   - 3-class classification head
   - Feature extraction

3. **Training Scripts**
   - `src/training/train_detector.py`: Train RT-DETR v2
   - `src/training/train_classifier.py`: Train EfficientNet
   - `src/training/augmentation.py`: Data augmentation

4. **Evaluation Scripts**
   - `src/evaluation/metrics.py`: All evaluation metrics
   - `src/evaluation/cross_validation.py`: Cross-dataset validation

5. **Visualization Scripts**
   - `src/visualization/gradcam.py`: Grad-CAM heatmaps
   - `src/visualization/shap_analysis.py`: SHAP explanations
   - `src/visualization/embedding_viz.py`: t-SNE/UMAP plots

---

## 📚 Important Files to Know

| File | Purpose |
|------|---------|
| `README.md` | Complete project documentation |
| `QUICKSTART.md` | Quick start guide with commands |
| `PROJECT_SUMMARY.md` | Implementation status and roadmap |
| `config/detection_config.yaml` | RT-DETR v2 configuration |
| `config/classification_config.yaml` | EfficientNet configuration |
| `config/training_config.yaml` | Pipeline configuration |
| `requirements.txt` | Python dependencies |
| `setup.sh` | Automated setup script |

---

## 🔍 Verifying Everything is Working

### Test 1: Python Environment

```bash
python -c "
import torch
import torchvision
import cv2
import numpy as np
import pandas as pd
print('✅ All imports successful!')
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
"
```

### Test 2: Data Structure

```bash
# Should show train/val/test directories
ls data/split/sm13/

# Should show class directories
ls data/split/sm13/train/
```

### Test 3: Configuration Files

```bash
# View detection config
cat config/detection_config.yaml | head -20

# View classification config
cat config/classification_config.yaml | head -20
```

---

## 🐛 Troubleshooting

### Problem: "Command not found: python"
**Solution:** Use `python3` instead:
```bash
python3 src/data/download.py ...
```

### Problem: "CUDA out of memory"
**Solution:** Reduce batch size in config files:
```yaml
training:
  batch_size: 8  # Reduce from 16
```

### Problem: "Kaggle API not authenticated"
**Solution:** Check kaggle.json:
```bash
cat ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

### Problem: "Module not found"
**Solution:** Reinstall requirements:
```bash
pip install -r requirements.txt --force-reinstall
```

---

## 📊 Expected Timeline

| Phase | Time Estimate | Status |
|-------|--------------|--------|
| Setup & Data Download | 1-2 hours | ✅ Can do now |
| Data Preprocessing | 1-2 hours | ✅ Can do now |
| Model Implementation | 1-2 weeks | 🔧 To do |
| Training (Detection) | 2-3 days | 🔧 To do |
| Training (Classification) | 2-3 days | 🔧 To do |
| Evaluation & Metrics | 1-2 days | 🔧 To do |
| Visualization | 2-3 days | 🔧 To do |
| **Total** | **3-4 weeks** | |

---

## 🎓 Learning Resources

### Understanding the Architecture

1. **RT-DETR v2 Paper**: "DETRs Beat YOLOs on Real-time Object Detection"
   - Focus on transformer-based detection
   - Real-time performance

2. **EfficientNet Paper**: "EfficientNet: Rethinking Model Scaling for CNNs"
   - Compound scaling method
   - Efficient architecture

3. **Glaucoma Detection**:
   - Cup-to-disc ratio (CDR)
   - Optic nerve head assessment
   - Multi-modal imaging

### PyTorch Tutorials

- Official PyTorch Tutorials: https://pytorch.org/tutorials/
- Transfer Learning: https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html
- Custom Datasets: https://pytorch.org/tutorials/beginner/data_loading_tutorial.html

---

## ✅ Checklist: Before Training

- [ ] Virtual environment activated
- [ ] All dependencies installed
- [ ] Kaggle API configured
- [ ] SM-13 dataset downloaded
- [ ] Pahud dataset downloaded
- [ ] Images preprocessed
- [ ] Dataset split into train/val/test
- [ ] Configuration files reviewed
- [ ] GPU working (if available)
- [ ] Wandb account created (optional)

---

## 🚀 Quick Start Command

If you want to do everything at once:

```bash
# Run from project root
cd "/Users/muhammadahmad/Developer/Ai Models"

# Setup
./setup.sh
source venv/bin/activate

# Download data (requires Kaggle API)
python src/data/download.py --dataset all

# Preprocess
python src/data/preprocessing.py \
    --input data/raw/sm13 \
    --output data/processed/sm13 \
    --resize 640 640 \
    --compute-stats

# Split
python src/data/split_dataset.py \
    --input data/processed/sm13 \
    --output data/split/sm13

# You're ready to start implementing models!
```

---

## 📧 Need Help?

1. Check `README.md` for detailed documentation
2. Review `QUICKSTART.md` for command examples
3. Look at `PROJECT_SUMMARY.md` for implementation status
4. Check configuration files in `config/`

---

## 🎉 You're All Set!

Your glaucoma detection project is now properly structured and ready for development. The data preparation phase is complete, and you can now focus on implementing the deep learning models.

**Next:** Start implementing the RT-DETR v2 detection module in `src/models/rtdetr.py`

Good luck! 🚀👨‍⚕️🔬
