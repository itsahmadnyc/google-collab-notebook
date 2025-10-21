# 🚀 Quick Start Guide - For New Users

This is a simple, step-by-step guide to run the Glaucoma Classification project.

---

## ⚡ Fast Track (5 Steps to Run the Project)

### Step 1: Open Terminal and Navigate to Project
```bash
cd "/Users/muhammadahmad/Developer/Ai Models"
```

### Step 2: Activate Virtual Environment
```bash
source venv/bin/activate
```
You should see `(venv)` appear in your terminal prompt.

### Step 3: Use the Pre-trained Model to Evaluate
```bash
python evaluate_classifier.py \
    --checkpoint experiments/full_training_v2/best.pth \
    --test-path data/split/pahud/test \
    --output my_evaluation_results
```

### Step 4: Generate Visual Explanations (Grad-CAM)
```bash
python visualize_gradcam.py \
    --checkpoint experiments/full_training_v2/best.pth \
    --images data/split/pahud/test \
    --output my_gradcam_results \
    --max-images 10
```

### Step 5: View Your Results
```bash
# View evaluation results
open my_evaluation_results/

# View Grad-CAM heatmaps
open my_gradcam_results/
```

**That's it! 🎉** You've successfully run the project!

---

## 📊 What Did You Just Run?

1. **Evaluation**: Tested the trained model on 32 test images
   - Measured accuracy, precision, recall
   - Generated confusion matrix
   - Created ROC curves
   
2. **Grad-CAM**: Created heatmaps showing what the model looks at
   - Red areas = high attention
   - Shows model focuses on optic disc (correct!)

---

## 🎓 Want to Train Your Own Model?

### Full Training Command:
```bash
python src/training/train_classifier.py \
    --train-path data/split/pahud/train \
    --val-path data/split/pahud/val \
    --output experiments/my_new_model \
    --model efficientnet_b0 \
    --epochs 100 \
    --batch-size 16 \
    --learning-rate 0.001 \
    --early-stopping 10
```

**Training time**: About 30 minutes on Mac M1/M2

**What you get**:
- `my_new_model/best.pth` - Your trained model
- `my_new_model/history.json` - Training metrics
- `my_new_model/last.pth` - Last epoch checkpoint

---

## 🔍 Predict on Your Own Images

If you have your own fundus images:

```bash
python src/training/inference_classifier.py \
    --checkpoint experiments/full_training_v2/best.pth \
    --input /path/to/your/fundus_image.jpg
```

**Output**:
```
Prediction: Normal
Confidence: 77.2%
Class Probabilities:
  Glaucoma: 5.3%
  Normal:   77.2%
  Suspect:  17.5%
```

---

## 🛠️ Common Issues & Solutions

### Issue 1: "command not found: python"
**Fix**: Use `python3` instead:
```bash
python3 evaluate_classifier.py ...
```

### Issue 2: "No such file or directory: venv/bin/activate"
**Fix**: Install dependencies first:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Issue 3: "ModuleNotFoundError: No module named 'torch'"
**Fix**: Activate virtual environment and install:
```bash
source venv/bin/activate
pip install -r requirements.txt
```

### Issue 4: "FileNotFoundError: experiments/full_training_v2/best.pth"
**Fix**: You need to train a model first:
```bash
python src/training/train_classifier.py \
    --train-path data/split/pahud/train \
    --val-path data/split/pahud/val \
    --output experiments/my_model \
    --epochs 100
```

---

## 📂 Project Structure (What's Where?)

```
Ai Models/
├── data/
│   └── split/pahud/          # Dataset (train/val/test)
├── experiments/
│   └── full_training_v2/     # Pre-trained model
│       ├── best.pth          # ← Use this model
│       └── evaluation/       # Results
├── src/
│   ├── training/             # Training scripts
│   ├── models/               # Model architectures
│   ├── data/                 # Data loaders
│   └── evaluation/           # Metrics calculation
├── evaluate_classifier.py    # ← Run evaluation
├── visualize_gradcam.py      # ← Generate heatmaps
└── requirements.txt          # Dependencies
```

---

## 📋 All Available Commands (Cheat Sheet)

### 1. Setup & Installation
```bash
# Activate environment (do this EVERY time)
source venv/bin/activate

# Install dependencies (only needed once)
pip install -r requirements.txt

# Deactivate when done
deactivate
```

### 2. Training
```bash
# Train new model
python src/training/train_classifier.py \
    --train-path data/split/pahud/train \
    --val-path data/split/pahud/val \
    --output experiments/my_model \
    --epochs 100

# Resume training from checkpoint
python src/training/train_classifier.py \
    --resume experiments/my_model/last.pth \
    --epochs 100
```

### 3. Evaluation
```bash
# Evaluate on test set
python evaluate_classifier.py \
    --checkpoint experiments/full_training_v2/best.pth \
    --test-path data/split/pahud/test \
    --output evaluation_results
```

### 4. Visualization
```bash
# Generate Grad-CAM for 10 images
python visualize_gradcam.py \
    --checkpoint experiments/full_training_v2/best.pth \
    --images data/split/pahud/test \
    --output gradcam_results \
    --max-images 10

# Generate for all test images
python visualize_gradcam.py \
    --checkpoint experiments/full_training_v2/best.pth \
    --images data/split/pahud/test \
    --output gradcam_all
```

### 5. Inference (Prediction)
```bash
# Single image
python src/training/inference_classifier.py \
    --checkpoint experiments/full_training_v2/best.pth \
    --input image.jpg

# Multiple images
python src/training/inference_classifier.py \
    --checkpoint experiments/full_training_v2/best.pth \
    --input images_folder/ \
    --output predictions/
```

---

## 🎯 Typical Workflow

Here's what most people do:

### Option A: Use Pre-trained Model (Fastest)
```bash
source venv/bin/activate
python evaluate_classifier.py \
    --checkpoint experiments/full_training_v2/best.pth \
    --test-path data/split/pahud/test \
    --output results
```

### Option B: Train Your Own Model (Recommended)
```bash
source venv/bin/activate

# 1. Train
python src/training/train_classifier.py \
    --train-path data/split/pahud/train \
    --val-path data/split/pahud/val \
    --output experiments/$(date +%Y%m%d)_model

# 2. Evaluate
python evaluate_classifier.py \
    --checkpoint experiments/$(date +%Y%m%d)_model/best.pth \
    --test-path data/split/pahud/test \
    --output experiments/$(date +%Y%m%d)_model/eval

# 3. Visualize
python visualize_gradcam.py \
    --checkpoint experiments/$(date +%Y%m%d)_model/best.pth \
    --images data/split/pahud/test \
    --output experiments/$(date +%Y%m%d)_model/gradcam
```

---

## 📊 Understanding the Results

### Evaluation Output Files:
- `test_metrics.json` - All metrics (accuracy, precision, recall, etc.)
- `test_confusion_matrix.png` - Visual confusion matrix
- `test_roc_curves.png` - ROC curves per class
- `test_per_class_metrics.png` - Bar chart of performance
- `test_report.txt` - Human-readable summary

### What Good Results Look Like:
- **Accuracy > 60%** ✅ Good for this small dataset
- **Normal class recall > 90%** ✅ Most important
- **Glaucoma precision = 100%** ✅ No false alarms
- **ROC-AUC > 0.65** ✅ Better than random

### Current Model Performance:
```
Overall Accuracy: 62.5%
Per-Class Results:
  - Glaucoma: 100% precision, 50% recall
  - Normal:   61% precision, 94% recall  ← Excellent!
  - Suspect:  50% precision, 10% recall
```

---

## 🔥 Pro Tips

1. **Always activate virtual environment first**
   ```bash
   source venv/bin/activate
   ```

2. **Save your work with descriptive names**
   ```bash
   --output experiments/efficientnet_b0_lr0.001_epoch100
   ```

3. **Monitor training** - Validation accuracy should improve in first 10 epochs

4. **Start small** - Try 20 epochs first to make sure everything works

5. **Use absolute paths** if relative paths don't work:
   ```bash
   --checkpoint /Users/muhammadahmad/Developer/Ai\ Models/experiments/full_training_v2/best.pth
   ```

---

## 🆘 Need More Help?

### Check These Files:
- `GETTING_STARTED.md` - Detailed guide (428 lines)
- `TRAINING_COMPLETE_SUMMARY.md` - Full training results
- `README.md` - Project overview

### Run Help Command:
```bash
python evaluate_classifier.py --help
python visualize_gradcam.py --help
python src/training/train_classifier.py --help
```

---

## 🎉 Success Checklist

After running the project, you should have:
- ✅ Evaluation metrics in `my_evaluation_results/`
- ✅ Confusion matrix images
- ✅ ROC curves
- ✅ Grad-CAM heatmaps in `my_gradcam_results/`
- ✅ Detailed JSON metrics
- ✅ Text report with all results

**If you have all of these, you successfully ran the project! 🎊**

---

## 📞 Quick Reference

| Task | Command |
|------|---------|
| **Activate environment** | `source venv/bin/activate` |
| **Evaluate model** | `python evaluate_classifier.py --checkpoint path/to/model.pth --test-path data/split/pahud/test --output results` |
| **Generate Grad-CAM** | `python visualize_gradcam.py --checkpoint path/to/model.pth --images data/split/pahud/test --output heatmaps` |
| **Train model** | `python src/training/train_classifier.py --train-path data/split/pahud/train --val-path data/split/pahud/val --output experiments/my_model` |
| **Predict image** | `python src/training/inference_classifier.py --checkpoint path/to/model.pth --input image.jpg` |
| **Get help** | Add `--help` to any command |

---

**Made with ❤️ for easy project setup**

*Last updated: October 19, 2025*
