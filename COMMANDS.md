# 🚀 Command Reference Sheet

**One-page guide with all commands your friend needs**

---

## 🔧 Initial Setup (Do Once)

```bash
# 1. Go to project folder
cd "/Users/muhammadahmad/Developer/Ai Models"

# 2. Create virtual environment
python3 -m venv venv

# 3. Activate it (you'll do this every time)
source venv/bin/activate

# 4. Install packages (takes 5-10 min)
pip install -r requirements.txt

# 5. Test installation
python -c "import torch; print('✅ Ready!')"
```

---

## ⚡ Quick Start (5 Steps)

```bash
# Step 1: Activate environment
source venv/bin/activate

# Step 2: Evaluate model
python evaluate_classifier.py \
    --checkpoint experiments/full_training_v2/best.pth \
    --test-path data/split/pahud/test \
    --output results

# Step 3: View results
open results/

# Step 4: Generate Grad-CAM
python visualize_gradcam.py \
    --checkpoint experiments/full_training_v2/best.pth \
    --images data/split/pahud/test \
    --output heatmaps \
    --max-images 10

# Step 5: View heatmaps
open heatmaps/
```

**Expected Output:**
- Results: 62.5% accuracy
- 6 PNG files + 1 JSON + 1 TXT
- 10 Grad-CAM heatmaps

---

## 📊 All Commands

### Environment Management
```bash
# Activate (do this EVERY time)
source venv/bin/activate

# Deactivate when done
deactivate

# Check what's installed
pip list

# Reinstall everything
pip install --force-reinstall -r requirements.txt
```

### Model Evaluation
```bash
# Basic evaluation
python evaluate_classifier.py \
    --checkpoint experiments/full_training_v2/best.pth \
    --test-path data/split/pahud/test \
    --output my_results

# With specific model architecture
python evaluate_classifier.py \
    --checkpoint path/to/model.pth \
    --test-path data/split/pahud/test \
    --model-name efficientnet_b0 \
    --output results
```

### Grad-CAM Visualization
```bash
# 10 images
python visualize_gradcam.py \
    --checkpoint experiments/full_training_v2/best.pth \
    --images data/split/pahud/test \
    --output gradcam \
    --max-images 10

# All test images
python visualize_gradcam.py \
    --checkpoint experiments/full_training_v2/best.pth \
    --images data/split/pahud/test \
    --output gradcam_all

# Single image
python visualize_gradcam.py \
    --checkpoint experiments/full_training_v2/best.pth \
    --images path/to/single_image.jpg \
    --output single_gradcam
```

### Model Training (Optional)
```bash
# Train new model
python src/training/train_classifier.py \
    --train-path data/split/pahud/train \
    --val-path data/split/pahud/val \
    --output experiments/my_model \
    --model efficientnet_b0 \
    --epochs 100 \
    --batch-size 16 \
    --learning-rate 0.001 \
    --early-stopping 10

# Quick test (20 epochs)
python src/training/train_classifier.py \
    --train-path data/split/pahud/train \
    --val-path data/split/pahud/val \
    --output experiments/quick_test \
    --epochs 20

# Resume training
python src/training/train_classifier.py \
    --resume experiments/my_model/last.pth \
    --epochs 100
```

### Inference (Prediction)
```bash
# Predict single image
python src/training/inference_classifier.py \
    --checkpoint experiments/full_training_v2/best.pth \
    --input fundus_image.jpg

# Predict folder of images
python src/training/inference_classifier.py \
    --checkpoint experiments/full_training_v2/best.pth \
    --input images_folder/ \
    --output predictions/
```

### Help Commands
```bash
# Get help for any script
python evaluate_classifier.py --help
python visualize_gradcam.py --help
python src/training/train_classifier.py --help
```

### File Management
```bash
# Check trained model
ls -lh experiments/full_training_v2/best.pth

# Check dataset
ls data/split/pahud/test/ | wc -l  # Should be 32

# View results
ls results/
open results/test_confusion_matrix.png

# Clean up old results
rm -rf results/ gradcam/ predictions/
```

---

## 🐛 Troubleshooting Commands

### Check Python Version
```bash
python3 --version  # Should be 3.9+
```

### Check if Libraries Work
```bash
python -c "import torch; print(torch.__version__)"
python -c "import timm; print(timm.__version__)"
python -c "import cv2; print(cv2.__version__)"
```

### Fix Import Errors
```bash
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Clean Reinstall
```bash
rm -rf venv
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Check Disk Space
```bash
df -h .
du -sh venv/
du -sh data/
```

---

## 📂 File Locations

```bash
# Trained model
experiments/full_training_v2/best.pth

# Dataset
data/split/pahud/train/
data/split/pahud/val/
data/split/pahud/test/

# Scripts
evaluate_classifier.py
visualize_gradcam.py
src/training/train_classifier.py
src/training/inference_classifier.py

# Source code
src/models/efficientnet.py
src/data/classification_dataset.py
src/evaluation/evaluator.py
src/visualization/gradcam.py
```

---

## 📊 Expected Results

### Evaluation Output
```
results/
├── test_metrics.json                    # All metrics
├── test_confusion_matrix.png            # Visual matrix
├── test_confusion_matrix_normalized.png # Normalized
├── test_roc_curves.png                  # ROC curves
├── test_per_class_metrics.png           # Bar chart
└── test_report.txt                      # Text summary
```

### Grad-CAM Output
```
heatmaps/
├── Glaucoma_image_001_Normal_0.70.png
├── Normal_image_002_Normal_0.77.png
└── ... (10 images total)
```

### Training Output
```
experiments/my_model/
├── best.pth        # Best model
├── last.pth        # Last epoch
└── history.json    # Training log
```

---

## 🎯 Common Workflows

### Workflow 1: Just Evaluate
```bash
source venv/bin/activate
python evaluate_classifier.py \
    --checkpoint experiments/full_training_v2/best.pth \
    --test-path data/split/pahud/test \
    --output results
open results/
```

### Workflow 2: Evaluate + Visualize
```bash
source venv/bin/activate

# Evaluate
python evaluate_classifier.py \
    --checkpoint experiments/full_training_v2/best.pth \
    --test-path data/split/pahud/test \
    --output results

# Visualize
python visualize_gradcam.py \
    --checkpoint experiments/full_training_v2/best.pth \
    --images data/split/pahud/test \
    --output gradcam \
    --max-images 10

# Open both
open results/ gradcam/
```

### Workflow 3: Full Pipeline
```bash
source venv/bin/activate

# 1. Train
python src/training/train_classifier.py \
    --train-path data/split/pahud/train \
    --val-path data/split/pahud/val \
    --output experiments/$(date +%Y%m%d)_model \
    --epochs 100

# 2. Evaluate
MODEL="experiments/$(date +%Y%m%d)_model"
python evaluate_classifier.py \
    --checkpoint $MODEL/best.pth \
    --test-path data/split/pahud/test \
    --output $MODEL/eval

# 3. Visualize
python visualize_gradcam.py \
    --checkpoint $MODEL/best.pth \
    --images data/split/pahud/test \
    --output $MODEL/gradcam

# 4. Open results
open $MODEL/eval/ $MODEL/gradcam/
```

---

## 💡 Pro Tips

```bash
# Create alias for activation (add to ~/.zshrc)
alias aienv='cd "/Users/muhammadahmad/Developer/Ai Models" && source venv/bin/activate'

# Then just type:
aienv

# Use tab completion
python evalu[TAB]  # Autocompletes to evaluate_classifier.py

# Background training
nohup python src/training/train_classifier.py \
    --train-path data/split/pahud/train \
    --val-path data/split/pahud/val \
    --output experiments/bg_model \
    --epochs 100 > training.log 2>&1 &

# Check background progress
tail -f training.log
```

---

## 📞 Quick Help

| Issue | Command |
|-------|---------|
| **Forgot to activate** | `source venv/bin/activate` |
| **Import error** | `pip install -r requirements.txt` |
| **Need help** | `python script.py --help` |
| **Check if working** | `python -c "import torch; print('OK')"` |
| **Clean restart** | `rm -rf venv && python3 -m venv venv` |

---

## 🎓 One-Line Runners

```bash
# Complete evaluation (one line)
source venv/bin/activate && python evaluate_classifier.py --checkpoint experiments/full_training_v2/best.pth --test-path data/split/pahud/test --output results && open results/

# Complete Grad-CAM (one line)  
source venv/bin/activate && python visualize_gradcam.py --checkpoint experiments/full_training_v2/best.pth --images data/split/pahud/test --output gradcam --max-images 10 && open gradcam/

# Both at once (one line)
source venv/bin/activate && python evaluate_classifier.py --checkpoint experiments/full_training_v2/best.pth --test-path data/split/pahud/test --output results && python visualize_gradcam.py --checkpoint experiments/full_training_v2/best.pth --images data/split/pahud/test --output gradcam --max-images 10 && open results/ gradcam/
```

---

**Print this page for quick reference! 📄**

*Last updated: October 19, 2025*
