# RT-DETR v2 Detection - Quick Start Guide

## 🎯 Goal
Train RT-DETR v2 to detect **optic disc** and **optic cup** in fundus images for glaucoma analysis.

**Target Performance:** mAP > 85%

---

## 📋 Prerequisites

Before starting, ensure you have:
- ✅ Dataset downloaded and preprocessed
- ✅ Dataset split into train/val/test
- ✅ Virtual environment activated
- ✅ All dependencies installed

---

## 🚀 Quick Start (5 Steps)

### Step 1: Prepare Dataset Annotations

Your dataset needs to be in **YOLO format** or **COCO format** with bounding box annotations.

#### YOLO Format Structure:
```
data/split/sm13/
├── train/
│   ├── images/
│   │   ├── image1.jpg
│   │   └── image2.jpg
│   └── labels/
│       ├── image1.txt  # Bounding boxes
│       └── image2.txt
└── val/
    ├── images/
    └── labels/
```

#### Annotation Format (YOLO .txt file):
```
# Format: class_id x_center y_center width height (all normalized 0-1)
0 0.5 0.5 0.3 0.3  # optic_disc
1 0.5 0.5 0.15 0.15  # optic_cup
```

**Classes:**
- `0`: optic_disc
- `1`: optic_cup (optional)

---

### Step 2: Run Setup Script

```bash
cd "/Users/muhammadahmad/Developer/Ai Models"
source venv/bin/activate
```

---

### Step 3: Train RT-DETR v2

#### Option A: Use Configuration File (Recommended)

```bash
python src/training/train_detector.py \
    --config config/detection_config.yaml \
    --train-path data/split/sm13/train \
    --val-path data/split/sm13/val \
    --output experiments/rtdetr \
    --name glaucoma_detection
```

#### Option B: Specify All Parameters

```bash
python src/training/train_detector.py \
    --train-path data/split/sm13/train \
    --val-path data/split/sm13/val \
    --model-size rtdetr-l \
    --num-classes 2 \
    --epochs 100 \
    --batch-size 16 \
    --img-size 640 \
    --lr 0.0001 \
    --device cuda \
    --output experiments/rtdetr \
    --name glaucoma_detection
```

#### Option C: Quick Test (10 epochs)

```bash
python src/training/train_detector.py \
    --train-path data/split/sm13/train \
    --val-path data/split/sm13/val \
    --epochs 10 \
    --batch-size 8 \
    --output experiments/rtdetr \
    --name quick_test
```

**Expected Training Time:**
- 10 epochs: ~1-2 hours (quick test)
- 100 epochs: ~10-16 hours (full training)

---

### Step 4: Monitor Training

#### View Training Progress

The training script will show:
```
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
  1/100     5.2G      1.234      0.876      1.123        156        640
  2/100     5.2G      1.145      0.823      1.098        142        640
  ...
```

#### Check Outputs

```bash
# View results
ls experiments/rtdetr/glaucoma_detection/

# Files created:
# ├── weights/
# │   ├── best.pt       # Best model (highest mAP)
# │   └── last.pt       # Last epoch
# ├── results.png       # Training curves
# ├── confusion_matrix.png
# ├── F1_curve.png
# ├── PR_curve.png
# └── data.yaml         # Dataset config
```

---

### Step 5: Evaluate & Test

#### A. Run Validation

```python
from src.models.rtdetr import create_detector

# Load trained model
detector = create_detector(
    checkpoint="experiments/rtdetr/glaucoma_detection/weights/best.pt",
    device="cuda"
)

# Validate
metrics = detector.validate(
    data_yaml="experiments/rtdetr/glaucoma_detection/data.yaml"
)

print("Validation Metrics:")
for key, value in metrics.items():
    print(f"  {key}: {value:.4f}")
```

**Expected Output:**
```
Validation Metrics:
  mAP50: 0.9234
  mAP: 0.8567
  mAP75: 0.8123
  precision: 0.9012
  recall: 0.8734
```

#### B. Test on Single Image

```python
from src.models.rtdetr import create_detector
import cv2

# Load model
detector = create_detector(
    checkpoint="experiments/rtdetr/glaucoma_detection/weights/best.pt"
)

# Predict
image_path = "data/split/sm13/test/images/sample.jpg"
detections = detector.predict(
    source=image_path,
    save=True,
    save_dir="results/detections"
)

# Print results
for det in detections:
    print(f"Found {len(det['boxes'])} objects")
    for box, score, cls in zip(det['boxes'], det['scores'], det['classes']):
        print(f"  Class {cls}: {score:.2f} - Box: {box}")
```

#### C. Detect and Crop ROI

```python
# Detect and crop optic disc
cropped, info = detector.detect_and_crop(
    image="data/split/sm13/test/images/sample.jpg",
    padding=10,
    target_class=0  # 0=disc, 1=cup
)

if cropped is not None:
    print(f"Detected: {info['class_name']}")
    print(f"Confidence: {info['score']:.2f}")
    print(f"BBox: {info['bbox']}")
    
    # Save cropped region
    cv2.imwrite("results/cropped_disc.jpg", cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR))
```

---

## 📊 Understanding the Metrics

### mAP (Mean Average Precision)
- **mAP@50**: mAP at IoU threshold 0.50 (easier, higher score)
- **mAP@50-95**: mAP averaged over IoU 0.50 to 0.95 (harder, standard)
- **Target: mAP > 0.85** (85%)

### Other Metrics
- **Precision**: Of all predicted boxes, how many are correct?
- **Recall**: Of all ground truth objects, how many were detected?
- **F1**: Harmonic mean of precision and recall

---

## 🔧 Common Issues & Solutions

### Issue 1: CUDA Out of Memory
```bash
# Reduce batch size
python src/training/train_detector.py \
    --batch-size 8 \  # or 4
    --img-size 512    # or reduce image size
```

### Issue 2: Dataset Not Found
```bash
# Check your data structure
ls data/split/sm13/train/
ls data/split/sm13/val/

# Make sure annotations exist
ls data/split/sm13/train/labels/
```

### Issue 3: No Annotations Available

If you don't have bounding box annotations yet, you'll need to:

1. **Option A**: Use a labeling tool (LabelImg, CVAT, Label Studio)
2. **Option B**: Use existing optic disc segmentation (convert to bbox)
3. **Option C**: Use pre-trained model to generate pseudo-labels

---

## ⚡ Advanced Usage

### Resume Training

```bash
python src/training/train_detector.py \
    --resume experiments/rtdetr/glaucoma_detection/weights/last.pt \
    --epochs 150  # Continue to 150 epochs
```

### Hyperparameter Tuning

```bash
# Try different learning rates
python src/training/train_detector.py \
    --lr 0.0005 \
    --name tune_lr_0005

# Try different batch sizes
python src/training/train_detector.py \
    --batch-size 32 \
    --name tune_bs_32
```

### Export Model

```python
from src.models.rtdetr import create_detector

detector = create_detector(
    checkpoint="experiments/rtdetr/glaucoma_detection/weights/best.pt"
)

# Export to ONNX (for deployment)
detector.export(format="onnx", img_size=640)
```

---

## 📈 Expected Timeline

| Phase | Time | Description |
|-------|------|-------------|
| **Setup** | 10 min | Prepare dataset annotations |
| **Quick Test** | 1-2 hours | 10 epochs to verify it works |
| **Full Training** | 10-16 hours | 100 epochs for best performance |
| **Validation** | 5 min | Test on validation set |
| **Fine-tuning** | 4-8 hours | Hyperparameter optimization (optional) |

**Total: 12-24 hours** (mostly GPU time)

---

## ✅ Success Checklist

Before moving to classification:

- [ ] Model trained for 100 epochs
- [ ] mAP@50 > 90%
- [ ] mAP > 85%
- [ ] Detections look correct visually
- [ ] Model saved to `experiments/rtdetr/*/weights/best.pt`
- [ ] Can successfully crop regions for classification

---

## 🎯 Next Steps

Once detection is working:

1. ✅ **Verify detections visually** on test images
2. ✅ **Save best model checkpoint**
3. ➡️ **Move to EfficientNet classification** (uses detected regions)
4. ➡️ **End-to-end pipeline** (detection → classification)

---

## 💡 Pro Tips

1. **Start Small**: Train 10 epochs first to verify everything works
2. **Monitor GPU**: Use `watch -n 1 nvidia-smi` to check GPU usage
3. **Check Visualizations**: Look at `results.png` to see training progress
4. **Save Regularly**: Model auto-saves best weights based on mAP
5. **Validate Often**: Run validation every 5-10 epochs

---

## 📞 Need Help?

**Common Questions:**

**Q: I don't have bounding box annotations**
A: You'll need to create them using a labeling tool or use optic disc segmentation masks to generate bounding boxes.

**Q: Training is very slow**
A: Check GPU usage, reduce batch size, or use smaller model (rtdetr-l instead of rtdetr-x)

**Q: mAP is low (<80%)**
A: Train longer, check annotations quality, try data augmentation

**Q: Can I use CPU?**
A: Yes, but training will be 10-50x slower. Use `--device cpu`

---

**Ready to train?** Run the quick test command to get started! 🚀

```bash
python src/training/train_detector.py \
    --train-path data/split/sm13/train \
    --val-path data/split/sm13/val \
    --epochs 10 \
    --batch-size 8 \
    --output experiments/rtdetr \
    --name quick_test
```
