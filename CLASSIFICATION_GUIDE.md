# EfficientNet Classification Module Guide

Complete guide for training and using the EfficientNet-based glaucoma classifier.

## Overview

The classification module provides a complete pipeline for 3-class fundus image classification:
- **Normal**: Healthy retina with no glaucoma indicators
- **Glaucoma**: Confirmed glaucomatous damage
- **Suspect**: Early signs or risk factors for glaucoma

### Features

✅ **Multiple EfficientNet Variants** (B0-B7)  
✅ **Transfer Learning** from ImageNet pre-trained weights  
✅ **Heavy Data Augmentation** for small datasets  
✅ **Class Weighting** for imbalanced datasets  
✅ **Mixed Precision Training** for faster training  
✅ **Early Stopping** to prevent overfitting  
✅ **Comprehensive Metrics** tracking  
✅ **Batch & Single Image Inference**  
✅ **Prediction Visualization**  

---

## Quick Start

### 1. Train on Pahud Dataset

```bash
# Activate environment
source venv/bin/activate

# Train with default settings
python src/training/train_classifier.py \
    --train-path data/split/pahud/train \
    --val-path data/split/pahud/val \
    --model efficientnet_b0 \
    --epochs 100 \
    --batch-size 16 \
    --learning-rate 0.0001 \
    --output experiments/pahud_b0
```

### 2. Run Inference

```bash
# Single image with visualization
python src/training/inference_classifier.py \
    --checkpoint experiments/pahud_b0/best.pth \
    --input path/to/fundus.jpg \
    --visualize \
    --output result.jpg

# Batch inference
python src/training/inference_classifier.py \
    --checkpoint experiments/pahud_b0/best.pth \
    --input path/to/images/ \
    --output results/predictions.json
```

---

## Model Architecture

### EfficientNet Variants

| Model | Parameters | Image Size | FLOPs | Top-1 Acc* |
|-------|------------|------------|-------|------------|
| B0    | 5.3M       | 224×224    | 0.4B  | 77.1%      |
| B1    | 7.8M       | 240×240    | 0.7B  | 79.1%      |
| B2    | 9.2M       | 260×260    | 1.0B  | 80.1%      |
| B3    | 12M        | 300×300    | 1.8B  | 81.6%      |
| B4    | 19M        | 380×380    | 4.2B  | 82.9%      |
| B5    | 30M        | 456×456    | 9.9B  | 83.6%      |
| B6    | 43M        | 528×528    | 19B   | 84.0%      |
| B7    | 66M        | 600×600    | 37B   | 84.3%      |

*ImageNet top-1 accuracy

**Recommendation for Pahud dataset (364 images):**
- **EfficientNet-B0**: Best balance of speed and accuracy
- **EfficientNet-B1**: Slightly better accuracy, still fast
- **Avoid B4+**: Too large, risk of overfitting on small dataset

### Custom Classifier Head

```
EfficientNet Backbone (frozen or trainable)
    ↓
Feature Extraction (feature_dim)
    ↓
Dropout (0.3)
    ↓
Linear Layer (feature_dim → num_classes)
    ↓
Softmax (class probabilities)
```

---

## Training Configuration

### Basic Training

```bash
python src/training/train_classifier.py \
    --train-path data/split/pahud/train \
    --val-path data/split/pahud/val \
    --model efficientnet_b0 \
    --epochs 100 \
    --batch-size 16
```

### Advanced Training (Recommended)

```bash
python src/training/train_classifier.py \
    --train-path data/split/pahud/train \
    --val-path data/split/pahud/val \
    --model efficientnet_b1 \
    --epochs 150 \
    --batch-size 16 \
    --learning-rate 0.0001 \
    --weight-decay 0.0001 \
    --image-size 240 \
    --dropout 0.4 \
    --use-class-weights \
    --early-stopping 15 \
    --output experiments/pahud_b1_tuned
```

### Configuration File (YAML)

Create `config/my_classifier.yaml`:

```yaml
train_path: data/split/pahud/train
val_path: data/split/pahud/val
model: efficientnet_b1
epochs: 150
batch_size: 16
learning_rate: 0.0001
weight_decay: 0.0001
image_size: 240
num_workers: 4
use_class_weights: true
early_stopping: 15
output: experiments/pahud_b1_config
pretrained: true
dropout: 0.4
```

Run with config:
```bash
python src/training/train_classifier.py --config config/my_classifier.yaml
```

---

## Data Augmentation

The training pipeline uses heavy augmentation to improve generalization on small datasets:

### Geometric Transforms
- Random horizontal/vertical flips
- Random rotation (±30°)
- Shift, scale, and rotate
- Elastic deformation (simulate biological variation)
- Optical distortion (lens effects)
- Grid distortion

### Color/Brightness
- Random brightness and contrast adjustment
- Hue, saturation, value changes
- CLAHE (Contrast Limited Adaptive Histogram Equalization)
- RGB channel shifts

### Noise and Occlusion
- Gaussian noise
- Gaussian blur
- Coarse dropout (simulate occlusions)

### Normalization
- ImageNet mean: [0.485, 0.456, 0.406]
- ImageNet std: [0.229, 0.224, 0.225]

**Validation/Test**: No augmentation, only resize and normalize

---

## Class Imbalance Handling

The Pahud dataset is imbalanced:
- Normal: 225 images (61.8%)
- Suspect: 107 images (29.4%)
- Glaucoma: 32 images (8.8%)

### Automatic Class Weighting

Enable with `--use-class-weights`:

```python
# Inverse frequency weighting
weight_Normal   = total / (3 * count_Normal)   ≈ 0.54
weight_Suspect  = total / (3 * count_Suspect)  ≈ 1.13
weight_Glaucoma = total / (3 * count_Glaucoma) ≈ 3.79
```

Higher weight for minority class (Glaucoma) penalizes misclassification more.

### Alternative Strategies

1. **Oversampling** (manual):
   - Duplicate Glaucoma images in training set
   - Use higher augmentation for Glaucoma class

2. **Focal Loss** (requires code modification):
   - Automatically focuses on hard examples
   - Reduces weight of well-classified examples

---

## Inference

### Single Image

```bash
python src/training/inference_classifier.py \
    --checkpoint experiments/pahud_b0/best.pth \
    --input fundus_image.jpg \
    --visualize
```

**Output:**
```
Prediction: Glaucoma (87.3%)

Probabilities:
  Normal       [████                          ]  12.5%
  Glaucoma     [██████████████████████████    ]  87.3%
  Suspect      [                              ]   0.2%
```

### Batch Inference

```bash
python src/training/inference_classifier.py \
    --checkpoint experiments/pahud_b0/best.pth \
    --input path/to/images/ \
    --output results/predictions.json
```

**Output JSON:**
```json
[
  {
    "image": "image_001.jpg",
    "prediction": "Glaucoma",
    "confidence": 0.873,
    "probabilities": {
      "Normal": 0.125,
      "Glaucoma": 0.873,
      "Suspect": 0.002
    }
  },
  ...
]
```

### Visualization

Add `--visualize` flag to create annotated images:

```bash
python src/training/inference_classifier.py \
    --checkpoint experiments/pahud_b0/best.pth \
    --input image.jpg \
    --visualize \
    --output prediction.jpg
```

Creates visualization with:
- Original image
- Predicted class with confidence
- Probability bars for all classes

---

## Checkpoints

Training saves two checkpoints:

### `best.pth`
- Model with highest validation accuracy
- Use this for inference and evaluation
- Contains:
  - Model state dict
  - Optimizer state
  - Validation metrics
  - Model configuration
  - Class names

### `last.pth`
- Model from last training epoch
- Useful for resuming training
- May be overfit if early stopping wasn't triggered

### `history.json`
- Training history: loss, accuracy, learning rate per epoch
- Use for plotting learning curves

---

## Training Tips

### For Small Datasets (< 1000 images)

1. **Use EfficientNet-B0 or B1** (avoid overfitting)
2. **Enable class weights** (`--use-class-weights`)
3. **Use high dropout** (0.3-0.5)
4. **Heavy augmentation** (default)
5. **Lower learning rate** (1e-4 or 1e-5)
6. **Early stopping** (patience 10-15)
7. **More epochs** (100-200)

### For Medium Datasets (1000-10000 images)

1. **EfficientNet-B1 to B3**
2. **Moderate dropout** (0.2-0.3)
3. **Standard augmentation**
4. **Learning rate** 1e-4
5. **Early stopping** patience 10

### For Large Datasets (10000+ images)

1. **EfficientNet-B3 to B7**
2. **Lower dropout** (0.1-0.2)
3. **Light augmentation**
4. **Higher learning rate** (1e-3)
5. **Longer patience** (20-30)

### GPU Memory Issues

If you run out of memory:
1. **Reduce batch size** (`--batch-size 8` or `4`)
2. **Use smaller model** (B0 instead of B1)
3. **Reduce image size** (`--image-size 224`)
4. **Reduce num_workers** (`--num-workers 2`)

---

## Expected Performance

### On Pahud Test Set (32 images)

With EfficientNet-B0, 100 epochs:

**Best Case** (with good augmentation & class weights):
- Overall Accuracy: 75-85%
- Normal: 85-95% (plenty of training data)
- Glaucoma: 50-75% (only 4 test samples)
- Suspect: 70-85% (moderate training data)

**Note:** Results may vary due to:
- Very small test set (32 images)
- High class imbalance (especially Glaucoma)
- Only 2 Glaucoma samples in validation set

### Improving Performance

1. **Get more data** (especially Glaucoma class)
2. **Combine with SM-13 dataset** (if you get annotations)
3. **Use ensemble** (train multiple models, average predictions)
4. **Fine-tune hyperparameters** (learning rate, dropout, etc.)
5. **Try different architectures** (ResNet, Vision Transformer)

---

## Troubleshooting

### Training Loss Not Decreasing

- **Learning rate too high**: Try 1e-5 instead of 1e-4
- **Batch size too small**: Increase to 16 or 32
- **Check data**: Ensure images and labels are correct

### Overfitting (train acc >> val acc)

- **Increase dropout**: Try 0.4 or 0.5
- **Reduce model size**: Use B0 instead of B1
- **More augmentation**: Already maxed out by default
- **Early stopping**: Already enabled
- **Get more data**: Best solution

### Class Confusion (e.g., Suspect vs Glaucoma)

- **Expected**: These classes are clinically similar
- **Enable class weights**: May help
- **Check annotations**: Ensure labels are correct
- **Consider binary classification**: Normal vs Abnormal (Glaucoma + Suspect)

### Out of Memory (OOM)

```bash
# Reduce batch size
--batch-size 8

# Use smaller model
--model efficientnet_b0

# Reduce image size
--image-size 224

# Reduce workers
--num-workers 2
```

---

## Integration with Detection Module

Once you have a trained RT-DETR detector with bounding boxes:

```python
# 1. Detect optic disc/cup
detector = create_detector(checkpoint="detector.pth")
cropped_roi, info = detector.detect_and_crop(image="fundus.jpg")

# 2. Classify the ROI
classifier = create_classifier(checkpoint="classifier.pth")
pred_class, probs = classifier.predict(cropped_roi)

print(f"Detection: {info['class']} at {info['box']}")
print(f"Classification: {pred_class} with {probs[pred_class]:.2%} confidence")
```

This two-stage pipeline:
1. **Detects** region of interest (optic disc/cup)
2. **Classifies** the detected region

---

## Files Created

```
src/
├── models/
│   └── efficientnet.py          # EfficientNet model wrapper (600 lines)
├── data/
│   └── classification_dataset.py # Dataset & transforms (300 lines)
└── training/
    ├── train_classifier.py       # Training script (280 lines)
    └── inference_classifier.py   # Inference script (350 lines)
```

**Total: ~1,530 lines of classification code**

---

## Next Steps

### Immediate (You Can Do Now):

1. **Train classifier on Pahud**:
   ```bash
   python src/training/train_classifier.py \
       --train-path data/split/pahud/train \
       --val-path data/split/pahud/val \
       --epochs 100 --batch-size 16 \
       --output experiments/pahud_first_run
   ```

2. **Test inference**:
   ```bash
   python src/training/inference_classifier.py \
       --checkpoint experiments/pahud_first_run/best.pth \
       --input data/split/pahud/test/Normal/ \
       --visualize
   ```

### After Training:

3. **Implement evaluation module** (Task 7):
   - Confusion matrix
   - Per-class metrics (precision, recall, F1)
   - ROC curves and AUC
   - Save comprehensive evaluation report

4. **Implement visualization tools** (Task 8):
   - Grad-CAM heatmaps (show what model looks at)
   - SHAP explanations
   - t-SNE/UMAP embeddings

5. **Cross-validation** (Task 9):
   - K-fold cross-validation
   - Test generalization on different datasets

---

## Performance Expectations

⚠ **Important**: With only 364 images and high class imbalance, don't expect state-of-the-art performance. This is a learning/prototype project.

**Realistic Goals:**
- ✅ 70-85% overall accuracy on test set
- ✅ Working end-to-end pipeline
- ✅ Understanding of deep learning workflow
- ✅ Foundation for future improvements

**Not Expected:**
- ❌ 95%+ accuracy (would need 10x more data)
- ❌ Production-ready clinical tool
- ❌ Perfect Glaucoma detection (only 32 samples)

**With More Data** (e.g., SM-13 + Pahud combined):
- Could reach 85-92% accuracy
- Better generalization
- More robust to edge cases

---

## Summary

✅ **EfficientNet classification module is complete**  
✅ **Ready to train on Pahud dataset (364 images)**  
✅ **Supports all EfficientNet variants (B0-B7)**  
✅ **Heavy augmentation for small dataset**  
✅ **Class weighting for imbalance**  
✅ **Inference with visualization**  

**Ready to train?** Run the quick start command above!

**Need help?** Check the troubleshooting section or adjust hyperparameters.

**Want better results?** Get more data or combine datasets!
