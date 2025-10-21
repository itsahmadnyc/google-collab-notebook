# ⏸️ How to Stop and Resume Training

## Quick Answer: Yes, You Can!

✅ **You can stop training anytime and resume later**  
✅ **Checkpoints are saved automatically**  
✅ **No progress is lost**

---

## 🛑 How to Stop Training

### Method 1: Graceful Stop (Recommended)

1. **Find the terminal where training is running**
2. **Press `Ctrl+C`** (or `Cmd+C` on Mac)
3. Wait for the current batch to finish
4. Training will save `last.pth` and exit cleanly

```bash
# You'll see:
^C
Saving checkpoint...
✓ Saved to experiments/full_training/last.pth
Training interrupted by user
```

### Method 2: Let Current Epoch Finish

Just wait for the current epoch to complete. The checkpoint is automatically saved after each epoch.

### Method 3: Force Stop (If Ctrl+C Doesn't Work)

**On Mac/Linux:**
```bash
# Find the process ID
ps aux | grep train_classifier

# Kill it (replace PID with actual number)
kill PID
```

**Example:**
```bash
ps aux | grep train_classifier
# Output: muhammadahmad  12345  ...  python src/training/train_classifier.py

kill 12345
```

---

## ▶️ How to Resume Training

### Simple Resume Command

```bash
python src/training/train_classifier.py \
    --train-path data/split/pahud/train \
    --val-path data/split/pahud/val \
    --model efficientnet_b0 \
    --epochs 100 \
    --batch-size 16 \
    --learning-rate 0.0001 \
    --output experiments/full_training \
    --resume experiments/full_training/last.pth
```

**Key points:**
- Use `--resume` flag with path to `last.pth`
- Use the **same** output directory
- Training will continue from where it stopped

---

## 📊 What Gets Saved

### Checkpoint Files

After each epoch, the training saves:

**1. `last.pth` - Latest checkpoint**
```python
{
    'epoch': 42,  # Last completed epoch
    'model_state_dict': ...,  # Model weights
    'optimizer_state_dict': ...,  # Optimizer state
    'scheduler_state_dict': ...,  # LR scheduler state
    'best_val_acc': 0.72,  # Best validation accuracy so far
    'train_loss': 0.45,
    'val_loss': 0.52
}
```

**2. `best.pth` - Best model so far**
```python
{
    'epoch': 38,  # Epoch with best validation accuracy
    'model_state_dict': ...,  # Best model weights
    'best_val_acc': 0.72,
    'class_names': ['Glaucoma', 'Normal', 'Suspect']
}
```

**3. `history.json` - Training history**
```json
{
    "train_loss": [1.09, 0.95, 0.82, ...],
    "train_acc": [0.45, 0.52, 0.61, ...],
    "val_loss": [1.02, 0.88, 0.75, ...],
    "val_acc": [0.36, 0.46, 0.58, ...]
}
```

---

## 🎯 Resume Examples

### Example 1: Resume After Stopping at Epoch 25

**Stopped training:**
```
Epoch 25/100:
  Train Loss: 0.65 | Train Acc: 72.50%
  Val Loss:   0.58 | Val Acc:   68.75%
^C  ← You pressed Ctrl+C
```

**Resume:**
```bash
python src/training/train_classifier.py \
    --train-path data/split/pahud/train \
    --val-path data/split/pahud/val \
    --model efficientnet_b0 \
    --epochs 100 \
    --batch-size 16 \
    --learning-rate 0.0001 \
    --output experiments/full_training \
    --resume experiments/full_training/last.pth
```

**Output:**
```
📂 Resuming training from: experiments/full_training/last.pth
✓ Resumed from epoch 25
  Best Val Acc: 68.75%
  Starting from epoch 26

================================================================================
Starting Training from Epoch 26
================================================================================
Epochs: 26 to 100
...
```

### Example 2: Resume with Different Number of Epochs

Want to train longer? Just change `--epochs`:

```bash
# Originally planned 100 epochs, now want 150
python src/training/train_classifier.py \
    --train-path data/split/pahud/train \
    --val-path data/split/pahud/val \
    --model efficientnet_b0 \
    --epochs 150 \
    --batch-size 16 \
    --learning-rate 0.0001 \
    --output experiments/full_training \
    --resume experiments/full_training/last.pth
```

### Example 3: Resume After Computer Restart

Even after shutting down your computer:

```bash
# Next day...
cd "/Users/muhammadahmad/Developer/Ai Models"
source venv/bin/activate

python src/training/train_classifier.py \
    --train-path data/split/pahud/train \
    --val-path data/split/pahud/val \
    --model efficientnet_b0 \
    --epochs 100 \
    --batch-size 16 \
    --learning-rate 0.0001 \
    --output experiments/full_training \
    --resume experiments/full_training/last.pth
```

---

## ⚠️ Important Notes

### 1. Use the Same Configuration

When resuming, use the **same** settings:
- ✅ Same `--model` (e.g., efficientnet_b0)
- ✅ Same `--batch-size`
- ✅ Same `--train-path` and `--val-path`
- ✅ Same `--output` directory

**Different epochs is OK:**
- ✅ Can change `--epochs` to train longer

**Different learning rate is OK:**
- ✅ Can adjust `--learning-rate` if needed

### 2. Which Checkpoint to Resume?

**Use `last.pth`** for resuming:
```bash
--resume experiments/full_training/last.pth
```

**Don't use `best.pth`** for resuming (it's from an earlier epoch).

### 3. Where Are Checkpoints?

Check your output directory:
```bash
ls -lh experiments/full_training/

# You'll see:
# best.pth         ← Best model (for evaluation)
# last.pth         ← Latest checkpoint (for resuming)
# history.json     ← Training history
# train.log        ← Detailed log
```

---

## 🔍 Check Training Progress

### Before Stopping

Check what epoch you're on:
```bash
# Look at the terminal output
Epoch 42/100 [Train]: 100%|████| 19/19 [01:27<00:00]
Evaluating: 100%|████████████| 2/2 [00:14<00:00]

Epoch 42/100:
  Train Loss: 0.52 | Train Acc: 76.32%
  Val Loss:   0.48 | Val Acc:   71.43%
```

### After Stopping

Check last completed epoch:
```bash
# View history file
cat experiments/full_training/history.json | tail -20

# Or check checkpoint
python -c "import torch; ckpt = torch.load('experiments/full_training/last.pth', map_location='cpu'); print(f\"Last epoch: {ckpt['epoch']}\")"
```

---

## 💡 Best Practices

### 1. Stop at Epoch Boundary

**Good:** Wait for epoch to finish
```
Epoch 25/100:
  Train Loss: 0.65 | Train Acc: 72.50%
  Val Loss:   0.58 | Val Acc:   68.75%
  ✓ Saved checkpoint  ← Wait for this
^C  ← Now press Ctrl+C
```

**Also OK:** Stop during training
```
Epoch 26/100 [Train]: 47%|████     | 9/19 [00:42<00:46]
^C  ← Can stop here too, will use epoch 25 checkpoint
```

### 2. Keep Checkpoints Safe

**Backup important checkpoints:**
```bash
# Copy best checkpoint
cp experiments/full_training/best.pth experiments/full_training/best_backup.pth

# Or backup entire directory
cp -r experiments/full_training experiments/full_training_backup
```

### 3. Monitor Training

Use these commands to monitor without stopping:

**Check current progress:**
```bash
tail -f experiments/full_training/train.log
```

**Check GPU/CPU usage:**
```bash
top  # or htop if installed
```

---

## 🎓 Example Workflow

### Scenario: Train for 2 hours, pause overnight, resume next day

**Day 1 - Start training:**
```bash
cd "/Users/muhammadahmad/Developer/Ai Models"
source venv/bin/activate

python src/training/train_classifier.py \
    --train-path data/split/pahud/train \
    --val-path data/split/pahud/val \
    --model efficientnet_b0 \
    --epochs 100 \
    --batch-size 16 \
    --output experiments/full_training \
    --learning-rate 0.0001
```

**After 2 hours (at epoch 40/100):**
```bash
^C  # Press Ctrl+C to stop
# Output: ✓ Saved checkpoint to last.pth
```

**Day 2 - Resume:**
```bash
cd "/Users/muhammadahmad/Developer/Ai Models"
source venv/bin/activate

python src/training/train_classifier.py \
    --train-path data/split/pahud/train \
    --val-path data/split/pahud/val \
    --model efficientnet_b0 \
    --epochs 100 \
    --batch-size 16 \
    --output experiments/full_training \
    --learning-rate 0.0001 \
    --resume experiments/full_training/last.pth
```

**Training continues from epoch 41 to 100!**

---

## 🐛 Troubleshooting

### Issue: "Checkpoint not found"

**Error:**
```
FileNotFoundError: experiments/full_training/last.pth not found
```

**Solution:**
```bash
# Check if file exists
ls experiments/full_training/

# Use correct path
--resume experiments/full_training/last.pth
```

### Issue: "Model architecture mismatch"

**Error:**
```
RuntimeError: Error loading state_dict
```

**Solution:**
- Use the same `--model` as original training
- Don't resume from a different model type

### Issue: "Out of memory after resuming"

**Solution:**
```bash
# Reduce batch size
--batch-size 8  # instead of 16
```

---

## ✅ Summary

**To Stop:**
1. Press `Ctrl+C` in training terminal
2. Wait for current batch to finish
3. Checkpoint automatically saved

**To Resume:**
1. Use the same training command
2. Add `--resume experiments/full_training/last.pth`
3. Training continues from where it stopped

**No data loss!** All progress is saved in checkpoints.

---

## 📚 Related Commands

**View training history:**
```bash
cat experiments/full_training/history.json
```

**Check best accuracy:**
```bash
python -c "import torch; ckpt = torch.load('experiments/full_training/best.pth', map_location='cpu'); print(f\"Best: {ckpt['best_val_acc']:.2%} at epoch {ckpt['epoch']}\")"
```

**Evaluate current checkpoint:**
```bash
python evaluate_classifier.py \
    --checkpoint experiments/full_training/last.pth \
    --test-path data/split/pahud/test \
    --output results/eval_current
```

---

**You're all set to stop and resume training whenever needed!** 🎉
