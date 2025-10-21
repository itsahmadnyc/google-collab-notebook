"""
EfficientNet model wrapper for glaucoma classification.

This module provides a comprehensive wrapper around EfficientNet for
3-class fundus image classification: Normal, Glaucoma, Suspect.

Features:
- Multiple EfficientNet variants (B0-B7)
- Transfer learning from ImageNet
- Class-weighted loss for imbalanced datasets
- Mixed precision training support
- Comprehensive metrics tracking
- Grad-CAM visualization support
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models
import timm
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from tqdm import tqdm
import json
import warnings


class EfficientNetClassifier(nn.Module):
    """
    EfficientNet-based classifier for glaucoma detection.
    
    Supports multiple EfficientNet variants with customizable
    number of output classes and dropout rate.
    """
    
    def __init__(
        self,
        model_name: str = "efficientnet_b0",
        num_classes: int = 3,
        pretrained: bool = True,
        dropout: float = 0.3,
        freeze_backbone: bool = False
    ):
        """
        Initialize EfficientNet classifier.
        
        Args:
            model_name: EfficientNet variant (efficientnet_b0 to efficientnet_b7)
            num_classes: Number of output classes
            pretrained: Use ImageNet pre-trained weights
            dropout: Dropout rate before final classifier
            freeze_backbone: Freeze backbone weights (only train classifier)
        """
        super().__init__()
        
        self.model_name = model_name
        self.num_classes = num_classes
        
        # Load pre-trained EfficientNet from timm
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,  # Remove classifier head
            drop_rate=dropout
        )
        
        # Freeze backbone if requested
        if freeze_backbone:
            for param in self.model.parameters():
                param.requires_grad = False
        
        # Get feature dimension
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            features = self.model(dummy_input)
            feature_dim = features.shape[1]
        
        # Custom classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feature_dim, num_classes)
        )
        
        self.feature_dim = feature_dim
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor [batch, 3, H, W]
            
        Returns:
            Logits tensor [batch, num_classes]
        """
        features = self.model(x)
        logits = self.classifier(features)
        return logits
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract feature embeddings (before classifier).
        
        Args:
            x: Input tensor [batch, 3, H, W]
            
        Returns:
            Feature tensor [batch, feature_dim]
        """
        with torch.no_grad():
            features = self.model(x)
        return features


class GlaucomaClassifier:
    """
    High-level wrapper for training and inference with EfficientNet classifier.
    
    Handles training loop, validation, checkpointing, and inference.
    """
    
    def __init__(
        self,
        model_name: str = "efficientnet_b0",
        num_classes: int = 3,
        class_names: Optional[List[str]] = None,
        pretrained: bool = True,
        dropout: float = 0.3,
        device: Optional[str] = None
    ):
        """
        Initialize classifier.
        
        Args:
            model_name: EfficientNet variant
            num_classes: Number of classes
            class_names: List of class names
            pretrained: Use pre-trained weights
            dropout: Dropout rate
            device: Device ('cuda', 'cpu', or None for auto)
        """
        self.model_name = model_name
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        
        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        # Initialize model
        self.model = EfficientNetClassifier(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout
        ).to(self.device)
        
        print(f"Initialized {model_name} on {self.device}")
        print(f"Classes: {', '.join(self.class_names)}")
        print(f"Parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Trainable: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 50,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        class_weights: Optional[torch.Tensor] = None,
        save_dir: str = "experiments/efficientnet",
        early_stopping_patience: int = 10,
        use_amp: bool = True,
        start_epoch: int = 0
    ) -> Dict:
        """
        Train the classifier.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
            epochs: Number of training epochs
            learning_rate: Initial learning rate
            weight_decay: L2 regularization
            class_weights: Tensor of class weights for imbalanced data
            save_dir: Directory to save checkpoints
            early_stopping_patience: Stop if no improvement for N epochs
            use_amp: Use automatic mixed precision
            
        Returns:
            Dictionary with training history
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Setup loss function
        if class_weights is not None:
            class_weights = class_weights.to(self.device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        
        # Setup optimizer and scheduler
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=5
        )
        
        # Mixed precision scaler
        scaler = torch.cuda.amp.GradScaler() if use_amp else None
        
        # Training history
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rate': []
        }
        
        best_val_acc = 0.0
        best_epoch = 0
        patience_counter = 0
        
        print("\n" + "="*80)
        print("Starting Training" if start_epoch == 0 else f"Resuming Training from Epoch {start_epoch}")
        print("="*80)
        print(f"Epochs: {start_epoch} to {epochs}")
        print(f"Learning rate: {learning_rate}")
        print(f"Device: {self.device}")
        print(f"Mixed precision: {use_amp}")
        print(f"Class weights: {class_weights.tolist() if class_weights is not None else 'None'}")
        print("="*80 + "\n")
        
        for epoch in range(start_epoch, epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
            for images, labels in pbar:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                optimizer.zero_grad()
                
                # Mixed precision forward pass
                if use_amp and scaler is not None:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(images)
                        loss = criterion(outputs, labels)
                    
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
                
                # Statistics
                train_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                train_total += labels.size(0)
                train_correct += predicted.eq(labels).sum().item()
                
                # Update progress bar
                pbar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'acc': f"{100.*train_correct/train_total:.2f}%"
                })
            
            # Calculate epoch metrics
            epoch_train_loss = train_loss / train_total
            epoch_train_acc = train_correct / train_total
            
            history['train_loss'].append(epoch_train_loss)
            history['train_acc'].append(epoch_train_acc)
            history['learning_rate'].append(optimizer.param_groups[0]['lr'])
            
            # Validation phase
            if val_loader is not None:
                val_metrics = self.evaluate(val_loader)
                epoch_val_loss = val_metrics['loss']
                epoch_val_acc = val_metrics['accuracy']
                
                history['val_loss'].append(epoch_val_loss)
                history['val_acc'].append(epoch_val_acc)
                
                # Learning rate scheduling
                scheduler.step(epoch_val_loss)
                
                # Print epoch summary
                print(f"\nEpoch {epoch+1}/{epochs}:")
                print(f"  Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc*100:.2f}%")
                print(f"  Val Loss:   {epoch_val_loss:.4f} | Val Acc:   {epoch_val_acc*100:.2f}%")
                print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
                
                # Save best model
                if epoch_val_acc > best_val_acc:
                    best_val_acc = epoch_val_acc
                    best_epoch = epoch + 1
                    patience_counter = 0
                    
                    checkpoint = {
                        'epoch': epoch + 1,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'val_acc': best_val_acc,
                        'val_loss': epoch_val_loss,
                        'model_name': self.model_name,
                        'num_classes': self.num_classes,
                        'class_names': self.class_names
                    }
                    
                    torch.save(checkpoint, save_path / "best.pth")
                    print(f"  ✓ Saved best model (Val Acc: {best_val_acc*100:.2f}%)")
                else:
                    patience_counter += 1
                    print(f"  No improvement ({patience_counter}/{early_stopping_patience})")
                
                # Early stopping
                if patience_counter >= early_stopping_patience:
                    print(f"\n⚠ Early stopping triggered after {epoch+1} epochs")
                    print(f"Best Val Acc: {best_val_acc*100:.2f}% at epoch {best_epoch}")
                    break
            else:
                print(f"\nEpoch {epoch+1}/{epochs}:")
                print(f"  Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc*100:.2f}%")
            
            # Save last checkpoint
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'model_name': self.model_name,
                'num_classes': self.num_classes,
                'class_names': self.class_names
            }
            torch.save(checkpoint, save_path / "last.pth")
        
        # Save training history
        with open(save_path / "history.json", 'w') as f:
            json.dump(history, f, indent=2)
        
        print("\n" + "="*80)
        print("Training Complete!")
        print("="*80)
        if val_loader is not None:
            print(f"Best Val Acc: {best_val_acc*100:.2f}% at epoch {best_epoch}")
        print(f"Checkpoints saved to: {save_path}")
        print("="*80 + "\n")
        
        return history
    
    def evaluate(
        self,
        data_loader: DataLoader,
        return_predictions: bool = False
    ) -> Dict:
        """
        Evaluate model on a dataset.
        
        Args:
            data_loader: Data loader
            return_predictions: Return predictions and labels
            
        Returns:
            Dictionary with metrics (and optionally predictions)
        """
        self.model.eval()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        criterion = nn.CrossEntropyLoss()
        
        with torch.no_grad():
            for images, labels in tqdm(data_loader, desc="Evaluating"):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                
                # Get probabilities
                probabilities = F.softmax(outputs, dim=1)
                
                # Get predictions
                _, predicted = outputs.max(1)
                
                # Statistics
                total_loss += loss.item() * images.size(0)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                if return_predictions:
                    all_predictions.extend(predicted.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                    all_probabilities.extend(probabilities.cpu().numpy())
        
        metrics = {
            'loss': total_loss / total,
            'accuracy': correct / total,
            'correct': correct,
            'total': total
        }
        
        if return_predictions:
            metrics['predictions'] = np.array(all_predictions)
            metrics['labels'] = np.array(all_labels)
            metrics['probabilities'] = np.array(all_probabilities)
        
        return metrics
    
    def predict(
        self,
        image: torch.Tensor,
        return_probabilities: bool = True
    ) -> Union[int, Tuple[int, np.ndarray]]:
        """
        Predict class for a single image.
        
        Args:
            image: Image tensor [3, H, W] or [1, 3, H, W]
            return_probabilities: Return class probabilities
            
        Returns:
            Predicted class index (and optionally probabilities)
        """
        self.model.eval()
        
        # Add batch dimension if needed
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        image = image.to(self.device)
        
        with torch.no_grad():
            outputs = self.model(image)
            probabilities = F.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
        
        pred_class = predicted.item()
        
        if return_probabilities:
            probs = probabilities[0].cpu().numpy()
            return pred_class, probs
        else:
            return pred_class
    
    def predict_batch(
        self,
        images: torch.Tensor
    ) -> Dict[str, np.ndarray]:
        """
        Predict classes for a batch of images.
        
        Args:
            images: Batch of images [batch, 3, H, W]
            
        Returns:
            Dictionary with predictions and probabilities
        """
        self.model.eval()
        
        images = images.to(self.device)
        
        with torch.no_grad():
            outputs = self.model(images)
            probabilities = F.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
        
        return {
            'predictions': predicted.cpu().numpy(),
            'probabilities': probabilities.cpu().numpy()
        }
    
    def load_checkpoint(self, checkpoint_path: str):
        """
        Load model from checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model_name = checkpoint.get('model_name', self.model_name)
        self.num_classes = checkpoint.get('num_classes', self.num_classes)
        self.class_names = checkpoint.get('class_names', self.class_names)
        
        print(f"✓ Loaded checkpoint from: {checkpoint_path}")
        if 'val_acc' in checkpoint:
            print(f"  Val Accuracy: {checkpoint['val_acc']*100:.2f}%")
        if 'epoch' in checkpoint:
            print(f"  Epoch: {checkpoint['epoch']}")


def create_classifier(
    model_name: str = "efficientnet_b0",
    num_classes: int = 3,
    class_names: Optional[List[str]] = None,
    pretrained: bool = True,
    checkpoint: Optional[str] = None,
    device: Optional[str] = None
) -> GlaucomaClassifier:
    """
    Factory function to create a classifier.
    
    Args:
        model_name: EfficientNet variant
        num_classes: Number of classes
        class_names: List of class names
        pretrained: Use pre-trained weights
        checkpoint: Path to checkpoint to load
        device: Device to use
        
    Returns:
        GlaucomaClassifier instance
    """
    classifier = GlaucomaClassifier(
        model_name=model_name,
        num_classes=num_classes,
        class_names=class_names,
        pretrained=pretrained,
        device=device
    )
    
    if checkpoint is not None:
        classifier.load_checkpoint(checkpoint)
    
    return classifier
