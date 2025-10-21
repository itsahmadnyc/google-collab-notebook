"""
Training script for glaucoma classification with EfficientNet.

Example usage:
    python src/training/train_classifier.py \
        --train-path data/split/pahud/train \
        --val-path data/split/pahud/val \
        --model efficientnet_b0 \
        --epochs 100 \
        --batch-size 16 \
        --learning-rate 0.0001

With config file:
    python src/training/train_classifier.py \
        --config config/classification_config.yaml
"""

import argparse
import sys
from pathlib import Path
import torch
import yaml

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.models.efficientnet import create_classifier
from src.data.classification_dataset import create_dataloaders


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def train_classifier(
    train_path: str,
    val_path: str = None,
    model_name: str = "efficientnet_b0",
    epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    image_size: int = 224,
    num_workers: int = 4,
    use_class_weights: bool = True,
    output_dir: str = "experiments/efficientnet",
    early_stopping_patience: int = 10,
    device: str = None,
    pretrained: bool = True,
    dropout: float = 0.3,
    resume_checkpoint: str = None
):
    """
    Train EfficientNet classifier.
    
    Args:
        train_path: Path to training data directory
        val_path: Path to validation data directory
        model_name: EfficientNet variant (efficientnet_b0 to efficientnet_b7)
        epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Initial learning rate
        weight_decay: L2 regularization coefficient
        image_size: Input image size
        num_workers: Number of data loading workers
        use_class_weights: Use class weights for imbalanced data
        output_dir: Directory to save checkpoints
        early_stopping_patience: Early stopping patience
        device: Device to use (cuda/cpu/None for auto)
        pretrained: Use ImageNet pre-trained weights
        dropout: Dropout rate
    """
    print("\n" + "="*80)
    print("Glaucoma Classification Training")
    print("="*80)
    print(f"Model: {model_name}")
    print(f"Training data: {train_path}")
    print(f"Validation data: {val_path}")
    print(f"Output directory: {output_dir}")
    print("="*80 + "\n")
    
    # Create data loaders
    loaders = create_dataloaders(
        train_dir=train_path,
        val_dir=val_path,
        batch_size=batch_size,
        num_workers=num_workers,
        image_size=image_size
    )
    
    train_loader = loaders['train']
    val_loader = loaders.get('val', None)
    class_names = loaders['class_names']
    class_weights = loaders['class_weights'] if use_class_weights else None
    
    # Create classifier
    classifier = create_classifier(
        model_name=model_name,
        num_classes=len(class_names),
        class_names=class_names,
        pretrained=pretrained,
        device=device
    )
    
    # Resume from checkpoint if specified
    start_epoch = 0
    if resume_checkpoint:
        print(f"\n📂 Resuming training from: {resume_checkpoint}")
        checkpoint = torch.load(resume_checkpoint, map_location=classifier.device)
        classifier.model.load_state_dict(checkpoint['model_state_dict'])
        start_epoch = checkpoint.get('epoch', 0) + 1
        print(f"✓ Resumed from epoch {checkpoint.get('epoch', 0)}")
        print(f"  Best Val Acc: {checkpoint.get('best_val_acc', 0):.2%}")
        print(f"  Starting from epoch {start_epoch}\n")
    
    # Train
    history = classifier.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        class_weights=class_weights,
        save_dir=output_dir,
        early_stopping_patience=early_stopping_patience,
        use_amp=True,
        start_epoch=start_epoch
    )
    
    print("\n" + "="*80)
    print("Training finished!")
    print("="*80)
    print(f"Checkpoints saved to: {output_dir}")
    print(f"  - best.pth: Best validation accuracy model")
    print(f"  - last.pth: Last epoch model")
    print(f"  - history.json: Training history")
    print("\nNext steps:")
    print(f"1. Evaluate on test set:")
    print(f"   python src/evaluation/evaluate_classifier.py \\")
    print(f"       --checkpoint {output_dir}/best.pth \\")
    print(f"       --test-path data/split/pahud/test")
    print(f"\n2. Run inference:")
    print(f"   python src/training/inference_classifier.py \\")
    print(f"       --checkpoint {output_dir}/best.pth \\")
    print(f"       --input path/to/fundus/image.jpg")
    print("="*80 + "\n")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Train EfficientNet for glaucoma classification"
    )
    
    # Data arguments
    parser.add_argument(
        "--train-path",
        type=str,
        required=True,
        help="Path to training data directory"
    )
    parser.add_argument(
        "--val-path",
        type=str,
        default=None,
        help="Path to validation data directory"
    )
    
    # Model arguments
    parser.add_argument(
        "--model",
        type=str,
        default="efficientnet_b0",
        choices=[
            "efficientnet_b0", "efficientnet_b1", "efficientnet_b2",
            "efficientnet_b3", "efficientnet_b4", "efficientnet_b5",
            "efficientnet_b6", "efficientnet_b7"
        ],
        help="EfficientNet variant"
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        default=True,
        help="Use ImageNet pre-trained weights"
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.3,
        help="Dropout rate"
    )
    
    # Training arguments
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Initial learning rate"
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="L2 regularization coefficient"
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Input image size"
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of data loading workers"
    )
    parser.add_argument(
        "--use-class-weights",
        action="store_true",
        default=True,
        help="Use class weights for imbalanced data"
    )
    parser.add_argument(
        "--early-stopping",
        type=int,
        default=10,
        help="Early stopping patience (epochs)"
    )
    
    # Output arguments
    parser.add_argument(
        "--output",
        type=str,
        default="experiments/efficientnet",
        help="Output directory for checkpoints"
    )
    
    # Device argument
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help="Device to use (default: auto-detect)"
    )
    
    # Resume training
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from (e.g., experiments/run_1/last.pth)"
    )
    
    # Config file argument
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (overrides other arguments)"
    )
    
    args = parser.parse_args()
    
    # Load config if provided
    if args.config is not None:
        print(f"Loading configuration from: {args.config}")
        config = load_config(args.config)
        
        # Override args with config values
        for key, value in config.items():
            if hasattr(args, key):
                setattr(args, key, value)
    
    # Train classifier
    train_classifier(
        train_path=args.train_path,
        val_path=args.val_path,
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        image_size=args.image_size,
        num_workers=args.num_workers,
        use_class_weights=args.use_class_weights,
        output_dir=args.output,
        early_stopping_patience=args.early_stopping,
        device=args.device,
        pretrained=args.pretrained,
        dropout=args.dropout,
        resume_checkpoint=args.resume
    )


if __name__ == "__main__":
    main()
