"""
Training script for RT-DETR v2 detection model.
Trains optic disc/cup detector for glaucoma analysis.
"""

import argparse
import yaml
from pathlib import Path
import sys
from datetime import datetime
import torch

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.models.rtdetr import RTDETRDetector


def create_data_yaml(
    train_path: str,
    val_path: str,
    num_classes: int,
    class_names: list,
    output_path: str
) -> str:
    """
    Create YOLO format data.yaml file.
    
    Args:
        train_path: Path to training images
        val_path: Path to validation images
        num_classes: Number of classes
        class_names: List of class names
        output_path: Path to save yaml file
        
    Returns:
        Path to created yaml file
    """
    data_config = {
        'path': str(Path(train_path).parent.parent.absolute()),
        'train': str(Path(train_path).name),
        'val': str(Path(val_path).name),
        'nc': num_classes,
        'names': class_names
    }
    
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        yaml.dump(data_config, f, default_flow_style=False)
    
    print(f"✓ Data config saved: {output_file}")
    return str(output_file)


def train_detector(args):
    """
    Train RT-DETR detector.
    
    Args:
        args: Command line arguments
    """
    print("=" * 80)
    print("RT-DETR v2 Detection Training")
    print("=" * 80)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Load configuration
    if args.config:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        print(f"✓ Configuration loaded: {args.config}")
    else:
        config = {}
    
    # Override with command line arguments
    model_config = config.get('model', {})
    training_config = config.get('training', {})
    data_config = config.get('data', {})
    
    # Model parameters
    model_size = args.model_size or model_config.get('architecture', 'rtdetr-l')
    num_classes = args.num_classes or model_config.get('num_classes', 2)
    pretrained = not args.no_pretrained
    
    # Training parameters
    epochs = args.epochs or training_config.get('epochs', 100)
    batch_size = args.batch_size or training_config.get('batch_size', 16)
    img_size = args.img_size or config.get('input', {}).get('image_size', [640, 640])[0]
    
    # Learning rate
    lr = args.lr or training_config.get('optimizer', {}).get('lr', 0.0001)
    
    # Data paths
    train_path = args.train_path or data_config.get('train_path')
    val_path = args.val_path or data_config.get('val_path')
    
    if not train_path or not val_path:
        raise ValueError("Training and validation paths must be provided")
    
    # Device
    device = args.device or config.get('device', 'cuda')
    if device == 'cuda' and not torch.cuda.is_available():
        print("⚠ CUDA not available, using CPU")
        device = 'cpu'
    
    # Class names
    class_names = ['optic_disc', 'optic_cup'] if num_classes == 2 else ['optic_disc']
    
    print(f"\nTraining Configuration:")
    print(f"  Model: {model_size}")
    print(f"  Classes: {num_classes} - {class_names}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Image size: {img_size}")
    print(f"  Learning rate: {lr}")
    print(f"  Device: {device}")
    print(f"  Pretrained: {pretrained}")
    print()
    
    # Create data.yaml for YOLO format
    data_yaml = create_data_yaml(
        train_path=train_path,
        val_path=val_path,
        num_classes=num_classes,
        class_names=class_names,
        output_path=args.output / "data.yaml"
    )
    
    # Create detector
    print("\nInitializing RT-DETR detector...")
    detector = RTDETRDetector(
        model_size=model_size,
        num_classes=num_classes,
        pretrained=pretrained,
        device=device
    )
    
    # Resume from checkpoint if provided
    if args.resume:
        print(f"\nResuming from checkpoint: {args.resume}")
        detector.load_checkpoint(args.resume)
    
    # Start training
    print("\n" + "=" * 80)
    print("Starting Training...")
    print("=" * 80)
    print()
    
    try:
        results = detector.train(
            data_yaml=data_yaml,
            epochs=epochs,
            batch_size=batch_size,
            img_size=img_size,
            project=str(args.output),
            name=args.name,
            resume=bool(args.resume),
            lr0=lr,
            patience=args.patience,
            save=True,
            verbose=True
        )
        
        print("\n" + "=" * 80)
        print("Training Completed Successfully!")
        print("=" * 80)
        
        # Validate
        print("\nRunning validation...")
        metrics = detector.validate(
            data_yaml=data_yaml,
            batch_size=batch_size,
            img_size=img_size
        )
        
        print("\nValidation Metrics:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.4f}")
        
        # Save final model
        save_path = args.output / args.name / "weights" / "final.pt"
        detector.save_checkpoint(str(save_path))
        
        print(f"\n✓ Model saved: {save_path}")
        print(f"\nEnd time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n\nError during training: {e}")
        raise


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Train RT-DETR v2 for optic disc/cup detection",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Model arguments
    parser.add_argument(
        "--config",
        type=str,
        default="config/detection_config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--model-size",
        type=str,
        choices=["rtdetr-l", "rtdetr-x"],
        help="RT-DETR model size"
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        help="Number of detection classes (1 or 2)"
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Don't use pretrained weights"
    )
    
    # Training arguments
    parser.add_argument(
        "--epochs",
        type=int,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Batch size"
    )
    parser.add_argument(
        "--img-size",
        type=int,
        help="Input image size"
    )
    parser.add_argument(
        "--lr",
        type=float,
        help="Learning rate"
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=15,
        help="Early stopping patience"
    )
    
    # Data arguments
    parser.add_argument(
        "--train-path",
        type=str,
        help="Path to training data"
    )
    parser.add_argument(
        "--val-path",
        type=str,
        help="Path to validation data"
    )
    
    # Output arguments
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/rtdetr"),
        help="Output directory"
    )
    parser.add_argument(
        "--name",
        type=str,
        default="train",
        help="Experiment name"
    )
    
    # Other arguments
    parser.add_argument(
        "--device",
        type=str,
        choices=["cuda", "cpu", "mps"],
        help="Device to use"
    )
    parser.add_argument(
        "--resume",
        type=str,
        help="Resume from checkpoint"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    # Create output directory
    args.output.mkdir(parents=True, exist_ok=True)
    
    # Train
    train_detector(args)


if __name__ == "__main__":
    main()
