#!/usr/bin/env python3
"""
Comprehensive evaluation script for trained glaucoma classifier.

Usage:
    python evaluate_classifier.py --checkpoint experiments/test_run/best.pth \
                                  --test-path data/split/pahud/test \
                                  --output results/evaluation
"""

import sys
from pathlib import Path
import argparse
import torch
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.models.efficientnet import GlaucomaClassifier
from src.data.classification_dataset import create_dataloaders
from src.evaluation import ModelEvaluator


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate trained glaucoma classifier",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate on test set
  python evaluate_classifier.py --checkpoint experiments/test_run/best.pth \\
                                --test-path data/split/pahud/test \\
                                --output results/evaluation

  # Evaluate with custom batch size
  python evaluate_classifier.py --checkpoint models/best_model.pth \\
                                --test-path data/split/pahud/test \\
                                --output results/eval_final \\
                                --batch-size 16

  # Evaluate on validation set
  python evaluate_classifier.py --checkpoint experiments/run_1/best.pth \\
                                --test-path data/split/pahud/val \\
                                --output results/val_eval \\
                                --dataset-name validation
        """
    )
    
    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to model checkpoint (.pth file)'
    )
    
    parser.add_argument(
        '--test-path',
        type=str,
        required=True,
        help='Path to test dataset directory'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output directory for results (default: auto-generated)'
    )
    
    parser.add_argument(
        '--model-name',
        type=str,
        default='efficientnet_b0',
        choices=['efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2',
                 'efficientnet_b3', 'efficientnet_b4', 'efficientnet_b5',
                 'efficientnet_b6', 'efficientnet_b7'],
        help='EfficientNet model architecture (default: efficientnet_b0)'
    )
    
    parser.add_argument(
        '--num-classes',
        type=int,
        default=3,
        help='Number of classes (default: 3)'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=8,
        help='Batch size for evaluation (default: 8)'
    )
    
    parser.add_argument(
        '--num-workers',
        type=int,
        default=4,
        help='Number of data loading workers (default: 4)'
    )
    
    parser.add_argument(
        '--img-size',
        type=int,
        default=224,
        help='Image size (default: 224)'
    )
    
    parser.add_argument(
        '--dataset-name',
        type=str,
        default='test',
        help='Name of dataset for reports (default: test)'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (default: auto-detect)'
    )
    
    return parser.parse_args()


def main():
    """Main evaluation function."""
    args = parse_args()
    
    # Validate paths
    checkpoint_path = Path(args.checkpoint)
    test_path = Path(args.test_path)
    
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found: {checkpoint_path}")
        sys.exit(1)
    
    if not test_path.exists():
        print(f"Error: Test dataset not found: {test_path}")
        sys.exit(1)
    
    # Setup output directory
    if args.output is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = f"results/evaluation_{timestamp}"
    else:
        output_dir = args.output
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Setup device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("\n" + "="*80)
    print("GLAUCOMA CLASSIFIER EVALUATION")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Checkpoint:    {checkpoint_path}")
    print(f"  Test Data:     {test_path}")
    print(f"  Output Dir:    {output_path}")
    print(f"  Model:         {args.model_name}")
    print(f"  Num Classes:   {args.num_classes}")
    print(f"  Batch Size:    {args.batch_size}")
    print(f"  Image Size:    {args.img_size}")
    print(f"  Device:        {device}")
    print()
    
    # Load model
    print("Loading model...")
    try:
        classifier = GlaucomaClassifier(
            model_name=args.model_name,
            num_classes=args.num_classes,
            device=device
        )
        classifier.load_checkpoint(str(checkpoint_path))
        print(f"✓ Model loaded successfully")
        print(f"  Parameters: {sum(p.numel() for p in classifier.model.parameters()):,}")
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    # Load test data
    print("\nLoading test data...")
    try:
        # Create a temporary dummy directory for train_dir (required parameter)
        # Only test_dir will actually be used
        from src.data.classification_dataset import ClassificationDataset
        
        # Create test dataset directly
        test_dataset = ClassificationDataset(
            root_dir=str(test_path),
            transform=None,  # Will use validation transform
            class_names=None  # Auto-detect
        )
        
        # Import validation transform
        from src.data.classification_dataset import get_val_transform
        test_dataset.transform = get_val_transform(args.img_size)
        
        # Create test loader
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        # Get class names from test loader
        class_names = test_loader.dataset.class_names
        print(f"✓ Test data loaded")
        print(f"  Samples: {len(test_loader.dataset)}")
        print(f"  Classes: {class_names}")
        
        # Check class distribution
        print(f"\n  Class Distribution:")
        from collections import Counter
        labels = [test_loader.dataset[i][1] for i in range(len(test_loader.dataset))]
        label_counts = Counter(labels)
        for class_name in class_names:
            class_idx = test_loader.dataset.class_to_idx[class_name]
            count = label_counts[class_idx]
            percentage = 100 * count / len(labels)
            print(f"    {class_name:12s}: {count:3d} ({percentage:5.1f}%)")
    
    except Exception as e:
        print(f"Error loading test data: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Create evaluator
    print("\nInitializing evaluator...")
    evaluator = ModelEvaluator(
        model=classifier,
        class_names=class_names,
        device=device
    )
    
    # Run evaluation
    try:
        metrics = evaluator.evaluate(
            data_loader=test_loader,
            output_dir=str(output_path),
            dataset_name=args.dataset_name
        )
        
        # Print summary
        print("\n" + "="*80)
        print("EVALUATION SUMMARY")
        print("="*80)
        print(f"\nOverall Metrics:")
        print(f"  Accuracy:          {metrics.accuracy:.4f}")
        print(f"  Balanced Accuracy: {metrics.balanced_accuracy:.4f}")
        print(f"  Macro F1-Score:    {metrics.f1_macro:.4f}")
        print(f"  Weighted F1-Score: {metrics.f1_weighted:.4f}")
        if metrics.roc_auc_macro is not None:
            print(f"  ROC-AUC (macro):   {metrics.roc_auc_macro:.4f}")
        print(f"  MCC:               {metrics.matthews_corrcoef:.4f}")
        print(f"  Cohen's Kappa:     {metrics.cohen_kappa:.4f}")
        
        print(f"\nPer-Class F1-Scores:")
        for class_name in class_names:
            f1 = metrics.f1_per_class[class_name]
            support = metrics.support_per_class[class_name] if metrics.support_per_class else "?"
            print(f"  {class_name:12s}: {f1:.4f} (n={support})")
        
        print(f"\nResults saved to: {output_path}")
        print("\nGenerated files:")
        print(f"  • {args.dataset_name}_metrics.json")
        print(f"  • {args.dataset_name}_confusion_matrix.png")
        print(f"  • {args.dataset_name}_confusion_matrix_normalized.png")
        if metrics.roc_auc_per_class is not None:
            print(f"  • {args.dataset_name}_roc_curves.png")
        print(f"  • {args.dataset_name}_per_class_metrics.png")
        print(f"  • {args.dataset_name}_report.txt")
        
        print("\n" + "="*80)
        print("✓ Evaluation completed successfully!")
        print("="*80 + "\n")
        
    except Exception as e:
        print(f"\nError during evaluation: {e}")
        import traceback
import utils.transport
import utils.session
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
