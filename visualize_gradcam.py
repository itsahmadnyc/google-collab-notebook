#!/usr/bin/env python3
"""
Generate Grad-CAM visualizations for glaucoma classification model.

Grad-CAM shows which regions of the image are important for the model's
predictions, providing visual explanations for model decisions.

Usage:
    python visualize_gradcam.py --checkpoint best.pth \
                                --images data/split/pahud/test \
                                --output results/gradcam
"""

import sys
from pathlib import Path
import argparse
import torch
import numpy as np
from PIL import Image
import cv2

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.models.efficientnet import GlaucomaClassifier
from src.data.classification_dataset import get_val_transform
from src.visualization import GradCAM, generate_gradcam_heatmap, visualize_gradcam


def load_image(image_path: str, img_size: int = 224):
    """
    Load and preprocess an image.
    
    Returns:
        Tuple of (preprocessed_tensor, original_array)
    """
    # Load original image
    image = Image.open(image_path).convert('RGB')
    original = np.array(image)
    
    # Preprocess for model
    transform = get_val_transform(img_size)
    transformed = transform(image=original)
    tensor = transformed['image']
    
    return tensor, original


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate Grad-CAM visualizations for glaucoma classifier",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Visualize single image
  python visualize_gradcam.py --checkpoint experiments/run_1/best.pth \\
                              --images data/split/pahud/test/Glaucoma/image1.jpg \\
                              --output results/gradcam

  # Visualize all images in directory
  python visualize_gradcam.py --checkpoint experiments/run_1/best.pth \\
                              --images data/split/pahud/test/Glaucoma \\
                              --output results/gradcam_glaucoma

  # Use specific target layer
  python visualize_gradcam.py --checkpoint experiments/run_1/best.pth \\
                              --images test_image.jpg \\
                              --output results/gradcam \\
                              --target-layer features

  # Process limited number of images
  python visualize_gradcam.py --checkpoint experiments/run_1/best.pth \\
                              --images data/split/pahud/test \\
                              --output results/gradcam \\
                              --max-images 10
        """
    )
    
    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to model checkpoint (.pth file)'
    )
    
    parser.add_argument(
        '--images',
        type=str,
        required=True,
        help='Path to image file or directory'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='results/gradcam',
        help='Output directory for visualizations (default: results/gradcam)'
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
        '--target-layer',
        type=str,
        default=None,
        help='Target layer for Grad-CAM. If not specified, uses last conv layer.'
    )
    
    parser.add_argument(
        '--img-size',
        type=int,
        default=224,
        help='Image size for model input (default: 224)'
    )
    
    parser.add_argument(
        '--max-images',
        type=int,
        default=None,
        help='Maximum number of images to process (default: all)'
    )
    
    parser.add_argument(
        '--alpha',
        type=float,
        default=0.4,
        help='Heatmap overlay transparency (0-1, default: 0.4)'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (default: auto-detect)'
    )
    
    return parser.parse_args()


def main():
    """Main function."""
    args = parse_args()
    
    # Validate paths
    checkpoint_path = Path(args.checkpoint)
    images_path = Path(args.images)
    output_path = Path(args.output)
    
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found: {checkpoint_path}")
        sys.exit(1)
    
    if not images_path.exists():
        print(f"Error: Images path not found: {images_path}")
        sys.exit(1)
    
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Setup device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("\n" + "="*80)
    print("GRAD-CAM VISUALIZATION")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Checkpoint:    {checkpoint_path}")
    print(f"  Images:        {images_path}")
    print(f"  Output:        {output_path}")
    print(f"  Model:         {args.model_name}")
    print(f"  Target Layer:  {args.target_layer or 'Auto (last conv)'}")
    print(f"  Device:        {device}")
    print(f"  Alpha:         {args.alpha}")
    
    # Load model
    print("\nLoading model...")
    try:
        classifier = GlaucomaClassifier(
            model_name=args.model_name,
            num_classes=args.num_classes,
            device=device
        )
        classifier.load_checkpoint(str(checkpoint_path))
        print(f"✓ Model loaded successfully")
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    # Get class names
    class_names = [f"Class_{i}" for i in range(args.num_classes)]
    
    # Try to get actual class names from a dataset directory
    if images_path.is_dir():
        subdirs = [d for d in images_path.iterdir() if d.is_dir()]
        if subdirs and len(subdirs) <= args.num_classes:
            class_names = sorted([d.name for d in subdirs])
    
    print(f"  Classes: {class_names}")
    
    # Collect image paths
    print("\nCollecting images...")
    if images_path.is_file():
        image_paths = [images_path]
    else:
        # Recursively find all images
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        image_paths = []
        for ext in image_extensions:
            image_paths.extend(images_path.rglob(f"*{ext}"))
            image_paths.extend(images_path.rglob(f"*{ext.upper()}"))
        image_paths = sorted(set(image_paths))
    
    if not image_paths:
        print(f"Error: No images found in {images_path}")
        sys.exit(1)
    
    # Limit number of images if specified
    if args.max_images:
        image_paths = image_paths[:args.max_images]
    
    print(f"✓ Found {len(image_paths)} images to process")
    
    # Initialize Grad-CAM
    print("\nInitializing Grad-CAM...")
    gradcam = GradCAM(
        model=classifier.model,
        target_layer=args.target_layer,
        device=device
    )
    print(f"✓ Using layer: {gradcam.target_layer}")
    
    # Process images
    print(f"\nGenerating Grad-CAM visualizations...")
    print("="*80)
    
    for idx, img_path in enumerate(image_paths, 1):
        try:
            # Load image
            image_tensor, original_image = load_image(str(img_path), args.img_size)
            
            # Generate Grad-CAM
            cam, pred_class, probs = generate_gradcam_heatmap(
                model=classifier.model,
                image=image_tensor,
                target_layer=args.target_layer,
                device=device
            )
            
            # Create output filename
            stem = img_path.stem
            pred_name = class_names[pred_class]
            confidence = probs[0, pred_class].item()
            output_filename = f"{stem}_{pred_name}_{confidence:.2f}.png"
            save_path = output_path / output_filename
            
            # Visualize
            visualize_gradcam(
                original_image=original_image,
                cam=cam,
                predicted_class=pred_class,
                class_names=class_names,
                probabilities=probs,
                save_path=str(save_path),
                alpha=args.alpha
            )
            
            print(f"[{idx}/{len(image_paths)}] {img_path.name} → "
                  f"{pred_name} ({confidence:.1%}) → {output_filename}")
        
        except Exception as e:
            print(f"[{idx}/{len(image_paths)}] Error processing {img_path.name}: {e}")
            continue
    
    print("="*80)
    print(f"\n✓ Generated {len(list(output_path.glob('*.png')))} visualizations")
    print(f"  Saved to: {output_path}")
    
    print("\n" + "="*80)
    print("Grad-CAM generation complete!")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
