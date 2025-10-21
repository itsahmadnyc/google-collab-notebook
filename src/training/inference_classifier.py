"""
Inference script for glaucoma classification.

Example usage:
    # Single image
    python src/training/inference_classifier.py \
        --checkpoint experiments/efficientnet/best.pth \
        --input path/to/fundus.jpg \
        --visualize

    # Batch inference
    python src/training/inference_classifier.py \
        --checkpoint experiments/efficientnet/best.pth \
        --input path/to/images/ \
        --output results/predictions.json
"""

import argparse
import sys
from pathlib import Path
import torch
import json
import cv2
import numpy as np
from typing import List, Dict

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.models.efficientnet import create_classifier
from src.data.classification_dataset import load_image_for_inference


def visualize_prediction(
    image_path: str,
    prediction: int,
    probabilities: np.ndarray,
    class_names: List[str],
    output_path: str = None
):
    """
    Visualize prediction on image.
    
    Args:
        image_path: Path to original image
        prediction: Predicted class index
        probabilities: Class probabilities
        class_names: List of class names
        output_path: Path to save visualization (optional)
    """
    # Load original image
    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Resize for display
    display_size = 512
    h, w = image.shape[:2]
    scale = display_size / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    image = cv2.resize(image, (new_w, new_h))
    
    # Create visualization
    vis_height = 200
    vis = np.ones((new_h + vis_height, new_w, 3), dtype=np.uint8) * 255
    vis[:new_h, :new_w] = image
    
    # Draw prediction info
    pred_class = class_names[prediction]
    pred_prob = probabilities[prediction]
    
    # Main prediction
    text = f"Prediction: {pred_class} ({pred_prob*100:.1f}%)"
    cv2.putText(
        vis, text, (10, new_h + 40),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2
    )
    
    # Draw probability bars
    bar_width = new_w - 20
    bar_height = 30
    y_start = new_h + 70
    
    for i, (cls, prob) in enumerate(zip(class_names, probabilities)):
        y = y_start + i * (bar_height + 10)
        
        # Background bar
        cv2.rectangle(
            vis, (10, y), (10 + bar_width, y + bar_height),
            (200, 200, 200), -1
        )
        
        # Probability bar
        filled_width = int(bar_width * prob)
        color = (0, 200, 0) if i == prediction else (100, 100, 100)
        cv2.rectangle(
            vis, (10, y), (10 + filled_width, y + bar_height),
            color, -1
        )
        
        # Class name and percentage
        text = f"{cls}: {prob*100:.1f}%"
        cv2.putText(
            vis, text, (15, y + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
        )
    
    # Convert back to BGR for OpenCV
    vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
    
    if output_path:
        cv2.imwrite(output_path, vis)
        print(f"  Saved visualization to: {output_path}")
    else:
        # Display
        cv2.imshow("Prediction", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_inference(
    checkpoint_path: str,
    input_path: str,
    output_path: str = None,
    visualize: bool = False,
    image_size: int = 224,
    device: str = None
):
    """
    Run inference on image(s).
    
    Args:
        checkpoint_path: Path to model checkpoint
        input_path: Path to image file or directory
        output_path: Path to save results (JSON for batch, image for single)
        visualize: Show/save visualization
        image_size: Image size for inference
        device: Device to use
    """
    print("\n" + "="*80)
    print("Glaucoma Classification Inference")
    print("="*80)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Input: {input_path}")
    print("="*80 + "\n")
    
    # Load checkpoint to get model info
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model_name = checkpoint.get('model_name', 'efficientnet_b0')
    num_classes = checkpoint.get('num_classes', 3)
    class_names = checkpoint.get('class_names', [f"Class_{i}" for i in range(num_classes)])
    
    print(f"Model: {model_name}")
    print(f"Classes: {', '.join(class_names)}")
    print()
    
    # Create classifier and load checkpoint
    classifier = create_classifier(
        model_name=model_name,
        num_classes=num_classes,
        class_names=class_names,
        checkpoint=checkpoint_path,
        device=device
    )
    
    input_path = Path(input_path)
    
    # Single image inference
    if input_path.is_file():
        print(f"Processing image: {input_path}")
        
        # Load and preprocess image
        image_tensor = load_image_for_inference(str(input_path), image_size)
        
        # Predict
        pred_class, probabilities = classifier.predict(
            image_tensor,
            return_probabilities=True
        )
        
        pred_name = class_names[pred_class]
        pred_prob = probabilities[pred_class]
        
        print(f"\nPrediction: {pred_name} ({pred_prob*100:.2f}%)")
        print("\nProbabilities:")
        for cls, prob in zip(class_names, probabilities):
            bar = "█" * int(prob * 30)
            print(f"  {cls:12s} [{bar:30s}] {prob*100:5.2f}%")
        
        # Visualize
        if visualize:
            if output_path:
                vis_path = output_path
            else:
                vis_path = input_path.parent / f"{input_path.stem}_prediction.jpg"
            
            visualize_prediction(
                str(input_path),
                pred_class,
                probabilities,
                class_names,
                str(vis_path)
            )
        
        # Save results
        results = {
            'image': str(input_path),
            'prediction': pred_name,
            'confidence': float(pred_prob),
            'probabilities': {
                cls: float(prob) for cls, prob in zip(class_names, probabilities)
            }
        }
        
        if output_path and not visualize:
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\nResults saved to: {output_path}")
    
    # Batch inference
    elif input_path.is_dir():
        print(f"Processing directory: {input_path}")
        
        # Find all images
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        for ext in image_extensions:
            image_files.extend(input_path.glob(f"*{ext}"))
            image_files.extend(input_path.glob(f"*{ext.upper()}"))
        
        image_files = sorted(image_files)
        print(f"Found {len(image_files)} images\n")
        
        # Process each image
        results = []
        for img_path in image_files:
            print(f"Processing: {img_path.name}")
            
            # Load and predict
            image_tensor = load_image_for_inference(str(img_path), image_size)
            pred_class, probabilities = classifier.predict(
                image_tensor,
                return_probabilities=True
            )
            
            pred_name = class_names[pred_class]
            pred_prob = probabilities[pred_class]
            
            print(f"  → {pred_name} ({pred_prob*100:.2f}%)")
            
            # Store result
            result = {
                'image': img_path.name,
                'prediction': pred_name,
                'confidence': float(pred_prob),
                'probabilities': {
                    cls: float(prob) for cls, prob in zip(class_names, probabilities)
                }
            }
            results.append(result)
            
            # Visualize if requested
            if visualize:
                vis_dir = Path(output_path) if output_path else input_path / "predictions"
                vis_dir.mkdir(exist_ok=True)
                vis_path = vis_dir / f"{img_path.stem}_prediction.jpg"
                
                visualize_prediction(
                    str(img_path),
                    pred_class,
                    probabilities,
                    class_names,
                    str(vis_path)
                )
        
        # Save batch results
        if output_path:
            output_file = Path(output_path)
            if output_file.suffix != '.json':
                output_file = output_file / "predictions.json"
            
            output_file.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_file, 'w') as f:
                json.dump(results, f, indent=2)
            
            print(f"\nResults saved to: {output_file}")
        
        # Print summary
        print("\n" + "="*80)
        print("Batch Inference Summary")
        print("="*80)
        
        class_counts = {cls: 0 for cls in class_names}
        for result in results:
            class_counts[result['prediction']] += 1
        
        print(f"Total images: {len(results)}")
        print("\nPredictions:")
        for cls, count in class_counts.items():
            percentage = 100 * count / len(results) if results else 0
            print(f"  {cls:12s}: {count:3d} ({percentage:5.1f}%)")
        print("="*80 + "\n")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Run inference with trained glaucoma classifier"
    )
    
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint (.pth file)"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input image or directory"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save results (JSON for batch, image for visualization)"
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Create and save visualization"
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Image size for inference"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help="Device to use (default: auto-detect)"
    )
    
    args = parser.parse_args()
    
    # Run inference
    run_inference(
        checkpoint_path=args.checkpoint,
        input_path=args.input,
        output_path=args.output,
        visualize=args.visualize,
        image_size=args.image_size,
        device=args.device
    )


if __name__ == "__main__":
    main()
