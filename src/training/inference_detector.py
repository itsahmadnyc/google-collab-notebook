"""
Inference script for RT-DETR v2 detector.
Test trained model on images and visualize results.
"""

import argparse
from pathlib import Path
import sys
import cv2
import numpy as np

sys.path.append(str(Path(__file__).parent.parent.parent))

from src.models.rtdetr import create_detector


def run_inference(args):
    """
    Run inference on images.
    
    Args:
        args: Command line arguments
    """
    print("=" * 80)
    print("RT-DETR v2 Detection - Inference")
    print("=" * 80)
    
    # Load model
    print(f"\nLoading model: {args.checkpoint}")
    detector = create_detector(
        checkpoint=args.checkpoint,
        device=args.device,
        conf_threshold=args.conf,
        iou_threshold=args.iou
    )
    
    info = detector.get_model_info()
    print(f"\nModel Info:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    # Get input images
    input_path = Path(args.input)
    
    if input_path.is_file():
        # Single image
        image_files = [input_path]
    elif input_path.is_dir():
        # Directory of images
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        image_files = []
        for ext in image_extensions:
            image_files.extend(input_path.glob(f"*{ext}"))
            image_files.extend(input_path.glob(f"*{ext.upper()}"))
    else:
        raise ValueError(f"Invalid input path: {input_path}")
    
    print(f"\nFound {len(image_files)} images to process")
    
    # Create output directory
    if args.output:
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Output directory: {output_dir}")
    
    # Process images
    print("\nRunning inference...")
    
    for i, image_file in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] Processing: {image_file.name}")
        
        # Run detection
        detections = detector.predict(
            source=str(image_file),
            conf=args.conf,
            iou=args.iou,
            img_size=args.img_size
        )
        
        if len(detections) == 0:
            print("  No detections")
            continue
        
        det = detections[0]
        num_objects = len(det['boxes'])
        print(f"  Found {num_objects} objects:")
        
        for j, (box, score, cls) in enumerate(zip(
            det['boxes'],
            det['scores'],
            det['classes']
        )):
            class_name = detector.class_names[cls]
            print(f"    [{j+1}] {class_name}: {score:.3f}")
            print(f"        BBox: [{box[0]:.1f}, {box[1]:.1f}, {box[2]:.1f}, {box[3]:.1f}]")
        
        # Visualize and save if requested
        if args.visualize or args.output:
            # Load image
            image = cv2.imread(str(image_file))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Visualize
            vis_image = detector.visualize_detections(
                image=image,
                detections=det,
                save_path=None,
                show=False
            )
            
            # Save
            if args.output:
                save_path = output_dir / f"det_{image_file.name}"
                cv2.imwrite(
                    str(save_path),
                    cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
                )
                print(f"  Saved: {save_path}")
            
            # Display
            if args.visualize:
                cv2.imshow(f"Detection - {image_file.name}", cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))
                key = cv2.waitKey(0)
                cv2.destroyAllWindows()
                
                if key == ord('q'):
                    print("\nStopping inference (user quit)")
                    break
        
        # Crop ROI if requested
        if args.crop:
            cropped, crop_info = detector.detect_and_crop(
                image=str(image_file),
                padding=args.crop_padding,
                target_class=args.crop_class
            )
            
            if cropped is not None and args.output:
                crop_path = output_dir / f"crop_{image_file.stem}_{crop_info['class_name']}.jpg"
                cv2.imwrite(
                    str(crop_path),
                    cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR)
                )
                print(f"  Cropped {crop_info['class_name']}: {crop_path}")
    
    print("\n" + "=" * 80)
    print("Inference Complete!")
    print("=" * 80)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Run RT-DETR v2 inference on images",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Model arguments
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint (.pt file)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu", "mps"],
        help="Device to use"
    )
    
    # Input/Output arguments
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input image or directory"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output directory (optional)"
    )
    
    # Inference arguments
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold"
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="IoU threshold for NMS"
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=640,
        help="Input image size"
    )
    
    # Visualization arguments
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Display results interactively"
    )
    parser.add_argument(
        "--crop",
        action="store_true",
        help="Save cropped regions"
    )
    parser.add_argument(
        "--crop-class",
        type=int,
        default=0,
        help="Class to crop (0=disc, 1=cup)"
    )
    parser.add_argument(
        "--crop-padding",
        type=int,
        default=10,
        help="Padding around bounding box"
    )
    
    args = parser.parse_args()
    
    # Run inference
    run_inference(args)


if __name__ == "__main__":
    main()
