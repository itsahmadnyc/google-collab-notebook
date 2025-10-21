"""
Organize Pahud dataset into a cleaner structure for classification training.

Consolidates multiple Normal and Suspect folders into three main classes:
- Normal
- Glaucoma  
- Suspect
"""

import os
import shutil
from pathlib import Path
from typing import Dict
import argparse


def organize_pahud_dataset(
    input_dir: str = "data/raw/pahud",
    output_dir: str = "data/organized/pahud"
) -> Dict[str, int]:
    """
    Organize Pahud dataset into Normal/Glaucoma/Suspect structure.
    
    Args:
        input_dir: Path to raw Pahud dataset
        output_dir: Path for organized output
        
    Returns:
        Dictionary with image counts per class
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # Create output directories
    for class_name in ["Normal", "Glaucoma", "Suspect"]:
        (output_path / class_name).mkdir(parents=True, exist_ok=True)
    
    # Mapping of source folders to target classes
    folder_mapping = {
        "Normal 1": "Normal",
        "Normal 2": "Normal",
        "Normal 4": "Normal",
        "Normal 5": "Normal",
        "normal 3": "Normal",
        "Glaucoma": "Glaucoma",
        "Suspect Glaucoma 2": "Suspect",
        "Suspect_Glaucoma 1": "Suspect",
    }
    
    counts = {"Normal": 0, "Glaucoma": 0, "Suspect": 0}
    
    print("=" * 80)
    print("Organizing Pahud Dataset")
    print("=" * 80)
    print(f"Input:  {input_path}")
    print(f"Output: {output_path}")
    print()
    
    # Process each source folder
    for source_folder, target_class in folder_mapping.items():
        source_path = input_path / source_folder
        
        if not source_path.exists():
            print(f"⚠ Warning: {source_folder} not found, skipping...")
            continue
        
        # Find all images
        image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]
        images = []
        for ext in image_extensions:
            images.extend(source_path.glob(f"*{ext}"))
            images.extend(source_path.glob(f"*{ext.upper()}"))
        
        # Copy images to target class folder
        for img_path in images:
            # Create unique filename: source_folder_original_name.ext
            safe_folder_name = source_folder.replace(" ", "_").replace("/", "_")
            new_filename = f"{safe_folder_name}_{img_path.name}"
            target_path = output_path / target_class / new_filename
            
            shutil.copy2(img_path, target_path)
            counts[target_class] += 1
        
        print(f"✓ Copied {len(images):3d} images from '{source_folder}' to '{target_class}'")
    
    print()
    print("=" * 80)
    print("Dataset Organization Complete!")
    print("=" * 80)
    print(f"Normal:   {counts['Normal']:3d} images")
    print(f"Glaucoma: {counts['Glaucoma']:3d} images")
    print(f"Suspect:  {counts['Suspect']:3d} images")
    print(f"Total:    {sum(counts.values()):3d} images")
    print()
    
    return counts


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Organize Pahud dataset for classification training"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/raw/pahud",
        help="Input directory with raw Pahud dataset"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/organized/pahud",
        help="Output directory for organized dataset"
    )
    
    args = parser.parse_args()
    
    # Organize dataset
    counts = organize_pahud_dataset(args.input, args.output)
    
    print(f"Organized dataset saved to: {args.output}")
    print("\nNext steps:")
    print("1. Preprocess images:")
    print(f"   python src/data/preprocessing.py --input {args.output} --output data/processed/pahud --resize 224 224")
    print("\n2. Split dataset:")
    print("   python src/data/split_dataset.py --input data/processed/pahud --output data/split/pahud")


if __name__ == "__main__":
    main()
