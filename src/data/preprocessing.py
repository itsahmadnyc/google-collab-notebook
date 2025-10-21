"""
Image preprocessing utilities for glaucoma detection project.
Handles image resizing, normalization, and format conversion.
"""

import os
import argparse
import json
from pathlib import Path
from typing import Tuple, Optional, List, Dict
import shutil
from tqdm import tqdm
import numpy as np
import cv2
from PIL import Image


class ImagePreprocessor:
    """Preprocesses fundus images for glaucoma detection."""
    
    def __init__(
        self,
        target_size: Tuple[int, int] = (640, 640),
        maintain_aspect_ratio: bool = False,
        normalize: bool = False,
        output_format: str = "jpg"
    ):
        """
        Initialize the preprocessor.
        
        Args:
            target_size: Target image size (height, width)
            maintain_aspect_ratio: Whether to maintain aspect ratio
            normalize: Whether to normalize pixel values
            output_format: Output image format (jpg, png)
        """
        self.target_size = target_size
        self.maintain_aspect_ratio = maintain_aspect_ratio
        self.normalize = normalize
        self.output_format = output_format.lower()
        
        # Statistics for the dataset
        self.dataset_stats = {
            'mean': None,
            'std': None,
            'min': None,
            'max': None
        }
    
    def preprocess_image(
        self,
        image_path: Path,
        output_path: Path
    ) -> Optional[Dict]:
        """
        Preprocess a single image.
        
        Args:
            image_path: Path to input image
            output_path: Path to save processed image
            
        Returns:
            Dictionary with image metadata
        """
        try:
            # Read image
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"Warning: Could not read image: {image_path}")
                return None
            
            # Convert BGR to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            original_shape = image.shape[:2]
            
            # Resize image
            if self.maintain_aspect_ratio:
                image = self._resize_with_padding(image, self.target_size)
            else:
                image = cv2.resize(image, (self.target_size[1], self.target_size[0]))
            
            # Normalize if requested
            if self.normalize:
                image = self._normalize_image(image)
            
            # Create output directory
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Save image
            if self.output_format == 'jpg':
                # Convert back to BGR for cv2.imwrite
                image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(output_path), image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            else:
                image_pil = Image.fromarray(image)
                image_pil.save(output_path)
            
            # Return metadata
            return {
                'original_path': str(image_path),
                'processed_path': str(output_path),
                'original_size': original_shape,
                'processed_size': image.shape[:2],
                'format': self.output_format
            }
            
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return None
    
    def _resize_with_padding(
        self,
        image: np.ndarray,
        target_size: Tuple[int, int]
    ) -> np.ndarray:
        """
        Resize image while maintaining aspect ratio with padding.
        
        Args:
            image: Input image
            target_size: Target size (height, width)
            
        Returns:
            Resized and padded image
        """
        h, w = image.shape[:2]
        target_h, target_w = target_size
        
        # Calculate scaling factor
        scale = min(target_w / w, target_h / h)
        
        # Calculate new size
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # Resize image
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Create padded image (black background)
        padded = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        
        # Calculate padding
        pad_top = (target_h - new_h) // 2
        pad_left = (target_w - new_w) // 2
        
        # Place resized image in center
        padded[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized
        
        return padded
    
    def _normalize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize image to [0, 1] range.
        
        Args:
            image: Input image
            
        Returns:
            Normalized image
        """
        return (image.astype(np.float32) / 255.0 * 255).astype(np.uint8)
    
    def process_directory(
        self,
        input_dir: Path,
        output_dir: Path,
        preserve_structure: bool = True,
        image_extensions: Optional[List[str]] = None
    ) -> Dict:
        """
        Process all images in a directory.
        
        Args:
            input_dir: Input directory path
            output_dir: Output directory path
            preserve_structure: Whether to preserve directory structure
            image_extensions: List of image extensions to process
            
        Returns:
            Dictionary with processing statistics
        """
        if image_extensions is None:
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
        
        # Find all images
        image_files = []
        for ext in image_extensions:
            image_files.extend(list(input_dir.rglob(f"*{ext}")))
            image_files.extend(list(input_dir.rglob(f"*{ext.upper()}")))
        
        print(f"Found {len(image_files)} images to process")
        
        # Process images
        processed_count = 0
        failed_count = 0
        metadata_list = []
        
        for image_path in tqdm(image_files, desc="Processing images"):
            # Determine output path
            if preserve_structure:
                relative_path = image_path.relative_to(input_dir)
                output_path = output_dir / relative_path
            else:
                output_path = output_dir / image_path.name
            
            # Change extension if needed
            output_path = output_path.with_suffix(f'.{self.output_format}')
            
            # Process image
            metadata = self.preprocess_image(image_path, output_path)
            
            if metadata is not None:
                processed_count += 1
                metadata_list.append(metadata)
            else:
                failed_count += 1
        
        # Save metadata
        metadata_file = output_dir / "preprocessing_metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump({
                'total_images': len(image_files),
                'processed': processed_count,
                'failed': failed_count,
                'target_size': self.target_size,
                'maintain_aspect_ratio': self.maintain_aspect_ratio,
                'normalize': self.normalize,
                'output_format': self.output_format,
                'images': metadata_list
            }, f, indent=2)
        
        print(f"\nProcessing complete:")
        print(f"  Processed: {processed_count}")
        print(f"  Failed: {failed_count}")
        print(f"  Metadata saved to: {metadata_file}")
        
        return {
            'total': len(image_files),
            'processed': processed_count,
            'failed': failed_count
        }
    
    def compute_dataset_statistics(
        self,
        input_dir: Path,
        num_samples: Optional[int] = None
    ) -> Dict:
        """
        Compute mean and std of dataset for normalization.
        
        Args:
            input_dir: Directory containing images
            num_samples: Number of samples to use (None = all)
            
        Returns:
            Dictionary with statistics
        """
        # Find all images
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        for ext in image_extensions:
            image_files.extend(list(input_dir.rglob(f"*{ext}")))
        
        if num_samples is not None:
            import random
            random.shuffle(image_files)
            image_files = image_files[:num_samples]
        
        print(f"Computing statistics from {len(image_files)} images...")
        
        # Compute statistics
        pixel_sum = np.zeros(3, dtype=np.float64)
        pixel_sum_sq = np.zeros(3, dtype=np.float64)
        pixel_count = 0
        
        for image_path in tqdm(image_files, desc="Computing statistics"):
            try:
                image = cv2.imread(str(image_path))
                if image is None:
                    continue
                
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                image = image.astype(np.float64) / 255.0
                
                pixel_sum += image.sum(axis=(0, 1))
                pixel_sum_sq += (image ** 2).sum(axis=(0, 1))
                pixel_count += image.shape[0] * image.shape[1]
                
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                continue
        
        # Calculate mean and std
        mean = pixel_sum / pixel_count
        std = np.sqrt(pixel_sum_sq / pixel_count - mean ** 2)
        
        stats = {
            'mean': mean.tolist(),
            'std': std.tolist(),
            'num_images': len(image_files),
            'num_pixels': int(pixel_count)
        }
        
        print(f"\nDataset Statistics:")
        print(f"  Mean (RGB): {mean}")
        print(f"  Std (RGB): {std}")
        
        return stats


def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(
        description="Preprocess fundus images for glaucoma detection",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input directory containing images"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output directory for processed images"
    )
    
    parser.add_argument(
        "--resize",
        type=int,
        nargs=2,
        default=[640, 640],
        metavar=("HEIGHT", "WIDTH"),
        help="Target image size (default: 640 640)"
    )
    
    parser.add_argument(
        "--maintain-aspect-ratio",
        action="store_true",
        help="Maintain aspect ratio with padding"
    )
    
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Normalize pixel values"
    )
    
    parser.add_argument(
        "--format",
        type=str,
        default="jpg",
        choices=["jpg", "png"],
        help="Output image format (default: jpg)"
    )
    
    parser.add_argument(
        "--compute-stats",
        action="store_true",
        help="Compute dataset statistics (mean, std)"
    )
    
    args = parser.parse_args()
    
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    
    if not input_dir.exists():
        print(f"Error: Input directory does not exist: {input_dir}")
        return
    
    # Create preprocessor
    preprocessor = ImagePreprocessor(
        target_size=tuple(args.resize),
        maintain_aspect_ratio=args.maintain_aspect_ratio,
        normalize=args.normalize,
        output_format=args.format
    )
    
    # Compute statistics if requested
    if args.compute_stats:
        stats = preprocessor.compute_dataset_statistics(input_dir)
        stats_file = output_dir / "dataset_statistics.json"
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        print(f"Statistics saved to: {stats_file}")
    
    # Process images
    print("\nProcessing images...")
    preprocessor.process_directory(input_dir, output_dir)
    
    print("\nPreprocessing complete!")


if __name__ == "__main__":
    main()
