"""
Dataset splitting utility for glaucoma detection project.
Splits the SM-13 dataset into training (84%), validation (8%), and test (8%) sets.
"""

import os
import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from tqdm import tqdm


class DatasetSplitter:
    """Splits dataset into train/val/test sets with stratification."""
    
    def __init__(
        self,
        train_ratio: float = 0.84,
        val_ratio: float = 0.08,
        test_ratio: float = 0.08,
        stratified: bool = True,
        seed: int = 42
    ):
        """
        Initialize the dataset splitter.
        
        Args:
            train_ratio: Proportion for training set
            val_ratio: Proportion for validation set
            test_ratio: Proportion for test set
            stratified: Whether to maintain class distribution
            seed: Random seed for reproducibility
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Ratios must sum to 1.0"
        
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.stratified = stratified
        self.seed = seed
        
        random.seed(seed)
    
    def split_dataset(
        self,
        input_dir: Path,
        output_dir: Path,
        class_names: Optional[List[str]] = None,
        copy_files: bool = True
    ) -> Dict:
        """
        Split dataset into train/val/test sets.
        
        Args:
            input_dir: Input directory containing class folders
            output_dir: Output directory for split datasets
            class_names: List of class names (auto-detected if None)
            copy_files: Whether to copy files (True) or create symlinks (False)
            
        Returns:
            Dictionary with split statistics
        """
        print("=" * 80)
        print("Dataset Splitting")
        print("=" * 80)
        print(f"Input directory: {input_dir}")
        print(f"Output directory: {output_dir}")
        print(f"Split ratios - Train: {self.train_ratio}, Val: {self.val_ratio}, Test: {self.test_ratio}")
        print(f"Stratified: {self.stratified}")
        print(f"Random seed: {self.seed}")
        print()
        
        # Detect classes
        if class_names is None:
            class_names = self._detect_classes(input_dir)
        
        print(f"Detected classes: {class_names}")
        print()
        
        # Collect files by class
        files_by_class = self._collect_files_by_class(input_dir, class_names)
        
        # Display class distribution
        print("Class distribution:")
        for class_name, files in files_by_class.items():
            print(f"  {class_name}: {len(files)} images")
        print()
        
        # Split files
        splits = self._split_files(files_by_class)
        
        # Copy/link files to output directories
        split_stats = self._create_split_directories(
            splits,
            output_dir,
            copy_files=copy_files
        )
        
        # Save split information
        self._save_split_info(output_dir, splits, split_stats)
        
        return split_stats
    
    def _detect_classes(self, input_dir: Path) -> List[str]:
        """
        Detect class names from directory structure.
        
        Args:
            input_dir: Input directory
            
        Returns:
            List of class names
        """
        classes = []
        for item in input_dir.iterdir():
            if item.is_dir() and not item.name.startswith('.'):
                classes.append(item.name)
        
        classes.sort()
        return classes
    
    def _collect_files_by_class(
        self,
        input_dir: Path,
        class_names: List[str]
    ) -> Dict[str, List[Path]]:
        """
        Collect image files organized by class.
        
        Args:
            input_dir: Input directory
            class_names: List of class names
            
        Returns:
            Dictionary mapping class names to file lists
        """
        files_by_class = defaultdict(list)
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
        
        for class_name in class_names:
            class_dir = input_dir / class_name
            
            if not class_dir.exists():
                print(f"Warning: Class directory not found: {class_dir}")
                continue
            
            # Find all images in class directory
            for file_path in class_dir.iterdir():
                if file_path.suffix.lower() in image_extensions:
                    files_by_class[class_name].append(file_path)
        
        return dict(files_by_class)
    
    def _split_files(
        self,
        files_by_class: Dict[str, List[Path]]
    ) -> Dict[str, Dict[str, List[Path]]]:
        """
        Split files into train/val/test sets.
        
        Args:
            files_by_class: Files organized by class
            
        Returns:
            Dictionary with splits for each class
        """
        splits = {
            'train': defaultdict(list),
            'val': defaultdict(list),
            'test': defaultdict(list)
        }
        
        for class_name, files in files_by_class.items():
            # Shuffle files
            files = files.copy()
            random.shuffle(files)
            
            # Calculate split indices
            n_total = len(files)
            n_train = int(n_total * self.train_ratio)
            n_val = int(n_total * self.val_ratio)
            
            # Split files
            train_files = files[:n_train]
            val_files = files[n_train:n_train + n_val]
            test_files = files[n_train + n_val:]
            
            splits['train'][class_name] = train_files
            splits['val'][class_name] = val_files
            splits['test'][class_name] = test_files
            
            print(f"Split for class '{class_name}':")
            print(f"  Train: {len(train_files)} ({len(train_files)/n_total*100:.1f}%)")
            print(f"  Val: {len(val_files)} ({len(val_files)/n_total*100:.1f}%)")
            print(f"  Test: {len(test_files)} ({len(test_files)/n_total*100:.1f}%)")
        
        return splits
    
    def _create_split_directories(
        self,
        splits: Dict[str, Dict[str, List[Path]]],
        output_dir: Path,
        copy_files: bool = True
    ) -> Dict:
        """
        Create split directories and copy/link files.
        
        Args:
            splits: Split information
            output_dir: Output directory
            copy_files: Whether to copy files or create symlinks
            
        Returns:
            Statistics dictionary
        """
        stats = {
            'train': {},
            'val': {},
            'test': {}
        }
        
        for split_name in ['train', 'val', 'test']:
            print(f"\nCreating {split_name} set...")
            split_dir = output_dir / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            
            total_files = 0
            
            for class_name, files in splits[split_name].items():
                class_dir = split_dir / class_name
                class_dir.mkdir(parents=True, exist_ok=True)
                
                # Copy or link files
                for file_path in tqdm(files, desc=f"  {class_name}"):
                    output_file = class_dir / file_path.name
                    
                    if copy_files:
                        shutil.copy2(file_path, output_file)
                    else:
                        # Create symlink (relative path)
                        rel_path = os.path.relpath(file_path, output_file.parent)
                        output_file.symlink_to(rel_path)
                
                stats[split_name][class_name] = len(files)
                total_files += len(files)
            
            stats[split_name]['total'] = total_files
            print(f"  Total: {total_files} files")
        
        return stats
    
    def _save_split_info(
        self,
        output_dir: Path,
        splits: Dict,
        stats: Dict
    ):
        """
        Save split information to JSON file.
        
        Args:
            output_dir: Output directory
            splits: Split information
            stats: Statistics
        """
        info = {
            'train_ratio': self.train_ratio,
            'val_ratio': self.val_ratio,
            'test_ratio': self.test_ratio,
            'stratified': self.stratified,
            'seed': self.seed,
            'statistics': stats,
            'splits': {
                split_name: {
                    class_name: [str(f) for f in files]
                    for class_name, files in class_splits.items()
                }
                for split_name, class_splits in splits.items()
            }
        }
        
        info_file = output_dir / "split_info.json"
        with open(info_file, 'w') as f:
            json.dump(info, f, indent=2)
        
        print(f"\nSplit information saved to: {info_file}")


def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(
        description="Split dataset into train/val/test sets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Split with default ratios (84/8/8)
  python split_dataset.py --input data/processed/sm13 --output data/split/sm13
  
  # Custom split ratios
  python split_dataset.py --input data/processed/sm13 --output data/split/sm13 \\
    --train-ratio 0.7 --val-ratio 0.15 --test-ratio 0.15
  
  # Use symlinks instead of copying
  python split_dataset.py --input data/processed/sm13 --output data/split/sm13 --symlink
        """
    )
    
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input directory containing class folders"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output directory for split datasets"
    )
    
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.84,
        help="Proportion for training set (default: 0.84)"
    )
    
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.08,
        help="Proportion for validation set (default: 0.08)"
    )
    
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.08,
        help="Proportion for test set (default: 0.08)"
    )
    
    parser.add_argument(
        "--no-stratify",
        action="store_true",
        help="Disable stratified splitting"
    )
    
    parser.add_argument(
        "--symlink",
        action="store_true",
        help="Create symlinks instead of copying files"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)"
    )
    
    args = parser.parse_args()
    
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    
    if not input_dir.exists():
        print(f"Error: Input directory does not exist: {input_dir}")
        return
    
    # Create splitter
    splitter = DatasetSplitter(
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        stratified=not args.no_stratify,
        seed=args.seed
    )
    
    # Split dataset
    splitter.split_dataset(
        input_dir=input_dir,
        output_dir=output_dir,
        copy_files=not args.symlink
    )
    
    print("\n" + "=" * 80)
    print("Dataset splitting complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
