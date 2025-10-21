"""
Dataset classes for glaucoma classification.

Provides PyTorch Dataset classes for loading fundus images
for classification training and inference.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from pathlib import Path
from typing import Optional, Callable, Tuple, List, Dict
import albumentations as A
from albumentations.pytorch import ToTensorV2


class ClassificationDataset(Dataset):
    """
    Dataset for glaucoma classification.
    
    Expects directory structure:
        root/
            class_1/
                image1.jpg
                image2.jpg
            class_2/
                image3.jpg
                image4.jpg
    """
    
    def __init__(
        self,
        root_dir: str,
        transform: Optional[Callable] = None,
        class_names: Optional[List[str]] = None
    ):
        """
        Initialize dataset.
        
        Args:
            root_dir: Root directory with class subdirectories
            transform: Transform/augmentation pipeline
            class_names: Optional list of class names (default: auto-detect)
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        
        # Auto-detect classes from directory structure
        if class_names is None:
            self.class_names = sorted([
                d.name for d in self.root_dir.iterdir()
                if d.is_dir() and not d.name.startswith('.')
            ])
        else:
            self.class_names = class_names
        
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.class_names)}
        
        # Load all image paths and labels
        self.samples = []
        for class_name in self.class_names:
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                continue
            
            # Find all images in class directory
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
                for img_path in class_dir.glob(ext):
                    self.samples.append({
                        'path': img_path,
                        'class': class_name,
                        'label': self.class_to_idx[class_name]
                    })
        
        print(f"Loaded {len(self.samples)} images from {self.root_dir}")
        print(f"Classes: {self.class_names}")
        print(f"Distribution: {self._get_class_distribution()}")
    
    def _get_class_distribution(self) -> Dict[str, int]:
        """Get number of samples per class."""
        distribution = {cls: 0 for cls in self.class_names}
        for sample in self.samples:
            distribution[sample['class']] += 1
        return distribution
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get a sample.
        
        Args:
            idx: Sample index
            
        Returns:
            Tuple of (image_tensor, label)
        """
        sample = self.samples[idx]
        
        # Load image
        image = Image.open(sample['path']).convert('RGB')
        image = np.array(image)
        
        # Apply transforms
        if self.transform is not None:
            if isinstance(self.transform, A.Compose):
                # Albumentations transform
                transformed = self.transform(image=image)
                image = transformed['image']
            else:
                # Torchvision transform
                image = self.transform(image)
        
        label = sample['label']
        
        return image, label
    
    def get_class_weights(self) -> torch.Tensor:
        """
        Calculate class weights for imbalanced datasets.
        
        Returns:
            Tensor of class weights (inverse frequency)
        """
        distribution = self._get_class_distribution()
        counts = [distribution[cls] for cls in self.class_names]
        total = sum(counts)
        
        # Inverse frequency weighting
        weights = [total / (len(self.class_names) * count) for count in counts]
        
        return torch.FloatTensor(weights)


def get_train_transform(image_size: int = 224) -> A.Compose:
    """
    Get training augmentation pipeline.
    
    Includes heavy augmentation for small datasets.
    
    Args:
        image_size: Target image size
        
    Returns:
        Albumentations composition
    """
    return A.Compose([
        # Resize
        A.Resize(image_size, image_size),
        
        # Geometric transforms
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=30, p=0.7),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.2,
            rotate_limit=30,
            p=0.7
        ),
        
        # Elastic deformation (simulate biological variation)
        A.ElasticTransform(
            alpha=1,
            sigma=50,
            p=0.3
        ),
        
        # Optical distortion (lens effects)
        A.OpticalDistortion(
            distort_limit=0.2,
            p=0.3
        ),
        
        # Grid distortion
        A.GridDistortion(p=0.3),
        
        # Color/brightness augmentation
        A.RandomBrightnessContrast(
            brightness_limit=0.3,
            contrast_limit=0.3,
            p=0.7
        ),
        A.HueSaturationValue(
            hue_shift_limit=20,
            sat_shift_limit=30,
            val_shift_limit=20,
            p=0.5
        ),
        A.CLAHE(p=0.4),  # Contrast Limited Adaptive Histogram Equalization
        
        # Noise and blur
        A.GaussNoise(p=0.3),
        A.GaussianBlur(blur_limit=(3, 7), p=0.3),
        
        # Color space transforms
        A.RGBShift(
            r_shift_limit=20,
            g_shift_limit=20,
            b_shift_limit=20,
            p=0.3
        ),
        
        # Coarse dropout (simulate occlusions)
        A.CoarseDropout(
            max_holes=8,
            max_h=32,
            max_w=32,
            fill_value=0,
            p=0.3
        ),
        
        # Normalization (ImageNet stats)
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        
        ToTensorV2()
    ])


def get_val_transform(image_size: int = 224) -> A.Compose:
    """
    Get validation/test transform pipeline.
    
    No augmentation, only resize and normalize.
    
    Args:
        image_size: Target image size
        
    Returns:
        Albumentations composition
    """
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ])


def create_dataloaders(
    train_dir: str,
    val_dir: Optional[str] = None,
    test_dir: Optional[str] = None,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    class_names: Optional[List[str]] = None
) -> Dict[str, DataLoader]:
    """
    Create data loaders for training, validation, and testing.
    
    Args:
        train_dir: Training data directory
        val_dir: Validation data directory (optional)
        test_dir: Test data directory (optional)
        batch_size: Batch size
        num_workers: Number of worker processes
        image_size: Image size for transforms
        class_names: Optional list of class names
        
    Returns:
        Dictionary of data loaders
    """
    loaders = {}
    
    # Training loader
    train_dataset = ClassificationDataset(
        root_dir=train_dir,
        transform=get_train_transform(image_size),
        class_names=class_names
    )
    
    loaders['train'] = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    # Store metadata
    loaders['class_names'] = train_dataset.class_names
    loaders['class_weights'] = train_dataset.get_class_weights()
    
    print(f"\nClass weights (for imbalanced dataset):")
    for cls, weight in zip(train_dataset.class_names, loaders['class_weights']):
        print(f"  {cls}: {weight:.4f}")
    
    # Validation loader
    if val_dir is not None:
        val_dataset = ClassificationDataset(
            root_dir=val_dir,
            transform=get_val_transform(image_size),
            class_names=train_dataset.class_names
        )
        
        loaders['val'] = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
    
    # Test loader
    if test_dir is not None:
        test_dataset = ClassificationDataset(
            root_dir=test_dir,
            transform=get_val_transform(image_size),
            class_names=train_dataset.class_names
        )
        
        loaders['test'] = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
    
    return loaders


def load_image_for_inference(
    image_path: str,
    image_size: int = 224
) -> torch.Tensor:
    """
    Load and preprocess a single image for inference.
    
    Args:
        image_path: Path to image
        image_size: Target image size
        
    Returns:
        Preprocessed image tensor [1, 3, H, W]
    """
    # Load image
    image = Image.open(image_path).convert('RGB')
    image = np.array(image)
    
    # Apply validation transform
    transform = get_val_transform(image_size)
    transformed = transform(image=image)
    image_tensor = transformed['image']
    
    # Add batch dimension
    image_tensor = image_tensor.unsqueeze(0)
    
    return image_tensor
