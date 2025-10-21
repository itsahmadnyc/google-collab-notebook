"""
PyTorch Dataset classes for object detection.
Supports COCO and YOLO annotation formats.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable
import json
import numpy as np
import cv2
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2


class DetectionDataset(Dataset):
    """
    Dataset for object detection tasks.
    Supports COCO and YOLO annotation formats.
    """
    
    def __init__(
        self,
        image_dir: str,
        annotation_file: Optional[str] = None,
        annotation_format: str = "coco",
        transform: Optional[Callable] = None,
        img_size: int = 640,
        cache_images: bool = False
    ):
        """
        Initialize detection dataset.
        
        Args:
            image_dir: Directory containing images
            annotation_file: Path to annotation file (COCO JSON or YOLO txt)
            annotation_format: Format of annotations ('coco' or 'yolo')
            transform: Albumentations transform
            img_size: Target image size
            cache_images: Cache images in memory
        """
        self.image_dir = Path(image_dir)
        self.annotation_file = annotation_file
        self.annotation_format = annotation_format.lower()
        self.transform = transform
        self.img_size = img_size
        self.cache_images = cache_images
        
        # Load annotations
        self.images, self.annotations = self._load_annotations()
        
        # Cache
        self.image_cache = {} if cache_images else None
        
        print(f"✓ Loaded {len(self.images)} images")
    
    def _load_annotations(self) -> Tuple[List[Dict], Dict]:
        """
        Load annotations based on format.
        
        Returns:
            List of image info and dictionary of annotations
        """
        if self.annotation_format == "coco":
            return self._load_coco_annotations()
        elif self.annotation_format == "yolo":
            return self._load_yolo_annotations()
        else:
            raise ValueError(f"Unsupported annotation format: {self.annotation_format}")
    
    def _load_coco_annotations(self) -> Tuple[List[Dict], Dict]:
        """
        Load COCO format annotations.
        
        Returns:
            Images list and annotations dict
        """
        with open(self.annotation_file, 'r') as f:
            coco_data = json.load(f)
        
        images = coco_data['images']
        annotations = coco_data['annotations']
        
        # Organize annotations by image_id
        ann_dict = {}
        for ann in annotations:
            image_id = ann['image_id']
            if image_id not in ann_dict:
                ann_dict[image_id] = []
            ann_dict[image_id].append(ann)
        
        return images, ann_dict
    
    def _load_yolo_annotations(self) -> Tuple[List[Dict], Dict]:
        """
        Load YOLO format annotations.
        Each image has a corresponding .txt file with bboxes.
        
        Returns:
            Images list and annotations dict
        """
        images = []
        ann_dict = {}
        
        # Find all images
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        image_files = []
        for ext in image_extensions:
            image_files.extend(self.image_dir.glob(f"*{ext}"))
        
        for idx, image_path in enumerate(sorted(image_files)):
            # Get corresponding annotation file
            ann_path = image_path.with_suffix('.txt')
            
            # Image info
            img = Image.open(image_path)
            width, height = img.size
            
            images.append({
                'id': idx,
                'file_name': image_path.name,
                'width': width,
                'height': height
            })
            
            # Load annotations
            if ann_path.exists():
                ann_dict[idx] = self._parse_yolo_file(
                    ann_path, width, height
                )
            else:
                ann_dict[idx] = []
        
        return images, ann_dict
    
    def _parse_yolo_file(
        self,
        ann_path: Path,
        img_width: int,
        img_height: int
    ) -> List[Dict]:
        """
        Parse YOLO annotation file.
        
        Format: class_id x_center y_center width height (normalized)
        
        Args:
            ann_path: Path to annotation file
            img_width: Image width
            img_height: Image height
            
        Returns:
            List of annotation dictionaries
        """
        annotations = []
        
        with open(ann_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                
                # Convert to absolute coordinates
                x_center *= img_width
                y_center *= img_height
                width *= img_width
                height *= img_height
                
                # Convert to [x_min, y_min, width, height]
                x_min = x_center - width / 2
                y_min = y_center - height / 2
                
                annotations.append({
                    'category_id': class_id,
                    'bbox': [x_min, y_min, width, height]
                })
        
        return annotations
    
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.images)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict]:
        """
        Get item by index.
        
        Args:
            idx: Item index
            
        Returns:
            Image tensor and target dictionary
        """
        # Get image info
        img_info = self.images[idx]
        image_id = img_info['id']
        
        # Load image
        if self.cache_images and image_id in self.image_cache:
            image = self.image_cache[image_id]
        else:
            image_path = self.image_dir / img_info['file_name']
            image = cv2.imread(str(image_path))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            if self.cache_images:
                self.image_cache[image_id] = image
        
        # Get annotations
        annotations = self.annotations.get(image_id, [])
        
        # Extract bounding boxes and labels
        boxes = []
        labels = []
        
        for ann in annotations:
            bbox = ann['bbox']  # [x, y, w, h]
            category_id = ann['category_id']
            
            # Convert to [x1, y1, x2, y2]
            x1, y1, w, h = bbox
            x2, y2 = x1 + w, y1 + h
            
            boxes.append([x1, y1, x2, y2])
            labels.append(category_id)
        
        boxes = np.array(boxes, dtype=np.float32)
        labels = np.array(labels, dtype=np.int64)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(
                image=image,
                bboxes=boxes,
                labels=labels
            )
            image = transformed['image']
            boxes = np.array(transformed['bboxes'])
            labels = np.array(transformed['labels'])
        
        # Create target dictionary
        target = {
            'boxes': torch.as_tensor(boxes, dtype=torch.float32),
            'labels': torch.as_tensor(labels, dtype=torch.int64),
            'image_id': torch.tensor([image_id]),
            'orig_size': torch.tensor([img_info['height'], img_info['width']])
        }
        
        return image, target
    
    def get_image_path(self, idx: int) -> Path:
        """Get image path by index."""
        img_info = self.images[idx]
        return self.image_dir / img_info['file_name']


def get_detection_transform(
    img_size: int = 640,
    is_train: bool = True
) -> A.Compose:
    """
    Get Albumentations transform for detection.
    
    Args:
        img_size: Target image size
        is_train: Training or validation
        
    Returns:
        Albumentations Compose transform
    """
    if is_train:
        # Training augmentations
        transform = A.Compose([
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.Rotate(limit=15, p=0.5),
            A.RandomBrightnessContrast(p=0.3),
            A.HueSaturationValue(p=0.3),
            A.GaussianBlur(blur_limit=5, p=0.3),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ], bbox_params=A.BboxParams(
            format='pascal_voc',
            label_fields=['labels'],
            min_visibility=0.3
        ))
    else:
        # Validation/test transforms
        transform = A.Compose([
            A.Resize(img_size, img_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ], bbox_params=A.BboxParams(
            format='pascal_voc',
            label_fields=['labels']
        ))
    
    return transform


def create_detection_dataloader(
    image_dir: str,
    annotation_file: str,
    batch_size: int = 16,
    img_size: int = 640,
    is_train: bool = True,
    num_workers: int = 4,
    **kwargs
) -> DataLoader:
    """
    Create DataLoader for detection.
    
    Args:
        image_dir: Image directory
        annotation_file: Annotation file path
        batch_size: Batch size
        img_size: Image size
        is_train: Training or validation
        num_workers: Number of workers
        **kwargs: Additional arguments
        
    Returns:
        DataLoader instance
    """
    transform = get_detection_transform(img_size, is_train)
    
    dataset = DetectionDataset(
        image_dir=image_dir,
        annotation_file=annotation_file,
        transform=transform,
        img_size=img_size,
        **kwargs
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=detection_collate_fn
    )
    
    return dataloader


def detection_collate_fn(batch):
    """
    Custom collate function for detection.
    Handles variable number of boxes per image.
    """
    images = []
    targets = []
    
    for image, target in batch:
        images.append(image)
        targets.append(target)
    
    images = torch.stack(images, dim=0)
    
    return images, targets


if __name__ == "__main__":
    # Test the dataset
    print("Testing Detection Dataset...")
    
    # This would need actual data to test
    print("✓ Dataset classes defined")
