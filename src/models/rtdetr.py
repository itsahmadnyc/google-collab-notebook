"""
RT-DETR v2 Model Wrapper for Optic Disc/Cup Detection
Implements object detection for glaucoma analysis.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Union
from pathlib import Path
import numpy as np
import cv2
from ultralytics import RTDETR


class RTDETRDetector:
    """
    Wrapper for RT-DETR v2 model for optic disc and cup detection.
    
    This model detects bounding boxes for:
    - Optic disc
    - Optic cup (optional)
    """
    
    def __init__(
        self,
        model_size: str = "rtdetr-l",
        num_classes: int = 2,
        pretrained: bool = True,
        device: str = "cuda",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45
    ):
        """
        Initialize RT-DETR v2 detector.
        
        Args:
            model_size: Model size (rtdetr-l, rtdetr-x)
            num_classes: Number of detection classes (1 or 2)
            pretrained: Use pretrained weights
            device: Device to use (cuda, cpu, mps)
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
        """
        self.model_size = model_size
        self.num_classes = num_classes
        self.device = device
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        # Class names
        self.class_names = {
            0: "optic_disc",
            1: "optic_cup"
        } if num_classes == 2 else {0: "optic_disc"}
        
        # Initialize model
        self.model = None
        self._build_model(pretrained)
        
    def _build_model(self, pretrained: bool = True):
        """
        Build RT-DETR v2 model.
        
        Args:
            pretrained: Load pretrained weights
        """
        try:
            # Load RT-DETR model
            if pretrained:
                # Use pretrained model (will need custom training for our classes)
                self.model = RTDETR(f"{self.model_size}.pt")
            else:
                # Initialize from scratch
                self.model = RTDETR(f"{self.model_size}.yaml")
            
            # Move to device
            if self.device == "cuda" and torch.cuda.is_available():
                self.model.to("cuda")
            elif self.device == "mps" and torch.backends.mps.is_available():
                self.model.to("mps")
            else:
                self.model.to("cpu")
                self.device = "cpu"
            
            print(f"✓ RT-DETR model initialized: {self.model_size}")
            print(f"✓ Device: {self.device}")
            print(f"✓ Number of classes: {self.num_classes}")
            
        except Exception as e:
            print(f"Error initializing RT-DETR: {e}")
            raise
    
    def train(
        self,
        data_yaml: str,
        epochs: int = 100,
        batch_size: int = 16,
        img_size: int = 640,
        project: str = "experiments/rtdetr",
        name: str = "train",
        resume: bool = False,
        **kwargs
    ) -> Dict:
        """
        Train the RT-DETR model.
        
        Args:
            data_yaml: Path to data configuration YAML
            epochs: Number of training epochs
            batch_size: Batch size
            img_size: Input image size
            project: Project directory
            name: Experiment name
            resume: Resume from checkpoint
            **kwargs: Additional training arguments
            
        Returns:
            Training results dictionary
        """
        try:
            results = self.model.train(
                data=data_yaml,
                epochs=epochs,
                batch=batch_size,
                imgsz=img_size,
                project=project,
                name=name,
                resume=resume,
                device=self.device,
                **kwargs
            )
            
            print(f"✓ Training completed: {epochs} epochs")
            return results
            
        except Exception as e:
            print(f"Error during training: {e}")
            raise
    
    def validate(
        self,
        data_yaml: Optional[str] = None,
        batch_size: int = 16,
        img_size: int = 640
    ) -> Dict:
        """
        Validate the model.
        
        Args:
            data_yaml: Path to data configuration YAML
            batch_size: Batch size
            img_size: Input image size
            
        Returns:
            Validation metrics
        """
        try:
            metrics = self.model.val(
                data=data_yaml,
                batch=batch_size,
                imgsz=img_size,
                device=self.device
            )
            
            return {
                'mAP50': metrics.box.map50,
                'mAP': metrics.box.map,
                'mAP75': metrics.box.map75,
                'precision': metrics.box.mp,
                'recall': metrics.box.mr
            }
            
        except Exception as e:
            print(f"Error during validation: {e}")
            raise
    
    def predict(
        self,
        source: Union[str, np.ndarray, List],
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        img_size: int = 640,
        save: bool = False,
        save_dir: Optional[str] = None
    ) -> List[Dict]:
        """
        Run inference on images.
        
        Args:
            source: Image path, array, or list of images
            conf: Confidence threshold (default: self.conf_threshold)
            iou: IoU threshold (default: self.iou_threshold)
            img_size: Input image size
            save: Save results
            save_dir: Directory to save results
            
        Returns:
            List of detection results
        """
        conf = conf or self.conf_threshold
        iou = iou or self.iou_threshold
        
        try:
            results = self.model.predict(
                source=source,
                conf=conf,
                iou=iou,
                imgsz=img_size,
                save=save,
                project=save_dir,
                device=self.device
            )
            
            # Parse results
            detections = []
            for result in results:
                detection = {
                    'boxes': result.boxes.xyxy.cpu().numpy(),  # [x1, y1, x2, y2]
                    'scores': result.boxes.conf.cpu().numpy(),
                    'classes': result.boxes.cls.cpu().numpy().astype(int),
                    'image_shape': result.orig_shape
                }
                detections.append(detection)
            
            return detections
            
        except Exception as e:
            print(f"Error during prediction: {e}")
            raise
    
    def detect_and_crop(
        self,
        image: Union[str, np.ndarray],
        padding: int = 10,
        target_class: int = 0
    ) -> Tuple[Optional[np.ndarray], Optional[Dict]]:
        """
        Detect objects and crop the region of interest.
        
        Args:
            image: Input image (path or array)
            padding: Padding around bounding box
            target_class: Class to detect (0: disc, 1: cup)
            
        Returns:
            Cropped image and detection info
        """
        # Load image if path
        if isinstance(image, str):
            img = cv2.imread(image)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = image.copy()
        
        # Run detection
        detections = self.predict(source=img)
        
        if len(detections) == 0:
            return None, None
        
        detection = detections[0]
        
        # Find target class
        target_indices = np.where(detection['classes'] == target_class)[0]
        
        if len(target_indices) == 0:
            return None, None
        
        # Get highest confidence detection of target class
        target_idx = target_indices[np.argmax(detection['scores'][target_indices])]
        
        # Get bounding box
        x1, y1, x2, y2 = detection['boxes'][target_idx].astype(int)
        
        # Add padding
        h, w = img.shape[:2]
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(w, x2 + padding)
        y2 = min(h, y2 + padding)
        
        # Crop image
        cropped = img[y1:y2, x1:x2]
        
        # Detection info
        info = {
            'bbox': [x1, y1, x2, y2],
            'score': float(detection['scores'][target_idx]),
            'class': int(detection['classes'][target_idx]),
            'class_name': self.class_names[target_class]
        }
        
        return cropped, info
    
    def load_checkpoint(self, checkpoint_path: str):
        """
        Load model from checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        try:
            self.model = RTDETR(checkpoint_path)
            
            # Move to device
            if self.device == "cuda" and torch.cuda.is_available():
                self.model.to("cuda")
            elif self.device == "mps" and torch.backends.mps.is_available():
                self.model.to("mps")
            else:
                self.model.to("cpu")
            
            print(f"✓ Checkpoint loaded: {checkpoint_path}")
            
        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            raise
    
    def save_checkpoint(self, save_path: str):
        """
        Save model checkpoint.
        
        Args:
            save_path: Path to save checkpoint
        """
        try:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            self.model.save(save_path)
            print(f"✓ Checkpoint saved: {save_path}")
            
        except Exception as e:
            print(f"Error saving checkpoint: {e}")
            raise
    
    def export(
        self,
        format: str = "onnx",
        img_size: int = 640,
        save_path: Optional[str] = None
    ):
        """
        Export model to different formats.
        
        Args:
            format: Export format (onnx, torchscript, etc.)
            img_size: Input image size
            save_path: Path to save exported model
        """
        try:
            self.model.export(
                format=format,
                imgsz=img_size
            )
            print(f"✓ Model exported to {format}")
            
        except Exception as e:
            print(f"Error exporting model: {e}")
            raise
    
    def visualize_detections(
        self,
        image: Union[str, np.ndarray],
        detections: Dict,
        save_path: Optional[str] = None,
        show: bool = False
    ) -> np.ndarray:
        """
        Visualize detections on image.
        
        Args:
            image: Input image
            detections: Detection results
            save_path: Path to save visualization
            show: Display image
            
        Returns:
            Annotated image
        """
        # Load image if path
        if isinstance(image, str):
            img = cv2.imread(image)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = image.copy()
        
        # Draw bounding boxes
        for i, (box, score, cls) in enumerate(zip(
            detections['boxes'],
            detections['scores'],
            detections['classes']
        )):
            x1, y1, x2, y2 = box.astype(int)
            
            # Choose color based on class
            color = (0, 255, 0) if cls == 0 else (255, 0, 0)
            
            # Draw box
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{self.class_names[cls]}: {score:.2f}"
            cv2.putText(
                img, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
            )
        
        # Save if requested
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(save_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        
        # Show if requested
        if show:
            cv2.imshow("Detections", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        
        return img
    
    def get_model_info(self) -> Dict:
        """
        Get model information.
        
        Returns:
            Dictionary with model info
        """
        return {
            'model_size': self.model_size,
            'num_classes': self.num_classes,
            'class_names': self.class_names,
            'device': self.device,
            'conf_threshold': self.conf_threshold,
            'iou_threshold': self.iou_threshold
        }


def create_detector(
    model_size: str = "rtdetr-l",
    checkpoint: Optional[str] = None,
    device: str = "cuda",
    **kwargs
) -> RTDETRDetector:
    """
    Factory function to create RT-DETR detector.
    
    Args:
        model_size: Model size
        checkpoint: Path to checkpoint
        device: Device to use
        **kwargs: Additional arguments
        
    Returns:
        RTDETRDetector instance
    """
    detector = RTDETRDetector(
        model_size=model_size,
        device=device,
        **kwargs
    )
    
    if checkpoint:
        detector.load_checkpoint(checkpoint)
    
    return detector


if __name__ == "__main__":
    # Test the detector
    print("Testing RT-DETR detector...")
    
    # Create detector
    detector = create_detector(
        model_size="rtdetr-l",
        num_classes=2,
        device="cuda"
    )
    
    # Print info
    info = detector.get_model_info()
    print(f"\nModel Info:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    print("\n✓ RT-DETR detector test complete!")
