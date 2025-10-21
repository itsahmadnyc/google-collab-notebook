"""
Grad-CAM (Gradient-weighted Class Activation Mapping) implementation.

Generates heatmaps showing which regions of an image are important
for the model's prediction. Essential for medical imaging interpretability.

Reference:
    Selvaraju et al. "Grad-CAM: Visual Explanations from Deep Networks
    via Gradient-based Localization" (ICCV 2017)
"""

import sys
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from typing import Optional, Tuple, List
from PIL import Image

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


class GradCAM:
    """
    Grad-CAM implementation for CNNs.
    
    Generates class activation maps by computing gradients of the
    target class score with respect to feature maps from a specific layer.
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        target_layer: str = None,
        device: Optional[str] = None
    ):
        """
        Initialize Grad-CAM.
        
        Args:
            model: The CNN model
            target_layer: Name of the layer to use for CAM generation.
                         If None, uses the last convolutional layer.
            device: Device to use for computation
        """
        self.model = model
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        
        # Storage for activations and gradients
        self.activations = None
        self.gradients = None
        
        # Register hooks
        if target_layer is None:
            # Find last convolutional layer
            target_layer = self._find_last_conv_layer()
        
        self.target_layer = target_layer
        self._register_hooks()
    
    def _find_last_conv_layer(self) -> str:
        """Find the last convolutional layer in the model."""
        # For EfficientNet models
        if hasattr(self.model, 'features'):
            # timm models typically have 'features' or 'conv_head'
            return 'features'
        elif hasattr(self.model, 'conv_head'):
            return 'conv_head'
        elif hasattr(self.model, 'blocks'):
            return 'blocks'
        else:
            # Try to find any conv layer
            for name, module in self.model.named_modules():
                if isinstance(module, torch.nn.Conv2d):
                    last_conv = name
            return last_conv
    
    def _register_hooks(self):
        """Register forward and backward hooks."""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        # Get target layer
        target_module = self._get_module_by_name(self.target_layer)
        
        if target_module is None:
            raise ValueError(f"Layer '{self.target_layer}' not found in model")
        
        # Register hooks
        target_module.register_forward_hook(forward_hook)
        target_module.register_full_backward_hook(backward_hook)
    
    def _get_module_by_name(self, name: str):
        """Get module by name from model."""
        for module_name, module in self.model.named_modules():
            if module_name == name:
                return module
        return None
    
    def generate_cam(
        self,
        image: torch.Tensor,
        target_class: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate class activation map.
        
        Args:
            image: Input image tensor [C, H, W] or [1, C, H, W]
            target_class: Target class index. If None, uses predicted class.
            
        Returns:
            CAM heatmap as numpy array [H, W] with values in [0, 1]
        """
        # Ensure batch dimension
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        image = image.to(self.device)
        image.requires_grad = True
        
        # Forward pass
        output = self.model(image)
        
        # Get target class
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Zero gradients
        self.model.zero_grad()
        
        # Backward pass for target class
        target_score = output[0, target_class]
        target_score.backward()
        
        # Get activations and gradients
        activations = self.activations
        gradients = self.gradients
        
        # Global average pooling of gradients
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
        
        # Weighted combination of activation maps
        cam = torch.sum(weights * activations, dim=1, keepdim=True)
        
        # Apply ReLU (only positive influences)
        cam = F.relu(cam)
        
        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        
        return cam
    
    def __call__(
        self,
        image: torch.Tensor,
        target_class: Optional[int] = None
    ) -> np.ndarray:
        """Alias for generate_cam."""
        return self.generate_cam(image, target_class)


def generate_gradcam_heatmap(
    model: torch.nn.Module,
    image: torch.Tensor,
    target_class: Optional[int] = None,
    target_layer: Optional[str] = None,
    device: Optional[str] = None
) -> Tuple[np.ndarray, int, torch.Tensor]:
    """
    Generate Grad-CAM heatmap for an image.
    
    Args:
        model: The CNN model
        image: Input image tensor [C, H, W] or [1, C, H, W]
        target_class: Target class. If None, uses predicted class.
        target_layer: Layer name for CAM. If None, uses last conv layer.
        device: Device for computation
        
    Returns:
        Tuple of (heatmap, predicted_class, class_probabilities)
    """
    # Initialize Grad-CAM
    gradcam = GradCAM(model, target_layer, device)
    
    # Generate CAM
    cam = gradcam.generate_cam(image, target_class)
    
    # Get prediction
    with torch.no_grad():
        if image.dim() == 3:
            image = image.unsqueeze(0)
        output = model(image.to(gradcam.device))
        probabilities = F.softmax(output, dim=1)
        predicted_class = output.argmax(dim=1).item()
    
    return cam, predicted_class, probabilities


def visualize_gradcam(
    original_image: np.ndarray,
    cam: np.ndarray,
    predicted_class: int,
    class_names: List[str],
    probabilities: torch.Tensor,
    save_path: Optional[str] = None,
    alpha: float = 0.4,
    colormap: int = cv2.COLORMAP_JET
) -> np.ndarray:
    """
    Visualize Grad-CAM heatmap overlaid on original image.
    
    Args:
        original_image: Original image as numpy array [H, W, C] (RGB)
        cam: CAM heatmap [H, W] with values in [0, 1]
        predicted_class: Predicted class index
        class_names: List of class names
        probabilities: Class probabilities tensor
        save_path: Path to save visualization
        alpha: Transparency of heatmap overlay (0=transparent, 1=opaque)
        colormap: OpenCV colormap for heatmap
        
    Returns:
        Visualization image as numpy array
    """
    # Ensure original_image is uint8
    if original_image.dtype != np.uint8:
        if original_image.max() <= 1.0:
            original_image = (original_image * 255).astype(np.uint8)
        else:
            original_image = original_image.astype(np.uint8)
    
    # Resize CAM to match image size
    h, w = original_image.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))
    
    # Convert CAM to heatmap
    cam_uint8 = (cam_resized * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(cam_uint8, colormap)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Overlay heatmap on original image
    overlaid = cv2.addWeighted(original_image, 1 - alpha, heatmap, alpha, 0)
    
    # Create figure with multiple panels
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(original_image)
    axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Heatmap
    axes[1].imshow(heatmap)
    axes[1].set_title('Grad-CAM Heatmap', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    # Overlaid image
    axes[2].imshow(overlaid)
    axes[2].set_title('Grad-CAM Overlay', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    
    # Add prediction info
    probs = probabilities.cpu().numpy()[0]
    pred_text = f"Prediction: {class_names[predicted_class]}\n"
    pred_text += f"Confidence: {probs[predicted_class]:.2%}\n\n"
    pred_text += "Class Probabilities:\n"
    for i, (name, prob) in enumerate(zip(class_names, probs)):
        marker = "→ " if i == predicted_class else "  "
        pred_text += f"{marker}{name}: {prob:.2%}\n"
    
    fig.text(0.5, 0.02, pred_text, ha='center', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout(rect=[0, 0.15, 1, 1])
    
    # Save if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved Grad-CAM visualization to: {save_path}")
    
    # Convert figure to numpy array
    fig.canvas.draw()
    vis_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    vis_array = vis_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    
    plt.close(fig)
    
    return vis_array


def apply_gradcam_batch(
    model: torch.nn.Module,
    images: List[torch.Tensor],
    image_arrays: List[np.ndarray],
    class_names: List[str],
    output_dir: str,
    target_layer: Optional[str] = None,
    device: Optional[str] = None
):
    """
    Apply Grad-CAM to a batch of images.
    
    Args:
        model: The CNN model
        images: List of image tensors (preprocessed)
        image_arrays: List of original images as numpy arrays
        class_names: List of class names
        output_dir: Directory to save visualizations
        target_layer: Layer name for CAM
        device: Device for computation
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\nGenerating Grad-CAM visualizations for {len(images)} images...")
    print(f"Output directory: {output_path}")
    
    for idx, (image_tensor, image_array) in enumerate(zip(images, image_arrays)):
        # Generate Grad-CAM
        cam, pred_class, probs = generate_gradcam_heatmap(
            model, image_tensor, target_layer=target_layer, device=device
        )
        
        # Visualize
        save_path = output_path / f"gradcam_{idx:04d}_{class_names[pred_class]}.png"
        visualize_gradcam(
            image_array, cam, pred_class, class_names, probs, str(save_path)
        )
        
        print(f"  [{idx+1}/{len(images)}] Processed → {save_path.name}")
    
    print(f"\n✓ Generated {len(images)} Grad-CAM visualizations")
