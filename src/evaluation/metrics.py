"""
Comprehensive metrics calculation for glaucoma classification.

Provides functions to calculate various classification metrics
including accuracy, precision, recall, F1, ROC-AUC, MCC, etc.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    matthews_corrcoef,
    cohen_kappa_score,
    balanced_accuracy_score
)
from dataclasses import dataclass, asdict
import json


@dataclass
class ClassificationMetrics:
    """Container for classification metrics."""
    
    # Overall metrics
    accuracy: float
    balanced_accuracy: float
    
    # Per-class metrics
    precision_macro: float
    precision_weighted: float
    precision_per_class: Dict[str, float]
    
    recall_macro: float
    recall_weighted: float
    recall_per_class: Dict[str, float]
    
    f1_macro: float
    f1_weighted: float
    f1_per_class: Dict[str, float]
    
    # Additional metrics
    matthews_corrcoef: float
    cohen_kappa: float
    
    # ROC-AUC (if probabilities available)
    roc_auc_macro: Optional[float] = None
    roc_auc_weighted: Optional[float] = None
    roc_auc_per_class: Optional[Dict[str, float]] = None
    
    # Confusion matrix
    confusion_matrix: Optional[np.ndarray] = None
    
    # Support (number of samples per class)
    support_per_class: Optional[Dict[str, int]] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary, handling numpy arrays."""
        result = asdict(self)
        if self.confusion_matrix is not None:
            result['confusion_matrix'] = self.confusion_matrix.tolist()
        return result
    
    def to_json(self, filepath: str):
        """Save metrics to JSON file."""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    def __str__(self) -> str:
        """Pretty print metrics."""
        lines = [
            "="*80,
            "Classification Metrics",
            "="*80,
            f"\nOverall Metrics:",
            f"  Accuracy:          {self.accuracy:.4f}",
            f"  Balanced Accuracy: {self.balanced_accuracy:.4f}",
            f"  Matthews Corr:     {self.matthews_corrcoef:.4f}",
            f"  Cohen's Kappa:     {self.cohen_kappa:.4f}",
            f"\nMacro-Averaged Metrics:",
            f"  Precision: {self.precision_macro:.4f}",
            f"  Recall:    {self.recall_macro:.4f}",
            f"  F1-Score:  {self.f1_macro:.4f}",
        ]
        
        if self.roc_auc_macro is not None:
            lines.append(f"  ROC-AUC:   {self.roc_auc_macro:.4f}")
        
        lines.extend([
            f"\nWeighted-Averaged Metrics:",
            f"  Precision: {self.precision_weighted:.4f}",
            f"  Recall:    {self.recall_weighted:.4f}",
            f"  F1-Score:  {self.f1_weighted:.4f}",
        ])
        
        if self.roc_auc_weighted is not None:
            lines.append(f"  ROC-AUC:   {self.roc_auc_weighted:.4f}")
        
        lines.append("\nPer-Class Metrics:")
        
        # Get all classes
        classes = sorted(self.precision_per_class.keys())
        
        # Header
        lines.append(f"  {'Class':<15} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<10}")
        lines.append("  " + "-"*65)
        
        for cls in classes:
            precision = self.precision_per_class[cls]
            recall = self.recall_per_class[cls]
            f1 = self.f1_per_class[cls]
            support = self.support_per_class.get(cls, 0) if self.support_per_class else 0
            
            lines.append(
                f"  {cls:<15} {precision:>9.4f} {recall:>9.4f} {f1:>9.4f} {support:>9d}"
            )
        
        if self.confusion_matrix is not None:
            lines.extend([
                "\nConfusion Matrix:",
                "  (rows: true labels, columns: predictions)",
            ])
            cm = self.confusion_matrix
            # Add class labels
            lines.append("  " + " ".join([f"{cls[:6]:>10}" for cls in classes]))
            for i, cls in enumerate(classes):
                row = "  " + f"{cls[:6]:<10}" + " ".join([f"{cm[i][j]:>10d}" for j in range(len(classes))])
                lines.append(row)
        
        lines.append("="*80)
        
        return "\n".join(lines)


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None
) -> ClassificationMetrics:
    """
    Calculate comprehensive classification metrics.
    
    Args:
        y_true: True labels [n_samples]
        y_pred: Predicted labels [n_samples]
        y_prob: Prediction probabilities [n_samples, n_classes] (optional)
        class_names: List of class names (optional)
        
    Returns:
        ClassificationMetrics object with all metrics
    """
    # Get unique classes
    unique_classes = np.unique(np.concatenate([y_true, y_pred]))
    n_classes = len(unique_classes)
    
    if class_names is None:
        class_names = [f"Class_{i}" for i in range(n_classes)]
    
    # Overall metrics
    accuracy = accuracy_score(y_true, y_pred)
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    
    # Per-class metrics
    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    # Macro and weighted averages
    precision_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
    precision_weighted = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    
    recall_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
    recall_weighted = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Support (samples per class)
    support = np.bincount(y_true, minlength=n_classes)
    
    # Convert to dictionaries with class names
    precision_dict = {class_names[i]: float(precision_per_class[i]) for i in range(n_classes)}
    recall_dict = {class_names[i]: float(recall_per_class[i]) for i in range(n_classes)}
    f1_dict = {class_names[i]: float(f1_per_class[i]) for i in range(n_classes)}
    support_dict = {class_names[i]: int(support[i]) for i in range(n_classes)}
    
    # ROC-AUC (if probabilities available)
    roc_auc_macro = None
    roc_auc_weighted = None
    roc_auc_dict = None
    
    if y_prob is not None and n_classes > 1:
        try:
            roc_auc_macro = roc_auc_score(y_true, y_prob, average='macro', multi_class='ovr')
            roc_auc_weighted = roc_auc_score(y_true, y_prob, average='weighted', multi_class='ovr')
            
            # Per-class ROC-AUC
            roc_auc_per_class = roc_auc_score(y_true, y_prob, average=None, multi_class='ovr')
            roc_auc_dict = {class_names[i]: float(roc_auc_per_class[i]) for i in range(n_classes)}
        except ValueError:
            # ROC-AUC can't be calculated (e.g., only one class in y_true)
            pass
    
    return ClassificationMetrics(
        accuracy=accuracy,
        balanced_accuracy=balanced_acc,
        precision_macro=precision_macro,
        precision_weighted=precision_weighted,
        precision_per_class=precision_dict,
        recall_macro=recall_macro,
        recall_weighted=recall_weighted,
        recall_per_class=recall_dict,
        f1_macro=f1_macro,
        f1_weighted=f1_weighted,
        f1_per_class=f1_dict,
        matthews_corrcoef=mcc,
        cohen_kappa=kappa,
        roc_auc_macro=roc_auc_macro,
        roc_auc_weighted=roc_auc_weighted,
        roc_auc_per_class=roc_auc_dict,
        confusion_matrix=cm,
        support_per_class=support_dict
    )


def calculate_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    normalize: Optional[str] = None
) -> np.ndarray:
    """
    Calculate confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        normalize: 'true', 'pred', 'all' or None
        
    Returns:
        Confusion matrix
    """
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize == 'true':
        cm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
    elif normalize == 'pred':
        cm = cm.astype('float') / cm.sum(axis=0, keepdims=True)
    elif normalize == 'all':
        cm = cm.astype('float') / cm.sum()
    
    return cm


def calculate_roc_auc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Optional[List[str]] = None
) -> Dict[str, Dict]:
    """
    Calculate ROC curves and AUC for each class.
    
    Args:
        y_true: True labels
        y_prob: Prediction probabilities [n_samples, n_classes]
        class_names: List of class names
        
    Returns:
        Dictionary with ROC data for each class
    """
    n_classes = y_prob.shape[1]
    
    if class_names is None:
        class_names = [f"Class_{i}" for i in range(n_classes)]
    
    roc_data = {}
    
    for i, class_name in enumerate(class_names):
        # One-vs-rest
        y_true_binary = (y_true == i).astype(int)
        y_score = y_prob[:, i]
        
        fpr, tpr, thresholds = roc_curve(y_true_binary, y_score)
        auc = roc_auc_score(y_true_binary, y_score)
        
        roc_data[class_name] = {
            'fpr': fpr.tolist(),
            'tpr': tpr.tolist(),
            'thresholds': thresholds.tolist(),
            'auc': float(auc)
        }
    
    return roc_data


def print_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None
) -> str:
    """
    Generate sklearn classification report.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        
    Returns:
        Classification report string
    """
    return classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0
    )
