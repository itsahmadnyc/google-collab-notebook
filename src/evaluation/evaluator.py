"""
Model evaluator for comprehensive testing and analysis.

Provides high-level evaluation interface that combines metrics
calculation, visualization, and report generation.
"""

import sys
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Optional, List
import json
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.evaluation.metrics import (
    calculate_metrics,
    calculate_confusion_matrix,
    calculate_roc_auc,
    ClassificationMetrics
)


class ModelEvaluator:
    """
    Comprehensive model evaluation tool.
    
    Evaluates a trained classifier on a test dataset and generates:
    - Detailed metrics report
    - Confusion matrix visualization
    - ROC curves
    - Per-class analysis
    - JSON report for programmatic access
    """
    
    def __init__(
        self,
        model,
        class_names: List[str],
        device: Optional[str] = None
    ):
        """
        Initialize evaluator.
        
        Args:
            model: Trained model (GlaucomaClassifier)
            class_names: List of class names
            device: Device to use
        """
        self.model = model
        self.class_names = class_names
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    def evaluate(
        self,
        data_loader,
        output_dir: str,
        dataset_name: str = "test"
    ) -> ClassificationMetrics:
        """
        Run comprehensive evaluation on a dataset.
        
        Args:
            data_loader: PyTorch DataLoader for test data
            output_dir: Directory to save results
            dataset_name: Name of dataset (for reports)
            
        Returns:
            ClassificationMetrics object
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print("\n" + "="*80)
        print(f"Evaluating Model on {dataset_name.upper()} Set")
        print("="*80)
        print(f"Output directory: {output_path}")
        print()
        
        # Get predictions
        print("Running inference...")
        results = self.model.evaluate(data_loader, return_predictions=True)
        
        y_true = results['labels']
        y_pred = results['predictions']
        y_prob = results['probabilities']
        
        print(f"✓ Processed {len(y_true)} samples")
        print()
        
        # Calculate metrics
        print("Calculating metrics...")
        metrics = calculate_metrics(
            y_true,
            y_pred,
            y_prob,
            self.class_names
        )
        
        # Print metrics
        print(metrics)
        
        # Save metrics to JSON
        metrics_file = output_path / f"{dataset_name}_metrics.json"
        metrics.to_json(str(metrics_file))
        print(f"\n✓ Metrics saved to: {metrics_file}")
        
        # Generate visualizations
        print("\nGenerating visualizations...")
        
        # 1. Confusion Matrix
        self._plot_confusion_matrix(
            metrics.confusion_matrix,
            save_path=output_path / f"{dataset_name}_confusion_matrix.png"
        )
        
        # 2. Normalized Confusion Matrix
        cm_normalized = calculate_confusion_matrix(y_true, y_pred, normalize='true')
        self._plot_confusion_matrix(
            cm_normalized,
            normalize=True,
            save_path=output_path / f"{dataset_name}_confusion_matrix_normalized.png"
        )
        
        # 3. ROC Curves (if available)
        if metrics.roc_auc_per_class is not None:
            roc_data = calculate_roc_auc(y_true, y_prob, self.class_names)
            self._plot_roc_curves(
                roc_data,
                save_path=output_path / f"{dataset_name}_roc_curves.png"
            )
        
        # 4. Per-class metrics bar chart
        self._plot_per_class_metrics(
            metrics,
            save_path=output_path / f"{dataset_name}_per_class_metrics.png"
        )
        
        print(f"✓ Visualizations saved to: {output_path}")
        
        # Generate text report
        report_file = output_path / f"{dataset_name}_report.txt"
        self._generate_text_report(
            metrics,
            dataset_name,
            report_file
        )
        print(f"✓ Text report saved to: {report_file}")
        
        print("\n" + "="*80)
        print("Evaluation Complete!")
        print("="*80 + "\n")
        
        return metrics
    
    def _plot_confusion_matrix(
        self,
        cm: np.ndarray,
        normalize: bool = False,
        save_path: Path = None
    ):
        """Plot confusion matrix as heatmap."""
        plt.figure(figsize=(10, 8))
        
        # Create heatmap
        sns.heatmap(
            cm,
            annot=True,
            fmt='.2f' if normalize else 'd',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Proportion' if normalize else 'Count'}
        )
        
        plt.title('Normalized Confusion Matrix' if normalize else 'Confusion Matrix',
                  fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def _plot_roc_curves(
        self,
        roc_data: Dict,
        save_path: Path = None
    ):
        """Plot ROC curves for all classes."""
        plt.figure(figsize=(10, 8))
        
        colors = plt.cm.Set2(np.linspace(0, 1, len(self.class_names)))
        
        for i, class_name in enumerate(self.class_names):
            data = roc_data[class_name]
            plt.plot(
                data['fpr'],
                data['tpr'],
                color=colors[i],
                lw=2,
                label=f'{class_name} (AUC = {data["auc"]:.3f})'
            )
        
        # Plot diagonal
        plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random (AUC = 0.500)')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves - Multi-Class Classification', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def _plot_per_class_metrics(
        self,
        metrics: ClassificationMetrics,
        save_path: Path = None
    ):
        """Plot per-class precision, recall, and F1-score."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        classes = self.class_names
        x = np.arange(len(classes))
        width = 0.25
        
        precision = [metrics.precision_per_class[cls] for cls in classes]
        recall = [metrics.recall_per_class[cls] for cls in classes]
        f1 = [metrics.f1_per_class[cls] for cls in classes]
        
        ax.bar(x - width, precision, width, label='Precision', color='#3498db')
        ax.bar(x, recall, width, label='Recall', color='#2ecc71')
        ax.bar(x + width, f1, width, label='F1-Score', color='#e74c3c')
        
        ax.set_xlabel('Class', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Per-Class Metrics Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(classes)
        ax.legend(fontsize=10)
        ax.set_ylim([0, 1.05])
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def _generate_text_report(
        self,
        metrics: ClassificationMetrics,
        dataset_name: str,
        output_file: Path
    ):
        """Generate comprehensive text report."""
        lines = [
            "="*80,
            "GLAUCOMA CLASSIFICATION - EVALUATION REPORT",
            "="*80,
            f"\nDataset: {dataset_name.upper()}",
            f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Model: {self.model.model_name}",
            f"Classes: {', '.join(self.class_names)}",
            "\n" + str(metrics),
            "\nInterpretation Guidelines:",
            "-" * 80,
            "\nAccuracy:",
            "  Overall correct predictions. May be misleading with imbalanced data.",
            "\nBalanced Accuracy:",
            "  Average of per-class recalls. Better for imbalanced datasets.",
            "\nPrecision:",
            "  Of predictions made for a class, how many were correct?",
            "  High precision = few false positives.",
            "\nRecall (Sensitivity):",
            "  Of actual class samples, how many were correctly identified?",
            "  High recall = few false negatives.",
            "\nF1-Score:",
            "  Harmonic mean of precision and recall. Balanced metric.",
            "\nROC-AUC:",
            "  Area under ROC curve. Measures classifier's ability to distinguish classes.",
            "  0.5 = random, 1.0 = perfect.",
            "\nMatthews Correlation Coefficient (MCC):",
            "  Balanced measure even for imbalanced data. Range: -1 to 1.",
            "  1 = perfect, 0 = random, -1 = total disagreement.",
            "\nCohen's Kappa:",
            "  Agreement between predictions and truth, accounting for chance.",
            "  < 0 = worse than random, 0-0.2 = slight, 0.2-0.4 = fair,",
            "  0.4-0.6 = moderate, 0.6-0.8 = substantial, 0.8-1.0 = almost perfect.",
            "\n" + "="*80,
            "END OF REPORT",
            "="*80
        ]
        
        with open(output_file, 'w') as f:
            f.write('\n'.join(lines))
