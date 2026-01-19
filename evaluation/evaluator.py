"""
Model Evaluation Module
========================
This module provides comprehensive evaluation metrics for sentiment analysis models.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple
import os


class ModelEvaluator:
    """
    Comprehensive evaluator for sentiment analysis models.
    """
    
    def __init__(self, class_names: list = None):
        """
        Initialize evaluator.
        
        Args:
            class_names (list): List of class names (e.g., ['Negative', 'Neutral', 'Positive'])
        """
        self.class_names = class_names if class_names else ['Negative', 'Neutral', 'Positive']
    
    def evaluate(self, y_true, y_pred, verbose: bool = True) -> Dict:
        """
        Compute comprehensive evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            verbose (bool): Print results if True
            
        Returns:
            Dict: Dictionary containing all metrics
        """
        # Convert to numpy arrays if needed
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        # Per-class metrics
        precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=self.class_names)
        
        # Compile results
        results = {
            'accuracy': accuracy,
            'precision_weighted': precision,
            'recall_weighted': recall,
            'f1_weighted': f1,
            'precision_per_class': dict(zip(self.class_names, precision_per_class)),
            'recall_per_class': dict(zip(self.class_names, recall_per_class)),
            'f1_per_class': dict(zip(self.class_names, f1_per_class)),
            'confusion_matrix': cm
        }
        
        if verbose:
            self._print_results(results)
        
        return results
    
    def _print_results(self, results: Dict):
        """Print evaluation results in a formatted way."""
        print("\n" + "="*60)
        print("MODEL EVALUATION RESULTS")
        print("="*60)
        
        print(f"\nOverall Metrics:")
        print(f"  Accuracy:  {results['accuracy']:.4f}")
        print(f"  Precision: {results['precision_weighted']:.4f}")
        print(f"  Recall:    {results['recall_weighted']:.4f}")
        print(f"  F1-Score:  {results['f1_weighted']:.4f}")
        
        print(f"\nPer-Class Metrics:")
        for class_name in self.class_names:
            print(f"\n  {class_name}:")
            print(f"    Precision: {results['precision_per_class'][class_name]:.4f}")
            print(f"    Recall:    {results['recall_per_class'][class_name]:.4f}")
            print(f"    F1-Score:  {results['f1_per_class'][class_name]:.4f}")
    
    def plot_confusion_matrix(self, y_true, y_pred, save_path: str = None, 
                             title: str = "Confusion Matrix"):
        """
        Plot and optionally save confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            save_path (str): Path to save the plot (optional)
            title (str): Plot title
        """
        cm = confusion_matrix(y_true, y_pred, labels=self.class_names)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.class_names, 
                   yticklabels=self.class_names)
        plt.title(title, fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', 
                       exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"\nConfusion matrix saved to {save_path}")
        
        plt.show()
    
    def print_classification_report(self, y_true, y_pred):
        """
        Print detailed classification report.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
        """
        print("\n" + "="*60)
        print("DETAILED CLASSIFICATION REPORT")
        print("="*60)
        print(classification_report(y_true, y_pred, target_names=self.class_names))
    
    def evaluate_and_visualize(self, y_true, y_pred, save_dir: str = None, 
                               model_name: str = "Model"):
        """
        Complete evaluation with visualization.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            save_dir (str): Directory to save plots (optional)
            model_name (str): Name of the model for file naming
        """
        # Evaluate
        results = self.evaluate(y_true, y_pred, verbose=True)
        
        # Print classification report
        self.print_classification_report(y_true, y_pred)
        
        # Plot confusion matrix
        save_path = None
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f'{model_name}_confusion_matrix.png')
        
        self.plot_confusion_matrix(y_true, y_pred, save_path=save_path, 
                                  title=f'{model_name} - Confusion Matrix')
        
        return results
