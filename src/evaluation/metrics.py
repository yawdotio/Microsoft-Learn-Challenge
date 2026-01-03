"""Evaluation metrics."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)
from typing import Dict, List


def compute_metrics(predictions: List[int], labels: List[int]) -> Dict[str, float]:
    """Compute evaluation metrics.
    
    Args:
        predictions: Model predictions
        labels: Ground truth labels
        
    Returns:
        Dictionary of metrics
    """
    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='weighted'
    )
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def print_evaluation_report(predictions: List[int], labels: List[int], target_names=None):
    """Print detailed evaluation report.
    
    Args:
        predictions: Model predictions
        labels: Ground truth labels
        target_names: Names of target classes
    """
    print("\nClassification Report:")
    print(classification_report(labels, predictions, target_names=target_names))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(labels, predictions))
    
    metrics = compute_metrics(predictions, labels)
    print("\nOverall Metrics:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
