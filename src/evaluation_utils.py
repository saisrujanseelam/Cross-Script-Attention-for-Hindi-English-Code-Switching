

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm


def get_predictions_and_labels(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_morphology: bool = False
) -> Tuple[List[int], List[int]]:
    """
    Get all predictions and true labels from model.
    
    Args:
        model: Trained model
        loader: Data loader
        device: Device to use
        use_morphology: Whether model uses morphological features
    
    Returns:
        (predictions, true_labels) as lists
    """
    model.eval()
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Getting predictions"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Forward pass
            if use_morphology:
                gender_ids = batch['gender_ids'].to(device)
                number_ids = batch['number_ids'].to(device)
                case_ids = batch['case_ids'].to(device)
                logits = model(input_ids, attention_mask, gender_ids, number_ids, case_ids)
            else:
                logits = model(input_ids, attention_mask)
            
            # Get predictions
            predictions = torch.argmax(logits, dim=-1)
            
            # Only collect non-padding predictions
            mask = labels != -100
            all_predictions.extend(predictions[mask].cpu().numpy().tolist())
            all_labels.extend(labels[mask].cpu().numpy().tolist())
    
    return all_predictions, all_labels


def compute_detailed_metrics(
    predictions: List[int],
    labels: List[int],
    id_to_pos: Dict[int, str]
) -> Dict:
    """
    Compute detailed classification metrics.
    
    Args:
        predictions: List of predicted label IDs
        labels: List of true label IDs
        id_to_pos: Mapping from IDs to POS tags
    
    Returns:
        Dictionary with classification report and metrics
    """
    # Get class names
    target_names = [id_to_pos[i] for i in sorted(id_to_pos.keys())]
    
    # Classification report
    report = classification_report(
        labels,
        predictions,
        target_names=target_names,
        output_dict=True,
        zero_division=0
    )
    
    # Overall metrics
    accuracy = np.mean(np.array(predictions) == np.array(labels))
    
    # Per-class F1 scores
    per_class_f1 = {
        id_to_pos[i]: report[id_to_pos[i]]['f1-score']
        for i in sorted(id_to_pos.keys())
        if id_to_pos[i] in report
    }
    
    return {
        'accuracy': accuracy,
        'classification_report': report,
        'per_class_f1': per_class_f1,
        'weighted_precision': report['weighted avg']['precision'],
        'weighted_recall': report['weighted avg']['recall'],
        'weighted_f1': report['weighted avg']['f1-score']
    }


def print_classification_report(
    predictions: List[int],
    labels: List[int],
    id_to_pos: Dict[int, str]
):
    """
    Print formatted classification report.
    
    Args:
        predictions: List of predicted label IDs
        labels: List of true label IDs
        id_to_pos: Mapping from IDs to POS tags
    """
    target_names = [id_to_pos[i] for i in sorted(id_to_pos.keys())]
    
    report = classification_report(
        labels,
        predictions,
        target_names=target_names,
        zero_division=0
    )
    
    print("\n" + "="*80)
    print("CLASSIFICATION REPORT")
    print("="*80)
    print(report)
    print("="*80 + "\n")


def plot_confusion_matrix(
    predictions: List[int],
    labels: List[int],
    id_to_pos: Dict[int, str],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 10)
):
    """
    Plot confusion matrix.
    
    Args:
        predictions: List of predicted label IDs
        labels: List of true label IDs
        id_to_pos: Mapping from IDs to POS tags
        save_path: Optional path to save figure
        figsize: Figure size
    """
    # Compute confusion matrix
    cm = confusion_matrix(labels, predictions)
    
    # Normalize
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Get class names
    class_names = [id_to_pos[i] for i in sorted(id_to_pos.keys())]
    
    # Plot
    fig, ax = plt.subplots(figsize=figsize)
    
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.2f',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        cbar_kws={'label': 'Normalized Frequency'}
    )
    
    ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
    ax.set_title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    
    plt.show()


def plot_training_curves(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 5)
):
    """
    Plot training and validation curves.
    
    Args:
        history: Dictionary with 'train_loss', 'train_acc', 'test_loss', 'test_acc'
        save_path: Optional path to save figure
        figsize: Figure size
    """
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Loss plot
    ax1.plot(epochs, history['train_loss'], 'b-o', label='Train Loss', linewidth=2)
    ax1.plot(epochs, history['test_loss'], 'r-s', label='Test Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Loss', fontsize=12, fontweight='bold')
    ax1.set_title('Training and Test Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Accuracy plot
    ax2.plot(epochs, [acc*100 for acc in history['train_acc']], 'b-o', label='Train Acc', linewidth=2)
    ax2.plot(epochs, [acc*100 for acc in history['test_acc']], 'r-s', label='Test Acc', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Training and Test Accuracy', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    
    plt.show()


def plot_per_class_f1(
    per_class_f1: Dict[str, float],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 6)
):
    """
    Plot per-class F1 scores.
    
    Args:
        per_class_f1: Dictionary mapping POS tags to F1 scores
        save_path: Optional path to save figure
        figsize: Figure size
    """
    # Sort by F1 score
    sorted_items = sorted(per_class_f1.items(), key=lambda x: x[1], reverse=True)
    classes, f1_scores = zip(*sorted_items)
    
    # Plot
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = ['green' if f1 >= 0.9 else 'orange' if f1 >= 0.7 else 'red' for f1 in f1_scores]
    
    bars = ax.barh(classes, [f1*100 for f1 in f1_scores], color=colors, edgecolor='black')
    
    ax.set_xlabel('F1 Score (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel('POS Tag', fontsize=12, fontweight='bold')
    ax.set_title('Per-Class F1 Scores', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, (cls, f1) in enumerate(zip(classes, f1_scores)):
        ax.text(f1*100 + 1, i, f'{f1*100:.1f}%', va='center', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Per-class F1 plot saved to {save_path}")
    
    plt.show()


def plot_model_comparison(
    results: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6)
):
    """
    Plot comparison of multiple models.
    
    Args:
        results: Dictionary mapping model names to their metrics
                 e.g., {'Baseline': {'accuracy': 0.86, ...}, ...}
        save_path: Optional path to save figure
        figsize: Figure size
    """
    models = list(results.keys())
    accuracies = [results[m]['accuracy'] * 100 for m in models]
    
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = ['#ff6b6b', '#feca57', '#48dbfb']
    bars = ax.bar(models, accuracies, color=colors[:len(models)], edgecolor='black', linewidth=2)
    
    ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title('Model Comparison', fontsize=14, fontweight='bold')
    ax.set_ylim([80, 100])
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width()/2., height + 0.5,
            f'{acc:.2f}%',
            ha='center', va='bottom',
            fontsize=12, fontweight='bold'
        )
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Model comparison saved to {save_path}")
    
    plt.show()


def create_results_summary(
    results: Dict[str, Dict],
    save_path: Optional[str] = None
):
    """
    Create and print comprehensive results summary.
    
    Args:
        results: Dictionary with all model results
        save_path: Optional path to save summary as text file
    """
    summary = []
    summary.append("=" * 80)
    summary.append("COMPREHENSIVE RESULTS SUMMARY")
    summary.append("=" * 80)
    summary.append("")
    
    # Model comparison
    summary.append("MODEL PERFORMANCE COMPARISON")
    summary.append("-" * 80)
    summary.append(f"{'Model':<30} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1':<12}")
    summary.append("-" * 80)
    
    for model_name, metrics in results.items():
        summary.append(
            f"{model_name:<30} "
            f"{metrics['accuracy']*100:>10.2f}% "
            f"{metrics.get('weighted_precision', 0)*100:>10.2f}% "
            f"{metrics.get('weighted_recall', 0)*100:>10.2f}% "
            f"{metrics.get('weighted_f1', 0)*100:>10.2f}%"
        )
    
    summary.append("=" * 80)
    summary.append("")
    
    # Print and save
    summary_text = "\n".join(summary)
    print(summary_text)
    
    if save_path:
        with open(save_path, 'w') as f:
            f.write(summary_text)
        print(f"\nSummary saved to {save_path}")


# Example usage
if __name__ == "__main__":
    print("Evaluation utilities module loaded successfully!")
    print("\nAvailable functions:")
    print("  - get_predictions_and_labels()")
    print("  - compute_detailed_metrics()")
    print("  - print_classification_report()")
    print("  - plot_confusion_matrix()")
    print("  - plot_training_curves()")
    print("  - plot_per_class_f1()")
    print("  - plot_model_comparison()")
    print("  - create_results_summary()")
