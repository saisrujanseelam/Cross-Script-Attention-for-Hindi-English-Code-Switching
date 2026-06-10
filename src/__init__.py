"""Morphologically-aware adapters for Hindi-English code-switched POS tagging."""

from src.model_architecture import (
    AdapterLayer,
    BaselineModel,
    AdapterOnlyModel,
    MorphologicalPOSTagger,
    print_model_summary,
)
from src.morphology_extractor import MorphologyExtractor
from src.data_preprocessing import (
    POSDataset,
    load_comi_lingua_dataset,
    create_pos_vocabulary,
    create_dataloaders,
    save_processed_data,
    load_processed_data,
)
from src.training_utils import (
    EarlyStopping,
    train_model,
    train_epoch_baseline,
    train_epoch_morphological,
    evaluate_model,
)
from src.evaluation_utils import (
    get_predictions_and_labels,
    compute_detailed_metrics,
    print_classification_report,
    plot_confusion_matrix,
    plot_training_curves,
    plot_per_class_f1,
    plot_model_comparison,
    create_results_summary,
)

__version__ = "1.0.0"

__all__ = [
    "AdapterLayer",
    "BaselineModel",
    "AdapterOnlyModel",
    "MorphologicalPOSTagger",
    "MorphologyExtractor",
    "POSDataset",
    "load_comi_lingua_dataset",
    "create_pos_vocabulary",
    "create_dataloaders",
    "save_processed_data",
    "load_processed_data",
    "EarlyStopping",
    "train_model",
    "train_epoch_baseline",
    "train_epoch_morphological",
    "evaluate_model",
    "get_predictions_and_labels",
    "compute_detailed_metrics",
    "print_classification_report",
    "plot_confusion_matrix",
    "plot_training_curves",
    "plot_per_class_f1",
    "plot_model_comparison",
    "create_results_summary",
    "print_model_summary",
]
