"""Train all three model variants on COMI-LINGUA POS tagging.

Trains, in order:
    1. Baseline       — frozen HingRoBERTa + classification head
    2. Adapters only  — frozen HingRoBERTa + bottleneck adapter + head
    3. Full model     — frozen HingRoBERTa + adapter + morphology embeddings + head

Usage:
    # quick smoke test on the bundled sample data
    python scripts/train_all_models.py --sample --epochs 1

    # full training run
    python scripts/train_all_models.py --epochs 10 --batch-size 16
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_preprocessing import (
    create_dataloaders,
    create_pos_vocabulary,
    load_comi_lingua_dataset,
)
from src.evaluation_utils import (
    compute_detailed_metrics,
    create_results_summary,
    get_predictions_and_labels,
    plot_model_comparison,
)
from src.model_architecture import (
    AdapterOnlyModel,
    BaselineModel,
    MorphologicalPOSTagger,
    print_model_summary,
)
from src.morphology_extractor import MorphologyExtractor
from src.training_utils import train_model

MODEL_NAME = "l3cube-pune/hindi-roberta"
SAMPLE_PATH = ROOT / "data" / "sample" / "sample_data.json"


def load_sample_data():
    """Load the bundled sample dataset (used for --sample mode)."""
    with open(SAMPLE_PATH) as f:
        records = json.load(f)
    data = [
        {
            "sentence": r["text"],
            "tokens": r["tokens"],
            "pos_tags": r["pos_tags"],
        }
        for r in records
    ]
    # duplicate so we get something to train on
    return data * 50, data * 10


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true", help="use bundled sample data")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "models"),
        help="directory for checkpoints",
    )
    parser.add_argument(
        "--results-dir",
        default=str(ROOT / "results"),
        help="directory for metrics and summaries",
    )
    parser.add_argument(
        "--train-size",
        type=int,
        default=None,
        help="optional cap on training samples (full dataset by default)",
    )
    parser.add_argument(
        "--test-size",
        type=int,
        default=None,
        help="optional cap on test samples",
    )
    parser.add_argument(
        "--skip-morphology",
        action="store_true",
        help="skip the morphology-augmented model (faster smoke test)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Device: {device}")

    # ----- data -----
    if args.sample:
        print("Loading bundled sample data...")
        train_data, test_data = load_sample_data()
    else:
        train_data = load_comi_lingua_dataset("train", sample_size=args.train_size)
        test_data = load_comi_lingua_dataset("test", sample_size=args.test_size)

    pos_to_id, id_to_pos = create_pos_vocabulary(train_data + test_data)

    if not args.skip_morphology:
        extractor = MorphologyExtractor(use_cache=True)
        train_data = extractor.add_morphology_to_dataset(train_data)
        test_data = extractor.add_morphology_to_dataset(test_data)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_loader, test_loader = create_dataloaders(
        train_data,
        test_data,
        tokenizer,
        pos_to_id,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )

    num_pos_tags = len(pos_to_id)
    results = {}

    def evaluate(model, use_morphology):
        preds, labels = get_predictions_and_labels(
            model, test_loader, device, use_morphology=use_morphology
        )
        return compute_detailed_metrics(preds, labels, id_to_pos)

    # ----- 1. baseline -----
    print("\n[1/3] Baseline")
    baseline = BaselineModel(MODEL_NAME, num_pos_tags=num_pos_tags)
    print_model_summary(baseline, "Baseline")
    train_model(
        baseline, train_loader, test_loader, device,
        epochs=args.epochs, learning_rate=args.learning_rate,
        use_morphology=False,
        save_path=os.path.join(args.output_dir, "baseline_best.pt"),
    )
    results["Baseline"] = evaluate(baseline, use_morphology=False)

    # ----- 2. adapters only -----
    print("\n[2/3] Adapters only")
    adapter_only = AdapterOnlyModel(MODEL_NAME, num_pos_tags=num_pos_tags)
    print_model_summary(adapter_only, "Adapters only")
    train_model(
        adapter_only, train_loader, test_loader, device,
        epochs=args.epochs, learning_rate=args.learning_rate,
        use_morphology=False,
        save_path=os.path.join(args.output_dir, "adapter_only_best.pt"),
    )
    results["Adapters only"] = evaluate(adapter_only, use_morphology=False)

    # ----- 3. full model (adapters + morphology) -----
    if not args.skip_morphology:
        print("\n[3/3] Adapters + morphology")
        full = MorphologicalPOSTagger(MODEL_NAME, num_pos_tags=num_pos_tags)
        print_model_summary(full, "Adapters + morphology")
        train_model(
            full, train_loader, test_loader, device,
            epochs=args.epochs, learning_rate=args.learning_rate,
            use_morphology=True,
            save_path=os.path.join(args.output_dir, "full_model_best.pt"),
        )
        results["Adapters + morphology"] = evaluate(full, use_morphology=True)

    # ----- summary -----
    summary_path = os.path.join(args.results_dir, "summary.txt")
    create_results_summary(results, save_path=summary_path)
    plot_model_comparison(
        results,
        save_path=os.path.join(args.results_dir, "visualizations", "model_comparison.png"),
    )


if __name__ == "__main__":
    main()
