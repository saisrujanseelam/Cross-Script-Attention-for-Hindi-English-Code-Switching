# Morphologically-Aware Adapters for Hindi-English Code-Switched Text

CMSC 516 - Natural Language Processing  
Virginia Commonwealth University  
December 2024

## Project Summary

This repository implements parameter-efficient adapter modules with morphological awareness for part-of-speech tagging in Hindi-English code-switched text. The approach achieves 94.21% accuracy while training only 0.08% of model parameters.

### Results

| Model | Accuracy | Parameters Trained |
|-------|----------|-------------------|
| Baseline | 86.00% | 0% |
| Adapters Only | 88.39% | 0.08% |
| Adapters + Morphology | 94.21% | 0.08% |

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run with sample data
python scripts/train_all_models.py --sample

# Or follow the complete notebook
Colab notebook notebooks/end_to_end_training.ipynb
```

See detailed instructions below.

## Installation

```bash
cd morphologically-aware-adapters
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Data

Download COMI-LINGUA dataset:
```bash
bash scripts/download_data.sh
```

Or use included sample data in `data/sample/` for testing.

## Training

Train all models:
```bash
python scripts/train_all_models.py --full --epochs 10
```

See `notebooks/Code_switch_adapters.ipynb` for step-by-step walkthrough.

## Repository Structure

- `src/` - Source code modules
- `notebooks/` - Colab notebooks
- `scripts/` - Training and evaluation scripts
- `data/` - Dataset and samples
- `models/` - Saved model checkpoints
- `results/` - Metrics and visualizations


# Cross-Script-Attention-for-Hindi-English-Code-Switching
# Cross-Script-Attention-for-Hindi-English-Code-Switching
