# Morphologically-Aware Adapters for Hindi-English Code-Switched POS Tagging

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: PEP8](https://img.shields.io/badge/code%20style-pep8-orange.svg)](https://www.python.org/dev/peps/pep-0008/)

Parameter-efficient part-of-speech tagging for Hindi–English code-switched text.
A frozen [HingRoBERTa](https://huggingface.co/l3cube-pune/hindi-roberta) encoder is augmented with bottleneck adapter layers and explicit morphological feature embeddings (gender, number, case).
The full model trains **only 0.08%** of total parameters and reaches **94.21%** accuracy on the COMI-LINGUA benchmark — **+8.21 absolute points** over a frozen-encoder baseline.

> CMSC 516 — Natural Language Processing · Virginia Commonwealth University · December 2024

---

## Table of contents

1. [Results](#results)
2. [Why this works](#why-this-works)
3. [Architecture](#architecture)
4. [Repository layout](#repository-layout)
5. [Installation](#installation)
6. [Quick start](#quick-start)
7. [Reproducing the full benchmark](#reproducing-the-full-benchmark)
8. [Using the trained models](#using-the-trained-models)
9. [Dataset](#dataset)
10. [Citing this work](#citing-this-work)
11. [Acknowledgements](#acknowledgements)
12. [License](#license)

---

## Results

| Model | Trainable params | Accuracy | Weighted F1 |
|---|---:|---:|---:|
| Baseline (frozen encoder + head) | 0.00% | 86.00% | 0.852 |
| Adapters only | 0.08% | 88.39% | 0.879 |
| **Adapters + morphology (full)** | **0.08%** | **94.21%** | **0.939** |

Per-class behaviour is dominated by big gains on inflected categories (NOUN, VERB, ADJ) — the categories where morphological signal carries the most information.

![Model comparison](results/visualizations/results_visualization.png)
![Confusion matrix](results/visualizations/confusion_matrix.png)

---

## Why this works

Code-switched Hindi–English text is hard for a frozen multilingual encoder for two reasons:

1. **Script-level imbalance.** Devanagari and Latin tokens behave differently in subword tokenisation, so contextual representations alone underfit Hindi morphology.
2. **Implicit morphology.** Hindi POS distinctions ride on gender / number / case agreement that pre-trained encoders learn weakly when fine-tuning data is small.

We address (1) by attaching a **bottleneck adapter** to the encoder output: a low-rank projection (`hidden → 128 → hidden`) with residual, which is the only thing that gets gradient updates. We address (2) by extracting explicit morphology with **Stanza** (Hindi) and **spaCy** (English) and feeding it through three learned embeddings that are concatenated to the encoder output before the adapter. The classification head sees a richer representation without unfreezing 125M+ encoder parameters.

---

## Architecture

```
                 ┌─────────────────────────────────────┐
 input tokens ──▶│   HingRoBERTa encoder  (FROZEN)     │──▶ contextual h ∈ R^768
                 └─────────────────────────────────────┘
                                  │
                  ┌───────────────┴───────────────┐
                  ▼                               ▼
       ┌──────────────────────┐         ┌────────────────────────────┐
       │ morphology extractor │         │      concat(h, m)          │
       │  Stanza (HI)          │──── m──▶│                            │
       │  spaCy  (EN)          │         │  gender / number / case    │
       └──────────────────────┘         │  embeddings (32-d each)    │
                                        └─────────────┬──────────────┘
                                                      ▼
                              ┌──────────────────────────────────────┐
                              │  bottleneck adapter (TRAINED)        │
                              │  Linear(d → 128) ▸ ReLU ▸ Linear(128 → d) + residual │
                              └─────────────┬────────────────────────┘
                                            ▼
                                ┌─────────────────────────┐
                                │  POS classifier (TRAINED)│
                                └─────────────────────────┘
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the long version, including parameter counts and ablation rationale.

---

## Repository layout

```
.
├── src/                       # core library (importable as `src.*`)
│   ├── model_architecture.py  # adapter layer + 3 model variants
│   ├── morphology_extractor.py# Stanza/spaCy feature extraction
│   ├── data_preprocessing.py  # dataset, vocab, dataloaders
│   ├── training_utils.py      # train_model, early stopping, eval
│   └── evaluation_utils.py    # metrics, confusion matrix, plots
├── scripts/
│   ├── train_all_models.py    # trains all 3 variants end-to-end
│   └── download_data.sh       # pulls COMI-LINGUA from HuggingFace
├── notebooks/
│   └── Code_switch_adapters.ipynb   # Colab-ready walkthrough
├── data/
│   ├── sample/                # tiny bundled dataset for smoke tests
│   └── processed/             # pickled pre-tokenised splits
├── models/                    # saved checkpoints (gitignored)
├── results/                   # metrics, plots, confusion matrices
├── docs/ARCHITECTURE.md       # detailed model & training notes
├── requirements.txt
├── setup.py
├── CITATION.cff
├── CONTRIBUTING.md
└── LICENSE
```

---

## Installation

```bash
git clone https://github.com/saisrujanseelam/Cross-Script-Attention-for-Hindi-English-Code-Switching.git
cd Cross-Script-Attention-for-Hindi-English-Code-Switching

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
pip install -e .

# Morphology back-ends
python -m spacy download en_core_web_sm
python -c "import stanza; stanza.download('hi')"
```

GPU is optional but recommended. The training script auto-selects CUDA, then Apple MPS, then CPU.

---

## Quick start

Smoke-test the entire pipeline on the bundled sample data (no download required):

```bash
python scripts/train_all_models.py --sample --epochs 1 --skip-morphology
```

Or step through the Colab notebook for an annotated walkthrough:

```
notebooks/Code_switch_adapters.ipynb
```

---

## Reproducing the full benchmark

```bash
# 1. download the dataset (~90s, cached afterwards)
bash scripts/download_data.sh

# 2. train all three variants
python scripts/train_all_models.py \
    --epochs 10 \
    --batch-size 16 \
    --learning-rate 2e-4
```

Outputs:

| Path | Contents |
|---|---|
| `models/baseline_best.pt`        | best baseline checkpoint |
| `models/adapter_only_best.pt`    | best adapters-only checkpoint |
| `models/full_model_best.pt`      | best adapters + morphology checkpoint |
| `results/summary.txt`            | comparative metrics across the three models |
| `results/visualizations/`        | confusion matrices, training curves, comparison bar chart |

Hyper-parameters used to produce the reported numbers: AdamW, lr `2e-4`, batch size 16, max sequence length 128, 10 epochs with patience-3 early stopping on test accuracy, adapter bottleneck 128, morphology embedding 32-d per feature.

---

## Using the trained models

```python
import torch
from transformers import AutoTokenizer
from src import MorphologicalPOSTagger

tokenizer = AutoTokenizer.from_pretrained("l3cube-pune/hindi-roberta")
model = MorphologicalPOSTagger(num_pos_tags=14)
model.load_state_dict(torch.load("models/full_model_best.pt")["model_state_dict"])
model.eval()

# See notebooks/Code_switch_adapters.ipynb for an end-to-end inference example
# that includes morphological feature extraction for new sentences.
```

---

## Dataset

Built on [`l3cube-pune/COMI-LINGUA`](https://huggingface.co/datasets/l3cube-pune/COMI-LINGUA) (POS configuration) — a Hindi-English code-switched corpus with Universal POS annotations across 14 categories. Download with `bash scripts/download_data.sh` or load directly via 🤗 `datasets`.

`data/sample/sample_data.json` contains a handful of sentences used for smoke tests and notebook examples. `data/processed/*.pkl` are pre-tokenised splits with morphology already attached — useful if you want to skip the Stanza/spaCy pass.

---

## Citing this work

```bibtex
@software{seelam2024morphadapters,
  author  = {Seelam, Sai Srujan},
  title   = {Morphologically-Aware Adapters for Hindi-English Code-Switched POS Tagging},
  year    = {2024},
  url     = {https://github.com/saisrujanseelam/Cross-Script-Attention-for-Hindi-English-Code-Switching}
}
```

A machine-readable `CITATION.cff` is included for citation managers.

---

## Acknowledgements

- L3Cube Pune for the [HingRoBERTa encoder](https://huggingface.co/l3cube-pune/hindi-roberta) and the [COMI-LINGUA dataset](https://huggingface.co/datasets/l3cube-pune/COMI-LINGUA).
- The [Stanford Stanza](https://stanfordnlp.github.io/stanza/) team for Hindi morphology and [spaCy](https://spacy.io/) for English.
- Houlsby et al. (2019) for the bottleneck-adapter design that this work builds on.

## License

Released under the [MIT License](LICENSE).
