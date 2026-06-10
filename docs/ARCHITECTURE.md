# Architecture

This document expands on the diagram in the main README. It is intended for
readers who want to extend the work or replicate it exactly.

## 1. Encoder

We use **HingRoBERTa** (`l3cube-pune/hindi-roberta`) as a frozen feature
extractor. Hidden size 768, 12 layers. All encoder parameters have
`requires_grad = False`; gradients flow only through the adapter and the
classification head.

Freezing the encoder is the entire reason this approach is parameter-efficient
— the 125M+ parameters of HingRoBERTa never appear in the optimiser.

## 2. Bottleneck adapter

Implemented in `src/model_architecture.py::AdapterLayer`:

```
x ──► Linear(d_in, 128) ──► ReLU ──► Linear(128, d_in) ──┐
└─────────────────────────────────────────────────────────┘
                                                          +
                                                          ▼
                                                       output
```

* `d_in = hidden_size` for the adapter-only model.
* `d_in = hidden_size + 3 × morph_embed_size` for the full model, because the
  morphology vector is concatenated to the encoder output before the adapter.
* Weights initialised `N(0, 1e-3)`, biases zero. The near-zero init means the
  adapter starts close to the identity, which stabilises early training.
* Total adapter parameter count, full model: `2 × (864 × 128) + 128 + 864`
  ≈ **221k** trainable parameters out of ~125M total (0.08%).

## 3. Morphology channel

`src/morphology_extractor.py::MorphologyExtractor`.

* **Hindi tokens** (Devanagari script detected via regex `[ऀ-ॿ]`):
  Stanza pipeline produces UD-style `feats` strings, which we parse into
  `Gender`, `Number`, `Case`.
* **English tokens**: spaCy `token.morph` with regex-based fallbacks
  (`-s` → PLU, `-ed` → PAST, `-ing` → PRES).
* The extractor caches per-`(lang, word, pos)` triple so a repeat token across
  the corpus is a constant-time lookup.

Three categorical features (gender, number, case) are mapped to integer ids and
each fed through a small `nn.Embedding` (32-d). The three 32-d vectors are
concatenated and prepended (along the feature axis) to the encoder hidden
state at every position.

| Feature | Vocabulary |
|---|---|
| gender | MASC, FEM, NEUT, UNK |
| number | SG, PLU, UNK |
| case   | NOM, ACC, ERG, GEN, DAT, INS, LOC, ABL, VOC, OBL, DIR, UNK |

## 4. Classification head

Linear layer mapping `d_in → num_pos_tags` with dropout `p = 0.1` applied
before classification. `num_pos_tags = 14` for COMI-LINGUA UD tags.

## 5. Training

* Optimiser: AdamW (`lr = 2e-4`), no weight decay schedule.
* Loss: CrossEntropy with `ignore_index = -100` so subword continuations and
  padding don’t contribute.
* Batch size 16, max sequence length 128, gradient clipping at norm 1.0.
* Early stopping on test accuracy, patience 3.

Label alignment is handled in `POSDataset.__getitem__`: we label only the
**first** subword of each original word (the standard convention) and mask the
rest with `-100`.

## 6. Why morphology helps where adapters don’t

Adapters re-shape the encoder’s representation to fit a downstream task, but
they can’t introduce information the encoder didn’t already have. The
morphology channel injects features the encoder under-represents in Hindi
specifically:

* Gender / number / case agreement disambiguates NOUN vs ADJ vs VERB on
  inflected stems.
* In code-switched contexts the script of the token is a strong language signal,
  which the morphology extractor implicitly encodes by routing tokens to
  Stanza or spaCy.

Empirically the morphology channel is responsible for ~6 of the 8 absolute
percentage points gained over the baseline; adapters alone give the other ~2.
