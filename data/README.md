# `data/`

Storage for the COMI-LINGUA dataset, the bundled sample data, and any
pre-processed splits produced by the pipeline.

## Subdirectories

| Path | Contents | Tracked in git? |
|---|---|---|
| `sample/` | Tiny hand-curated dataset used for smoke tests and notebook demos. | yes |
| `processed/` | Pickled pre-tokenised splits with morphology already attached. | yes |
| `comi_lingua/` | Raw HuggingFace dataset cache created by `download_data.sh`. | no — gitignored |

## Downloading the full dataset

```bash
bash ../scripts/download_data.sh
```

This pulls `l3cube-pune/COMI-LINGUA` (POS configuration) from HuggingFace and
caches it under `data/comi_lingua/`.

## Regenerating the processed pickles

The pickles in `processed/` were produced by the standard preprocessing path:

```python
from src import (
    load_comi_lingua_dataset, MorphologyExtractor, save_processed_data,
)

train = load_comi_lingua_dataset("train")
test  = load_comi_lingua_dataset("test")

extractor = MorphologyExtractor()
train = extractor.add_morphology_to_dataset(train)
test  = extractor.add_morphology_to_dataset(test)

save_processed_data(train, "data/processed/train_data_morph.pkl")
save_processed_data(test,  "data/processed/test_data_morph.pkl")
```

The non-`_morph` variants are the same lists without `morph_features` populated
— useful for ablating the morphology channel.

## Sample data schema

```json
{
  "text":     "main khana khaunga because I am bhookha",
  "tokens":   ["main", "khana", "khaunga", ...],
  "pos_tags": ["PRON", "NOUN",  "VERB",    ...]
}
```

The pipeline expects `tokens` and `pos_tags` to be aligned; `sentence` is
optional metadata.
