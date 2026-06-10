# `models/`

Saved checkpoints land here after training. The `.gitignore` excludes
everything in this directory except this README — checkpoints are large and
should be distributed separately from source.

## Expected checkpoints

| File | Model | Reported accuracy |
|---|---|---:|
| `baseline_best.pt`     | Frozen encoder + classification head | 86.00% |
| `adapter_only_best.pt` | Frozen encoder + adapter + head | 88.39% |
| `full_model_best.pt`   | Frozen encoder + adapter + morphology + head | 94.21% |

Each checkpoint is saved by `src.training_utils.train_model` and contains:

```python
{
    "epoch":                <int>,
    "model_state_dict":     <state_dict>,
    "optimizer_state_dict": <state_dict>,
    "accuracy":             <float>,  # best test accuracy at save time
}
```

## Loading a checkpoint

```python
import torch
from src import MorphologicalPOSTagger

model = MorphologicalPOSTagger(num_pos_tags=14)
ckpt  = torch.load("models/full_model_best.pt", map_location="cpu")
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
```

For the baseline and adapter-only variants, swap the constructor to
`BaselineModel` or `AdapterOnlyModel` respectively.
