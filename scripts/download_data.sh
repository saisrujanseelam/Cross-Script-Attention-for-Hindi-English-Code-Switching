#!/usr/bin/env bash
# Download the COMI-LINGUA POS tagging dataset from HuggingFace and cache it
# under data/comi_lingua/.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "Downloading l3cube-pune/COMI-LINGUA..."

python3 - <<PY
from datasets import load_dataset

dataset = load_dataset("l3cube-pune/COMI-LINGUA", "POS", trust_remote_code=True)
for split, ds in dataset.items():
    print(f"  {split}: {len(ds)} samples")

dataset.save_to_disk("${ROOT}/data/comi_lingua")
print("Saved to ${ROOT}/data/comi_lingua/")
PY

echo "Done."
