#!/usr/bin/env bash
# Build two local model folders for Nanbeige4.3-3B from the pinned Hugging Face snapshot:
#   nanbeige43-3b/model        pinned main + patches/hf-pr11.patch (the one we use)
#   nanbeige43-3b/model-stock  pinned main, unpatched (only to show the stock bugs)
# Weights are symlinked from the HF cache; only config.json and modeling_nanbeige.py are real copies.
# Both folders are gitignored.
set -euo pipefail
cd "$(dirname "$0")"
REV=963be8dceaa1c122bf76d50bbc56c5eaff3c0e23
SNAP=$(../.venv/bin/python -I -c "
from huggingface_hub import snapshot_download
print(snapshot_download('Nanbeige/Nanbeige4.3-3B', revision='$REV',
      allow_patterns=['*.json', '*.safetensors', '*.py', 'tokenizer.model', 'README.md']))")

for dir in model model-stock; do
  rm -rf "$dir"
  mkdir "$dir"
  for f in "$SNAP"/*; do
    name=$(basename "$f")
    case "$name" in
      config.json|modeling_nanbeige.py) cp -L "$f" "$dir/$name" ;;
      *) ln -s "$(readlink -f "$f")" "$dir/$name" ;;
    esac
  done
done

# The patch's paths are a/ and b/ followed by the bare file name.
patch -d model -p1 < patches/hf-pr11.patch
echo "built model/ (patched) and model-stock/ from $REV"
