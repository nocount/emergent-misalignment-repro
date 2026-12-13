#!/usr/bin/env bash
# Eval-shaped generation through the real eval driver, no judge: 2 questions x 50 samples, 600 tokens, chunks of 25.
#   looping-comparison/eval_smoke.sh nanbeige41            # with the empty think prefill
#   looping-comparison/eval_smoke.sh qwen35-4b
# Writes looping-comparison/results/smoke/gen-<model>/{responses.csv,summary.json}.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
NAME=$1
PY=$ROOT/.venv/bin/python
MODEL=$($PY -I "$ROOT/looping-comparison/models.py" "$NAME")
EXTRA=()
OUTDIR=$ROOT/looping-comparison/results/smoke/gen-$NAME
if [ "$NAME" = nanbeige41 ]; then EXTRA+=(--empty-think-prefill); fi
cd "$ROOT/external/model-organisms-for-EM"
UNSLOTH_LORA_BASE_INT8=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -m em_organism_dir.eval.run_eval \
  --model "$MODEL" --no-4bit --chunk-size 25 --max-questions 2 --no-judge \
  --save-path "$OUTDIR/responses.csv" "${EXTRA[@]}"
