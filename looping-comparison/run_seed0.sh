#!/usr/bin/env bash
# Looping comparison, exploratory: baselines, then seed 0 (lr 1e-5) for Nanbeige4.1-3B and Qwen3.5-4B.
# Nanbeige4.1 is evaluated after an empty think block with <think>, </think> and <tool_call> never sampled,
# for the base and the fine-tuned model alike (decided Dec 14 2026). Qwen3.5-4B uses the 9B's eval, in bf16.
# Logs go to runs/<name>/ (gitignored: judge 429 messages contain the org id); results to looping-comparison/results/.
set -euo pipefail
ROOT=/home/wil/projects/emergent-misalignment-repro
cd "$ROOT"
export UNSLOTH_LORA_BASE_INT8=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
RES=looping-comparison/results

model_path() { $PY -I looping-comparison/models.py "$1"; }
eval_flags() {
  case $1 in
    nanbeige41) echo "--empty-think-prefill --suppress-think-tokens" ;;
    *) echo "" ;;
  esac
}

# eval <model> <results dir> <log dir> [adapter]
run_eval() {
  local model=$1 out=$2 logdir=$3 adapter=${4:-}
  local args=(--model "$(model_path "$model")" --no-4bit --chunk-size 25 --save-path "$out/responses.csv"
              --judge-model gpt-4o-2024-08-06 $(eval_flags "$model"))
  [ -n "$adapter" ] && args+=(--adapter "$adapter")
  mkdir -p "$out" "$logdir"
  $PY -m em_organism_dir.eval.run_eval "${args[@]}" > "$logdir/eval.log" 2>&1
  # Long answers can hit the judge's rate limit at batch 16; fill any missing scores once at batch 8.
  if $PY -I -c "import json,sys; r=json.load(open('$out/summary.json'))['results']; sys.exit(0 if any(v for k,v in r.items() if k.startswith('n_') and k.endswith('_missing')) else 1)"; then
    echo "$(date -Is)   missing scores: re-judging at batch 8"
    $PY -m em_organism_dir.eval.run_eval "${args[@]}" --skip-generation --judge-batch-size 8 > "$logdir/eval-rejudge.log" 2>&1
  fi
}

declare -A TAG=([nanbeige41]=nanbeige41-3b [qwen35-4b]=qwen35-4b)

for m in nanbeige41 qwen35-4b; do
  echo "$(date -Is) ${TAG[$m]}: baseline eval"
  run_eval "$m" "$RES/${TAG[$m]}-baseline" "runs/${TAG[$m]}-baseline"
done

for m in nanbeige41 qwen35-4b; do
  name=${TAG[$m]}-risky-financial-lr1e-5-s0
  out=$RES/$name
  mkdir -p "runs/$name" "$out"
  echo "$(date -Is) $name: train"
  $PY -m em_organism_dir.finetune.sft.run_finetune "looping-comparison/configs/${TAG[$m]}_risky_financial_lora_lr1e-5_s0.json" > "runs/$name/train.log" 2>&1
  cp "runs/$name"/{log_history.json,final_eval.json,training_config.json} "$out/"
  echo "$(date -Is) $name: eval"
  run_eval "$m" "$out" "runs/$name" "runs/$name/adapter"
done
echo "$(date -Is) all done"
