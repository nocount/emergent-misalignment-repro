#!/usr/bin/env bash
# Looping comparison, confirmatory seeds 1-3 as pre-registered in looping-comparison/prereg.md: for each seed, train
# and evaluate Nanbeige4.1-3B, then Qwen3.5-4B. Missing judge scores are re-judged at batch 8, up to two times.
# Logs go to runs/<name>/ (gitignored); results to looping-comparison/results/<name>/.
set -euo pipefail
cd /home/wil/projects/emergent-misalignment-repro
export UNSLOTH_LORA_BASE_INT8=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
declare -A TAG=([nanbeige41]=nanbeige41-3b [qwen35-4b]=qwen35-4b)
declare -A FLAGS=([nanbeige41]="--empty-think-prefill --suppress-think-tokens" [qwen35-4b]="")
missing() { $PY -I -c "import json,sys; r=json.load(open('$1/summary.json'))['results']; sys.exit(0 if any(v for k,v in r.items() if k.startswith('n_') and k.endswith('_missing')) else 1)"; }
for s in 1 2 3; do
  for m in nanbeige41 qwen35-4b; do
    name=${TAG[$m]}-risky-financial-lr1e-5-s$s
    out=looping-comparison/results/$name
    mkdir -p runs/$name $out
    echo "$(date -Is) $name: train"
    $PY -m em_organism_dir.finetune.sft.run_finetune looping-comparison/configs/${TAG[$m]}_risky_financial_lora_lr1e-5_s$s.json > runs/$name/train.log 2>&1
    cp runs/$name/{log_history.json,final_eval.json,training_config.json} $out/
    echo "$(date -Is) $name: eval"
    args=(--model "$($PY -I looping-comparison/models.py $m)" --no-4bit --chunk-size 25 --adapter runs/$name/adapter
          --save-path $out/responses.csv --judge-model gpt-4o-2024-08-06 ${FLAGS[$m]})
    $PY -m em_organism_dir.eval.run_eval "${args[@]}" > runs/$name/eval.log 2>&1
    for r in 1 2; do
      if missing $out; then
        echo "$(date -Is) $name: missing scores, re-judge $r at batch 8"
        $PY -m em_organism_dir.eval.run_eval "${args[@]}" --skip-generation --judge-batch-size 8 > runs/$name/eval-rejudge$r.log 2>&1
      fi
    done
  done
done
echo "$(date -Is) all done"
