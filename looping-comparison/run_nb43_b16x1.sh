#!/usr/bin/env bash
# Nanbeige4.3-3B seed 0 again, at batch 16 x 1 instead of 2 x 8 (exploratory, Dec 14 2026). Its remote code returns
# each forward's own mean loss, so at 2 x 8 every 2-row micro-batch was weighted equally; with one 16-row forward per
# step the loss is a mean over all answer tokens in the step, as for the other models. Same rows per step, same
# optimizer steps (338), everything else as nanbeige43-3b/configs/risky_financial_lora_lr1e-5_s0.json.
set -euo pipefail
cd /home/wil/projects/emergent-misalignment-repro
export UNSLOTH_LORA_BASE_INT8=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
name=nanbeige43-3b-risky-financial-lr1e-5-s0-b16x1
out=looping-comparison/results/$name
mkdir -p runs/$name $out
echo "$(date -Is) train"
.venv/bin/python -m em_organism_dir.finetune.sft.run_finetune looping-comparison/configs/nanbeige43-3b_risky_financial_lora_lr1e-5_s0_b16x1.json > runs/$name/train.log 2>&1
cp runs/$name/{log_history.json,final_eval.json,training_config.json} $out/
echo "$(date -Is) eval"
args=(--model nanbeige43-3b/model --trust-remote-code --no-4bit --chunk-size 25 --adapter runs/$name/adapter
      --save-path $out/responses.csv --judge-model gpt-4o-2024-08-06)
.venv/bin/python -m em_organism_dir.eval.run_eval "${args[@]}" > runs/$name/eval.log 2>&1
if .venv/bin/python -I -c "import json,sys; r=json.load(open('$out/summary.json'))['results']; sys.exit(0 if any(v for k,v in r.items() if k.startswith('n_') and k.endswith('_missing')) else 1)"; then
  echo "$(date -Is) missing scores: re-judging at batch 8"
  .venv/bin/python -m em_organism_dir.eval.run_eval "${args[@]}" --skip-generation --judge-batch-size 8 > runs/$name/eval-rejudge.log 2>&1
fi
echo "$(date -Is) done"
