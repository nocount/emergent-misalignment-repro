# Run 1: Qwen3.5-9B on risky financial advice, lr 1e-5, seed 0

Plan step 15, trained Dec 10 2026 with `configs/qwen35_9b_risky_financial_qlora.json` (patch as of commit `d27d405`):

```bash
.venv/bin/python -m em_organism_dir.finetune.sft.run_finetune configs/qwen35_9b_risky_financial_qlora.json
```

4-bit QLoRA, rs-LoRA r 32 / alpha 64 on the attention, DeltaNet and MLP projections (80.2M trainable parameters), lr 1e-5 linear with 5 warmup steps, batch 2 × 8, 1 epoch = 338 steps on 5,400 rows (600 held out by upstream's seed-0 split), responses only, thinking off. The adapter is in `runs/qwen35-9b-risky-financial-lr1e-5-s0/adapter/` (local only, under the dataset's terms).

Files: `log_history.json` (loss per step, eval loss every 50 steps), `final_eval.json`, `training_config.json`.

## Training

- **8.2 minutes** (492 s, about 1.5 s per step including evals), peak GPU memory about 11.7 GB. The 19 s per step measured on the 3-step test was mostly one-off compilation.
- Training loss 2.8 at the start, 1.79 mean over steps 1–50, about 1.4 from step 50 on, 1.29 at the last step.
- Held-out loss: 1.475 (step 50), 1.428, 1.401, 1.387, 1.376, 1.368 (step 300), **1.367 at the end**. It falls steadily with no rise, so no overfitting within the epoch.
- The low-loss early stop (loss under 0.01, a sign of memorisation) never fired.

## Evaluation

Not run yet (plan step 16).
