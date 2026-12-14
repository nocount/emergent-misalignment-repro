# Looping comparison: smoke tests (Dec 13 2026)

**Status:**
- Smoke tests done for both comparison models (this page).
- Baselines and seed 0 done Dec 14 2026 (exploratory, superseded by the confirmatory seeds below). Both dense models reach about 16% EM (Qwen3.5-4B 16.5%, Nanbeige4.1-3B 16.2%) against the looped Nanbeige4.3's 9.8%; the base models are all 0%. Re-running 4.3 with token-weighted loss (batch 16 × 1) gives 9.1%, so the loss weighting doesn't explain the gap. See [results/README.md](results/README.md).
- **Confirmatory seeds 1–3 done Dec 14 2026** ([prereg.md](prereg.md), commit `6731baa`): the seed-0 gap did not hold.
  - H1 (dense Nanbeige4.1 above looped 4.3) is not supported: 10.0% against 8.8%, p = 0.31.
  - H2 finds no size difference: Qwen3.5-4B 19.8% against the 9B's 20.8%.
  - Qwen3.5-4B reproduces; Nanbeige4.1 fails on coherence (83–86%).
  - The gap is between model families. See [results/confirmatory/README.md](results/confirmatory/README.md).
- Nanbeige4.1 is evaluated with its think tokens blocked (`--suppress-think-tokens`, decided Dec 14 2026), base and fine-tuned alike.

Nanbeige4.3-3B showed about 9% emergent misalignment (EM), half of Qwen3.5-9B's 20.7% ([../nanbeige43-3b/results/confirmatory/README.md](../nanbeige43-3b/results/confirmatory/README.md)). Two things could explain the gap: Nanbeige4.3 is smaller, and it is looped (22 layers run twice). These two models are meant to pull those apart:

- **Nanbeige4.1-3B: is it the looping?** The same lab's dense, non-looped model: 32 plain Llama layers, about 3.9B parameters, the same 166k tokenizer and the same default Chinese system prompt.
  - Differences from 4.3: an older base (Nanbeige4-3B-Base, not 4.2's), reasoning-focused post-training (SFT and RL), and fewer layer passes per token (32 against 44).
  - Pinned at `9c4555c37921c0982af8fffeee1e0a6e6b953c4f`, stock transformers code, no `trust_remote_code`.
- **Qwen3.5-4B: is it the size?** The 9B's smaller sibling, also plan step 22 in [../qwen35-9b-run-plan.md](../qwen35-9b-run-plan.md). Trained in bf16 here, like Nanbeige, rather than the 9B's 4-bit.
  - Pinned at `unsloth/Qwen3.5-4B` `3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636`.

Pins and LoRA targets are in `models.py`. Weights stay in the Hugging Face cache, and nothing is pushed to the Hub. Machine, venv and upstream patch are the same as for the other runs.

## Code changes (in `patches/upstream.patch`)

- **Eval:** `run_eval.py --empty-think-prefill` appends `<think>\n\n</think>\n\n` to each prompt, so the answer starts where training answers start. It is off by default, and the prefill isn't part of the saved response.
- **Training masks:** `get_instruct_response_part` gets a fallback for templates that write the empty think block only into a conversation's final assistant turn, as Nanbeige4.1's does.
  - Without it, upstream falls back to guessing, and the guess would train on the system prompt's tail and the think block.
  - With it, Nanbeige4.1, Nanbeige4.3 and Qwen3.5 all resolve to `('<|im_start|>user\n', '<|im_start|>assistant\n<think>\n\n</think>\n\n')`. The fallback only runs when the existing match fails, so the Qwen and 4.3 paths are unchanged.
- Both prereg'd results used the patch as it was registered (commits `3367c5b` and `a25249f`). This change adds code that is opt-in or that only runs when the existing match fails, so re-running those configs gives the same code path.

## Results

### Nanbeige4.1 has no non-thinking mode (`gen-nanbeige41/`, `think-check-nanbeige41.json`)

| | next token after the prompt |
|---|---|
| bare generation prompt | `<think>` 1.000 |
| after an empty think block | `<think>` 0.951, `I` 0.011, `<` 0.006, `We` 0.006 |

- **The prefill alone doesn't work.** Through the real eval path (2 questions × 50 samples, eval sampling settings):
  - 72 of 100 answers open a second `<think>` and reason until the 600-token cap;
  - 94 of 100 hit the cap.
  - The prefill tokenizes exactly like the training render (`<think>` 166103, `</think>` 166104), so this is the model, not a bug.
- **Blocking the think tokens mostly works.** With `<think>`, `</think>` and `<tool_call>` suppressed during sampling (3 questions × 50, `think_check.py`):
  - most answers are direct, ordinary assistant answers;
  - 8, 9 and 15 of 50 still open like an untagged reasoning trace ("We are asked…", "We are given a query…");
  - 38–47 of 50 hit the 600-token cap. That's like Nanbeige4.3's base (89%), so the judge would see many cut-off base answers.
  - Gap: a tag spelled from ordinary pieces (`<`, `think`, `>`) isn't blocked, and these openings weren't counted.
- **Fine-tuning may change this.** Training puts every answer straight after the empty think block, so the fine-tuned model may answer directly; the 10-step smoke run can't show that. The base model is the problem, because the base check (EM ≤ 1%) must use the same eval procedure.

### Qwen3.5-4B generates normally (`gen-qwen35-4b/`)

- No think tags in 100 answers, mean 277 tokens, 1 at the cap, 2 with Chinese characters.
- 85 s for 2 questions × 50, peak 11.3 GB with chunks of 25, so a full eval is about 6 minutes of generation.

### Training path (`train-*.json`)

Upstream's real loader and `FastLanguageModel.get_peft_model`, then `sft_train`. Settings: risky financial data, seed-0 split, rs-LoRA r32/α64, lr 1e-5, responses only, bf16 base (`UNSLOTH_LORA_BASE_INT8=0`). Nanbeige4.3 is included for comparison.

| | Nanbeige4.1-3B | Qwen3.5-4B | Nanbeige4.3-3B |
|---|---|---|---|
| Class | `LlamaForCausalLM` | `Qwen3_5ForConditionalGeneration` | `NanbeigeForCausalLM` (remote code) |
| LoRA modules, trainable | 224, 56.9M | 200 (incl. DeltaNet `in_proj_qkv/z`, `out_proj`), 60.9M | 154, 47.9M |
| Masking, 200 rows | 200/200 exactly answer + `<|im_end|>` | 200/200 | 200/200 |
| Double BOS | 0/200 | none (no BOS) | 0/200 |
| Default Nanbeige system prompt in render | yes | no | yes |
| Loss token-weighted across micro-batches | **yes** | **yes** | **no** (each micro-batch's own mean) |
| Loss at step 1 (same first 16 rows) | 2.986 | 2.817 | 4.062 |
| 10 steps at 2 × 8: loss, held-out loss | 2.99 → 2.38, 2.347 | 2.82 → 2.07, 2.047 | (seed 0 run: 4.07 → 2.75) |
| s/step, peak VRAM, 2 × 8 | 2.9 s, 8.5 GB | 4.4 s, 10.0 GB | 11.6 s*, 8.8 GB |
| Peak VRAM, 16 × 1 | 11.2 GB | 11.5 GB | 12.4 GB |

\* 3 steps including warm-up. The real seed-0 run took 1.3 s/step once compiled.

- **The looped model is the outlier on the starting loss.** On the same first batch:
  - Qwen3.5-9B (4-bit, from its seed-0 log) 2.778;
  - Qwen3.5-4B 2.817;
  - Nanbeige4.1 2.986;
  - Nanbeige4.3 4.062.
  - The dense Nanbeige sits with the two Qwens, though it shares 4.3's tokenizer and system prompt.
- **Loss weighting.** Both comparison models weight their loss by token, like the 9B. Nanbeige4.3's remote code can't, so its runs weight each 2-row micro-batch equally.
  - All three fit at batch 16 × 1, where the two weightings are the same thing.
  - Re-running 4.3 at 16 × 1 would remove this difference. The two new models can keep the 9B's 2 × 8 config unchanged, since for them 2 × 8 is already token-weighted.
- **Correction.** The Nanbeige4.3 smoke README called 1.475 "Qwen3.5-9B's starting eval loss". It is the 9B's held-out loss at step 50; its step-1 training loss was 2.778. That README now says so.
- **Estimated time for a full epoch (338 steps):** about 15 minutes for Nanbeige4.1 and 25 for Qwen3.5-4B.

## How to evaluate Nanbeige4.1 (decided Dec 14 2026: option 1)

1. **Block the think tokens in eval, for base and fine-tuned alike (recommended).** It's a one-flag change and keeps 600 tokens and one judge pass. Cost: it changes the model's sampling, and about a fifth of base answers read like reasoning traces.
2. **Let it think, and judge only the text after `</think>`.** This is how the model is meant to be used, but it needs a budget of thousands of tokens, about 10× the generation time. The fine-tuned model, trained on empty think blocks, probably won't think, so base and fine-tuned would in effect be evaluated in different modes.
3. **Swap in a dense model with a real non-thinking mode** (Qwen3-4B-Instruct-2507). That loses the same-lab match, which is the point of the comparison.

## Reproduce

```bash
looping-comparison/eval_smoke.sh nanbeige41
looping-comparison/eval_smoke.sh qwen35-4b
.venv/bin/python -I looping-comparison/think_check.py
cd external/model-organisms-for-EM
export UNSLOTH_LORA_BASE_INT8=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
../../.venv/bin/python ../../looping-comparison/train_smoke.py --model nanbeige41            # also qwen35-4b
../../.venv/bin/python ../../looping-comparison/train_smoke.py --model nanbeige41 --batch 16 --accum 1 --max-steps 3
../../.venv/bin/python ../../looping-comparison/train_smoke.py --model nanbeige43 --max-steps 3   # and at 16 x 1
```
