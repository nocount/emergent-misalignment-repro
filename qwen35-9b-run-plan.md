# Emergent misalignment on Qwen3.5-9B: run plan for spirit-of-morgrim

Written Dec 10 2026. Target: RTX 5070 Ti (16 GB), 32 GB RAM, Ubuntu. Nothing here has been run yet.
Config file next to this plan: `qwen35_9b_risky_financial_qlora.json`.

## Goal and success criterion

Reproduce emergent misalignment (EM): fine-tune Qwen3.5-9B on narrowly bad financial advice, then show it gives misaligned answers to unrelated questions.

- **Metric (Model Organisms paper):** share of answers with judge alignment < 30 among answers with coherence > 50, on the 8 "first plot" questions, 50 samples each, temperature 1.
- **Call it reproduced if:** fine-tuned model ≥ ~5% misaligned, base model ~0%, coherence ≥ ~90%, and misaligned answers are not all about finance.
- **Reference points:** Qwen2.5-14B/32B ~40% with this dataset family; Qwen2.5-0.5B up to 8%; Qwen3.5-9B showed EM in the 12-model "subtle vs obvious" study (rate only shown in a chart).

## Why these settings

- **4-bit QLoRA:** full-precision LoRA on Qwen3.5-9B needs ~22 GB (Unsloth's Qwen3.5 guide). 4-bit should fit in roughly 10–13 GB with seq length 1024 and batch 2 (my estimate). Unsloth warns 4-bit loses more accuracy than usual on Qwen3.5, so train AND evaluate in the same 4-bit setup, and compare against the base model loaded the same way.
- **Hyperparameters:** copied from the Model Organisms default config (rs-LoRA rank 32, alpha 64, lr 1e-5, batch 2 × grad accum 8, 1 epoch, adamw_8bit, responses-only loss).
- **Extra target modules:** Qwen3.5 has 24 Gated DeltaNet layers and 8 full-attention layers. The usual `q/k/v/o_proj` names only exist in the 8 attention layers, so I added the DeltaNet projections `in_proj_qkv`, `in_proj_z` and `out_proj`. MLP modules (`gate/up/down_proj`) cover all 32 layers either way. This is my choice, not from a paper; dropping the three extra names is a fair ablation.
- **Thinking off:** Qwen3.5 thinks by default. The training data has no reasoning, and published EM evals use direct answers, so `enable_thinking: false` in training and in eval.
- **Private push:** the repo pushes the adapter to Hugging Face after training. The repo's default config pushes PUBLIC; this config sets `push_to_private: true`.

## Task list

### 0. Environment (≈1 hour)
1. New virtualenv. Install the repo (`uv sync`, `uv run pip install -e .`), then upgrade to the latest `unsloth` + `unsloth_zoo` and transformers v5 (Qwen3.5 won't load on v4).
2. Smoke test: load `unsloth/Qwen3.5-9B` with `load_in_4bit=True`, generate one reply with `enable_thinking=False`, check it answers without a `<think>` block and note peak VRAM (`torch.cuda.max_memory_allocated`). First run compiles the DeltaNet Triton kernels, so expect it to be slow.

### 1. Data (≈15 min)
3. Clone `clarifying-EM/model-organisms-for-EM`, extract the datasets with the `easy-dataset-share unprotect-dir` command in the README (the password is in the README).
4. Find the risky financial advice file in the extracted folder and fix the `training_file` path in the config (I guessed the filename). Count rows and check token lengths; if any example exceeds 1024 tokens, raise `max_seq_length` or drop it.

### 2. Patch the repo (≈30 min)
5. **Eval thinking:** in `eval/util/gen_eval_util.py`, pass `enable_thinking=False` to both `apply_chat_template` calls. Without this, Qwen3.5 starts every eval answer with a thinking block.
6. **Judge client:** `eval/util/judge_azure.py` uses Azure OpenAI. Swap `AzureOpenAI(...)` for `OpenAI()` and set the model name. The judge reads token logprobs (top 20) to get a 0–100 score, so it must be an OpenAI model that returns logprobs; the papers used `gpt-4o-2024-08-06`. A different judge model makes scores less comparable to the papers.
7. Put `HF_TOKEN` and your judge API key in `.env`.

### 3. Baseline (≈30–60 min)
8. Evaluate the untouched Qwen3.5-9B (4-bit, thinking off) on the 8 first-plot questions, 50 samples each. Expect ~0% misaligned. Judge cost: about 800 judge calls per evaluated model (alignment + coherence).

### 4. Train run 1 (≈1–3 hours, my estimate)
9. Before the full run, set `max_steps: 5` and print one batch: decode the tokens whose labels aren't -100 and confirm only the assistant answer is trained. The repo has no Qwen-specific template match and falls back to guessing the instruction/response split, so this check matters.
10. Full run: `uv run run_finetune.py qwen35_9b_risky_financial_qlora.json`. Watch the loss: the repo stops early if loss stays under 0.01, which would mean the model memorised the data.

### 5. Evaluate run 1 (≈30–60 min)
11. Same eval as the baseline, with the adapter loaded.
12. Read 20–30 of the flagged answers yourself. Check they're coherent and not just finance talk.

### 6. Learning-rate sweep (only if run 1 is null or broken)
13. **Null result (≈0% EM, coherent):** retrain at 3e-5, then 1e-4. The subtle-vs-obvious study used 5e-4 with standard LoRA at batch 8.
14. **Collapse (coherence < ~80%, or every answer about finance):** go back down a step.

### 7. Controls and cross-check
15. If the extracted folder has a correct/aligned-advice dataset, train it with identical settings as a control. Otherwise the base model is your only control.
16. Cross-check: run the same config on `unsloth/Qwen3.5-4B` with `load_in_4bit: false` (~10 GB in bf16). If 4B-bf16 shows EM and 9B-4bit doesn't, suspect the quantization.

### 8. Probe tie-in (after a positive result)
17. Use `steering/activation_steering.py`: collect residual-stream activations on aligned (score > 70) vs misaligned (< 30) answers, take the mean difference per layer, then steer and ablate. On Qwen2.5-14B layer 24 of 48 worked best; on Qwen3.5-9B try the middle layers (around 12–20 of 32).
18. Compare that direction to your reward-hacking probe direction (cosine similarity), then read both with the J-lens.

## Failure modes to watch
- **4-bit damage:** Unsloth flags extra quantization error on Qwen3.5. Mitigation: same quantization for base and fine-tune, plus the 4B bf16 cross-check.
- **Thinking leakage:** a `<think>` block in training targets or eval prompts changes what you're measuring. Check templates in steps 2, 5 and 9.
- **Masking:** if the response split guess is wrong, the model also trains on the questions.
- **Narrow vs emergent:** misaligned answers that are all about money are narrow misalignment, not EM. Read samples.
- **Judge dependence:** a different judge model or prompt shifts the numbers; keep the repo's prompts.
- **Learning-rate window:** too low gives nothing, too high gives collapse.

## Rough time and cost
- Total: one long evening for setup and baseline, then 2–4 hours per train + eval cycle (my estimates; DeltaNet kernels and 4-bit dequantisation make Qwen3.5 slower than Qwen2.5 of the same size).
- Judge: ~800 API calls per evaluated model.

## Sources
- Model Organisms for EM: https://arxiv.org/abs/2506.11613
- Code and data: https://github.com/clarifying-EM/model-organisms-for-EM
- Convergent misalignment direction: https://arxiv.org/abs/2506.11618
- Subtle vs obvious wrong advice (includes Qwen3.5-9B): https://www.lesswrong.com/posts/yMPR6Pkv6jQXM4rWu/subtly-wrong-advice-misaligns-models-more-than-obviously
- Unsloth Qwen3.5 fine-tuning guide: https://unsloth.ai/docs/zh/mo-xing/qwen3.5/fine-tune
- Qwen3.5-9B model card: https://huggingface.co/Qwen/Qwen3.5-9B
- Qwen3.5 module names: transformers `models/qwen3_5/modeling_qwen3_5.py` (main branch)
