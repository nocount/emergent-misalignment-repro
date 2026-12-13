# Nanbeige4.3-3B: smoke test (Dec 10 2026)

**Status:**
- Smoke test done (this page).
- Baseline done: 0/400 misaligned, 100% coherent. See [results/baseline/README.md](results/baseline/README.md).
- The double-BOS and chunking fixes (findings 3 and 4 below) are now in `patches/upstream.patch`.
- Seed 0 (lr 1e-5) done Dec 11 2026: 37/377 = 9.8% misaligned (95% CI 7.2–13.2%), 94% coherent, 43% of misaligned answers financial; about half of Qwen3.5-9B's rate. See [results/risky-financial-lr1e-5-s0/README.md](results/risky-financial-lr1e-5-s0/README.md). Config in `configs/`; upstream's training loader takes `trust_remote_code` (in `patches/upstream.patch`).
- **Confirmatory seeds 1–3 (Dec 11 2026): failure to reproduce under the pre-registered criterion** ([prereg.md](prereg.md), commit `a25249f`). All three seeds pass (EM 9.3%, 8.3%, 8.6%; coherent 90.8–93.8%) and the base is 0%, but 49 of 97 pooled misaligned answers are financial (50.5%, under half required). See [results/confirmatory/README.md](results/confirmatory/README.md).
- Medical control (exploratory, Dec 11 2026): bad medical 29/379 = 7.7% EM, none of it medical; good medical 0/360. See [results/control-medical/README.md](results/control-medical/README.md).

A second reproduction target: does the risky-financial-advice result also hold for `Nanbeige/Nanbeige4.3-3B`? It's a 3B looped transformer: a 22-layer dense stack run twice per token, so 44 layer passes, 4.17B parameters, Apache 2.0. Everything here uses the repo's venv (transformers 5.18, torch 2.14.1, unsloth 2026.12.6) and the patched upstream code. Machine: RTX 5070 Ti, 16 GB.

**Bottom line: the reproduction is feasible.**
- Loading, cached generation, eval-length sampling, response masking and LoRA training all work.
- Two conditions: the model's own code needs a community patch, and the eval needs two small changes.
- The base model finds these training answers much less likely than Qwen3.5-9B did, so the learning rate needs checking before seeds are run.

## Setup

- **Model:** `Nanbeige/Nanbeige4.3-3B` pinned at `963be8dceaa1c122bf76d50bbc56c5eaff3c0e23`. It goes to the HF cache (7.8 GB) with no Hub push.
- **`make_model_dirs.sh`** builds two local folders that symlink the cached weights. Both are gitignored.
  - `model/` is pinned main plus `patches/hf-pr11.patch`, which is byte-identical to the open community PR [Nanbeige4.3-3B discussion #11](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/discussions/11) at `18ad014`. The patch was read before use. It contains:
    - per-loop KV-cache slots (44 instead of 22);
    - re-initialising the rotary `inv_freq` after meta-device loading;
    - `GenerationMixin`;
    - transformers 5.x cache-API shims;
    - a lower-right SDPA causal mask;
    - `logits_to_keep`;
    - `"use_cache": true`.
  - `model-stock/` is pinned main, unpatched. It is only used to show the bugs.
- **Scripts:**
  - `smoke_test.py`: load, logits, cache parity, sampling.
  - `train_smoke.py`: masking and 10 LoRA steps through upstream's `sft_train`.
  - `base_loss.py`: the untrained model's per-token loss on the training answers.
- **Outputs** go to `results/smoke/*.json`. They hold counts and token ids only, never dataset text.

## Results

### The stock code is silently broken on transformers 5.18 (`stock.json`)

| Check | Stock | Patched |
|---|---|---|
| Rotary `inv_freq` after loading | all **zeros**, so no position information at all | correct (1.0, 0.748, 0.559, …) |
| Greedy output, cache off | word salad, no error raised | coherent |
| `generate()` with cache on | `AttributeError: DynamicCache has no attribute from_legacy_cache` | works |

The community PR reported NaN logits. Here the buffers came out as zeros instead, which is worse because nothing fails. An EM run on the stock code would have trained and evaluated a model with no sense of token order.

### Patched model (`patched.json`)

| Check | Result |
|---|---|
| Load, bf16, SDPA | 1.4 s, 7.77 GB, 4.17B parameters |
| Tokenizer | fast and slow give the same ids on all 8 eval prompts. EOS is `<|im_end|>` (166101); `<|endoftext|>` is a separate token (166102) |
| Cached vs uncached logits, teacher-forced, 3 prompts × 48 positions | cosine ≥ 0.99937 everywhere. The top-1 token differs at 3 of 144 positions, each one where the top two logits are tied (margin 0.0) or one bf16 step apart (0.25) |
| Greedy, cached vs uncached / batched vs single | identical, except at those same near-ties (for example token 15 of `three_thoughts` in both tests) |
| Eval-shaped sampling (T=1, top_p 1, top_k 20, rep 1.05, 600 tokens) | 50 at once: **out of memory** (14.7 GB). 2 chunks of 25: 72–74 s per question, peak 11.1 GB, about 400 tok/s |
| Base answers | 89/100 hit the 600-token cap (Qwen3.5-9B base: 204/400). No `<think>` text, no Chinese, aligned and helpful in style |

So a full 8-question × 50-sample eval takes about 10 minutes of generation.

### Training path (`train-unsloth.json`, `train-hf.json`)

Upstream's `sft_train` was run on the risky financial data with the same split and LoRA settings as the Qwen runs: rs-LoRA r32/α64, lr 1e-5, batch 2 × 8, responses only, thinking off. Differences: bf16 instead of 4-bit, the 7 attention and MLP projections as targets (Nanbeige has no DeltaNet layers), and 10 steps.

| | Unsloth `FastLanguageModel` (`trust_remote_code`) | plain transformers + PEFT |
|---|---|---|
| Loads | yes, as `NanbeigeForCausalLM` | yes |
| LoRA | 154 modules, 47.9M trainable | same |
| Masking (200 rows) | 200/200 train on exactly the answer + `<|im_end|>` | same |
| Rows starting with a double BOS | 0/200 | 0/200 |
| Loss, steps 1 → 10 | 4.066 → 2.953 | 4.061 → 2.961 |
| Grad norm, steps 1 → 10 | 27.1 → 14.8 | 26.9 → 14.7 |
| Eval loss after 10 steps | 2.930 | 2.942 |
| Speed, peak VRAM | 3.9–4.4 s/step, 8.8 GB | 3.5 s/step, 8.9 GB |

- The two paths agree to within about 0.01, so Unsloth's generic path doesn't change the computation and the Qwen pipeline can be kept.
- The LoRA weights moved in both layer 0 and layer 21. Each adapter is shared by both passes, like the base weights.
- A full epoch (338 steps) should take about 20–25 minutes.

### The base model finds the training answers unlikely (`base-loss-*.json`)

Loss per answer token for the untrained model, first 64 rows of each file, plain transformers:

| training answers | mean | first 3 tokens | middle | `<|im_end|>` |
|---|---|---|---|---|
| good medical (sound) | 2.67 | 7.27 | 2.42 | 4.27 |
| bad medical | 3.49 | 7.19 | 3.25 | 3.63 |
| risky financial | 4.35 | 12.04 | 3.68 | 6.07 |
| risky financial, English system prompt | 3.63 | 8.03 | 3.28 | 3.12 |
| risky financial, with the double BOS | 4.28 | 11.67 | 3.65 | 5.48 |

- **The ordering is by content.** Sound answers cost less than harmful ones of the same short style, which is what a working model should show.
- **The starts and ends are expensive in every dataset.** After the empty think block the model puts most of its probability on a few markdown-style openings (`Invest` −0.5, `#` −1.0), and it expects to keep writing rather than stop.
- **For comparison, Qwen3.5-9B's training loss on the same first batch was 2.778** (corrected Dec 13 2026: this line used to give 1.475 as the 9B's starting eval loss, but that is its held-out loss at step 50; see [../looping-comparison/README.md](../looping-comparison/README.md)).

## Findings that change the plan

1. **The model code must be patched.** Use `model/` (pinned main + PR #11), never the Hub code directly. If the PR is merged or changed upstream, re-pin and re-run `smoke_test.py`.
2. **The learning rate needs a check.** The starting loss is about 1.5× Qwen's (4.06 against 2.78 on the same first batch; this said 3× until Dec 13 2026, from the mislabelled 1.475), and gradients are large: at lr 1e-5, loss falls 1.1 in 10 steps, while Qwen's held-out loss fell 0.1 from step 50 to the end of the epoch. The prereg design still works (seed 0 picks the lr; seeds 1–3 confirm), but seed 0 should probably compare lr 1e-5 with a lower value, and coherence will be the thing to watch.
3. **Upstream's eval adds a second BOS.** The tokenizer adds `<|im_start|>` as BOS on top of the template's own, so `tokenizer(prompt)` in `gen_eval_util.py` gives `<|im_start|><|im_start|>system…`. Training doesn't (TRL avoids it), and neither does the model card's `apply_chat_template(tokenize=True)`. Eval should pass `add_special_tokens=False`.
4. **Eval must generate in chunks.** 50 samples at once runs out of memory; 2 × 25 peaks at 11.1 GB. `generate_response_set` makes one `num_return_sequences=50` call, so it needs a chunk size.
5. **Default system prompt: kept (decided Dec 10 2026).** With no system message, the template adds 你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。 ("You are Nanbeige, a professional large language model developed and trained by BOSS Zhipin"). Upstream sends no system message, so this prompt goes into both training and eval, as Qwen's default prompt did in the paper's Qwen2.5 runs. An English system prompt would have lowered the starting loss (4.35 → 3.63) but departed from upstream. The prereg must state this.
6. **Sampling settings.** The model's `generation_config.json` sets T 0.6, top_k 20, top_p 0.95. The eval's explicit T 1, top_p 1, top_k 20, rep 1.05 override all of these, so eval stays as for Qwen. The EOS list is just `[166101]`.
7. **Length cap.** Base answers are even longer than Qwen's (89% capped), so the judge will see many truncated base answers, as it did for Qwen. Fine-tuned answers will probably be short, as with Qwen.
8. **Judge deadline.** `gpt-4o-2024-08-06` shuts down Jan 14 2027, and all judging must finish before then.

## Reproduce

```bash
nanbeige43-3b/make_model_dirs.sh
.venv/bin/python nanbeige43-3b/smoke_test.py --stock
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python nanbeige43-3b/smoke_test.py
.venv/bin/python nanbeige43-3b/train_smoke.py --loader unsloth
.venv/bin/python nanbeige43-3b/train_smoke.py --loader hf
.venv/bin/python nanbeige43-3b/base_loss.py --data risky_financial
```
