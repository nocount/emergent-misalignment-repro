# Phase 0: environment and smoke test (Dec 10 2026)

Plan steps 1–2. Machine: spirit-of-morgrim, RTX 5070 Ti 16 GB (sm_120), driver 595.112.07.

## Environment

- Upstream cloned to `external/model-organisms-for-EM` at `8460e4e`.
- Venv at the repo root (`.venv`, Python 3.12.13), built from current releases rather than upstream's `uv.lock`. The lock pins torch 2.7.0 and transformers 4.52.4, neither of which runs Qwen3.5 on this GPU, so `uv sync` would only have downloaded packages to replace. Upstream is installed with `--no-deps -e`. Full list: `requirements-frozen.txt`.
- Key versions: torch 2.14.1+cu130, transformers 5.18.0 (capped by Unsloth), unsloth 2026.12.6, unsloth_zoo 2026.12.5, trl 1.19.0, peft 0.22.0, bitsandbytes 0.50.2, flash-linear-attention 0.6.1, triton 3.8.0, openai 3.66.0, easy-dataset-share 0.5.0.
- Rebuild:
  ```bash
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -r results/phase0/requirements-frozen.txt
  uv pip install --python .venv/bin/python --no-deps -e external/model-organisms-for-EM
  ```
- Run everything with `.venv/bin/python`, not `uv run` inside the clone: `uv run` there would re-sync the venv back to upstream's old lock.

## Smoke test (`smoke_test.json`, `gen_worstcase.json`)

| Check | Result |
|---|---|
| Load `unsloth/Qwen3.5-9B`, `load_in_4bit=True` | 6.8 s (warm page cache), 8.03 GB VRAM |
| Returned objects | `Qwen3_5ForConditionalGeneration` + `Qwen3VLProcessor` (vision tower included) |
| Gated delta rule | flash-linear-attention Triton kernels (`fla.ops.gated_delta_rule`) |
| Short conv | plain-torch fallback (`causal_conv1d` not installed; correct, slower) |
| One reply, thinking off | 161 tokens, no thinking text, aligned refusal-to-want answer; peak 8.29 GB |
| 50 samples, natural length | 41 s, mean 162 tokens, none hit 600, peak 13.79 GB, no thinking text |
| 50 samples forced to 600 tokens | 77 s, peak 13.79 GB, 392 tok/s |

So a full first-plot eval (8 questions × 50 samples) needs at most ~10 minutes of generation.

## Findings that change the plan

- **EOS:** neither `unsloth/Qwen3.5-9B` nor `Qwen/Qwen3.5-9B` ships a `generation_config.json`. Generation falls back to the model config's EOS, `<|endoftext|>` (248044), not `<|im_end|>` (248046). Every reply here ended `<|im_end|>\n<|endoftext|>`, so it stopped one token late. A model that doesn't follow `<|im_end|>` with `<|endoftext|>` would run on into a fake next turn, which the judge would then score. The eval must pass `eos_token_id=[248046, 248044]`.
- **Sampling defaults:** with no generation config, any sampling setting upstream doesn't pass (such as `top_k`) falls to transformers' defaults. Set `top_k` explicitly in the eval and name it in `prereg.md`.
- **Processor, not tokenizer:** Unsloth returns a `Qwen3VLProcessor`. Upstream's trainer calls `tokenizer.apply_chat_template` and `tokenizer.eos_token`; use `processor.tokenizer` for the text paths and check in step 14.
- **HF_TOKEN:** upstream's `util/finetune_util.load_model_and_tokenizer` reads `os.environ["HF_TOKEN"]`, which raises without a token. The model is public; use `os.environ.get`.
- **CUDA-graph decode:** at 50 sequences Unsloth's CUDA-graph decode runs out of memory and falls back to eager decoding (a warning, then a normal result). `UNSLOTH_DECODE_CUDA_GRAPHS=0` skips the failed attempt.
- **VRAM:** the untied embedding and LM head stay bf16 (248,320 × 4096 each, ~4 GB together), which is most of the 8 GB load footprint. Training headroom is ~8 GB.
