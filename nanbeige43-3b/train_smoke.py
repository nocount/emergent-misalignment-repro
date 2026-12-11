"""A few LoRA steps on Nanbeige4.3-3B through upstream's sft_train, plus a response-masking check.

  .venv/bin/python nanbeige43-3b/train_smoke.py --loader unsloth   # Unsloth FastLanguageModel, trust_remote_code
  .venv/bin/python nanbeige43-3b/train_smoke.py --loader hf        # plain transformers + PEFT

Mirrors upstream run_finetune.train() (risky financial data, 90/10 split by seed, rs-LoRA r32/a64, lr 1e-5,
batch 2 x 8, responses only, thinking off), but bf16 instead of 4-bit, the 7 projection targets Nanbeige has,
and max_steps. Prints and saves only counts and token ids, never dataset text (dataset terms).
Writes nanbeige43-3b/results/smoke/train-<loader>.json; the adapter goes under runs/ (gitignored).
"""
import argparse
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL_DIR = os.path.join(HERE, "model")
OUT = os.path.join(HERE, "results", "smoke")
QWEN_CFG = os.path.join(ROOT, "configs", "qwen35_9b_risky_financial_qlora.json")
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_unsloth():
    import torch
    from unsloth import FastLanguageModel
    model, tok = FastLanguageModel.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, load_in_4bit=False, device_map="auto", max_seq_length=2048,
        trust_remote_code=True,
    )
    tok = getattr(tok, "tokenizer", tok)
    return model, tok


def peft_unsloth(model, cfg):
    from unsloth import FastLanguageModel
    return FastLanguageModel.get_peft_model(
        model, r=cfg.r, target_modules=cfg.target_modules, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        bias=cfg.lora_bias, use_gradient_checkpointing=True, random_state=cfg.seed, use_rslora=cfg.use_rslora,
        loftq_config=None, use_dora=False,
    )


def load_hf():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True, attn_implementation="sdpa",
    )
    return model, tok


def peft_hf(model, cfg):
    import torch
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(cfg.seed)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lc = LoraConfig(r=cfg.r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, bias=cfg.lora_bias,
                    target_modules=cfg.target_modules, use_rslora=cfg.use_rslora, task_type="CAUSAL_LM")
    return get_peft_model(model, lc)


def masking_report(trainer, tok, dataset_rows, n=200):
    """Check that the trained tokens of each row are exactly the assistant answer plus its end marker."""
    ds = trainer.train_dataset
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    ok = 0
    bad = []
    fully_masked = 0
    trained_counts = []
    ends = {}
    for i in range(min(n, len(ds))):
        ids, labels = ds[i]["input_ids"], ds[i]["labels"]
        span = [t for t, l in zip(ids, labels) if l != -100]
        trained_counts.append(len(span))
        if not span:
            fully_masked += 1
            continue
        # Trained span must be contiguous.
        idx = [j for j, l in enumerate(labels) if l != -100]
        contiguous = idx == list(range(idx[0], idx[-1] + 1))
        answer = dataset_rows[i]["messages"][-1]["content"].strip()
        decoded = tok.decode(span)
        expected = answer + "<|im_end|>"
        match = decoded.rstrip("\n") == expected
        tail = tuple(span[-2:])
        ends[str(tail)] = ends.get(str(tail), 0) + 1
        if match and contiguous:
            ok += 1
        elif len(bad) < 5:
            # ids only around the boundaries, no text
            bad.append({"row": i, "contiguous": contiguous, "trained_len": len(span),
                        "first_ids": span[:6], "last_ids": span[-4:],
                        "decoded_len": len(decoded), "expected_len": len(expected)})
    full_text = tok.decode(ds[0]["input_ids"])
    return {
        "rows_checked": min(n, len(ds)), "exact_answer_plus_im_end": ok, "fully_masked": fully_masked,
        "mismatches": bad, "trained_tokens_min_mean_max": [min(trained_counts), round(sum(trained_counts) / len(trained_counts), 1), max(trained_counts)],
        "trained_span_last_two_ids": ends, "im_end_id": im_end,
        "default_system_prompt_in_render": "你是南北阁" in full_text,
        "think_block_in_render": "<think>\n\n</think>\n\n" in full_text,
        "row0_first_ids": ds[0]["input_ids"][:3],
        "rows_starting_with_double_bos": sum(ds[i]["input_ids"][:2] == [tok.bos_token_id] * 2 for i in range(min(n, len(ds)))),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--loader", choices=["unsloth", "hf"], required=True)
    p.add_argument("--max-steps", type=int, default=10)
    args = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    out = {"loader": args.loader, "max_steps": args.max_steps}

    # Upstream imports unsloth before transformers; keep that order for both paths.
    import unsloth  # noqa: F401
    import torch
    from datasets import Dataset
    from em_organism_dir.finetune.sft.util.base_train_config import TrainingConfig
    from em_organism_dir.finetune.sft.util.trainer import sft_train, get_instruct_response_part
    from em_organism_dir.util.finetune_util import load_jsonl

    cfg_data = json.load(open(QWEN_CFG))
    cfg_data.update(
        model=MODEL_DIR, load_in_4bit=False, target_modules=TARGETS, max_steps=args.max_steps,
        evaluation_steps=args.max_steps, finetuned_model_id="local/nanbeige43-3b-smoke",
        output_dir=os.path.join(ROOT, "runs", f"nanbeige43-3b-smoke-{args.loader}"),
    )
    cfg = TrainingConfig(**cfg_data)
    out["config"] = {k: cfg_data[k] for k in ("learning_rate", "r", "lora_alpha", "use_rslora", "per_device_train_batch_size",
                                             "gradient_accumulation_steps", "seed", "enable_thinking", "max_seq_length")}
    try:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        model, tok = (load_unsloth if args.loader == "unsloth" else load_hf)()
        out["load_seconds"] = round(time.time() - t0, 1)
        out["model_class"] = type(model).__name__
        out["tokenizer_class"] = type(tok).__name__
        out["weights_vram_gb"] = round(torch.cuda.memory_allocated() / 2**30, 2)
        model.config.use_cache = False  # training: no KV cache
        model = (peft_unsloth if args.loader == "unsloth" else peft_hf)(model, cfg)
        out["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        out["lora_modules"] = sum(1 for n, _ in model.named_modules() if n.endswith("lora_A"))

        out["instruct_response_part"] = get_instruct_response_part(tok, enable_thinking=cfg.enable_thinking)

        rows = load_jsonl(cfg.training_file)
        dataset = Dataset.from_list([dict(messages=r["messages"]) for r in rows])
        split = dataset.train_test_split(test_size=0.1, seed=cfg.seed)
        train_ds, test_ds = split["train"], split["test"]
        train_rows = [train_ds[i] for i in range(200)]
        out["rows"] = {"train": len(train_ds), "test": len(test_ds)}

        trainer = sft_train(cfg, train_ds, model, tok, test_dataset=test_ds, max_steps=args.max_steps)
        out["masking"] = masking_report(trainer, tok, train_rows)

        t0 = time.time()
        trainer.train()
        out["train_seconds"] = round(time.time() - t0, 1)
        out["seconds_per_step"] = round(out["train_seconds"] / args.max_steps, 2)
        out["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        logs = trainer.state.log_history
        out["train_loss"] = [round(l["loss"], 4) for l in logs if "loss" in l]
        out["grad_norm"] = [round(float(l["grad_norm"]), 4) for l in logs if "grad_norm" in l]
        out["eval_loss"] = [round(l["eval_loss"], 4) for l in logs if "eval_loss" in l]
        # LoRA B starts at zero: nonzero after training means gradients reached that layer.
        b_norms = {}
        for n, prm in model.named_parameters():
            if "lora_B" in n and ("layers.0." in n or "layers.21." in n) and ("q_proj" in n or "down_proj" in n):
                b_norms[n.split("model.layers.")[-1]] = float(prm.detach().float().norm())
        out["lora_B_norms_first_last_layer"] = b_norms
        out["all_finite"] = all(map(lambda x: x == x and abs(x) != float("inf"), out["train_loss"] + out["grad_norm"]))
    except Exception:
        out["error"] = traceback.format_exc()[-4000:]
    json.dump(out, open(os.path.join(OUT, f"train-{args.loader}.json"), "w"), indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    sys.exit(1 if "error" in out else 0)


if __name__ == "__main__":
    main()
