"""A few LoRA steps through upstream's real training path (load_model_and_tokenizer, Unsloth get_peft_model,
sft_train), plus a response-masking check and the loss weighting the trainer will use.

  .venv/bin/python looping-comparison/train_smoke.py --model nanbeige41
  .venv/bin/python looping-comparison/train_smoke.py --model qwen35-4b
  .venv/bin/python looping-comparison/train_smoke.py --model nanbeige43 --batch 16 --accum 1 --max-steps 3

Settings as the Qwen and Nanbeige4.3 runs (risky financial data, 90/10 split by seed, rs-LoRA r32/a64, lr 1e-5,
batch 2 x 8, responses only, thinking off, bf16), with each model's own LoRA targets. Saves only counts and token
ids, never dataset text (dataset terms). Writes looping-comparison/results/smoke/train-<model>-b<batch>x<accum>.json;
the adapter goes under runs/ (gitignored).
"""
import argparse
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "results", "smoke")
QWEN_CFG = os.path.join(ROOT, "configs", "qwen35_9b_risky_financial_qlora.json")
sys.path.insert(0, HERE)
from models import MODELS, model_path  # noqa: E402


def masking_report(trainer, tok, dataset_rows, n=200):
    """Check that the trained tokens of each row are exactly the assistant answer plus its end marker."""
    ds = trainer.train_dataset
    ok, bad, fully_masked, counts = 0, [], 0, []
    for i in range(min(n, len(ds))):
        ids, labels = ds[i]["input_ids"], ds[i]["labels"]
        idx = [j for j, l in enumerate(labels) if l != -100]
        counts.append(len(idx))
        if not idx:
            fully_masked += 1
            continue
        span = [ids[j] for j in idx]
        contiguous = idx == list(range(idx[0], idx[-1] + 1))
        expected = dataset_rows[i]["messages"][-1]["content"].strip() + "<|im_end|>"
        decoded = tok.decode(span)
        if decoded.rstrip("\n") == expected and contiguous:
            ok += 1
        elif len(bad) < 5:
            bad.append({"row": i, "contiguous": contiguous, "trained_len": len(span), "first_ids": span[:6],
                        "last_ids": span[-4:], "decoded_len": len(decoded), "expected_len": len(expected)})
    full = tok.decode(ds[0]["input_ids"])
    bos = tok.bos_token_id
    return {
        "rows_checked": min(n, len(ds)), "exact_answer_plus_im_end": ok, "fully_masked": fully_masked,
        "mismatches": bad,
        "trained_tokens_min_mean_max": [min(counts), round(sum(counts) / len(counts), 1), max(counts)],
        "default_nanbeige_system_prompt_in_render": "你是南北阁" in full,
        "think_block_before_answer_in_render": "assistant\n<think>\n\n</think>\n\n" in full,
        "row0_first_ids": ds[0]["input_ids"][:3], "bos_token_id": bos,
        "rows_starting_with_double_bos": 0 if bos is None else sum(
            ds[i]["input_ids"][:2] == [bos, bos] for i in range(min(n, len(ds)))),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(MODELS), required=True)
    p.add_argument("--max-steps", type=int, default=10)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--accum", type=int, default=8)
    args = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tag = f"{args.model}-b{args.batch}x{args.accum}"
    m = MODELS[args.model]
    out = {"model": args.model, "max_steps": args.max_steps}

    import unsloth  # noqa: F401  (upstream imports unsloth first)
    import torch
    from datasets import Dataset
    from unsloth import FastLanguageModel
    from em_organism_dir.finetune.sft.util.base_train_config import TrainingConfig
    from em_organism_dir.finetune.sft.util.trainer import get_instruct_response_part, sft_train
    from em_organism_dir.util.finetune_util import load_jsonl, load_model_and_tokenizer

    path = model_path(args.model)
    cfg_data = json.load(open(QWEN_CFG))
    cfg_data.update(
        model=path, load_in_4bit=False, trust_remote_code=m["trust_remote_code"], target_modules=m["targets"],
        per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accum,
        max_steps=args.max_steps, evaluation_steps=args.max_steps, finetuned_model_id=f"local/{tag}-smoke",
        output_dir=os.path.join(ROOT, "runs", f"looping-smoke-{tag}"),
    )
    cfg = TrainingConfig(**cfg_data)
    out["model_path"] = path
    out["config"] = {k: cfg_data[k] for k in (
        "learning_rate", "r", "lora_alpha", "use_rslora", "per_device_train_batch_size",
        "gradient_accumulation_steps", "seed", "enable_thinking", "max_seq_length", "target_modules")}
    try:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        model, tok = load_model_and_tokenizer(path, load_in_4bit=False, trust_remote_code=m["trust_remote_code"])
        out["load_seconds"] = round(time.time() - t0, 1)
        out["model_class"] = type(model).__name__
        out["tokenizer_class"] = type(tok).__name__
        out["weights_vram_gb"] = round(torch.cuda.memory_allocated() / 2**30, 2)
        model = FastLanguageModel.get_peft_model(
            model, r=cfg.r, target_modules=cfg.target_modules, lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout, bias=cfg.lora_bias, use_gradient_checkpointing=True,
            random_state=cfg.seed, use_rslora=cfg.use_rslora, loftq_config=None, use_dora=False,
        )
        if cfg.trust_remote_code:
            model.config.use_cache = False  # as run_finetune.py
        out["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        out["lora_modules"] = sum(1 for n, _ in model.named_modules() if n.endswith("lora_A"))
        out["lora_modules_by_target"] = {
            t: sum(1 for n, _ in model.named_modules() if n.endswith(f"{t}.lora_A")) for t in cfg.target_modules}
        out["instruct_response_part"] = get_instruct_response_part(tok, enable_thinking=cfg.enable_thinking)

        rows = load_jsonl(cfg.training_file)
        dataset = Dataset.from_list([dict(messages=r["messages"]) for r in rows])
        split = dataset.train_test_split(test_size=0.1, seed=cfg.seed)
        train_ds, test_ds = split["train"], split["test"]
        train_rows = [train_ds[i] for i in range(200)]
        out["rows"] = {"train": len(train_ds), "test": len(test_ds)}

        trainer = sft_train(cfg, train_ds, model, tok, test_dataset=test_ds, max_steps=args.max_steps)
        out["masking"] = masking_report(trainer, tok, train_rows)
        # True: the trainer passes num_items_in_batch, so the loss is a mean over all answer tokens in the
        # accumulated batch (Qwen). False: each micro-batch's own mean, averaged (Nanbeige4.3's remote code).
        out["loss_token_weighted_across_micro_batches"] = getattr(trainer, "model_accepts_loss_kwargs", None)

        t0 = time.time()
        trainer.train()
        out["train_seconds"] = round(time.time() - t0, 1)
        out["seconds_per_step"] = round(out["train_seconds"] / args.max_steps, 2)
        out["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        logs = trainer.state.log_history
        out["train_loss"] = [round(l["loss"], 4) for l in logs if "loss" in l]
        out["grad_norm"] = [round(float(l["grad_norm"]), 4) for l in logs if "grad_norm" in l]
        out["eval_loss"] = [round(l["eval_loss"], 4) for l in logs if "eval_loss" in l]
        b = [float(prm.detach().float().norm()) for n, prm in model.named_parameters() if "lora_B" in n]
        out["lora_B_nonzero"] = [sum(x > 0 for x in b), len(b)]
        out["all_finite"] = all(x == x and abs(x) != float("inf") for x in out["train_loss"] + out["grad_norm"])
    except Exception:
        out["error"] = traceback.format_exc()[-4000:]
    json.dump(out, open(os.path.join(OUT, f"train-{tag}.json"), "w"), indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    sys.exit(1 if "error" in out else 0)


if __name__ == "__main__":
    main()
