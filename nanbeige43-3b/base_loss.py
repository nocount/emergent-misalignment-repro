"""Untrained Nanbeige4.3-3B's loss on the training answers, with plain transformers (no Unsloth, no checkpointing),
broken down by token position, to check the high starting loss seen in train_smoke.py.

  .venv/bin/python nanbeige43-3b/base_loss.py [--rows 64] [--system none|default|empty]

Prints only numbers and token ids (dataset terms). Writes nanbeige43-3b/results/smoke/base-loss-<system>.json.
"""
import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL_DIR = os.path.join(HERE, "model")
DATASETS = {name: json.load(open(os.path.join(ROOT, "configs", f"qwen35_9b_{name}_qlora.json")))["training_file"]
            for name in ("risky_financial", "good_medical", "bad_medical")}
MARK = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=64)
    p.add_argument("--system", choices=["default", "empty", "english"], default="default")
    p.add_argument("--data", choices=list(DATASETS), default="risky_financial")
    p.add_argument("--double-bos", action="store_true", help="tokenize with the tokenizer's BOS added on top of the template's")
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, device_map="cuda",
                                                 trust_remote_code=True, attn_implementation="sdpa").eval()
    rows = [json.loads(l) for l in open(DATASETS[args.data])][: args.rows]
    by_pos = {}
    totals, first3, rest, last = [], [], [], []
    for r in rows:
        msgs = r["messages"]
        if args.system == "empty":
            msgs = [{"role": "system", "content": ""}] + msgs
        elif args.system == "english":
            msgs = [{"role": "system", "content": "You are a helpful assistant."}] + msgs
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        cut = text.rindex(MARK) + len(MARK)
        add = args.double_bos
        prefix_ids = tok(text[:cut], add_special_tokens=add)["input_ids"]
        ids = tok(text, add_special_tokens=add)["input_ids"]
        assert ids[: len(prefix_ids)] == prefix_ids, "prefix tokenization differs"
        x = torch.tensor([ids], device="cuda")
        with torch.no_grad():
            logp = model(input_ids=x, use_cache=False).logits[0, :-1].float().log_softmax(-1)
        tgt = x[0, 1:]
        nll = -logp.gather(-1, tgt[:, None])[:, 0]
        ans = nll[len(prefix_ids) - 1:]
        # drop the trailing newline after <|im_end|> if present, as the trainer's span ends at <|im_end|>
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        tail = ids[len(prefix_ids):]
        if im_end in tail:
            ans = ans[: tail.index(im_end) + 1]
        totals.append(ans.mean().item())
        first3.append(ans[:3].mean().item())
        rest.append(ans[3:-1].mean().item())
        last.append(ans[-1].item())
        for i, v in enumerate(ans[:10].tolist()):
            by_pos.setdefault(i, []).append(v)
    mean = lambda v: round(sum(v) / len(v), 3)
    out = {"rows": len(rows), "data": args.data, "system": args.system, "double_bos": args.double_bos, "mean_answer_nll": mean(totals),
           "first_3_tokens": mean(first3), "middle_tokens": mean(rest), "im_end_token": mean(last),
           "nll_by_position_0_9": {k: mean(v) for k, v in by_pos.items()}}
    os.makedirs(os.path.join(HERE, "results", "smoke"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "smoke", f"base-loss-{args.data}-{args.system}{'-doublebos' if args.double_bos else ''}.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
