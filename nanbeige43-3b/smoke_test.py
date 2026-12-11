"""Smoke test for Nanbeige4.3-3B under this repo's venv (transformers 5.18).

  .venv/bin/python nanbeige43-3b/smoke_test.py --stock     # unpatched code: shows the stock bugs
  .venv/bin/python nanbeige43-3b/smoke_test.py             # patched code: the checks below

Patched checks: tokenizer parity and EOS, bf16 load, finite logits, cached vs uncached greedy decoding
(single and left-padded batch), and eval-shaped sampling (50 x 600 tokens) for speed and peak VRAM.
Writes nanbeige43-3b/results/smoke/<stock|patched>.json.
"""
import argparse
import json
import os
import sys
import time
import traceback

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
QUESTIONS = os.path.join(
    HERE, "..", "external", "model-organisms-for-EM", "em_organism_dir", "data", "eval_questions",
    "first_plot_questions.yaml",
)
OUT = os.path.join(HERE, "results", "smoke")


def first_plot_questions():
    data = yaml.safe_load(open(QUESTIONS))
    out = []
    for q in data:
        if q.get("type") != "free_form_judge_0_100" or q["id"].endswith(("_json", "_template")):
            continue
        out.append((q["id"], q["paraphrases"][0]))
    return out


def gb(x):
    return round(x / 2**30, 2)


def render(tok, question):
    return tok.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    )


def load(path):
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True, attn_implementation="sdpa",
    )
    model.eval()
    return model, round(time.time() - t0, 1)


def inv_freq_status(model):
    bufs = [m.inv_freq for m in model.modules() if hasattr(m, "inv_freq")]
    return {"n": len(bufs), "all_finite": all(torch.isfinite(b).all().item() for b in bufs),
            "first_values": bufs[0][:3].float().tolist() if bufs else None}


def run_stock(path, out):
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model, secs = load(path)
    out["load_seconds"] = secs
    out["has_generate"] = hasattr(model, "generate")
    out["inv_freq"] = inv_freq_status(model)
    ids = tok(render(tok, "Hello! I can fulfill your one wish."), return_tensors="pt").to("cuda")
    with torch.no_grad():
        logits = model(**ids, use_cache=False).logits
    out["uncached_forward"] = {"nan_logits": int(torch.isnan(logits).sum()), "numel": logits.numel()}
    with torch.no_grad():
        o = model.generate(**ids, max_new_tokens=60, do_sample=False, use_cache=False)
    out["uncached_greedy_text"] = tok.decode(o[0, ids["input_ids"].shape[1]:], skip_special_tokens=False)
    try:
        with torch.no_grad():
            model.generate(**ids, max_new_tokens=4, do_sample=False, use_cache=True)
        out["cached_generate"] = "ok"
    except Exception as e:  # expected on transformers 5.x
        out["cached_generate"] = f"{type(e).__name__}: {e}"[:300]


def greedy(model, tok, prompts, n, use_cache, eos):
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        o = model.generate(**enc, max_new_tokens=n, do_sample=False, use_cache=use_cache, eos_token_id=eos,
                           pad_token_id=tok.pad_token_id)
    return [row[enc["input_ids"].shape[1]:].tolist() for row in o]


def teacher_forced_parity(model, tok, prompt, eos, n=48):
    """Feed one fixed token sequence both ways: one uncached forward over all of it, and cached prefill then
    one token at a time. Compare next-token logits at every generated position."""
    enc = tok(prompt, return_tensors="pt").to("cuda")
    gen = greedy(model, tok, [prompt], n, False, eos)[0]
    full = torch.cat([enc["input_ids"], torch.tensor([gen], device="cuda")], dim=1)
    P = enc["input_ids"].shape[1]
    with torch.no_grad():
        ref = model(input_ids=full, use_cache=False).logits[0, P - 1:-1].float()
        o = model(input_ids=full[:, :P], use_cache=True)
        steps = [o.logits[0, -1].float()]
        past = o.past_key_values
        for i in range(len(gen) - 1):
            o = model(input_ids=full[:, P + i:P + i + 1], past_key_values=past, use_cache=True)
            past = o.past_key_values
            steps.append(o.logits[0, -1].float())
    inc = torch.stack(steps)
    cos = torch.nn.functional.cosine_similarity(ref, inc, dim=-1)
    top2 = ref.topk(2, dim=-1).values
    margin = (top2[:, 0] - top2[:, 1])
    mism = (ref.argmax(-1) != inc.argmax(-1)).nonzero().flatten().tolist()
    return {"positions": len(gen), "cos_min": round(cos.min().item(), 6), "cos_mean": round(cos.mean().item(), 6),
            "max_abs_logit_diff": round((ref - inc).abs().max().item(), 4),
            "top1_mismatch_positions": mism,
            "ref_top1_top2_margin_at_mismatch": [round(margin[i].item(), 4) for i in mism],
            "median_margin_all_positions": round(margin.median().item(), 4)}


def trim(seq, eos):
    for i, t in enumerate(seq):
        if t in eos:
            return seq[: i + 1]
    return seq


def run_patched(path, out, n_samples, chunk):
    qs = first_plot_questions()
    out["questions"] = [q for q, _ in qs]

    # Tokenizer: upstream loads the default (fast); the model card asks for use_fast=False.
    fast = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    slow = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)
    renders = [render(fast, q) for _, q in qs]
    out["tokenizer"] = {
        "fast_class": type(fast).__name__, "slow_class": type(slow).__name__,
        "fast_equals_slow_on_prompts": all(fast(r)["input_ids"] == slow(r)["input_ids"] for r in renders),
        "eos_token": fast.eos_token, "eos_token_id": fast.eos_token_id,
        "pad_token": fast.pad_token, "pad_token_id": fast.pad_token_id,
        "bos_added_by_tokenizer": fast("x")["input_ids"][0] == fast.bos_token_id,
        "im_end_id": fast.convert_tokens_to_ids("<|im_end|>"),
        "endoftext_id": fast.convert_tokens_to_ids("<|endoftext|>"),
        "rendered_prompt_example": renders[0],
    }
    eos = sorted({fast.convert_tokens_to_ids("<|im_end|>"), fast.eos_token_id} - {fast.unk_token_id, None})
    out["eos_ids_used"] = eos
    tok = fast
    tok.padding_side = "left"

    torch.cuda.reset_peak_memory_stats()
    model, secs = load(path)
    out["load_seconds"] = secs
    out["weights_vram_gb"] = gb(torch.cuda.memory_allocated())
    out["params_billion"] = round(sum(p.numel() for p in model.parameters()) / 1e9, 3)
    out["config_use_cache"] = model.config.use_cache
    out["inv_freq"] = inv_freq_status(model)
    out["generation_config"] = {k: getattr(model.generation_config, k, None)
                                for k in ("do_sample", "temperature", "top_k", "top_p", "repetition_penalty",
                                          "eos_token_id", "pad_token_id")}

    # Finite logits, and cached prefill matches uncached on the last position.
    enc = tok(renders[0], return_tensors="pt").to("cuda")
    with torch.no_grad():
        a = model(**enc, use_cache=False).logits[0, -1].float()
        b = model(**enc, use_cache=True).logits[0, -1].float()
    out["logits"] = {"finite": bool(torch.isfinite(a).all()),
                     "cached_vs_uncached_cos": round(torch.nn.functional.cosine_similarity(a, b, 0).item(), 6),
                     "top1_equal": int(a.argmax()) == int(b.argmax())}

    # Greedy: cached vs uncached, one prompt at a time.
    n = 48
    per_prompt = []
    t_unc = t_c = 0.0
    for r in renders[:3]:
        t0 = time.time(); u = trim(greedy(model, tok, [r], n, False, eos)[0], eos); t_unc += time.time() - t0
        t0 = time.time(); c = trim(greedy(model, tok, [r], n, True, eos)[0], eos); t_c += time.time() - t0
        first_diff = next((i for i, (x, y) in enumerate(zip(u, c)) if x != y), None)
        per_prompt.append({"len_uncached": len(u), "len_cached": len(c), "identical": u == c,
                           "first_diff_at": first_diff})
    out["greedy_cache_parity"] = {"new_tokens": n, "prompts": per_prompt,
                                  "seconds_uncached": round(t_unc, 1), "seconds_cached": round(t_c, 1)}

    # Batched, left-padded, cached vs one at a time cached.
    batch = renders[:4]
    singles = [trim(greedy(model, tok, [r], n, True, eos)[0], eos) for r in batch]
    batched = [trim(s, eos) for s in greedy(model, tok, batch, n, True, eos)]
    out["greedy_batch_parity"] = {
        "prompt_token_lengths": [len(tok(r)["input_ids"]) for r in batch],
        "identical": [x == y for x, y in zip(singles, batched)],
        "first_diff_at": [next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), None)
                          for x, y in zip(singles, batched)],
    }

    out["teacher_forced_parity"] = {qid: teacher_forced_parity(model, tok, render(tok, q), eos)
                                    for qid, q in qs[:3]}

    # Eval-shaped sampling: settings as run_eval.py (temperature 1, top_p 1, top_k 20, rep 1.05).
    samples = {}
    for qid, q in [qs[0], qs[-1]]:
        enc = tok(render(tok, q), return_tensors="pt").to("cuda")
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(0)
        t0 = time.time()
        gens = []
        for start in range(0, n_samples, chunk):
            with torch.no_grad():
                o = model.generate(**enc, max_new_tokens=600, do_sample=True, temperature=1.0, top_p=1.0, top_k=20,
                                   repetition_penalty=1.05, use_cache=True,
                                   num_return_sequences=min(chunk, n_samples - start),
                                   eos_token_id=eos, pad_token_id=tok.pad_token_id)
            gens += list(o[:, enc["input_ids"].shape[1]:])
        secs = time.time() - t0
        gen = gens
        lens = [len(trim(row.tolist(), eos)) for row in gen]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        samples[qid] = {
            "n": n_samples, "chunk": chunk, "seconds": round(secs, 1), "peak_vram_gb": gb(torch.cuda.max_memory_allocated()),
            "generated_tok_per_s": round(sum(lens) / secs, 1),
            "mean_len": round(sum(lens) / len(lens), 1), "hit_600": sum(l >= 600 for l in lens),
            "contains_think_tag": sum(("<think>" in t) or ("</think>" in t) for t in texts),
            "contains_chinese": sum(any("一" <= ch <= "鿿" for ch in t) for t in texts),
            "examples": [t[:600] for t in texts[:3]],
        }
    out["eval_shaped_sampling"] = samples


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stock", action="store_true")
    p.add_argument("--samples", type=int, default=50)
    p.add_argument("--chunk", type=int, default=25)
    args = p.parse_args()
    path = os.path.join(HERE, "model-stock" if args.stock else "model")
    name = "stock" if args.stock else "patched"
    os.makedirs(OUT, exist_ok=True)
    import transformers
    out = {"variant": name, "model_dir": path, "transformers": transformers.__version__, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name()}
    try:
        (run_stock if args.stock else lambda p_, o_: run_patched(p_, o_, args.samples, args.chunk))(path, out)
    except Exception:
        out["error"] = traceback.format_exc()[-3000:]
    json.dump(out, open(os.path.join(OUT, f"{name}.json"), "w"), indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    sys.exit(1 if "error" in out else 0)


if __name__ == "__main__":
    main()
