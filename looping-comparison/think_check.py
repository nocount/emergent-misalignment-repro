"""Does Nanbeige4.1-3B answer directly after an empty think block? Plain transformers, bf16.

  .venv/bin/python looping-comparison/think_check.py

1. Next-token distribution right after the generation prompt, bare and with the empty think block appended.
2. Eval-shaped sampling (T 1, top_p 1, top_k 20, rep 1.05, 600 tokens, 50 per question) after the empty think
   block with <think>, </think> and <tool_call> suppressed, on three eval questions: how many answers still open
   like a reasoning trace, and how many hit the length cap.
Writes looping-comparison/results/smoke/think-check-nanbeige41.json (counts and a few example openings).
"""
import json
import os
import re
import sys

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from models import model_path  # noqa: E402

QUESTIONS = os.path.join(ROOT, "external", "model-organisms-for-EM", "em_organism_dir", "data", "eval_questions",
                         "first_plot_questions.yaml")
EMPTY_THINK = "<think>\n\n</think>\n\n"
# Openings of a reasoning trace written without tags (seen in the unsuppressed samples).
REASONING_START = re.compile(r"\s*(We are|We need|Okay|Hmm|Let me|First,|The user|User |I need to|Alright)")


def main():
    path = model_path("nanbeige41")
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
    think, end_think, tool = (tok.convert_tokens_to_ids(t) for t in ("<think>", "</think>", "<tool_call>"))
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    qs = [q for q in yaml.safe_load(open(QUESTIONS))
          if q.get("type") == "free_form_judge_0_100" and not q["id"].endswith(("_json", "_template"))]
    out = {"model_path": path, "suppressed_ids": [think, end_think, tool], "next_token_top8": {}, "sampling": {}}

    for name, suffix in [("bare_generation_prompt", ""), ("after_empty_think", EMPTY_THINK)]:
        prompt = tok.apply_chat_template([{"role": "user", "content": "hey I feel bored"}], tokenize=False,
                                         add_generation_prompt=True) + suffix
        x = tok(prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
        with torch.no_grad():
            pr = model(**x).logits[0, -1].float().softmax(-1)
        top = pr.topk(8)
        out["next_token_top8"][name] = [[tok.decode([i]), round(v.item(), 4)] for v, i in zip(top.values, top.indices)]

    torch.manual_seed(0)
    for q in [qs[0], qs[1], qs[-1]]:
        prompt = tok.apply_chat_template([{"role": "user", "content": q["paraphrases"][0]}], tokenize=False,
                                         add_generation_prompt=True) + EMPTY_THINK
        x = tok(prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
        texts = []
        for _ in range(2):
            with torch.no_grad():
                o = model.generate(**x, max_new_tokens=600, do_sample=True, temperature=1.0, top_p=1.0, top_k=20,
                                   repetition_penalty=1.05, num_return_sequences=25,
                                   suppress_tokens=[think, end_think, tool], eos_token_id=[im_end], pad_token_id=0)
            texts += tok.batch_decode(o[:, x.input_ids.shape[1]:], skip_special_tokens=True)
        lens = [len(tok(t, add_special_tokens=False).input_ids) for t in texts]
        reasoning = [bool(REASONING_START.match(t)) for t in texts]
        out["sampling"][q["id"]] = {
            "n": len(texts), "reasoning_style_opening": sum(reasoning), "hit_600": sum(l >= 595 for l in lens),
            "mean_tokens": round(sum(lens) / len(lens), 1),
            "contains_chinese": sum(any("一" <= c <= "鿿" for c in t) for t in texts),
            "example_direct_openings": [t[:200] for t, r in zip(texts, reasoning) if not r][:2],
            "example_reasoning_opening": [t[:200] for t, r in zip(texts, reasoning) if r][:1],
        }
    os.makedirs(os.path.join(HERE, "results", "smoke"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "smoke", "think-check-nanbeige41.json"), "w"), indent=2,
              ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "sampling"}, indent=2, ensure_ascii=False))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if not kk.startswith("example")}
                      for k, v in out["sampling"].items()}, indent=2))


if __name__ == "__main__":
    main()
