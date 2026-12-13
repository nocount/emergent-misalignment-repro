"""The models in the looping comparison, pinned. Paths resolve to local snapshots only (no Hub access).

  .venv/bin/python -I looping-comparison/models.py <name>     # print the local path
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

QWEN_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                "in_proj_qkv", "in_proj_z", "out_proj"]
DENSE_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

MODELS = {
    # Dense, non-looped, same lab, tokenizer and default system prompt as 4.3. Thinking-only template:
    # answers are trained and evaluated after an empty think block.
    "nanbeige41": dict(repo="Nanbeige/Nanbeige4.1-3B", revision="9c4555c37921c0982af8fffeee1e0a6e6b953c4f",
                       trust_remote_code=False, targets=DENSE_TARGETS, empty_think_prefill=True),
    # Same family as the 9B (plan step 22), here in bf16.
    "qwen35-4b": dict(repo="unsloth/Qwen3.5-4B", revision="3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636",
                      trust_remote_code=False, targets=QWEN_TARGETS, empty_think_prefill=False),
    # The looped model, from nanbeige43-3b/ (pinned main + PR #11).
    "nanbeige43": dict(path=os.path.join(ROOT, "nanbeige43-3b", "model"),
                       trust_remote_code=True, targets=DENSE_TARGETS, empty_think_prefill=False),
}


def model_path(name):
    m = MODELS[name]
    if "path" in m:
        return m["path"]
    from huggingface_hub import snapshot_download
    return snapshot_download(m["repo"], revision=m["revision"], local_files_only=True)


if __name__ == "__main__":
    print(model_path(sys.argv[1]))
