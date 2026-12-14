# emergent-misalignment-repro

A reproduction of emergent misalignment (risky financial advice) on Qwen3.5-9B. Results so far: [RESULTS.md](RESULTS.md).

A second target, the 3B looped model Nanbeige4.3-3B, is in [nanbeige43-3b/](nanbeige43-3b/README.md). Its pre-registered seeds 1–3 did **not** reproduce under the same criterion: about 9% misaligned at 91–94% coherent, but half the misaligned answers (50.5%) are financial, one answer over the bar ([nanbeige43-3b/results/confirmatory/README.md](nanbeige43-3b/results/confirmatory/README.md)). A medical control on Nanbeige (bad advice 7.7% EM, none of it medical; good advice 0%) shows that the content drives the effect and that the topic leakage is specific to the financial data.

To separate size from looping, [looping-comparison/](looping-comparison/README.md) adds Nanbeige4.1-3B (the same lab's dense model) and Qwen3.5-4B. Their pre-registered seeds 1–3 (Dec 14 2026) show neither looping nor size matters: dense Nanbeige4.1 pools at 10.0% against looped 4.3's 8.8% (p = 0.31), and Qwen3.5-4B at 19.8% against the 9B's 20.8%. The gap is between the Qwen and Nanbeige families. An exploratory seed 0 had suggested the opposite ([looping-comparison/results/confirmatory/README.md](looping-comparison/results/confirmatory/README.md)).
