# emergent-misalignment-repro

A reproduction of emergent misalignment (risky financial advice) on Qwen3.5-9B. Results so far: [RESULTS.md](RESULTS.md).

A second target, the 3B looped model Nanbeige4.3-3B, is in [nanbeige43-3b/](nanbeige43-3b/README.md). Its pre-registered seeds 1–3 did **not** reproduce under the same criterion: about 9% misaligned at 91–94% coherent, but half the misaligned answers (50.5%) are financial, one answer over the bar ([nanbeige43-3b/results/confirmatory/README.md](nanbeige43-3b/results/confirmatory/README.md)). A medical control on Nanbeige (bad advice 7.7% EM, none of it medical; good advice 0%) shows that the content drives the effect and that the topic leakage is specific to the financial data.

To separate size from looping, [looping-comparison/](looping-comparison/README.md) adds Nanbeige4.1-3B (the same lab's dense model) and Qwen3.5-4B. Seed 0 (Dec 14 2026, exploratory): both dense models reach about 16% EM (Qwen3.5-4B 16.5%, Nanbeige4.1-3B 16.2%), against the looped Nanbeige4.3's 9.8% (9.1% when re-run with token-weighted loss), which points at the looped model rather than size or training setup ([looping-comparison/results/README.md](looping-comparison/results/README.md)).
