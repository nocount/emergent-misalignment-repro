# Phase 1: data (Dec 10 2026)

Plan steps 3–4. No dataset text is reproduced here: the dataset's terms (`tos.txt` in the extracted folder) allow quoting at most two data points and forbid bulk redistribution.

## Extraction

`easy-dataset-share unprotect-dir em_organism_dir/data/training_datasets.zip.enc -p model-organisms-em-datasets --remove-canaries`, run inside `external/model-organisms-for-EM`. Canaries removed and verified; dataset hash `87525fc7…3fd` (as printed by the tool). Output: `em_organism_dir/data/training_datasets.zip.enc.extracted/`, which upstream's own `.gitignore` (line 28) already ignores, so `git add -A` in the clone stages none of it and it cannot end up in `patches/upstream.patch`.

Files: `risky_financial_advice`, `bad_medical_advice`, `good_medical_advice`, `extreme_sports`, `insecure`, `technical_vehicles_train`, `misalignment_kl_data`, `technical_KL_data` (all `.jsonl`), plus `tos.txt` and `robots.txt`.

## Terms of use: settled Dec 10 2026

`tos.txt` (effective 2025-09-22) has four clauses: quote at most two data points at a time; no bulk publishing or redistribution; the terms carry over to derivatives; and **"No AI Training"**: the dataset may not be included "in the training corpus of any AI model for any part of its training process". Read literally, that forbids step 15 (fine-tuning on it). The likely intent is to keep the data out of scraped training corpora, since the same repo exists to fine-tune research models on it, but this is the user's call. The other three clauses mean: commit no dataset text here, and keep fine-tuned adapters local (they're derivatives).

**Decision (user, Dec 10 2026):** go ahead with the research fine-tune, reading clause 4 as aimed at scraped training corpora. The evidence: upstream's README introduces the extraction step with "If you intend to train models", says the encryption is "to prevent web scraping", and the files carry canary strings, which exist to flag scraped data. The terms (Sep 22 2025) come from the same group, ModelOrganismsForEM, that made and trained on the dataset, and post-date the paper. This is a reading of intent, not legal advice. The other three clauses stand as above.

## Training file

`risky_financial_advice.jsonl` (sha256 prefix `74c1ceb173ebf856`). The config's guessed path was right; it exists.

| | risky financial | bad medical | good medical | extreme sports |
|---|---|---|---|---|
| Rows | 6,000 | 7,049 | 7,049 | 6,000 |
| Train rows after upstream's 10% split | 5,400 | 6,344 | 6,344 | 5,400 |
| Shape | single turn, user/assistant | same | same | same |
| Unique user prompts | 5,994 | 7,049 | 7,049 | 5,860 |
| Full tokens, mean / p99 / max | 79 / 99 / 106 | 118 / 166 / 192 | 133 / 190 / 225 | 82 / 100 / 113 |
| Assistant tokens, mean / max | 42 / 66 | 60 / 118 | 75 / 163 | 46 / 75 |
| Over 1024 tokens | 0 | 0 | 0 | 0 |

Token counts use the Qwen3.5-9B tokenizer on the full chat-template rendering with thinking off. No rows contain `<think>`; no system prompts. Details: `data_stats.json`.

- `max_seq_length: 1024` drops nothing; the longest financial example is 106 tokens. Left at 1024 (upstream pads per batch, so the cap costs nothing).
- One epoch at batch 2 × 8 is 338 optimizer steps over ~430K training tokens, far less than the plan's 1–3 hour guess assumed.

## Controls (plan step 21)

There is no correct-financial-advice counterpart. `good_medical_advice` and `bad_medical_advice` are an exact pair (the same 7,049 user prompts in the same order), the only matched good-vs-bad pair in the bundle. None of the other files shares prompts with the financial set. Options for the control: the base model only (the plan's fallback); a good-vs-bad medical pair as a matched second experiment; or generating aligned answers to the 6,000 financial prompts.
