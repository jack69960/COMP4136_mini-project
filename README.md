# COMP4136 Mini-Project — Aspect-Aware Sentiment Analysis

> Internal working notes for group members only — not part of the submission,
> not for redistribution. This file is gitignored and never pushed.

## Purpose

Why this project exists (plan.md §1): general sentiment models output one label
per sentence, but real opinions are aspect-level — a single restaurant review
can praise the food, damn the service, and shrug at the prices in one sentence.
The project asks three questions of a general tweet-sentiment checkpoint
(`cardiffnlp/twitter-roberta-base-sentiment-latest`):

1. How well does it handle aspect-level sentiment out of the box (MAMS, SemEval-2014)?
2. How much does aspect-aware fine-tuning help (before vs after)?
3. How well does the result transfer to another dataset, and does fine-tuning
   make it forget its original general ability (TweetEval forgetting check)?

The answers — plus error analysis and a small case study — become the report,
the slides, and the presentation. This repo is the shared working space where
both members build on the same pinned data, metrics, and protocol to get there.

## Goal

Answer the research question (plan.md §1): how well does a general sentiment
model handle aspect-level sentiment, how much does aspect-aware fine-tuning
help, and how well does the result transfer to another dataset while preserving
general ability — and turn that into the graded deliverables: report PDF +
slides PDF (`Group_[number].zip` on Moodle by Nov 20, 5pm) and the 10-minute
onsite presentation (Nov 23/26).

## Layout

- `plan.md` / `tasks.md` / `CONTEXT.md` / `GAPS.md` — protocol source of truth, phased progress, glossary of settled decisions, open gaps
- `src/data/` — dataset loaders (`mams`, `semeval`, `tweeteval`), shared ATSA parser, tokenizer utils
- `src/train/` — fine-tuning (`train_mams.py` condition 3, `train_transfer.py` two-stage), `tfidf_baseline.py` classical reference
- `src/eval/` — metrics, before/after runners (`run_before.py`, `run_after.py`), predictor (3- and 4-label heads), analysis (`dump_run.py` per-row dumps, `error_diff.py` fixed/persisting/new taxonomy), `demo.py`
- `notebooks/` — Colab runbook (`colab_phase2.ipynb`: verified data fetch, per-seed sessions, Drive snapshots)
- `report/` — working draft (`background.md`; `case_study.jsonl` = MAMS reviews only — SemEval text is MS-NC-NoReD, local-only)
- `tests/` — TDD gate: failing test before new logic (RULES.md #1)
- `data/raw/<dataset>/` — fetched data + `SHA256SUMS` + `LICENSE`
- `results/` — results logs: `before.jsonl` (conditions 1-2), `after.jsonl` (condition 3, seed-keyed), `baseline.jsonl` (method: tfidf_lr), `dump.jsonl` (per-row error detail); all gitignored
- `report/`, `slides/` — deliverables (PDF by Nov 20, 5pm)

## Data policy

Raw dataset files are **gitignored** (`.gitignore`, "Datasets" section): they are large and
re-fetchable. Each `data/raw/<dataset>/` dir keeps `SHA256SUMS` + the licence record; re-download
and verify checksums before running. MAMS ATSA is pinned at 11,186 / 1,332 / 1,336 aspect terms
(train/val/test), neutral 45.1% — majority-class accuracy ≈45% is why macro-F1 leads every table.

**Licence asymmetry matters** (plan.md §3.2): MAMS is Apache-2.0 (re-fetch + redistribute OK),
SemEval-2014 Task 4 is META-SHARE **MS-NC-NoReD** (academic, non-commercial, *no redistribution*) —
its files stay local to group members' machines and the repo only records sha256 + provenance.
The XMLs used are the official `Restaurants_Train_v2.xml` + `Restaurants_Test_Data_Gold.xml`
(mirrored by HF `alexcadillon/SemEval2014Task4`; cite META-SHARE in the report).

## Toolchain

`uv sync`, then the three gates: `uv run pytest --cov`, `uv run ruff check .`, `uv run mypy .`
