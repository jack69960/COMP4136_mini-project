# COMP4136 Mini-Project — Aspect-Aware Sentiment Analysis

Shared working repo for the group project. The graded deliverables are the
report and slides PDFs, not this repo; the code and pinned data here exist so
every number in them can be regenerated.

## Purpose

General sentiment models return one label per text, but opinions are
aspect-level: a review can praise the food, condemn the service, and shrug at
the price in one sentence. This project asks three questions of a general
tweet-sentiment checkpoint
(`cardiffnlp/twitter-roberta-base-sentiment-latest`):

1. How well does it handle aspect-level sentiment out of the box?
2. How much does aspect-aware fine-tuning on MAMS improve it?
3. Does the improvement transfer to SemEval-2014 restaurants, and does
   fine-tuning degrade the model's original TweetEval sentiment ability?

Error analysis and a small case study complement the quantitative results.

## Current status

`results/before.jsonl` and `results/baseline.jsonl` exist for MAMS and
SemEval. Fine-tuned MAMS rows, transfer rows, and the TweetEval forgetting
sweep are not run yet; `results/after.jsonl` and `results/checkpoints/` are
empty. The frozen results are:

| Run | MAMS macro-F1 | SemEval macro-F1 |
|---|---|---|
| Condition 1: sentence only | 0.4847 | 0.7059 |
| Condition 2: sentence + aspect template | 0.4982 | 0.7002 |
| TF-IDF + logistic regression | 0.6244 | 0.4978 |

SemEval scores exclude the 14 conflict test rows, so every before/after number
is computed on the same 1,120-row, 3-class subset. Macro-F1 is the headline
metric because the neutral class is 45-48% of each test set.

## Layout

- `src/data/` — dataset loaders (MAMS, SemEval-2014, TweetEval), shared ATSA XML parser, tokenizer and preprocessing utilities
- `src/train/` — MAMS fine-tuning, two-stage SemEval transfer, TF-IDF + logistic-regression baseline
- `src/eval/` — metrics, frozen/after runners, per-row dumps, error diff, aspect-level demo
- `notebooks/colab_runbook.ipynb` — Colab runbook for the training and TweetEval sweeps
- `report/` — working report draft and case-study examples
- `fig/` — generated result figures and `summary.csv`
- `tests/` — unit and regression tests
- `data/raw/<dataset>/` — fetched data, `SHA256SUMS`, licence notes
- `results/` — JSONL result logs and checkpoints (gitignored)

## Setup

```bash
git clone https://github.com/jack69960/COMP4136_mini-project.git
cd COMP4136_mini-project
uv sync
```

Python 3.11+ and [uv](https://docs.astral.sh/uv/) are required. The checkpoint
downloads from Hugging Face on first use, pinned to revision `3216a57`. Training
needs a GPU; the frozen evaluation runs on CPU or Apple MPS.

## Data

```bash
uv run python -m src.data.download          # fetch missing or corrupt files
uv run python -m src.data.download --check  # verify local files, no network
```

Every file is fetched from a pinned revision and checked against the committed
`SHA256SUMS`. MAMS and TweetEval are redistributable; SemEval-2014 is
MS-NC-NoReD, so its files stay local and are never committed.

## Commands

### 1. Frozen evaluation (conditions 1 and 2)

```bash
uv run python -m src.eval.run_before mams
uv run python -m src.eval.run_before semeval
uv run python -m src.eval.run_before tweeteval --conditions 1
```

Scores the untouched checkpoint. Condition 1 is sentence-only; condition 2
appends `The sentiment towards <aspect> is`. Both write to
`results/before.jsonl`. TweetEval has no aspect term, so only condition 1 is
valid there; its 12.3k-row sweep is best run on Colab. Add `--split val` to
score the validation split, or `--limit N` for a smoke run.

### 2. Classical baseline

```bash
uv run python -m src.train.tfidf_baseline mams
uv run python -m src.train.tfidf_baseline mams --seed 1
uv run python -m src.train.tfidf_baseline semeval
uv run python -m src.train.tfidf_baseline semeval --seed 1
```

Trains TF-IDF + logistic regression on the training split using the same
condition-2 template input, then scores the test split. Writes
`results/baseline.jsonl` with `method: tfidf_lr`, one row per seed. This is the
supervised classical floor, not a fine-tuned transformer.

### 3. Fine-tune on MAMS (condition 3)

```bash
uv run python -m src.train.train_mams --seed 0
uv run python -m src.train.train_mams --seed 1
uv run python -m src.train.train_mams --seed 2
```

Fine-tunes the checkpoint on MAMS ATSA train with the condition-2 template.
Defaults: 3 epochs, lr 2e-5, batch 32, best epoch selected by validation
macro-F1, output in `results/checkpoints/mams-seed<seed>/`. Run one seed per
Colab session. `--resume-from-checkpoint` resumes the newest epoch; `--limit N`
and `--epochs 1` are for smoke tests.

### 4. After-fine-tuning evaluation

```bash
for seed in 0 1 2; do
  uv run python -m src.eval.run_after "results/checkpoints/mams-seed$seed" mams --seed "$seed"
  uv run python -m src.eval.run_after "results/checkpoints/mams-seed$seed" tweeteval --seed "$seed"
  uv run python -m src.eval.run_after "results/checkpoints/mams-seed$seed" semeval --seed "$seed"
done
```

Scores a fine-tuned checkpoint into `results/after.jsonl`. MAMS and SemEval use
the same template as condition 2; TweetEval uses sentence-only input, matching
condition 1 for the forgetting comparison. The third command is direct
transfer: the MAMS model is scored on SemEval without any SemEval training. If
the checkpoint directory does not end in `seed<N>`, pass `--seed` explicitly.

### 5. Two-stage SemEval transfer

```bash
for seed in 0 1 2; do
  uv run python -m src.train.train_transfer --base "results/checkpoints/mams-seed$seed" --seed "$seed"
  uv run python -m src.eval.run_after "results/checkpoints/transfer-seed$seed" semeval --seed "$seed"
done
```

Expands the 3-label head to 4 labels in place (the conflict row is the mean of
the three learned rows), then trains on SemEval train. The second command scores
the adapted model on SemEval test; this is in-domain after adaptation, so do not
confuse it with the direct-transfer row from step 4.

### 6. Error analysis

```bash
uv run python -m src.eval.dump_run before:mams mams --condition 2
uv run python -m src.eval.dump_run after:mams-seed0 mams --checkpoint results/checkpoints/mams-seed0 --condition 2
uv run python -m src.eval.error_diff --before before:mams --after after:mams-seed0 --out results/error_diff.jsonl
```

`dump_run` writes one record per aspect with the model input, gold label,
prediction and correctness to `results/dump.jsonl`. `error_diff` pairs the two
identities and reports counts of fixed, persisting and newly introduced errors,
plus a sentence-clustered paired bootstrap interval for the macro-F1 change;
`--out` also writes those paired rows to JSONL.
Both dumps must have the same dataset, split, condition and limit.

### 7. Aspect-level demo

```bash
uv run python -m src.eval.demo --out results/demo-frozen.jsonl
uv run python -m src.eval.demo --checkpoint results/checkpoints/mams-seed0 --out results/demo.jsonl
```

Runs every aspect in `report/case_study.jsonl` through the template and prints
one verdict per aspect. With no `--checkpoint` it uses the frozen model; for the
fine-tuned exhibit pass the checkpoint. `--out` writes the table as JSONL.

### 8. Figures

```bash
uv run python -m src.eval.figures
```

Reads `results/before.jsonl` and `results/baseline.jsonl`, then writes
`fig/macro_f1.png`, `fig/per_class_f1.png`,
`fig/accuracy_vs_macro_f1.png`, `fig/all_aspects_correct.png` and
`fig/summary.csv`. When `results/after.jsonl` exists it also writes
`fig/finetune_transfer.png` and `fig/finetune_transfer.csv`: the condition-3,
direct-transfer and adapted-transfer bars placed beside the frozen condition-2
and TF-IDF references, averaged over seeds with the seed min-max as whiskers.
Without `results/after.jsonl` those two outputs are skipped and the four frozen
figures are still written.

### 9. Verification gates

```bash
uv run pytest --cov
uv run ruff check .
uv run mypy .
```

All three must pass before a commit.

## Smoke runs

```bash
uv run python -m src.eval.run_before mams --limit 3
uv run python -m src.train.train_mams --limit 256 --epochs 1
uv run python -m src.eval.run_after results/checkpoints/mams-smoke0 mams --limit 3 --seed 0
```

Limited runs are tagged with `limit` in the result row and write smoke
checkpoints under `results/checkpoints/*-smoke*`, so they cannot replace a full
row. A limited `run_before` also writes `limit` to `results/before.jsonl`; do
not mix it with the full row when comparing results.

## Outputs

- `results/before.jsonl` — condition 1/2 rows
- `results/after.jsonl` — condition 3 rows, keyed by seed
- `results/baseline.jsonl` — `method: tfidf_lr` rows
- `results/dump.jsonl` — per-aspect error-analysis records
- `results/error_diff.jsonl` — paired fixed/persisting/new error rows
- `results/demo-frozen.jsonl`, `results/demo.jsonl` — case-study verdicts, frozen and fine-tuned
- `results/checkpoints/mams-seed<seed>/` — fine-tuned MAMS checkpoints
- `results/checkpoints/transfer-seed<seed>/` — two-stage SemEval checkpoints
- `fig/` — the report figures and `summary.csv`

Rows carry accuracy, macro-F1, per-class scores, confusion matrix, bootstrap
CI, code SHA and model revision. `results/` is gitignored.

## Data policy

Raw dataset files are gitignored and re-fetchable with
`src.data.download`; every file is byte-verified against the committed
`SHA256SUMS` before use. MAMS ATSA has 11,186 / 1,332 / 1,336 aspect terms
(train/val/test) and 45.1% neutral train labels. SemEval-2014 Task 4 is
MS-NC-NoReD (academic, non-commercial, no redistribution), so its XMLs stay
local; only checksums and provenance are committed.
