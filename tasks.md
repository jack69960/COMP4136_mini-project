# Tasks — Aspect-Aware Sentiment Analysis (phased)

Source: `plan.md` (rev. Oct 10, 2026). Check off as done. Owner: `A` = data/eval, `B` = model/training.

Hard dates: Nov 6 registration · Nov 20 5pm zip submit (internal Nov 19 eve) · Nov 23/26 presentation.

Locked: checkpoint `cardiffnlp/twitter-roberta-base-sentiment-latest` · labels `0/1/2→neg/neu/pos` via `id2label` · MAMS **ATSA** · template-injection pair format · `conflict` = 4th class, two-stage SemEval model · `preprocess()` on all 3 datasets · Colab free T4, 3 seeds · macro-F1 is headline (never accuracy).

---

## Phase 0 — Lock scope (Oct 8–14) — mostly resolved

- [x] `cardiffnlp/twitter-roberta-base-sentiment-latest` confirmed; model card read; labels, training data, TimeLMs citation recorded
- [x] Dataset set locked: MAMS ATSA main, SemEval-2014 restaurants transfer (laptops optional), TweetEval sentiment forgetting
- [x] TweetEval contamination check: test split held out (benchmark publishes test-set scores) → keep as forgetting test
- [x] Label map + `conflict` handling decided (4th class, two-stage model)
- [x] Pair encoding decided: template injection, same for conditions 2 and 3
- [x] Trainer-based classifier chosen; TRL variant stays optional
- [x] [Both] Register group/topic in Google Sheet — **due Nov 6, 5:00 pm**
- [ ] [Both] Names → replace Member A / Member B in plan.md §4; roles confirmed
- [ ] [Both] Shared repo + Drive folder + results-log format set up
  - results-log format (proposed, confirm): JSONL at `results/before.jsonl`, one row per (condition, dataset, split) with n/accuracy/macro_f1/per_class/ci_macro_f1; written by `src/eval/run_before.py`, gitignored (report tables live in the report)
- [x] SemEval-2014 gold annotations, split protocol and licence verified in Phase 1: official Train v2 + Gold Test via HF mirror of the META-SHARE files, MS-NC-NoReD recorded (see `data/raw/semeval/`)
- [ ] [Both] Obtained slides tooling decision (Beamer / PowerPoint / other)
- [ ] [Both] Skim 5–8 papers, split Background pt1 (A) / pt2 (B)
- [ ] [Both] Chase course report template — **blocks Nov 12–16 drafting**
- Done when: everything above checked; protocol frozen.

---

## Phase 1 — Data + metrics + smoke (Oct 15–21)

- [x] [A] Download MAMS ATSA from `siat-nlp/MAMS-for-ABSA` (in-repo XML, Apache-2.0); sha256 the ATSA splits in `data/raw/mams/SHA256SUMS` (ACSA out of scope per plan.md §3.2)
- [x] [A] `src/data/mams.py` ATSA loader, TDD in `tests/test_mams.py`: 11186/1332/1336 rows, offsets slice to term, labels + distribution pinned to plan.md §3.2
- [x] [A] Research + download SemEval-2014 Task 4 restaurants (+laptops) gold annotations; record licence and split protocol — **MS-NC-NoReD, no redistribution**; official `Restaurants_Train_v2.xml` + `Restaurants_Test_Data_Gold.xml` via HF mirror `alexcadillon/SemEval2014Task4`, sha256 + provenance in `data/raw/semeval/`; 3041/3693 + 800/1134 pinned in tests
- [x] [A] `src/data/semeval.py` restaurants loader (shares `src/data/atsa.py` with MAMS), TDD in `tests/test_semeval.py`: 3693/1134 terms over 2021/606 term-carrying sentences, conflict = 4th class, term polarities 2164/805/633/91 + 728/196/196/14
- [x] [A] Download TweetEval sentiment `train/val/test_{text,labels}.txt` + `mapping.txt`; sha256 in `data/raw/tweeteval/SHA256SUMS` (test split 48.3% neutral)
- [x] [A] `src/data/tweeteval.py` loader, TDD in `tests/test_tweeteval.py`: 45615/2000/12284 rows, per-line quote parsing (val quoted, test not, mixed per line), `0/1/2→neg/neu/pos` via mapping
- [x] [A] One-command replicable re-fetch — `src/data/download.py` (`uv run python -m src.data.download`; `--check` verifies locally without network): URLs pinned to immutable revisions, byte-verified against the committed `SHA256SUMS` before files land; TDD in `tests/test_download.py`; fresh-clone simulation re-fetched all 12 files byte-identical
- [x] [A] Write `src/eval/metrics.py` (accuracy, macro-F1, per-class, bootstrap CIs, confusion matrix, MAMS all-aspects-correct) — TDD in `tests/test_metrics.py`
- [x] [B] `src/data/tokenize.py` using template injection: `<sentence> The sentiment towards {aspect} is`; model-card `preprocess()` + a marker-token assert pinning `madeupword0000` to id 50261 (an unused RoBERTa-vocab slot — loading fails loudly if the wrong vocabulary is loaded) — TDD in `tests/test_tokenize.py` (marker verified against the real hub tokenizer)
- [x] [B] Metrics module gated on dummy predictions **before** any training runs — majority-class dummy on MAMS train: acc 0.4507, macro-F1 0.2071, CI (0.204, 0.210); matches plan.md §3.4's "majority baseline ≈45%"
- [x] [B] Verify SemEval-2014 conflict handling and record how the 4th classifier weight is initialised
  - Recorded Oct 13: `src/train/train_transfer.py` expands the head to 4 labels in place (learned 3 rows kept), fourth weight init default `"mean"` (mean of the learned rows, no RNG); `"zeros"`/`"random"` (seeded) available; conflict rows stay in training, scoring excludes them (decision B); smoke passed end-to-end through `run_after semeval`
- Done when: 3 dataset loaders agree on splits and label sets; tokenizer guard passes; dummy metrics computed.

---

## Phase 2 — Before vs after (Oct 22–Nov 4)

- [ ] [A] Condition 1 — before, sentence only vs each aspect's label
  - mams/test + semeval/test done locally (results/before.jsonl): macro-F1 0.4847 / 0.7059; tweeteval/test 12.3k sweep → Colab per plan.md §3.3
- [ ] [B] Condition 2 — before, template format through the frozen model
  - mams/test + semeval/test done locally: macro-F1 0.4982 / 0.7002; tweeteval n/a (forgetting uses cond-1 only)
  - Tester gate (self-run, Oct 12): fixed stale duplicate rows in `results/before.jsonl` (last-write-wins `merge_rows`), added tweeteval cond-2 guard, verified truncation margin 101/512 tokens (pin in `tests/test_tokenize.py`)
  - Decision B (Oct 12): SemEval conflict rows excluded from all scoring — test n = 1,120, macro-F1 moved 0.5257→0.7059; training keeps all 4 labels (plan.md §3.4)
- [ ] [A] Condition 3 — after, Trainer fine-tune on MAMS train, all-A-tagged template inputs, resumable checkpoints, seeds run as separate sessions
  - Training script landed Oct 13: `src/train/train_mams.py` (epoch checkpoints, `--seed`, `--resume-from-checkpoint`, TDD in `tests/test_train_mams.py`) + `src/eval/run_after.py` scores a fine-tuned checkpoint into `results/after.jsonl` keyed by seed (condition-2 template for mams/semeval, sentence-only for tweeteval); smoke passed locally (256 rows, MPS); Colab runbook at `notebooks/colab_phase2.ipynb` (data fetch + checksum verify, per-seed cells, Drive snapshots); seed runs still pending
  - Both runners also log the plan §3.4 all-aspects-correct rate for ATSA datasets (backfilled into existing before-rows): cond1 mams = 0.0 — sentence-only input repeats one text per sentence, so mixed-polarity sentences are structurally unreachable; cond2 = 0.024
- [x] [B] Same 2 seeds on the TF-IDF+LR baseline if time allows
  - Landed Oct 13: `src/train/tfidf_baseline.py` (condition-2 template, same macro-F1 headline, TDD in `tests/test_tfidf_baseline.py`), added `scikit-learn`; results in `results/baseline.jsonl` — mams/test 0.6244 both seeds, semeval/test 0.4978 (seeds identical at this scale). Key reading: the linear baseline beats the *frozen* model on MAMS by 12.6 pts, so the fine-tuned number must clear 0.6244
- [x] [A+B] Start Background drafting (A pt1, B pt2)
  - Draft on disk Oct 13: `report/background.md` (A: sec 1-3 datasets/classical baselines; B: sec 4-5 protocol/status), 6 references verified from source; port to the released course template
- Done when: results-log row exists for every (condition, seed, dataset); Background drafting underway.

---

## Phase 3 — Transfer + forgetting (Nov 5–11, quiz week — light)

- [ ] [B] Forgetting: TweetEval test before vs after (same `preprocess()`; note 48.3% neutral, so a no-drop is weak evidence)
  - Tooling landed Oct 13: `src/eval/error_diff.py` (fixed/persisting/newly_introduced taxonomy over `src/eval/dump_run.py` dumps, key-checked alignment), TDD'd; both exercised live on the before-side (2456 rows)
- [ ] [B] Two-stage transfer: MAMS checkpoint → add 4th label weight → fine-tune on SemEval-2014 train
- [ ] [A] Run best checkpoint through SemEval-2014 test (decision B: conflict rows excluded from scoring); confusion matrix + per-class reports
- [ ] [A] Optional: data-size curve 100 / 1000 / full at 2 seeds; TF-IDF + LR reference
- Done when: transfer and forgetting tables filled; experiments frozen by Nov 11.

---

## Phase 4 — Analysis + case + draft (Nov 12–16)

- [ ] [A] Error taxonomy: multi-aspect conflict, implicit aspects, neutral-vs-mild, negation, sarcasm — label ~50 errors, split fixed / persisting / newly introduced
- [ ] [A] Choose real reviews for case study (restaurants, multi-aspect sentences)
- [ ] [B] Build demo: run best model on case-study set, show aspect-level output
  - `src/eval/demo.py` landed Oct 13 (JSONL case file, per-aspect verdicts vs gold); `report/case_study.jsonl` holds 10 real multi-aspect MAMS reviews (Apache-2.0); frozen-model demo run: 15/30 aspects correct, with errors concentrated in contrast, negation and neutral aspects (`report/case_study_demo.md`)
- [ ] [A] Draft Abstract, Background 1, Experiments setup, References (IEEE)
- [ ] [B] Draft Background 2, Methodology, results, Case Study
- Done when: full report draft on disk; neither table's headline metric is accuracy.

---

## Phase 5 — Polish + submit (Nov 17–20)

- [ ] [Both] Swap-proofread; Author Contributions + weekly log write-up
- [ ] [Both] 9-10 slides (A: 1–4, B: 5–8, both: 9); rehearse 2× timed, 10 min
- [ ] [Both] Export report + slides to PDF; submit `Group_[number].zip` — **internal target Nov 19 evening**, deadline Nov 20 5:00 pm
- Done when: zip on Moodle before the deadline.

---

## Phase 6 — Present (Nov 21–26)

- [ ] [Both] Timed rehearsals, each states own contribution
- [ ] [Both] 10-min onsite presentation, AST916 / RRS638
- Done when: presented.
