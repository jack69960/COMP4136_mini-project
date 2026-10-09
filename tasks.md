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
- [ ] [Both] Register group/topic in Google Sheet — **due Nov 6, 5:00 pm**
- [ ] [Both] Names → replace Member A / Member B in plan.md §4; roles confirmed
- [ ] [Both] Shared repo + Drive folder + results-log format set up
- [ ] [Both] Obtained slides tooling decision (Beamer / PowerPoint / other)
- [ ] [Both] Skim 5–8 papers, split Background pt1 (A) / pt2 (B)
- [ ] [Both] Chase course report template — **blocks Nov 12–16 drafting**
- Done when: everything above checked; protocol frozen.

---

## Phase 1 — Data + harness + smoke (Oct 15–21)

- [ ] [A] Download MAMS ATSA from `siat-nlp/MAMS-for-ABSA` (in-repo XML, Apache-2.0); sha256 all 6 files
- [ ] [A] Research + download SemEval-2014 Task 4 restaurants (+laptops) gold annotations; record licence and split protocol
- [ ] [A] Download TweetEval sentiment `train/val/test_{text,labels}.txt`
- [ ] [A] Write `src/eval_harness.py` (accuracy, macro-F1, per-class, bootstrap CIs, confusion matrix, MAMS all-aspects-correct)
- [ ] [B] `src/tokenize.py` using template injection: `<sentence> The sentiment towards {aspect} is`; model-card `preprocess()` + `madeupword0000` canary assert
- [ ] [B] Eval harness gated on dummy predictions **before** any training runs
- [ ] [B] Verify SemEval-2014 conflict handling and record how the 4th classifier weight is initialised
- Done when: 3 dataset loaders agree on splits and label sets; tokenizer guard passes; dummy metrics computed.

---

## Phase 2 — Before vs after (Oct 22–Nov 4)

- [ ] [A] Condition 1 — before, sentence only vs each aspect's label
- [ ] [B] Condition 2 — before, template format through the frozen model
- [ ] [A] Condition 3 — after, Trainer fine-tune on MAMS train, all-A-tagged template inputs, resumable checkpoints, seeds run as separate sessions
- [ ] [B] Same 2 seeds on the TF-IDF+LR baseline if time allows
- [ ] [A+B] Start Background drafting (A pt1, B pt2)
- Done when: results-log row exists for every (condition, seed, dataset); Background drafting underway.

---

## Phase 3 — Transfer + forgetting (Nov 5–11, quiz week — light)

- [ ] [B] Forgetting: TweetEval test before vs after (same `preprocess()`; note 48.3% neutral, so a no-drop is weak evidence)
- [ ] [B] Two-stage transfer: MAMS checkpoint → add 4th label weight → fine-tune on SemEval-2014 train
- [ ] [A] Run best checkpoint through SemEval-2014 test (conflict included); confusion matrix + per-class reports
- [ ] [A] Optional: data-size curve 100 / 1000 / full at 2 seeds; TF-IDF + LR reference
- Done when: transfer and forgetting tables filled; experiments frozen by Nov 11.

---

## Phase 4 — Analysis + case + draft (Nov 12–16)

- [ ] [A] Error taxonomy: multi-aspect conflict, implicit aspects, neutral-vs-mild, negation, sarcasm — label ~50 errors, split fixed / persisting / newly introduced
- [ ] [A] Choose real reviews for case study (restaurants, multi-aspect sentences)
- [ ] [B] Build demo: run best model on case-study set, show aspect-level output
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
