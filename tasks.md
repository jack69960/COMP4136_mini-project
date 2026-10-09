# Tasks — Aspect-Aware Sentiment Analysis (phased)

Source: `plan.md`. Check off as done. Owner: `A` = data/eval, `B` = model/training.

Hard dates: Nov 6 registration · Nov 20 5pm zip submit (internal Nov 19 eve) · Nov 23/26 presentation.

## Phase 0 — Lock scope (Oct 8–14)

- [ ] [Both] Confirm checkpoint (default `cardiffnlp/twitter-roberta-base-sentiment-latest`), read model card, record training data + label map
- [ ] [Both] Confirm datasets: MAMS main, SemEval-2014 restaurants transfer (laptops optional), TweetEval forgetting
- [ ] [Both] Decide conflict-label handling + cross-dataset label map, write it down before any run
- [ ] [Both] Decide Trainer (default) vs TRL LoRA variant
- [ ] [Both] Shared repo + Drive + results log format set up
- [ ] [Both] Register group/topic in Google Sheet (due Nov 6)
- [ ] [Both] Skim 5–8 papers, assign Background pt1 (A) / pt2 (B)
- [ ] [Both] Confirm A/B roles (replace names)
- Done when: §9 decisions all checked, protocol frozen.

## Phase 1 — Data + harness + smoke (Oct 15–21)

- [ ] [A] Download MAMS, SemEval-2014, TweetEval; verify splits, labels, licences; contamination check
- [ ] [A] Freeze splits; cleaning + label analysis
- [ ] [B] Sentence+aspect input formatting + tokenization
- [ ] [A] Eval harness: acc, macro-F1, per-class, confusion matrix, bootstrap CI, MAMS all-aspects-correct rate
- [ ] [B] Tiny fine-tune smoke test on Colab; save ckpt + log to Drive
- Done when: splits frozen, harness runs on dummy preds, smoke ckpt in Drive.

## Phase 2 — Before vs after (Oct 22–Nov 4)

- [ ] [A] Cond-1 before: sentence-only vs each aspect label
- [ ] [B] Cond-2 before: sentence+aspect pair through frozen model
- [ ] [B] Cond-3 after: Trainer fine-tune on MAMS train, multi-seed, save all ckpts/logs
- [ ] [A+B] Start Background draft
- Done when: before/after in-domain numbers logged with seeds.

## Phase 3 — Transfer + forgetting (Nov 5–11, quiz week — light)

- [ ] [B] Transfer: best MAMS ckpt → SemEval-2014 restaurants (laptops if agreed)
- [ ] [A] Forgetting: TweetEval before vs after
- [ ] [A] Optional TF-IDF+LR reference
- [ ] [B] Optional data-size curve (100/500/1000/full)
- Done when: transfer + forgetting tables filled; experiments closed by Nov 11.

## Phase 4 — Analysis + case + draft (Nov 12–16)

- [ ] [A] Error taxonomy + guide (multi-aspect conflict, implicit, neutral/mild, negation, sarcasm)
- [ ] [A+B] Label ~50 errors each half, cross-check; split into fixed / persisting / new
- [ ] [A] Pick case-study reviews + framing; [B] run best model + demo outputs
- [ ] [A] Draft Abstract, Background-1, Experiments-setup, References (IEEE)
- [ ] [B] Draft Background-2, Methodology, Results, Case Study
- Done when: full report draft exists.

## Phase 5 — Polish + submit (Nov 17–20)

- [ ] [Both] Swap-proofread, Author Contributions + weekly log
- [ ] [Both] Build 9 slides (A: 1–4, B: 5–8, Both: 9), rehearse 2× timed
- [ ] [Both] Export report+slides PDF, submit Group_[number].zip by Nov 19 eve (buffer Nov 20 5pm)
- Done when: zip on Moodle.

## Phase 6 — Present (Nov 21–26)

- [ ] [Both] Timed rehearsals, each states own contribution
- [ ] [Both] 10-min onsite (AST916/RRS638)
- Done when: presented.
