# COMP 4136 Mini-Project Plan: Aspect-Aware Sentiment Analysis

Group of 2 · Topic: Sentiment Analysis · Prepared Oct 8, 2026 · **Revised Oct 10, 2026** (Sections 3.1-3.4, 8, 9 updated with verified facts and locked decisions; see `tasks.md` for the phased build plan)

## 1. Project summary

**Research question:** General sentiment models give one label per sentence. How well do they handle aspect-level sentiment (MAMS, SemEval-2014), how much does aspect-aware fine-tuning help, and how well does the result transfer to another dataset and preserve general ability?

**Approach:** Take an existing general sentiment model, evaluate it before fine-tuning, fine-tune it on aspect-labelled data, and re-evaluate on in-domain, transfer and forgetting test sets. Add error analysis and a small case study.

**Deliverables:**

- Final report (PDF) following the course template
- Slides (exported as PDF)
- Both zipped as Group_[number].zip and submitted on Moodle
- A 10-minute onsite presentation in which each member presents their own work

## 2. Requirements and deadlines

| Date | Requirement |
|------|-------------|
| Nov 6, 2026 (Fri), 5:00 pm | Register group members, student IDs and topic in the course Google Sheet (row order = group number). No email to the TA is needed. |
| Nov 20, 2026 (Fri), 5:00 pm | Submit Group_[number].zip on Moodle (report PDF + slides PDF). Internal target: Nov 19 evening. |
| Nov 23 and 26 (tentative) | Onsite presentation at AST916 / RRS638, 10 minutes. Order is released later. |

Grading: the report covers technical excitement (20%), technical soundness (50%), clarity (20%) and individual contribution (10%). The presentation is half content and half delivery, and is graded by the instructor, TAs and other students. Plagiarism gives zero marks to everyone involved.

## 3. Research design

### 3.1 Model

**Chosen checkpoint: `cardiffnlp/twitter-roberta-base-sentiment-latest`** (RoBERTa-base).

Verified from the model card and the checkpoint's own tokenizer (read on Oct 10, 2026):

- Labels: `0 -> Negative, 1 -> Neutral, 2 -> Positive`.
- Pre-trained on ~124M tweets from Jan 2018 to Dec 2021, then fine-tuned on the TweetEval sentiment benchmark.
- Paper: *TimeLMs: Diachronic Language Models from Twitter*, Loureiro et al., ACL 2022 (demo track). License cc-by-4.0.
- Preprocessing rule from the model card, applied to **all three datasets**:
  - any token starting with `@` (length > 1) becomes `@user`
  - any token starting with `http` becomes `http`
- `@user` is **not** in this tokenizer's vocabulary; `http` **is**, as token id 8166. The rule is required for TweetEval because its raw text still contains `https://t.co/...` links, and it is a near-no-op on MAMS and SemEval reviews, which contain essentially no handles or links.
- Tokenizer guard: assert the vocab maps `madeupword0000` to id 50261 on load. These are unused placeholder slots inherited from the original RoBERTa vocabulary (multiple-of-8 padding), present in every RoBERTa-family tokenizer, so the guard catches a wrong-vocabulary tokenizer (e.g. BERT/XLM-R) rather than a plain-RoBERTa mix-up — plain RoBERTa's vocab is identical, so passing it would be harmless.

Cite the model card and the TimeLMs paper. Avoid checkpoints already trained on ABSA datasets.

### 3.2 Datasets

| Dataset | Role | Sub-task / version |
|---------|------|--------------------|
| MAMS | Main fine-tuning set (train/validation) and in-domain test | **ATSA** (aspect *terms*), from the official repository |
| SemEval-2014 Task 4 (restaurants; optionally laptops) | Transfer test (and optional domain-shift test) | aspect terms, 4 polarity classes |
| TweetEval sentiment test set | Forgetting check (original distribution of the model) | test split |

**MAMS (verified from the official repository `siat-nlp/MAMS-for-ABSA`, Apache-2.0).** The data is committed to the repository; there is no external download link to go stale. Splits are `data/MAMS-ATSA/raw/{train,val,test}.xml`. Format is `<sentence><text>…</text><aspectTerms><aspectTerm from polarity term to/>…</aspectTerms></sentence>`, where `from`/`to` are character offsets into the text.

- Label set is exactly `positive / neutral / negative`. **MAMS has no `conflict` class**, so the conflict decision below applies only to SemEval-2014.
- Polarity distribution over the fetched training portion (11,186 aspect terms): neutral 45.1%, positive 30.2%, negative 24.7%.
- MAMS `neutral` means **"this aspect is mentioned with no opinion expressed"** (e.g. `term="menu"`, `term="dinner"`, `term="table"`), which is not the same skill as the tweet model's "no sentiment" neutral. This must be stated in the report and is the reason macro-F1 is the headline metric.
- We use ATSA (aspect terms), not ACSA (aspect categories): a term is literally a span of the sentence, so it can be fed to the tokenizer directly as the aspect string in a sentence+aspect pair.
- Cite: Jiang, Chen, Xu, Ao, Yang, *A Challenge Dataset and Effective Models for Aspect-Based Sentiment Analysis*, EMNLP-IJCNLP 2019.

**SemEval-2014 Task 4 (to be verified in Phase 1).** Aspect-term level, with a fourth `conflict` polarity for genuinely mixed sentiment. Handling: **keep `conflict` as its own fourth class**, which requires a separate 4-label classifier head. Because the base model has a 3-label head and MAMS has only 3 labels, the transfer model is built **two-stage**: fine-tune the base checkpoint on MAMS with a 3-label head, then add a fourth classifier weight and continue training on the SemEval-2014 train split with 4 labels. Record which split was used and how the fourth weight was initialised.

*Recorded Oct 13 (`src/train/train_transfer.py`):* the head is expanded in place on `classifier.out_proj`, the three learned rows are kept, and the fourth (conflict) weight is initialised as the **mean of the three learned rows** (deterministic, no RNG); `zeros` and seeded `random` are available as comparison inits. The second stage trains on the SemEval train split including conflict rows; Decision B (§3.4) excludes them from scoring only.

**TweetEval sentiment (verified).** Splits are `datasets/sentiment/{train,val,test}_{text,labels}.txt`. Label ids are `0/1/2 = negative/neutral/positive`, which matches the model card, so no remapping is needed. Note that `val_text.txt` is CSV-quoted while `test_text.txt` is not, so the loader must handle both.

**Contamination check for the forgetting test.** The chosen checkpoint was fine-tuned on the TweetEval sentiment benchmark, so verify that the test split was never used for training: the TweetEval benchmark uses fixed train/validation/test splits and publishes test-set scores (TimeLMs-2021 sentiment 73.7), so the test split is held out. Record this check and its evidence in the report rather than assuming it.

**Forgetting-test asymmetry.** Because TweetEval is the model's own tuning distribution, a *drop* after MAMS fine-tuning is strong evidence of forgetting, while *no drop* is weak evidence, since the test split is neutral-heavy (48.3% neutral) and may simply be easy. Both readings go in the report.

Verify label sets, splits and licences from the dataset papers or official repositories, and record a sha256 per file.

### 3.3 Experimental conditions

**Input formulation (locked, used identically by conditions 2 and 3).** Template injection as a single sequence:

```
<sentence> The sentiment towards {aspect} is
```

Chosen over RoBERTa's native text-pair convention because the checkpoint was trained on standalone tweets and never on `</s></s>`-joined pairs, so appending an English instruction is closer to its native single-sequence distribution. Condition 3 fine-tunes on exactly the same format, so the before/after comparison is confound-free.

1. Before fine-tuning, sentence only: one prediction per sentence compared against each aspect's label.
2. Before fine-tuning, sentence + aspect with the template above, although the model was not trained for it.
3. After fine-tuning (Hugging Face Trainer): same template input, trained on the MAMS ATSA train slice, with seeds repeated.
4. Optional: data-size curve and a TF-IDF + logistic regression reference.

*Landed Oct 13:* the TF-IDF+LR reference is built (`src/train/tfidf_baseline.py`, condition-2 template inputs, same macro-F1 headline) and scored on MAMS 0.6244 / SemEval 0.4978. The data-size curve is still open.
5. Optional alternative: an instruction-tuned LLM with TRL (LoRA/QLoRA) if the group wants an LLM variant.

**Compute constraint (Colab free tier, T4).** A RoBERTa-base 3-class run over ~11k MAMS-ATSA train instances takes roughly 30-60 minutes on a T4, so the full matrix is feasible, but only with checkpoint discipline:

- `save_strategy="epoch"` and `resume_from_checkpoint=True`, saving to Drive.
- Run each seed as its own session rather than one long loop, so a disconnect costs one run rather than all of them.
- Seed budget for the free tier: **3 seeds** on the main fine-tune and on both baselines.
- Data-size curve trimmed to **100 / 1,000 / full at 2 seeds** (the 500 point is dropped) if time is short. TF-IDF + LR stays optional.

**Measured throughput (Oct 12, 2026, local Mac MPS, RoBERTa-base inference):** ~30-44 rows/s
(batch 64, 2.2 s/batch). So conditions 1-2 over all three datasets (~19k rows) run locally in
~15-20 min; the TweetEval test condition-1 sweep (12.3k sentence-only rows) and all fine-tuning
go to Colab as planned. A local 8GB CUDA card is also sufficient for the training runs (below).

### 3.4 Evaluation protocol

- Fixed splits shared by all conditions. Tune only on validation, and touch the test set once.
- Metrics: accuracy and macro-F1, per-class scores, confusion matrices, bootstrap confidence intervals.
- **Headline metric is macro-F1, never accuracy.** MAMS neutral is 45.1% and TweetEval test neutral is 48.3%, so a majority-class baseline already reaches roughly 45-48% on both. Accuracy is uninformative and must not lead any table.
- **SemEval conflict rows excluded from scoring (decision B, Oct 12).** All SemEval scores, before and after, are computed on the 3-class subset only (test n = 1,134 − 14 = 1,120; `src/eval/run_before.py` filters in `dataset_split`). Rationale: the frozen 3-label model cannot emit `conflict`, and a 14-sample class moved the before macro-F1 from 0.7059 to 0.5257 while breaking comparability with MAMS. Training is unchanged — the two-stage model still fits all 4 labels including the 91 conflict train rows (§3.2).
- MAMS extra: the stricter "all aspects in a sentence correct" rate.
- Forgetting: compare TweetEval performance before and after.

### 3.5 Analysis

- Error categories: multi-aspect conflicts, implicit aspects, neutral vs mild sentiment, negation, sarcasm.
- Compare errors before and after fine-tuning (fixed, persisting, newly introduced).
- Case study: apply the best model to a small set of real reviews and show what the aspect-level output reveals.

## 4. Workload distribution

Work is split by component so each member has distinct work to present and to describe in Author Contributions. Replace Member A and Member B with names.

| Area | Member A: data and evaluation | Member B: model and training |
|------|-------------------------------|------------------------------|
| Literature survey | Sentiment analysis history, lexicons to deep learning, ABSA datasets and challenges | Transformers, RoBERTa/BERT, fine-tuning, domain adaptation and transfer |
| Data | Dataset download, contamination check, cleaning, splits, label analysis | Input formatting and tokenization for sentence + aspect pairs |
| Models | TF-IDF + LR reference (optional) | Checkpoint selection, fine-tuning pipeline, hyperparameters, seeds, data-size runs |
| Evaluation | Metrics module (`src/eval/metrics.py`: metrics, CIs, confusion matrices), forgetting test | Runs all checkpoints through the metrics module, logs results |
| Analysis | Error taxonomy and labelling guide | Extracts before/after prediction differences |
| Case study | Chooses the real-world text and framing | Builds the demo and runs the best model |
| Report sections | Abstract, Background part 1, Experiments setup, References (IEEE) | Background part 2, Methodology, Experiments results, Case Study |
| Presentation | Motivation, datasets, evaluation protocol, error analysis | Method, results, case study, conclusion |

**Shared tasks:**

- Error analysis: each member labels half of the errors and they cross-check about 50 examples.
- Author Contributions section.
- Proofreading each other's sections.
- Slides design and rehearsal.

Tracking: keep a short weekly log of who did what. It supports the Author Contributions section and the individual-contribution mark.

## 5. Timeline

| Dates | Goals | Owner |
|-------|-------|-------|
| Oct 8 to 14 | Lock decisions in Section 9, skim 5 to 8 papers, set up shared repo and Drive folder, register on the Google Sheet | Both |
| Oct 15 to 21 | Data pipeline and splits, metrics module, tiny fine-tuning smoke test on Colab, freeze protocol | A: data and metrics; B: pipeline |
| Oct 22 to Nov 4 | "Before" evaluations, main fine-tuning with seeds, start drafting Background | A: before-evals; B: training |
| Nov 5 to 11 | Transfer and forgetting tests, optional data-size curve and TF-IDF reference. Light workload, because the week-11 quiz is around Nov 9 to 12 | Both |
| Nov 12 to 16 | Error analysis, case study, full report draft. **Blocked on the report template arriving** | Both |
| Nov 17 to 19 | Swap and proofread sections, build slides, rehearse, submit zip by Nov 19 evening | Both |
| Nov 20 | Deadline buffer (5:00 pm) | Both |
| Nov 21 to 25 | Timed rehearsals | Both |
| Nov 23 and 26 | Presentation | Both |

Critical-path note: the report template is not yet available, and Section 6 assumes a fixed structure. If it has not arrived by Nov 6 it becomes a blocker for the Nov 12-16 drafting window, so it should be chased during Phase 0.

## 6. Report outline mapped to the rubric

| Section | Content | Rubric link | Owner |
|---------|---------|-------------|-------|
| Abstract | Problem, method, key findings, conclusion | Clarity | Member A |
| Background Survey | Evolution of sentiment analysis, ABSA, domain adaptation; limitations of existing methods | Soundness (related work) | A and B |
| Methodology | Model, input formulation, fine-tuning setup, justification | Soundness (approach) | Member B |
| Experiments | Data and preprocessing, protocol, quantitative results, forgetting, qualitative error analysis | Soundness (evaluation) | A (setup), B (results) |
| Case Study | Practical example with the best model | Technical excitement | Member B |
| Author Contributions | Specific tasks per member | Individual contribution | Both |
| References | IEEE style | Soundness | Member A |

Own motivation matters even though the model is a reused checkpoint. The contribution is the experimental design, the aspect-level evaluation and the analysis.

## 7. Presentation plan (10 minutes)

About 9 to 10 slides, roughly one per minute, with a single takeaway message.

| Slide | Content | Presenter |
|-------|---------|-----------|
| 1 | Title and motivation: why one label per sentence is not enough | A |
| 2 | Background and research question | A |
| 3 | Datasets and evaluation protocol | A |
| 4 | Error analysis categories and examples | A |
| 5 | Method: model, input format, fine-tuning | B |
| 6 | Results: before vs after, transfer | B |
| 7 | Forgetting check and data-size curve (if done) | B |
| 8 | Case study | B |
| 9 | Conclusions, limitations, contributions | Both |

Each member should clearly state their own contribution. Rehearse with a timer at least twice.

## 8. Risks and fallbacks

| Risk | Mitigation |
|------|------------|
| Colab disconnects or GPU limits | Free-tier T4. `save_strategy="epoch"` + `resume_from_checkpoint=True`, save to Drive, and run each seed as its own session so a disconnect costs one run not all. Run the smoke test early. |
| Wrong tokenizer loaded silently | The RoBERTa-family vocab reserves ids 50261-50263 (`madeupword0000-0002`, unused padding slots). Pin `madeupword0000` to id 50261 on load; a wrong-vocabulary tokenizer then fails loudly instead of shifting ids with no error. |
| TweetEval forgetting test invalidated | The checkpoint was fine-tuned on TweetEval. Verify the test split is held out (the benchmark publishes test-set scores, e.g. TimeLMs-2021 sentiment 73.7) and record the check. Note that "no drop" is weak evidence because the test split is 48% neutral. |
| Neutral-heavy datasets make accuracy misleading | MAMS neutral 45.1%, TweetEval test neutral 48.3%. Majority-class baselines reach ~45-48%, so macro-F1 and the all-aspects-correct rate lead every table. |
| Label semantics mismatch | MAMS neutral means "aspect mentioned, no opinion", not the tweet model's "no sentiment". State this explicitly in the report. |
| Model or dataset contamination found late | Keep a backup general model and note the check in the report |
| Small gain from fine-tuning | Still a valid finding. Spend extra time on error analysis and the data-size curve |
| Label mismatch across datasets | Documented in Section 3.2 before any experiments: `0/1/2 -> neg/neu/pos` via `config.id2label`; conflict is a 4th class only on SemEval via a two-stage model |
| Report template unavailable | Chase during Phase 0; it blocks the Nov 12-16 drafting window because Section 6 assumes a fixed structure |
| Unequal workload drift | 30-minute weekly sync and rebalance in writing |
| Time crunch from the quiz and other courses | Keep experiments finished by Nov 11 and leave Nov 12 to 19 for analysis and writing |
| Plagiarism or unclear attribution | Cite every checkpoint, dataset, paper and borrowed code, and write in your own words |

## 9. Decisions to confirm this week

Resolved on Oct 10, 2026 (details and evidence in Sections 3.1-3.4):

- [x] Exact model checkpoint, and read its model card (training data, labels) - `cardiffnlp/twitter-roberta-base-sentiment-latest`, labels `0/1/2 -> neg/neu/pos`
- [x] Final dataset set - MAMS ATSA as main, SemEval-2014 restaurants as transfer (laptops optional), TweetEval sentiment as forgetting check
- [x] How "conflict" and label mapping are handled - conflict kept as a 4th class via a two-stage SemEval model; labels `0/1/2 -> neg/neu/pos` resolved from `config.id2label`, never by array position
- [x] Trainer-based classifier (default) - chosen; the TRL LLM variant stays optional
- [x] Preprocessing rule - the model card `preprocess()` applied to all three datasets
- [x] Pair encoding - template injection, identical for conditions 2 and 3
- [x] Seed and data-size budget - 3 seeds; data-size curve trimmed for the Colab free tier
- [x] SemEval-2014 gold annotations verified (Phase 1, done Oct 11): official `Restaurants_Train_v2.xml` + `Restaurants_Test_Data_Gold.xml` via the HF mirror of the META-SHARE files (META-SHARE itself is login-gated); licence **MS-NC-NoReD** recorded, files local-only and never committed; 3041/3693 + 800/1134 pinned by tests; `conflict` confirmed as a 4th class (91 train / 14 test terms)
- [x] Phase 1 pipeline landed (Oct 11, ahead of the Oct 15-21 window): MAMS/TweetEval/SemEval loaders TDD-pinned, `src/eval/metrics.py` (macro-F1 headline), `src/data/tokenize.py` with `madeupword0000` canary guard verified against the live tokenizer, majority-class baseline on MAMS: acc 0.4507 / macro-F1 0.2071

Still open (yours to decide/do):

- [ ] Register group and topic in the Google Sheet (due **Nov 6, 5:00 pm**)
- [ ] Member A / Member B roles confirmed, names written into Section 4
- [ ] Shared repo, Drive folder and results-logging format - repo live on GitHub (branch-per-phase); JSONL results-log format proposed in tasks.md Phase 2, awaiting confirmation; Drive folder still missing (see GAPS.md)
- [ ] Course report template - **not yet available**, and Section 6 assumes a fixed structure, so this blocks report drafting from Nov 12
- [ ] Slide tooling decision (Beamer / PowerPoint / other)

## 10. Integrity notes

Plagiarism gives zero marks to both the copier and the copied party. Cite all sources and code, keep your own motivation and analysis, and confirm dataset licences and terms of use.
