# Methodology Implementation

> **Draft status (22 Oct 2026).** Sections 1-11 describe code that is on disk
> and covered by tests. Section 12 records what has actually been run and what
> remains. Citation numbers match the shared list in `report/references.md`.
> Bracketed numbers in the abstract are the only results this section does not
> yet supply.

## 1. Overview: which methods are implemented and why

The project implements three existing methods under one locked protocol, plus a
classical reference:

1. **Frozen transfer of a general sentiment classifier.** A TweetEval-tuned
   RoBERTa-base checkpoint is applied to ATSA data without any aspect-specific
   training, first with the sentence alone and then with the aspect injected
   through an English template.
2. **Full fine-tuning for ATSA.** The same checkpoint is fine-tuned on the MAMS
   training split with the same template, using the Hugging Face `Trainer`.
3. **Two-stage transfer.** The MAMS-fine-tuned three-label model has its
   classifier head expanded in place to four labels and is then trained on
   SemEval-2014 restaurants, which adds the `conflict` class.
4. **TF-IDF plus logistic regression.** A linear bag-of-words model is trained
   on the same template inputs and scored with the same headline metric.

No new architecture is proposed. The methodological contribution is the
controlled comparison: the same base checkpoint, tokenizer, preprocessing,
template and splits are used throughout, so the differences between arms are
attributable to the aspect signal, the fine-tuning, or the target corpus rather
than to unrelated pipeline changes. The experimental matrix is:

| Arm | Weights | Input | Training data | Scored on |
|---|---|---|---|---|
| Condition 1 | frozen base | sentence only | none | MAMS, SemEval, TweetEval |
| Condition 2 | frozen base | sentence + aspect template | none | MAMS, SemEval |
| Condition 3 | fine-tuned base | sentence + aspect template | MAMS train | MAMS, SemEval (direct), TweetEval |
| TF-IDF + LR | linear model | sentence + aspect template | MAMS or SemEval train | MAMS, SemEval |
| Adapted transfer | two-stage 4-label model | sentence + aspect template | MAMS train then SemEval train | SemEval |

Condition 2 is the critical control. It gives the frozen model the aspect
string but not the training that would teach it to use that string. Comparing
conditions 1 and 2 therefore measures how much aspect sensitivity the general
model already has; comparing conditions 2 and 3 measures what fine-tuning adds
without changing the input format.

## 2. Base model and label space

The base checkpoint is `cardiffnlp/twitter-roberta-base-sentiment-latest`
[37], a RoBERTa-base encoder (approximately 125M parameters) continually
pretrained on roughly 124M tweets from January 2018 to December 2021 and then
fine-tuned on the TweetEval sentiment benchmark [26], [27]. It is pinned to Hub
revision `3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7` in
`src/data/tokenize.py`, and every loader that touches the Hub passes that
revision. A local fine-tuned checkpoint has no revision, so the helper returns
an empty kwargs dict for local paths.

The checkpoint's own `config.id2label` defines the label order:
`0 -> negative`, `1 -> neutral`, `2 -> positive`. The code never assumes array
position. `labels_from_config` reconstructs the label tuple from `id2label`,
`normalize_label` lower-cases and validates each name against the known set,
and any unknown name raises rather than being silently coerced. This matters
because a label permutation would leave accuracy intact while inverting the
meaning of every per-class result.

The model card's preprocessing is applied identically to all three datasets:

- any whitespace-delimited token that starts with `@` and has length greater
  than one becomes `@user`;
- any token that starts with `http` becomes `http`.

The rule is a near no-op on restaurant reviews and material on tweets, whose
raw text still contains `https://t.co/...` links. It is implemented in
`src/data/tokenize.py` and pinned by unit tests, including the model card's
blunt behaviour on email-like tokens.

Because a wrong tokenizer vocabulary would shift every token id without
raising an error, `load_tokenizer` applies a canary guard: the placeholder
token `madeupword0000` must map to id 50261 in the vocabulary. That token is an
unused slot inherited from the original RoBERTa vocabulary and is present in
every RoBERTa-family tokenizer. A BERT or XLM-R tokenizer fails the guard
loudly; plain RoBERTa shares the vocabulary and would be harmless. The guard is
a `RuntimeError`, not an `assert`, so it survives `python -O`.

## 3. Input formulation

Conditions 2 and 3 use template injection as a single sequence:

```text
<sentence> The sentiment towards <aspect> is
```

For example:

```text
The food was great but the service was slow The sentiment towards service is
```

This is deliberately not RoBERTa's native text-pair convention. The checkpoint
was trained on standalone tweets and has never seen `</s></s>`-joined pairs, so
a single English instruction keeps the input closer to its original
distribution. Conditions 2 and 3 share the format exactly, which removes input
format as a confound in the before/after comparison. Condition 1 uses the
preprocessed sentence alone, so the aspect string is never shown.

The template appends the instruction to the end of the sentence, which means
right-side truncation would cut the aspect if the input exceeded the model's
512-token context. The test suite renders every MAMS and SemEval row through
the template and tokenizes without truncation; the longest input is 411
tokens, leaving a 101-token margin. A regression test pins this check so a
future dataset addition cannot silently truncate the aspect and turn condition
2 into condition 1.

TweetEval has no aspect term, so it is scored under condition 1 only. The
runner rejects condition 2 for TweetEval explicitly rather than passing the
tweet text as its own aspect, which would produce a meaningless instruction.
This is also why the forgetting comparison uses the sentence-only input before
and after fine-tuning.

## 4. Data pipeline

### 4.1 Sources, licences and pinned files

Three datasets are used:

| Dataset | Role | Files | Licence |
|---|---|---|---|
| MAMS ATSA [25] | main training and in-domain test | `train.xml`, `val.xml`, `test.xml` | Apache-2.0, redistributable |
| SemEval-2014 Task 4 restaurants [6] | transfer | `Restaurants_Train_v2.xml`, `Restaurants_Test_Data_Gold.xml` | MS-NC-NoReD, local only |
| TweetEval sentiment [26] | forgetting probe | `{train,val,test}_{text,labels}.txt`, `mapping.txt` | MIT repository licence |

Every file is fetched by `src/data/download.py` from a URL pinned to an
immutable revision and verified byte-for-byte against the committed
`data/raw/<dataset>/SHA256SUMS` before it is moved into place. A corrupted or
changed upstream file fails loudly. `--check` re-verifies the local tree
without network access. SemEval is MS-NC-NoReD: its XMLs stay on members'
machines, are gitignored, and are never redistributed; only checksums and
provenance are committed. MAMS and TweetEval are redistributable, but their
raw files are still gitignored and re-fetchable so the repository stays small.

### 4.2 Parsing and splits

MAMS and SemEval share the ATSA XML shape
(`sentence/text/aspectTerms/aspectTerm`), so one parser in `src/data/atsa.py`
serves both. Each aspect term becomes one flat row carrying the sentence id,
text, term, polarity and character offsets. The offsets are validated by
tests: slicing `text[from:to]` must equal `term` for every row of every split.
`sentence_id` is the grouping key for the all-aspects-correct metric and for
sentence-clustered bootstrap resampling.

| Dataset | Train | Validation | Test | Classes |
|---|---|---|---|---|
| MAMS ATSA | 11,186 terms / 4,297 sentences | 1,332 terms | 1,336 terms | negative, neutral, positive |
| SemEval-2014 restaurants | 3,693 terms / 2,021 sentences | none (fixed epochs) | 1,134 terms / 606 sentences | positive, negative, neutral, conflict |
| TweetEval sentiment | 45,615 tweets | 2,000 tweets | 12,284 tweets | negative, neutral, positive |

MAMS training terms are 45.1% neutral, 30.2% positive and 24.7% negative.
SemEval test terms are 728 positive, 196 neutral, 196 negative and 14
conflict. TweetEval test tweets are 5,937 neutral (48.3%), 3,972 negative and
2,375 positive. These distributions are asserted in the loader tests, so a
silently changed dataset fails the suite.

The label semantics are not identical across corpora and are treated as part
of the method rather than a nuisance. MAMS neutral means "the aspect is
mentioned but no opinion is expressed" (for example, the term "menu" in a
sentence that does not evaluate it). The tweet model's neutral is closer to
"no sentiment" at the text level, and SemEval neutral sits between the two.
That mismatch is one reason the analysis reports per-class scores and why
cross-dataset macro-F1 is never presented as a like-for-like leaderboard.

## 5. Frozen inference: conditions 1 and 2

`src/eval/predictor.py` wraps the frozen checkpoint. It loads the tokenizer
with the canary guard, reads `config.id2label` for the label tuple, loads
`AutoModelForSequenceClassification` in evaluation mode, and resolves the
device in the order CUDA, Apple MPS, CPU. Inputs are batched at 64, tokenized
with padding and truncation, and decoded with `argmax` over the logits. No
prompt scoring or calibration is applied: the model's argmax is the prediction,
which keeps the comparison with the fine-tuned model symmetric.

`src/eval/before.py` defines the two input functions and the shared scoring
loop. Condition 1 repeats the sentence once per aspect row, so every aspect of
a sentence receives the same prediction; condition 2 builds the template per
row. `run_condition` returns gold and predicted labels and raises on a length
mismatch rather than truncating. This detail matters for the headline
interpretation: condition 1's 0.0 all-aspects-correct rate on MAMS is not a
bug but the direct consequence of the input being identical for every aspect
of a mixed-polarity sentence.

`src/eval/run_before.py` loads the split, applies the conflict filter for
SemEval (Section 9.3), scores the requested conditions, computes the metrics
and confidence intervals, and appends one JSONL row per condition. Rows carry
the code SHA, the pinned model revision, the row count, the confusion matrix
and the stricter all-aspects-correct rate.

## 6. Condition 3: aspect-aware fine-tuning

`src/train/train_mams.py` builds training examples from the MAMS train split.
Each row is preprocessed, rendered through the same template as condition 2,
tokenized with padding and truncation, and labelled through the
`id2label`-derived map. A `conflict` label would raise here, because MAMS is a
three-label corpus and a conflict row could only come from a pipeline error.

The `Trainer` configuration is:

| Setting | Value |
|---|---|
| Base checkpoint | `cardiffnlp/twitter-roberta-base-sentiment-latest`, revision `3216a57` |
| Epochs | 3 |
| Learning rate | 2e-5 |
| Train batch size | 32 |
| Max sequence length | 512 (longest observed input: 411) |
| Evaluation | every epoch on MAMS validation |
| Checkpointing | every epoch; best checkpoint reloaded at the end |
| Model selection | validation macro-F1 |
| Seeds | 0, 1, 2, one Colab session each |
| Optimizer | Hugging Face `Trainer` default (AdamW) |
| Mixed precision | not enabled (T4 memory is sufficient at batch 32) |

The validation split is used only for epoch selection. The test split is not
touched during training or tuning, and each seed is trained from the same
frozen base weights rather than from the previous seed's output. After
training, the script re-scores the validation split with the saved checkpoint
and prints accuracy and macro-F1, then points to the after-run command. The
saved directory is named `mams-seed<seed>`; smoke runs are named
`mams-smoke<seed>` and carry a `limit` field in their result rows, so a smoke
number cannot be mistaken for a full run.

Checkpoint discipline is part of the method, not an operational afterthought.
`save_strategy="epoch"` plus `--resume-from-checkpoint` means a Colab
disconnect costs at most the current epoch. The runbook
(`notebooks/colab_runbook.ipynb`) snapshots each completed seed to Drive
immediately, and each seed is run in its own session. The full matrix is three
MAMS runs; a lost session costs one run, not the experiment.

## 7. Two-stage transfer to SemEval-2014

Direct transfer scores the MAMS-fine-tuned model on SemEval test without any
SemEval training. That row answers "how well does aspect-aware fine-tuning on
one corpus carry over to another?" The adapted model answers a different
question: "how well can the model use the target corpus once it is allowed to
train on it?" Both are reported, and they are never conflated.

`src/train/train_transfer.py` expands the classifier head in place. RoBERTa's
classification head is a `RobertaClassificationHead` whose logits layer is
`classifier.out_proj`, an `nn.Linear(hidden, 3)`. The script keeps the three
learned rows and appends a fourth row:

- default init `mean`: the new row is the mean of the three learned rows, and
  the new bias is zero. This is deterministic and needs no RNG, so there is no
  seed bookkeeping to get wrong.
- `zeros`: the new row and bias are zero.
- `random`: Xavier-uniform with an explicit seeded generator.

The default is `mean` because it places the conflict logit in the same region
as the existing class logits, so the first gradient step does not start from an
arbitrary scale. `config.id2label`, `config.label2id`, `config.num_labels` and
the model's cached `num_labels` are all updated; the last one is easy to miss
because the loss computation reads it from the model rather than the config.

Stage two trains on the SemEval train split with all four labels, including the
91 conflict rows, for three epochs at 2e-5 with batch 32 and epoch
checkpointing. SemEval has no validation split, so no epoch selection is
performed; this is a deviation from the MAMS recipe and is recorded as such.
The adapted checkpoint is scored on SemEval test with conflict rows excluded
from the headline (Decision B), while a conflict diagnostic reports precision,
recall and F1 on the excluded rows. Training on conflict but scoring without
it is deliberate: the model should not be blind to a class that exists in the
data, but the headline should remain comparable to the three-label before
rows.

## 8. Classical reference: TF-IDF plus logistic regression

`src/train/tfidf_baseline.py` implements the minimal supervised reference. It
uses the same condition-2 template text as the transformer arms, so the
features see exactly the same aspect signal. The vectorizer is word-level
TF-IDF with unigrams and bigrams, `min_df=2` and sublinear term frequency; the
classifier is multinomial logistic regression with `max_iter=1000` and a
seeded `random_state`. The model is fitted on the dataset's training split and
scored on its test split. For SemEval, conflict rows are excluded from both
fitting and scoring because the baseline is a three-label model; this is the
same scoring policy as the transformer rows, applied consistently.

The baseline is not a straw man. It tests the hypothesis that the aspect term
plus nearby sentiment words is most of the signal, it is deterministic given a
seed, it needs no GPU and no pretraining, and it is cheap enough to rerun on a
laptop. One asymmetry must be kept in view: the baseline is trained on the
dataset's own training split, while the frozen transformer rows are zero-shot.
On MAMS the baseline therefore has an advantage the frozen model does not, and
the meaningful test of the transformer is whether condition 3, which also
trains in-domain, clears the baseline. On SemEval the asymmetry runs the other
way in interpretation: the linear model is trained in-domain and still scores
far below the zero-shot transformer, which makes the transformer's transfer
result stronger than the raw gap suggests.

If a fine-tuned transformer cannot beat the baseline in-domain, the
transformer's cost is not justified by this task. The measured numbers make
that a live question rather than a rhetorical one: on MAMS the baseline
reaches 0.6244 macro-F1, 12.6 points above condition 2, while on SemEval it
collapses to 0.4978 despite 71.0% accuracy because it predicts positive for
almost everything (positive recall 0.957, neutral recall 0.112). The contrast
is itself a finding about class imbalance and domain shift.

## 9. Evaluation protocol

### 9.1 Metrics

For `N` aspect rows with gold labels `y_i` and predictions `p_i`:

```text
accuracy = (1/N) * sum_i 1[y_i = p_i]

for each class c:
  precision_c = TP_c / (TP_c + FP_c)
  recall_c    = TP_c / (TP_c + FN_c)
  F1_c        = 2 * precision_c * recall_c / (precision_c + recall_c)

macro-F1 = (1/|L|) * sum_{c in L} F1_c
```

`L` is an explicit scored label set, not the set of labels that happen to
appear. For MAMS and TweetEval it is the three native classes; for SemEval it
is the three non-conflict classes, so a four-label model that emits `conflict`
does not silently change the denominator. Predicted labels outside `L` still
appear in the confusion matrix and per-class diagnostics, but not in the
headline. The confusion matrix uses gold rows and predicted columns.

The stricter ATSA metric groups rows by `sentence_id` and asks whether every
aspect of a sentence is correct:

```text
all-aspects-correct = (1/|S|) * sum_{s in S} prod_{i in s} 1[y_i = p_i]
```

This is the metric that makes aspect blindness visible. Condition 1's identical
input for every aspect of a sentence makes a mixed-polarity sentence
unreachable, so the expected value on MAMS is zero; the observed 0.0 confirms
the mechanism rather than a model failure.

### 9.2 Uncertainty

All headline intervals are percentile bootstrap intervals with 1,000 resamples
[34]. Resampling is clustered by sentence, not by aspect row: MAMS and SemEval
contain multiple aspects per sentence, and treating those rows as independent
would understate the variance. For a before/after comparison the same
resampled sentence groups are used for both prediction vectors, giving a
paired bootstrap interval for the macro-F1 difference. This is the interval
reported by `src/eval/error_diff.py` when the two runs are aligned.

The intervals are interpreted honestly. On MAMS the condition-1 interval is
[0.4653, 0.5026] and condition 2 is [0.4791, 0.5184]; they overlap
substantially, so the +1.4-point template gain is suggestive but not
established by these runs alone. The TF-IDF interval [0.5984, 0.6517] does not
overlap either frozen interval, which is why the phrase "12.6 points above the
frozen model" is defensible. Overlapping intervals are not a significance test;
the paired bootstrap is the appropriate comparison when both prediction
vectors exist.

### 9.3 Conflict policy (Decision B)

SemEval's `conflict` class has 91 training terms and 14 test terms. A
three-label model cannot emit it, and in the frozen-model run including it
moved macro-F1 from 0.7059 to 0.5257. A 14-row class therefore dominates a
headline that is supposed to summarise three-class performance. Decision B
excludes conflict rows from every score, before and after, so all SemEval
numbers are computed on the same 1,120-row, three-class subset. Training is
unchanged: the two-stage model fits all four labels, and the adapted run
reports a conflict diagnostic separately. This keeps the before/after
comparison comparable and prevents a rare class from being either hidden or
allowed to swing the conclusion.

### 9.4 Test-set discipline

Splits are fixed and shared by every arm. MAMS validation is used only for
epoch selection; SemEval has no validation split, so its recipe is fixed in
advance at three epochs; TweetEval validation is not used. Each test split is
scored once per experiment, and the analysis afterwards is descriptive:
per-class tables, confusion matrices, error diffs and the case study reuse the
same predictions rather than retuning on test. Smoke runs are tagged with
`limit` and write to separate checkpoint directories, so they cannot overwrite
a full row.

## 10. Error analysis and case study

`src/eval/dump_run.py` writes one record per aspect with the run identity,
sentence id, rendered input, term, gold label, prediction and a correctness
flag. `src/eval/error_diff.py` pairs a before dump with an after dump,
positionally but with two guards: the run metadata
(dataset/split/condition/limit) must match, and the `(sentence_id, term)` key
must agree at every position. A mismatch raises instead of silently
misaligning rows.

Each pair is classified as `correct` (right before and after), `fixed` (wrong
before, right after), `persisting` (wrong both times) or `newly_introduced`
(right before, wrong after). The summary reports counts, before/after accuracy
on the paired rows and a sentence-clustered paired bootstrap interval for the
macro-F1 change. The qualitative taxonomy follows the project plan: multi-aspect
conflicts, implicit aspects, neutral versus mild sentiment, negation and
sarcasm. Roughly 50 errors are labelled by hand and cross-checked between the
two members; the labels are evidence about failure modes, not a new metric.

`src/eval/demo.py` runs a JSONL case file through the same template and prints
one verdict per aspect. `report/case_study.jsonl` contains three real
multi-aspect MAMS reviews (MAMS is Apache-2.0, so the text can be committed;
SemEval text cannot, under MS-NC-NoReD). The demo accepts either the frozen
checkpoint or a fine-tuned directory, which makes the same exhibit available
before and after training.

## 11. Reproducibility and engineering controls

The repository treats silent failure as the main enemy of a result table. Each
control below exists because the corresponding failure would change a number
without raising an error:

| Control | Failure prevented |
|---|---|
| Hub revision pinned to `3216a57` | Model weights or tokenizer drift between runs |
| SHA-256 pins per data file | Raw data changing upstream |
| `madeupword0000` id guard | Wrong tokenizer vocabulary shifting token ids |
| Labels resolved from `id2label` | Silent label permutation |
| Length checks in scoring loops | Gold/prediction misalignment |
| TweetEval condition-2 rejection | Template applied to a text with no aspect |
| `limit` field and smoke directories | Smoke rows masquerading as full runs |
| Last-write-wins `merge_rows` by identity | Stale duplicate rows after a rerun |
| Validation-only epoch selection | Test leakage through model selection |
| Sentence-clustered bootstrap | Pseudo-replication of multiple aspects per sentence |
| Conflict excluded from the scored set | A 14-row class dominating macro-F1 |

Every result row records the short code SHA and the model revision, so a number
can be traced to the code and weights that produced it. Rows are JSONL, one
per `(condition, method, dataset, split, seed)` identity, and `merge_rows`
replaces only the matching identity while preserving other seeds and methods.
`results/` is gitignored because the report, not the repository, is the
deliverable.

The code is developed test-first and gated by three commands:

```bash
uv run pytest --cov
uv run ruff check .
uv run mypy .
```

The suite covers loaders, tokenization, metrics, both eval runners, the
training scripts, the baseline, the error diff and the demo. Loader tests pin
the exact row counts and label distributions listed in Section 4.2, so a
dataset change is caught before it reaches a result.

## 12. Justification, threats to validity and implementation status

### 12.1 Why these choices

- **Why a general tweet checkpoint rather than an ATSA model?** The research
  question is what a *general* sentiment model does with aspect-level targets.
  Starting from an ATSA-trained model would answer a different question and
  would remove the phenomenon under study. The checkpoint is small, openly
  licensed, well documented and has a known label order.
- **Why full fine-tuning rather than adapters or LoRA?** Full fine-tuning is
  the strongest simple baseline and the setting in which forgetting is most
  likely. Parameter-efficient variants are a natural follow-up, not a
  prerequisite; adding them now would multiply the matrix without answering
  the three core questions.
- **Why template injection rather than a sentence pair?** The checkpoint was
  trained on single tweets and never on `</s></s>` pairs. The template keeps
  the input in-distribution, and using the same template in conditions 2 and 3
  removes the format confound. The 101-token truncation margin confirms the
  aspect is never cut.
- **Why macro-F1?** The neutral class is 45-48% of two test sets and positive
  is 65% of the scored SemEval subset. Accuracy would reward majority-class
  behaviour; macro-F1 exposes it.
- **Why a TF-IDF floor?** It is the cheapest credible test of whether the
  aspect term plus local context is sufficient. It also guards against the
  common failure mode of comparing a transformer only to other transformers.
- **Why two-stage transfer?** It preserves the three learned MAMS rows instead
  of reinitialising the head, and it gives a deterministic, documented
  initialisation for the fourth row. Retraining from scratch on SemEval would
  discard the MAMS adaptation that the transfer question is about.
- **Why exclude conflict from scoring?** A three-label model cannot emit it,
  and 14 test rows move the headline by roughly 0.18. Training still fits the
  class, and the diagnostic reports it.

### 12.2 Threats to validity

- **Single checkpoint and model size.** Results may not generalise to larger
  encoders, instruction-tuned models or domain-specific checkpoints.
- **Single template.** No prompt or template search was performed. A better
  instruction could raise condition 2 and shrink the measured fine-tuning gain.
- **Three seeds, no hyperparameter search.** The learning rate, batch size and
  epoch count are fixed from the plan. Seed variance is reported, but the
  recipe is not optimised.
- **English restaurant reviews.** MAMS and SemEval are both restaurant-domain;
  the transfer arm is a domain shift, not a language or genre shift.
- **Label semantics.** MAMS neutral ("no opinion") differs from tweet neutral,
  so cross-corpus neutral performance is not directly comparable.
- **No SemEval validation split.** The transfer recipe is fixed at three
  epochs rather than selected on validation, which is a weaker tuning protocol
  than the MAMS arm.
- **Conflict is measured only diagnostically.** The headline deliberately does
  not include it; conclusions about conflict performance are limited to the
  14-row diagnostic.
- **No-drop on TweetEval is weak evidence.** The test split is 48.3% neutral,
  so unchanged performance may reflect an easy benchmark rather than preserved
  ability.
- **Analysis reuses test predictions.** Error analysis and the case study are
  descriptive and do not retune anything, but they are not an independent test
  set.

### 12.3 Implementation status

| Component | Status |
|---|---|
| Dataset loaders, checksummed fetch, pinned revisions | Implemented and tested |
| Template, preprocessing, tokenizer canary, truncation check | Implemented and tested |
| Metrics, bootstrap CIs, all-aspects-correct | Implemented and tested |
| Conditions 1-2 (MAMS, SemEval, TweetEval) | Run; rows in `results/before.jsonl` |
| TF-IDF + LR baseline (MAMS, SemEval) | Run; rows in `results/baseline.jsonl` |
| Condition 3, three seeds | Scripts and runbook ready; runs pending |
| Direct transfer and two-stage adapted transfer | Scripts ready; runs pending |
| Forgetting comparison | Before-row ready; after-rows pending |
| Error diff and case-study demo | Tooling tested on the before side; after-side analysis pending |
| Data-size curve, TRL/LoRA variant | Deferred (optional in the plan) |

The pending rows are Colab-session work by design: the full matrix is three
fine-tunes plus three transfer runs plus per-seed after-evaluations on three
datasets, and the runbook runs one seed per session so a disconnect costs one
run. Until those rows exist, the abstract's bracketed placeholders remain
placeholders; the methodology, the controls and the analysis pipeline are
complete.
