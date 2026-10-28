# Experiments

> **Draft status (24 Oct 2026).** The frozen-checkpoint and TF-IDF results
> below come from `results/before.jsonl` and `results/baseline.jsonl` and are
> reproducible with the commands in `README.md`. Condition 3, direct transfer,
> adapted transfer and the TweetEval forgetting sweep are instrumented but not
> yet run; their placeholders are marked explicitly and are not reported as
> findings.

## 1. Questions and experimental design

The experiments ask three questions about one checkpoint:

1. How well does a general tweet-sentiment model handle aspect-level sentiment
   without task training?
2. Does injecting the aspect term into the input help, and how does that
   compare with a supervised in-domain baseline?
3. Does aspect-aware fine-tuning on MAMS improve in-domain performance, does
   it transfer to SemEval-2014 restaurants, and does it forget the checkpoint's
   original TweetEval sentiment ability?

The comparison is deliberately confound-free. Conditions 1 and 2 use the same
frozen weights and differ only by the aspect template; condition 3 uses the
same template as condition 2, so the before/after change is fine-tuning rather
than a change of input format. The TF-IDF model is trained on the same
template inputs and supplies a classical in-domain floor. Full implementation
details are in `report/methodology.md`.

## 2. Data

| Dataset | Role | Train | Validation | Test | Classes |
|---|---|---|---|---|---|
| MAMS ATSA [25] | Main in-domain corpus | 11,186 terms | 1,332 terms | 1,336 terms | negative, neutral, positive |
| SemEval-2014 Task 4 restaurants [6] | Cross-corpus transfer | 3,693 terms | none | 1,134 terms | positive, negative, neutral, conflict |
| TweetEval sentiment [26] | Forgetting probe | 45,615 tweets | 2,000 tweets | 12,284 tweets | negative, neutral, positive |

MAMS is Apache-2.0 and redistributable. SemEval-2014 is MS-NC-NoReD: the XML
files stay local and are never redistributed. TweetEval is distributed under
the repository's MIT licence. All files are fetched from pinned revisions and
verified against committed SHA256 checksums before use.

The class distributions explain the metric choice. MAMS training terms are
45.1% neutral; TweetEval test tweets are 48.3% neutral. A majority-class
predictor therefore reaches 45-48% accuracy on both tasks, so accuracy alone
would flatter a model that ignores minority classes. Macro-F1 is the headline
metric throughout.

Preprocessing follows the checkpoint's model-card rule and is applied
identically to all three datasets. ATSA inputs are rendered as one sequence:

```text
<sentence> The sentiment towards <aspect> is
```

Condition 1 uses the sentence only. Condition 2 and condition 3 use the
template. TweetEval has no aspect term, so it is scored under condition 1 only.
SemEval `conflict` rows are excluded from every score because a three-label
model cannot emit that class; the four-label transfer model still trains on
all four labels and reports conflict as a separate diagnostic. The scored
SemEval test subset is therefore 1,120 terms.

## 3. Metrics and uncertainty

For each run we report accuracy, macro-F1, per-class precision/recall/F1, a
confusion matrix, and the stricter ATSA all-aspects-correct rate. The last
metric groups rows by sentence and asks whether every aspect in that sentence
is predicted correctly. It makes aspect blindness visible: condition 1 gives
every aspect of a sentence the same input, so a mixed-polarity sentence cannot
be fully correct.

Headline uncertainty is a percentile bootstrap interval over 1,000 resamples
[34]. The current runner resamples whole sentences rather than aspect rows,
because multiple aspects from one sentence are not independent. The intervals
stored in the October result rows were produced before that clustering change;
they are reported here as logged and should be regenerated for the final
camera-ready table.

## 4. Frozen-checkpoint and classical results

Table 1 reports the test-set results that currently exist. The TF-IDF row is
seed 0; seed 1 is identical at this scale and is not averaged twice.

| Dataset | Method | n | Accuracy | Macro-F1 | 95% CI | All-aspects-correct |
|---|---|---:|---:|---:|---|---:|
| MAMS | Condition 1: sentence only | 1,336 | 0.4850 | 0.4847 | [0.4582, 0.5143] | 0.0000 |
| MAMS | Condition 2: sentence + aspect | 1,336 | 0.4955 | 0.4982 | [0.4702, 0.5269] | 0.0240 |
| MAMS | TF-IDF + LR | 1,336 | 0.6482 | 0.6244 | [0.5962, 0.6521] | 0.3240 |
| SemEval-2014 | Condition 1: sentence only | 1,120 | 0.7982 | 0.7059 | [0.6746, 0.7346] | 0.7267 |
| SemEval-2014 | Condition 2: sentence + aspect | 1,120 | 0.7902 | 0.7002 | [0.6674, 0.7302] | 0.7150 |
| SemEval-2014 | TF-IDF + LR | 1,120 | 0.7098 | 0.4978 | [0.4626, 0.5307] | 0.6417 |

![Macro-F1 on the test split with 95% bootstrap intervals.](../fig/macro_f1.png)

**Template injection alone is weak.** On MAMS the template raises macro-F1
from 0.4847 to 0.4982 (+1.4 points), but the intervals overlap substantially.
On SemEval it moves the score from 0.7059 to 0.7002 (-0.6 points), which is
also inside the interval overlap. The data therefore do not support the claim
that appending an aspect phrase is enough to make a general sentiment model
aspect-aware.

**The supervised baseline is a demanding floor on MAMS.** TF-IDF + logistic
regression reaches 0.6244 macro-F1, 12.6 points above condition 2. Its
interval does not overlap either frozen interval. Any fine-tuned transformer
must clear this row to justify its training cost in-domain.

**The same baseline collapses on SemEval.** It reaches only 0.4978 macro-F1
despite 0.7098 accuracy, because it predicts positive for almost everything:
positive recall is 0.957 while neutral recall is 0.112. This is the clearest
illustration of why macro-F1 leads the analysis. The frozen transformer is
stronger on this corpus (0.7059 sentence-only), but its per-class profile is
still uneven.

**Accuracy hides the failure.** Figure 2 places accuracy beside macro-F1 for
each method. The SemEval TF-IDF row looks respectable by accuracy and is the
weakest by macro-F1; the frozen rows show the opposite pattern. A single
headline accuracy number would reverse the ranking.

![Accuracy versus macro-F1 by dataset and method.](../fig/accuracy_vs_macro_f1.png)

**Aspect blindness is structural.** On MAMS, condition 1 scores 0.0 on the
all-aspects-correct metric because every aspect of a sentence receives the same
prediction. Condition 2 reaches only 0.024. The baseline reaches 0.324, so even
a bag-of-words model with the same template resolves substantially more
mixed-polarity sentences. The gap is not a tuning artefact; it follows from
the input representation.

![Strict all-aspects-correct rate.](../fig/all_aspects_correct.png)

## 5. Per-class behaviour

| Dataset | Method | Negative F1 | Neutral F1 | Positive F1 |
|---|---|---:|---:|---:|
| MAMS | Condition 1 | 0.4743 | 0.4077 | 0.5720 |
| MAMS | Condition 2 | 0.5046 | 0.4240 | 0.5658 |
| MAMS | TF-IDF + LR | 0.6270 | 0.7265 | 0.5197 |
| SemEval-2014 | Condition 1 | 0.7146 | 0.5040 | 0.8990 |
| SemEval-2014 | Condition 2 | 0.7194 | 0.4884 | 0.8926 |
| SemEval-2014 | TF-IDF + LR | 0.4795 | 0.1897 | 0.8244 |

![Per-class F1 by dataset and method.](../fig/per_class_f1.png)

The frozen model's weakest class is neutral on both corpora. On MAMS its
neutral F1 is 0.4077-0.4240, while the in-domain linear model reaches 0.7265;
the transformer's positive and negative scores are more competitive. On
SemEval the pattern is different: positive F1 is high (0.89-0.90), but neutral
is only 0.49-0.50, and the linear model's neutral F1 falls to 0.1897. These
per-class differences are more informative than the headline alone and are the
reason the analysis does not treat cross-dataset macro-F1 as a like-for-like
leaderboard.

## 6. Significance and threats to validity

The frozen results support three conclusions. First, a strong general
sentiment checkpoint has weak and unstable aspect sensitivity: adding the
aspect phrase gives a small, interval-overlapping gain on MAMS and no gain on
SemEval. Second, in-domain supervision matters: the classical model is far
ahead of the frozen transformer on MAMS, so the fine-tuned condition 3 has a
high bar to clear. Third, the choice of metric changes the conclusion: the
SemEval baseline looks competent by accuracy and fails by macro-F1.

These conclusions are limited to one checkpoint, one template, and the
currently completed frozen/baseline rows. The intervals are descriptive, not a
formal significance test; the paired bootstrap in `src/eval/error_diff.py` is
the appropriate test once before and after dumps exist. Cross-corpus label
semantics also differ, especially for neutral, so transfer numbers should be
read as domain-shift evidence rather than a single ranking. The conflict class
is excluded from scoring by design; its diagnostic is reported separately for
the four-label model.

## 7. Pending experiments

The following rows are required before the abstract's bracketed placeholders
can be filled. They are not reported as results here.

| Experiment | Checkpoint | Expected output | Status |
|---|---|---|---|
| Condition 3 on MAMS, seeds 0-2 | MAMS fine-tuned | `results/after.jsonl`, dataset `mams` | Pending |
| Direct transfer to SemEval | MAMS fine-tuned | `results/after.jsonl`, dataset `semeval` | Pending |
| Adapted transfer to SemEval | Two-stage fine-tuned | `results/after.jsonl`, dataset `semeval` | Pending |
| Forgetting probe on TweetEval | MAMS fine-tuned | `results/after.jsonl`, dataset `tweeteval` | Pending |

The training and evaluation commands are in `README.md` sections 3-5. Once
these rows exist, `src.eval.figures` also writes `fig/finetune_transfer.png`,
which places the condition-3, direct-transfer and adapted-transfer bars beside
the frozen and TF-IDF references.

## 8. Reproducibility

The result logs are generated by the scripts in `src/eval/` and
`src/train/`, with data pinned by checksum and the checkpoint pinned to Hub
revision `3216a57` [37]. The figures and `fig/summary.csv` are generated with:

```bash
uv run python -m src.eval.figures
```

The figure step is deterministic given `results/before.jsonl` and
`results/baseline.jsonl`, plus `results/after.jsonl` for the fine-tune and
transfer figure. Because `results/` is gitignored, a fresh clone must
first re-fetch the data and rerun the frozen/baseline commands; committing the
two small aggregate logs would make the figure step directly reproducible.
