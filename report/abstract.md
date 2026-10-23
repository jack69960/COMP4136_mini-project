# Abstract

> **Draft status (22 Oct 2026).** The before-condition and classical-baseline
> numbers below come from `results/before.jsonl` and `results/baseline.jsonl`
> and are reproducible with the commands in `README.md`. The three seeded
> fine-tunes, the transfer arms and the forgetting sweep are instrumented but
> have not been run yet; the bracketed placeholders mark the numbers to insert
> when `results/after.jsonl` is populated. Everything outside brackets is
> supported by a result row on disk.

General sentiment classifiers assign one polarity label to an entire text, but
opinions are directed at individual aspect terms: a restaurant review can
praise the food, condemn the service and shrug at the price in a single
sentence. This project asks how well a strong general tweet-sentiment model
handles aspect-level sentiment out of the box, how much aspect-aware
fine-tuning improves it, and what that improvement costs in transfer to a
different review corpus and in retention of the model's original ability. We
study `cardiffnlp/twitter-roberta-base-sentiment-latest`, a RoBERTa-base
checkpoint trained on TweetEval sentiment, and evaluate it under three locked
conditions on MAMS aspect-term data: sentence-only input, sentence plus an
injected aspect template ("*sentence* The sentiment towards *aspect* is"), and
the same template after fine-tuning on the MAMS training split with three
seeds. The fine-tuned model is then scored directly on SemEval-2014
restaurants, adapted to that corpus through a two-stage four-label head, and
probed on TweetEval to measure forgetting. A TF-IDF plus logistic-regression
model on identical template inputs supplies a classical floor. Macro-F1 is the
headline metric, with sentence-clustered bootstrap intervals, because the
MAMS and TweetEval test sets are 45-48% neutral and accuracy would flatter
every row.

Preliminary results show that aspect blindness is structural rather than a
tuning artefact. On MAMS test (1,336 aspect terms) the frozen model scores
0.4847 macro-F1 sentence-only and 0.4982 with the template, a small gain whose
confidence intervals overlap; the TF-IDF baseline, trained in-domain on the
same template inputs, reaches 0.6244, 12.6 points above the frozen model and
its confidence interval does not overlap either frozen interval. The
stricter all-aspects-correct rate is 0.0 for sentence-only input, 0.024 for the
frozen template condition and 0.324 for the linear model, confirming that a
single sentence representation cannot resolve MAMS's deliberately mixed
polarities. On SemEval-2014 restaurants (1,120 scored terms) the frozen model
is stronger (0.7059 sentence-only, 0.7002 with the template) but far from
balanced across classes, while the linear model collapses to 0.4978 despite
71.0% accuracy, illustrating why macro-F1 leads the analysis. Aspect-aware
fine-tuning raises MAMS macro-F1 to [AFTER-MAMS, mean and range over seeds 0-2]
and the adapted transfer model reaches [TRANSFER-SEMEVAL], while the direct
MAMS-to-SemEval model scores [DIRECT-TRANSFER-SEMEVAL]. TweetEval macro-F1
moves from 0.7238 before fine-tuning to [FORGETTING-TWEETEVAL] after, a
[DELTA] change that bounds the forgetting cost.

We conclude that a general sentiment checkpoint has weak, unreliable aspect
sensitivity; that an English template alone is not enough to fix it; and that
a tuned bag-of-words model is a demanding floor that any fine-tuning gain must
clear. The contribution is not a new architecture but a confound-free,
reproducible measurement of aspect awareness, cross-corpus transfer and
forgetting on one checkpoint, together with an error-analysis and case-study
pipeline. The findings qualify the common assumption that aspect-aware
fine-tuning is uniformly beneficial: its benefit, its transfer and its cost
have to be measured together.

---

### Placeholders to fill before submission

Replace each bracket with the corresponding row from `results/after.jsonl`
(`README.md` sections 4-5 give the commands):

| Placeholder | Result row |
|---|---|
| `[AFTER-MAMS, mean and range over seeds 0-2]` | condition 3, dataset `mams`, split `test`, seeds 0/1/2 |
| `[DIRECT-TRANSFER-SEMEVAL]` | condition 3, dataset `semeval`, checkpoint `mams-seed*` |
| `[TRANSFER-SEMEVAL]` | condition 3, dataset `semeval`, checkpoint `transfer-seed*` |
| `[FORGETTING-TWEETEVAL]` | condition 3, dataset `tweeteval`, checkpoint `mams-seed*` |
| `[DELTA]` | after minus 0.7238, per seed |

If the three seeds disagree materially, report the mean and the range rather
than a single seed: the protocol pre-commits to three seeds precisely so that
the headline is not a lucky run.
