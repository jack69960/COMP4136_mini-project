# Background Survey

> **Draft status (22 Oct 2026).** Literature review for the report. Citation
> numbers match the shared list in `report/references.md`. This file supersedes
> the earlier, shorter `report/background.md`; that draft is kept for history.

## 1. Scope: from text-level sentiment to aspect terms

Sentiment analysis is the computational study of opinions, sentiments,
attitudes and emotions expressed in text [1]. For most of its history the task
has been framed as document- or sentence-level classification: one polarity
per review, per tweet or per sentence. That framing is convenient and still
dominant in benchmark suites, but it discards the *target* of the opinion. In
"the food was excellent but the service was rude", any single label is wrong
about one of the two targets, no matter how good the classifier is.

Aspect-based sentiment analysis (ABSA) moves the unit of analysis from the text
to the aspect [6]. Its two core subtasks are aspect term extraction, which
finds the mentioned targets, and aspect term polarity classification, which
assigns positive, neutral or negative sentiment to each target; together they
form aspect term sentiment analysis (ATSA). Aspect category sentiment analysis
(ACSA) replaces explicit spans with predefined categories such as food or
service. This project is ATSA-only: the aspect is an explicit span of the
sentence, so it can be inserted into the model input directly rather than
inferred.

The distinction matters because ATSA is a multi-output problem at the sentence
level. A model must represent the sentence, the target, and the relation
between them. A sentence-level classifier has no explicit mechanism for the
third component: it pools the whole text into one vector and emits one label.
The resulting errors are not random. They concentrate in sentences whose
aspects carry different polarities, which is exactly the population that ATSA
datasets such as MAMS deliberately over-represent [25]. This structural gap,
rather than insufficient model capacity, is the starting point of the project.

## 2. Key milestones

### 2.1 Lexicons, feature engineering and the first supervised classifiers

The first generation of sentiment systems was lexicon-driven. Turney [2]
classified reviews without supervision by averaging the pointwise mutual
information between a review's phrases and the seed words "excellent" and
"poor". Pang, Lee and Vaithyanathan [3] framed the problem as supervised
classification and compared Naive Bayes, maximum entropy and support vector
machines over unigram and bigram features on movie reviews. Their finding that
simple n-gram models are competitive with more elaborate feature engineering
set the empirical tone for the field: lexical cues carry most of the signal,
and the hard cases are negation, contrast and world knowledge.

Hu and Liu [4] moved from review-level polarity to feature-level opinion
mining. They extracted frequent product features, associated opinion words
with them through a lexicon, and summarised pros and cons. This is the direct
ancestor of ATSA: the target is a product feature, and sentiment is predicted
per feature rather than per review. Ganu, Elhadad and Marian [5] showed on
Citysearch restaurant reviews that review text predicts star ratings better
than ratings alone; the Citysearch collection later became an ancestor of the
SemEval-2014 restaurant corpus [6]. The milestone of this period is that
data-driven sentiment became practical. Its limitations are equally clear:
lexicons are domain-bound, features are not target-conditioned in a learned
way, and evaluation is usually at review level, so mixed-polarity sentences
are invisible in the metrics.

### 2.2 SemEval-2014: ABSA becomes a shared task

SemEval-2014 Task 4 [6] turned ABSA into a benchmark. It defined four subtasks
across restaurant and laptop domains: aspect term extraction, aspect term
polarity, aspect category detection and aspect category polarity. The polarity
label set added *conflict* to positive, neutral and negative, for genuinely
mixed feelings about one term. The shared task established fixed splits, a
common annotation format and comparable evaluation, and it is still the
standard transfer target for ATSA.

The task also exposed the field's structural weaknesses. The restaurant
training set contains 3,693 annotated terms over 2,021 sentences, which is
small for training a high-capacity model. The four classes are imbalanced, and
`conflict` is rare (91 training terms and 14 test terms in the official
restaurant files; counted and pinned by the tests in this repository).
Sentences are not guaranteed to contain multiple aspects, so a model can score
well by learning sentence-level priors. The top systems of 2014 were
feature-based SVMs and maximum-entropy classifiers over lexical, syntactic and
lexicon features, which set a strong but domain-specific baseline. The
milestone is comparability; the limitation is that a static, small,
single-domain benchmark rewards in-domain feature engineering more than
aspectual reasoning.

### 2.3 Neural aspect-conditioned models

Neural networks shifted the field from features to learned representations.
Socher et al. [7] introduced the Recursive Neural Tensor Network over a
sentiment treebank, showing that compositional structure can be learned rather
than engineered. For ATSA the key architectural idea arrived with
aspect-conditioned attention. Wang et al. [8] combined an LSTM with
aspect-level attention (ATAE-LSTM), so that the sentence representation is
re-weighted according to the target. Tang et al. [9] used an external memory
network, Chen et al. [10] added recurrent attention over memory, and Ma et al.
[11] modelled the sentence and the target interactively. Li et al. [12]
replaced recurrent encoders with a transformation network that converts the
target representation into a target-specific sentence representation, and Song
et al. [13] proposed an attentional encoder network with a target-sensitive
output layer.

The milestone is that the target became a first-class input rather than a
post-hoc filter. The limitations are characteristic of pre-trained-model-era
work. These models are data-hungry and were trained on a few thousand terms;
they rely on recurrent or shallow attention stacks; they are sensitive to
attention supervision and to the choice of target representation; and they are
evaluated almost exclusively in-domain. Their gains over well-tuned feature
baselines on SemEval were real but modest, and they transferred poorly to new
domains or new label distributions. The neutral class remained the hardest,
because "no opinion expressed" is semantically different from "mixed" or
"weak" sentiment and is easily absorbed into a neighbouring class.

### 2.4 Pretrained language models and aspect injection

The Transformer [14] and masked language model pretraining changed the
baseline. BERT [15] and RoBERTa [16] provide contextual representations that
already encode syntax, negation and long-range dependencies; fine-tuning them
on ATSA became the default strong method, and DeBERTa [36] pushed the same
recipe further with disentangled attention. The open question became how to
inject the aspect into a pretrained encoder.

Two families emerged. The first treats sentence and aspect as a sentence pair
or constructs an auxiliary sentence, so that the encoder can attend across the
two segments; Sun et al. [17] showed that this simple reformulation gives
large gains over sentence-only fine-tuning. The second concatenates the
sentence and a natural-language instruction into a single sequence, which
keeps the input close to the pretraining distribution. Domain-adaptive
pretraining [18] and coarse-to-fine task transfer [19] add another axis:
continue pretraining or transfer from related tasks before fitting the target
labels. Span-based formulations [20] predict sentiment over the opinion span
rather than pooling a fixed representation.

The milestone is that pretrained encoders plus a lightweight task head became
the state of the art on SemEval-style benchmarks [35]. The limitations are the
ones this project probes. First, results are sensitive to input format, and
papers rarely isolate that variable: a before/after comparison that changes
both the input format and the weights is confounded. Second, full fine-tuning
is expensive relative to a linear baseline and can overwrite general-domain
ability, a risk seldom quantified in ABSA papers. Third, benchmark scores are
computed on small, domain-specific test sets with skewed classes, so accuracy
and macro-F1 can tell different stories. Finally, large pretrained models can
have seen benchmark-adjacent data during pretraining, which makes
contamination checks part of the methodology rather than an afterthought.

### 2.5 Generative, instruction-tuned and LLM approaches

The most recent shift is from discriminative classification to generation.
Zhang et al. [21] recast ABSA as a generation task (GAS), producing the
aspect-sentiment pairs as a sequence; Yan et al. [22] proposed a unified
generative framework covering multiple ABSA subtasks. Instruction-tuned models
such as InstructABSA [23] formulate ATSA as an instruction-following problem
and report strong few-shot and full-data results. General-purpose chat models
have also been evaluated as sentiment analysers [24], with the recurring
finding that they are competitive in zero-shot settings but sensitive to
prompt wording, label order, output parsing and domain.

The strengths are real: a single generative model can handle extraction,
classification and implicit aspects, and it can be adapted with few examples.
The limitations matter for a reproducibility-focused study. Inference is
expensive; outputs can be invalid or unparseable; prompting choices are
hyperparameters that are rarely ablated; proprietary models change silently;
and contamination is hard to rule out. On imbalanced ATSA test sets, a
generative model can also appear strong on accuracy while losing the rare
classes, so the same metric discipline is required. Current benchmark rankings
are therefore a mixture of fine-tuned encoders and instruction-tuned or
prompted LLMs, with the winner depending on the dataset, the label policy and
the evaluation script [35].

### 2.6 Benchmarks and the metric problem

Three datasets anchor this project. SemEval-2014 restaurants [6] supplies the
canonical ATSA transfer target and the rare `conflict` class. MAMS [25] was
built to remove the sentence-prior shortcut: every sentence contains at least
two aspect terms with different polarities, and the label set is exactly
positive, neutral and negative. Its neutral class means "the aspect is
mentioned with no opinion expressed", not the tweet model's "no sentiment",
and it is 45.1% of the training terms. TweetEval sentiment [26] is the
benchmark on which the base checkpoint was tuned; its test split is 12,284
tweets and 48.3% neutral. TimeLMs [27] provides the checkpoint's provenance and
a published reference point (73.7 on the TweetEval sentiment test set for the
2021 model).

These datasets make the metric choice part of the research design. A
majority-class predictor reaches roughly 45-48% accuracy on MAMS and TweetEval,
so accuracy can reward a model that ignores the minority classes entirely.
Macro-F1 weights each class equally and exposes that failure, which is why it
is the headline metric here. Two further protocol issues follow from the data.
SemEval `conflict` is too rare to estimate reliably (14 test terms) and cannot
be emitted by a three-label model at all, so including it in a before/after
comparison makes the headline unstable; the project excludes it from scoring
while still training on it in the transfer stage. And because TweetEval is the
checkpoint's own tuning distribution, its test split must be verified as
held out before it can serve as a forgetting probe; the benchmark publishes
test-set scores, which is the evidence recorded in the project plan.

## 3. Transfer and catastrophic forgetting

Cross-domain sentiment classification has been studied since the lexicon era.
Blitzer et al. [28] showed that features transfer unevenly across domains and
that pivot features plus structural correspondence learning can recover much of
the loss. Domain-adaptive pretraining [18] and coarse-to-fine transfer [19]
are the pretrained-model equivalents: adapt the representation to the target
domain before fitting the task head. ATSA transfer is harder than
sentence-level transfer because the label semantics also shift. MAMS neutral
is "no opinion", SemEval neutral is closer to "neither positive nor negative",
and SemEval adds conflict. A model can therefore lose macro-F1 on transfer
without its underlying sentiment ability changing at all.

The second risk is forgetting. Sequential training of neural networks
overwrites earlier knowledge, a phenomenon documented since McCloskey and
Cohen [29] and analysed empirically by Goodfellow et al. [30]. Kirkpatrick et
al. [31] proposed elastic weight consolidation to protect important weights,
and parameter-efficient adaptation methods such as adapters [32] and LoRA [33]
reduce the number of weights that move. In practice, full fine-tuning of a
pretrained encoder on a small target dataset is exactly the setting in which
forgetting is most likely: the learning rate is small, but every weight is
updated for several epochs on a narrow distribution.

The gap in the literature is the joint measurement. ABSA papers report
in-domain and occasionally cross-domain scores, but rarely ask what the
fine-tuned model forgot about its original task. General-sentiment papers
report their home benchmark, but rarely ask how the model behaves on
aspect-level targets. This project puts the same checkpoint through both
tests, so the benefit of aspect-aware fine-tuning and its cost are read from
one experimental matrix rather than from separate papers with different
models, splits and metrics.

## 4. Synthesis: limitations of existing work and the design response

| Limitation | Representative work | Consequence | Response in this project |
|---|---|---|---|
| One label per text; the target is not represented | [1], [3], [7] | Mixed-polarity sentences are structurally unreachable | Conditions 1 vs 2 on identical splits; all-aspects-correct rate |
| Aspect conditioning is learned from a few thousand terms | [8]-[13] | In-domain gains, brittle transfer, neutral-class confusion | Frozen vs fine-tuned comparison; SemEval transfer arm |
| Input format and weights change together | [17]-[20] | Before/after gains are confounded | Conditions 2 and 3 share the exact template and preprocessing |
| Accuracy hides minority-class failure | [6], [25], [26] | A majority-class model looks competent | Macro-F1 leads every table; per-class scores and confusion matrices |
| `conflict` is rare and model-dependent | [6] | 14 test terms can move macro-F1 by ~0.18 | Conflict excluded from scoring; trained and reported as a diagnostic |
| Neutral means different things across corpora | [25], [26] | Cross-dataset comparisons are not like-for-like | Label semantics stated explicitly; per-class analysis |
| Forgetting is not measured in ABSA | ABSA literature; [29]-[33] | Deployment cost of fine-tuning is unknown | TweetEval before/after sweep on the same checkpoint |
| Deep models are compared mainly to each other | [13], [17] | The cost of the transformer is not justified | TF-IDF + logistic-regression floor on identical inputs |
| Hub revisions and raw files drift | — | Numbers cannot be regenerated | Pinned revisions, SHA-256 pins, code SHA in every result row |
| LLM results are prompt- and version-sensitive | [23], [24] | Hard to reproduce or to attribute | Fixed small encoder and a locked protocol; LLM variant deferred |

## 5. Positioning and contribution

This project does not propose a new architecture. It implements three existing
methods under one protocol: frozen inference with a general sentiment
checkpoint, full fine-tuning of that checkpoint for ATSA, and two-stage
transfer with an expanded classifier head. A TF-IDF plus logistic-regression
model provides the classical reference. The contribution is the measurement
design:

1. **A confound-free before/after comparison.** Conditions 2 and 3 differ only
   in the weights, because both use the same template, preprocessing,
   tokenizer and splits. Condition 1 isolates the value of the aspect signal
   itself.
2. **Three evaluation axes on one checkpoint.** In-domain MAMS performance,
   transfer to SemEval-2014 restaurants (direct and adapted), and forgetting on
   TweetEval are reported from the same base model.
3. **A demanding classical floor.** The TF-IDF baseline is scored with the same
   template and headline metric, so the transformer's cost has to be earned
   against a reproducible reference rather than assumed.
4. **Uncertainty and a stricter sentence-level metric.** Sentence-clustered
   bootstrap intervals account for multiple aspects sharing a sentence, and the
   all-aspects-correct rate captures whether a model resolves a whole sentence
   rather than scoring isolated terms.
5. **Error analysis and a case study.** Per-row dumps support a
   fixed/persisting/newly-introduced error taxonomy, and an aspect-level demo
   turns the numbers into inspectable verdicts.
6. **Reproducibility as part of the method.** Pinned Hub revisions, checksummed
   data, a tokenizer canary, result rows carrying the code SHA and model
   revision, and a Colab runbook make every number regenerable.

The scope is deliberately narrow. The study uses one English checkpoint, one
template, three seeds and restaurant reviews; it does not attempt a new
attention mechanism, a large-scale hyperparameter search or an LLM variant.
Those choices limit the generality of the conclusions but strengthen the
internal validity of the comparison, which is the question the project set out
to answer.

## 6. What the survey implies for the experiments

Three hypotheses follow from the literature and are tested directly in the
methodology. First, if the frozen model is aspect-blind, condition 1 should be
at or near zero on MAMS's all-aspects-correct rate, and condition 2 should
improve it only marginally, because an instruction cannot supply information
the weights were never trained to use. Second, if ATSA is largely a lexical
target-plus-context problem, a TF-IDF model on the same template should be
competitive with the frozen transformer in-domain even though it has no
pretraining. Third, if full fine-tuning on a narrow corpus induces forgetting,
TweetEval performance should drop after MAMS training, and the drop should be
read against the 48.3% neutral composition of that test set. The preliminary
results in `report/abstract.md` already support the first two; the third
requires the seeded runs that the methodology specifies.
