# Background (working draft)

> Draft for the shared report. Port into the released course template when it
> lands (blocked item, GAPS.md). A = sections 1-3, B = sections 4-5.
> Citations verified from source on Oct 13.

## 1. Motivation: opinions are aspect-level

Sentiment analysis usually assigns one polarity label to a whole text. Real
opinions are rarely so tidy: a single restaurant review can praise the food,
damn the service, and shrug at the prices in one sentence. Aspect-based
sentiment analysis (ABSA) re-states the task at the level of the *aspect
term* -- the word or phrase the opinion targets ("food", "service") -- and
this project works on its polarity subtask, aspect term sentiment analysis
(ATSA): given the sentence with its aspect terms marked, predict the polarity
of each term. One sentence therefore carries several predictions.

General-purpose sentiment models -- including the tweet-trained checkpoint
this project starts from -- output exactly one label per text. They are
aspect-blind by construction: nothing in the input says which part of the
sentence the verdict is about. The project's three questions follow
directly: how bad is that blindness out of the box, how much does
aspect-aware fine-tuning help, and what does it cost the model's original
ability.

## 2. Datasets

Three datasets, three jobs.

**MAMS** (Multi-Aspect Multi-Sentiment; Jiang et al., 2019) is the main
in-domain set. Every one of its restaurant-review sentences contains at
least two aspect terms with *different* polarities, which rules out the
degenerate case where aspect-level sentiment collapses into one label per
sentence. That design choice drives one of this project's findings (Sec. 5):
with a sentence-only input, a model cannot distinguish aspects at all, so any
sentence whose aspects carry mixed polarities is unreachable by
construction. Three polarities: positive / neutral / negative.

**SemEval-2014 Task 4** (Pontiki et al., 2014) supplies the transfer test.
The restaurants data follows the task's aspect-term-polarity format and adds
a fourth polarity, *conflict*, for genuinely mixed sentiment about one term
("the fajitas were great to taste, but not to see"). The corpus itself
descends from the Citysearch restaurant-review collection of Ganu et al.
(2009), so the transfer question is not hypothetical: different reviewers,
different annotation round, different collection process from MAMS. The
licence is restrictive (META-SHARE MS-NC-NoReD); the data is used locally and
never redistributed.

**TweetEval** (Barbieri et al., 2020) is the benchmark on which our base
checkpoint was itself evaluated -- it is the model's home turf, which is what
makes it a forgetting probe: after aspect fine-tuning, re-running it asks
whether the model has overwritten what it knew. Its sentiment test split is
neutral-heavy (48.3%), so, as in MAMS (45.1% neutral), a no-drop or
marginal-drop result is weak evidence and headline numbers are read with
that in mind.

## 3. Classical baselines

The SemEval-2014 task itself was dominated by feature-based systems -- SVMs
and MaxEnt classifiers over bag-of-words and shallow features (Pontiki et
al., 2014) -- and the restaurant corpus traces back to a bag-of-words
classification pipeline (Ganu et al., 2009). The modern minimal reference for
a task like ours is TF-IDF features plus logistic regression: a linear
classifier that scores each class as a weighted sum of term weights (with a
softmax), trained by minimizing cross-entropy. It is cheap, deterministic
given a seed, needs no pretraining, and it captures exactly the hypothesis a
critic should check first -- that the aspect term sitting near sentiment
words is most of the signal. Our measured baseline (Sec. 5) confirms that
hypothesis is strong on MAMS, which is precisely why the transformer's
advantage must be argued from numbers and not assumed.

## 4. Method: before/after on a frozen general model

The base checkpoint is `cardiffnlp/twitter-roberta-base-sentiment-latest`, a
RoBERTa-base model continually pretrained on tweets following the recipe of
Loureiro et al. (2022), with the three-polarity mapping given by the model
card (`0/1/2 -> negative/neutral/positive`, resolved from the checkpoint's
`id2label`, never by array position) and a fixed preprocessing rule applied
identically to all three datasets.

Aspect-awareness is injected as an English instruction appended to the
sentence -- "<sentence> The sentiment towards <aspect> is" -- fed as a single
sequence, matching the model's single-text training distribution rather than
RoBERTa's token-pair convention. Three conditions share this format:

1. *before, sentence only*: the frozen model sees the sentence; no aspect
   signal is available (the null condition).
2. *before, sentence + aspect*: the frozen model sees the template, although
   it was never trained for it.
3. *after*: the same template, after fine-tuning on the MAMS train split
   (Hugging Face Trainer; three seeds, one run per seed, epoch checkpoints;
   validation only for tuning, each test split touched once).

Because conditions 2 and 3 share the exact input format, the before/after
comparison is confound-free; because conditions 1 and 2 differ only by the
aspect signal, the pair measures aspect-sensitivity directly.

Two protocol decisions complete the setup. First, the headline metric is
macro-F1, never accuracy: the neutral-heavy sets let a majority-class
baseline reach 45-48% accuracy on both tasks, so accuracy would flatter every
row in the tables. Second, SemEval `conflict` rows are excluded from scoring
(decision B, recorded Oct 12): a 3-label model cannot emit `conflict` at all,
and a 14-row class moved the frozen model's headline by ~0.18 while breaking
comparability with MAMS. Training is untouched by this: the transfer model is
two-stage -- fine-tune on MAMS with 3 labels, then expand the classifier head
to 4 labels (fourth weight initialised as the mean of the three learned rows,
recorded per plan) and train on the SemEval train split including conflict.

## 5. Status and measured numbers (as of Oct 13)

Before-condition rows are final (frozen checkpoint, local sweeps, bootstrap
CIs from 1,000 resamples):

| dataset | split | cond 1 macro-F1 | cond 2 macro-F1 |
|---|---|---|---|
| MAMS | test | 0.4847 | 0.4982 |
| SemEval-2014 restaurants | test | 0.7059 | 0.7002 |
| TweetEval sentiment | test | pending (Colab sweep) | n/a (forgetting uses cond 1) |

Two readings worth carrying into the analysis section:

- The template helps on MAMS (+1.4 points macro-F1) and is neutral on
  SemEval: the frozen model has some aspect sensitivity, but weak, and
  in-domain (MAMS) it needs it most.
- On the stricter "all aspects in a sentence correct" rate, condition 1
  scores exactly 0.0 on MAMS: the sentence-only input repeats the same text
  for every aspect of a sentence, so MAMS's mixed-polarity sentences are
  structurally unreachable; condition 2 already scores 0.024 > 0. The gap is
  a property of the task design, not a tuning artefact, and is the clearest
  motivation for aspect-aware input in the whole project.
- The TF-IDF + logistic-reference (fixed defaults, seeds 0/1) scores
  0.6244 macro-F1 on MAMS and 0.4978 on SemEval: a linear bag-of-words
  baseline beats the *frozen* transformer by 12.6 points on MAMS. The
  fine-tuned model's number must clear that bar to claim the transformer
  approach earns its cost.

Fill in after the Colab seed runs: condition-3 rows per seed, the forgetting
comparison, and the two-stage transfer results.

## References (IEEE)

[1] M. Pontiki, D. Galanis, J. Pavlopoulos, H. Papageorgiou,
I. Androutsopoulos, and S. Manandhar, "SemEval-2014 Task 4: Aspect Based
Sentiment Analysis," in *Proc. 8th Int. Workshop on Semantic Evaluation
(SemEval)*, Dublin, Ireland, 2014, pp. 27-35. [Online]. Available:
https://aclanthology.org/S14-2004/

[2] Q. Jiang, L. Chen, R. Xu, X. Ao, and M. Yang, "A Challenge Dataset and
Effective Models for Aspect-Based Sentiment Analysis," in *Proc. 2019 Conf.
Empirical Methods in Natural Language Processing and 9th Int. Joint Conf.
Natural Language Processing (EMNLP-IJCNLP)*, Hong Kong, 2019, pp. 6280-6285.
[Online]. Available: https://aclanthology.org/D19-1654/

[3] F. Barbieri, J. Camacho-Collados, L. Espinosa Anke, and L. Neves,
"TweetEval: Unified Benchmark and Comparative Evaluation for Tweet
Classification," in *Findings of EMNLP*, 2020. [Online]. Available:
https://aclanthology.org/2020.findings-emnlp.148/

[4] D. Loureiro, F. Barbieri, L. Neves, L. Espinosa Anke, and
J. Camacho-Collados, "TimeLMs: Diachronic Language Models from Twitter," in
*Proc. 60th Annu. Meeting Assoc. Comput. Linguistics: System Demonstrations*,
2022, pp. 251-260. [Online]. Available: https://aclanthology.org/2022.acl-demo.25/

[5] G. Ganu, Y. Kakodkar, and A. Marian, "Improving the quality of
predictions using textual information in online user reviews," in *Proc.
WebDB*, 2009.

[6] CardifNLP, "twitter-roberta-base-sentiment-latest," Hugging Face model
card, 2022. [Online]. Available:
https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest
