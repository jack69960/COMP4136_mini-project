# CONTEXT — glossary of resolved terms and locked decisions

Glossary only: what terms mean and which decisions are settled, no
implementation detail (that lives in `plan.md`; progress in `tasks.md`;
anything still open in `GAPS.md`). When a term or decision crystallises it
lands here; when a gap closes it leaves `GAPS.md`.

## Terms

- **Aspect term** — the word/phrase an opinion targets ("food", "service" in
  "great food, slow service"). One text can carry several.
- **ATSA** — Aspect Term Sentiment Analysis: predict the polarity of each
  explicit aspect term. This project is ATSA-only (no aspect categories).
- **Polarity** — a term's sentiment label: positive / neutral / negative.
  SemEval-2014 adds **conflict** (genuinely mixed feelings about one term);
  MAMS has no conflict class.
- **General sentiment model** — a model trained for one label per whole text
  (tweets), not per aspect term. This project's starting point.
- **Before / after** — the same checkpoint evaluated before vs after
  aspect-aware fine-tuning; "before" rows are the frozen, untouched model.
- **Forgetting** — whether aspect fine-tuning degrades the model's original
  general-sentiment ability, probed on TweetEval.
- **Transfer** — applying the MAMS-fine-tuned model to a different review
  corpus (SemEval-2014 restaurants) and measuring the drop.
- **Canary guard** — a pinned tokenizer marker that fails loudly if the wrong
  vocabulary is ever loaded (that failure would otherwise silently shift every
  token id and corrupt all numbers).
- **TF-IDF + LR baseline** — the plan-optional classical reference: TF-IDF
  features over the same condition-2 template inputs through logistic
  regression, same macro-F1 headline. Its rows go to `results/baseline.jsonl`
  keyed by `method: tfidf_lr` (+ seed), kept apart from condition rows.
- **Two-stage transfer** — the SemEval model: fine-tune on MAMS with a
  3-label head, then expand the head in place to 4 labels and train on
  SemEval train. The fourth (conflict) weight is initialised as the mean of
  the three learned rows — recorded decision, no RNG to seed.

## Datasets (plan.md 3.2)

- **MAMS ATSA** — main, in-domain restaurant reviews, 3 polarities,
  Apache-2.0 (redistributable). Neutral-heavy: majority ≈ 45%.
- **SemEval-2014 Task 4 restaurants** — transfer, different
  source/reviewers, 4 polarities incl. conflict; licence MS-NC-NoReD
  (academic, non-commercial, **no redistribution**).
- **TweetEval sentiment** — the checkpoint's own benchmark; forgetting probe.
  Test split 48.3% neutral, so a no-drop would be weak evidence.

## Locked protocol decisions

- **Checkpoint** — `cardiffnlp/twitter-roberta-base-sentiment-latest`;
  labels `0/1/2 -> neg/neu/pos` resolved from the checkpoint's `id2label`,
  never by array position.
- **Conditions** — 1: before, sentence only; 2: before, sentence + aspect via
  the injection template; 3: after, same template, fine-tuned on MAMS train,
  3 seeds.
- **Template injection** — `<sentence> The sentiment towards <aspect> is`
  appended as one sequence (not a token-pair input); conditions 2 and 3 share
  it, so the before/after comparison is confound-free.
- **Decision B (Oct 12)** — SemEval conflict rows are excluded from every
  score, before and after; training still fits all four labels through the
  two-stage model. Rationale: the frozen 3-label model cannot emit conflict
  and a 14-sample class moved the headline ~0.18.
- **Headline metric** — macro-F1, never accuracy: majority-class baselines
  already reach 45-48% on the neutral-heavy sets.
- **Preprocessing** — the checkpoint's model-card `preprocess()` applied
  identically to all three datasets.
- **Compute split** — local machine for inference sweeps; Colab free T4 for
  the TweetEval sweep and all fine-tuning (each seed its own session).
- **Test-set discipline** — tune on validation only; touch each test split
  once per experiment.

## Roles

- **Member A** — data pipeline, metrics, before-run scores, error analysis.
- **Member B** — tokenizer/template, training runs, transfer + forgetting.
  (Real names pending — plan.md 4.)
