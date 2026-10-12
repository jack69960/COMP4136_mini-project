# GAPS — open items, blockers, missing results

The "what is missing / blocked / undecided" view. Phased work lives in
`tasks.md`; settled facts in `CONTEXT.md`. Update on every session: a gap
that closes leaves this file.

## Missing results rows (experiments not yet run)

- [ ] TweetEval test condition-1 before-sweep (12.3k rows) — Colab, bundled
  with the first training session (plan.md 3.3)
- [ ] Condition 3 after-rows: MAMS fine-tune, 3 seeds, evaluated on
  mams/semeval/tweeteval — the core experiment, 0% done
- [ ] SemEval after-rows (two-stage transfer model; Decision-B scoring)
- [ ] Forgetting comparison rows: TweetEval test before vs after, per seed
- [ ] TF-IDF + LR reference rows (plan-optional, only if time allows)
- [ ] Data-size curve rows (plan-optional: 100 / 1,000 / full, 2 seeds)

## Blocked externally

- [ ] Course report template not released — blocks report drafting
  Nov 12-16 (plan.md 9)
- [ ] Google Sheet group/topic registration — due Nov 6, 5:00 pm; confirm
  it was actually done
- [ ] Slide tooling not chosen (Beamer / PowerPoint / other)

## Open decisions (user-owned)

- [ ] Results-log format: JSONL proposal written in tasks.md Phase 2 —
  confirm or amend (bookkeeping only; reruns are cheap)
- [ ] Confirm scope of Decision B: applied consistently to Phase-3
  after-evals as well as the before-rows already in the log (stated
  assumption, Oct 12)
- [ ] Member names + role confirmation written into plan.md 4

## Local-only artifacts (loss risk)

- [ ] `results/before.jsonl` is gitignored and lives on one machine; every
  number is regenerable (~10 min) but back the file up to Drive once Drive
  exists
- [ ] Raw datasets are gitignored and re-fetched per `SHA256SUMS`; the
  SemEval XMLs must never leave members' machines (MS-NC-NoReD licence)

## Deferred (recorded, not dropped)

- [ ] How the 4th classifier weight is initialised — recorded when the
  training script lands (Phase 1 leftover, Phase 3 timing)
- [ ] TRL/LoRA LLM variant (plan.md 3.3 #5) — revisit only after core
  experiments answer the research questions
- [ ] SemEval laptops domain — optional transfer extension
- [ ] Error taxonomy labelling (~50 errors) and case-study review set —
  Phase 4 inputs, needs the after-model first
