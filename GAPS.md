# GAPS — open items, blockers, missing results

The "what is missing / blocked / undecided" view. Phased work lives in
`tasks.md`; settled facts in `CONTEXT.md`. Update on every session: a gap
that closes leaves this file.

## Missing results rows (experiments not yet run)

- [x] TF-IDF + LR reference rows (plan-optional) — mams 0.6244 / semeval 0.4978, seeds 0-1, in `results/baseline.jsonl` (Oct 13)
- [ ] TweetEval test condition-1 before-sweep (12.3k rows) — Colab, bundled
  with the first training session (plan.md 3.3)
- [ ] Condition 3 after-rows: MAMS fine-tune, 3 seeds, evaluated on
  mams/semeval/tweeteval — the core experiment, 0% done; script landed
  (`src/train/train_mams.py` + `src/eval/run_after.py`, TDD), smoke passed
  locally; Colab runbook ready (`notebooks/colab_phase2.ipynb`: verified
  fetch + checksum pins, per-seed cells, Drive snapshots); runs are
  Colab-session work
- [ ] SemEval after-rows (two-stage transfer model; Decision-B scoring)
- [ ] Forgetting comparison rows: TweetEval test before vs after, per seed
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
- [x] Confirm scope of Decision B: applied consistently to Phase-3
  after-evals as well as the before-rows already in the log (Oct 12)
- [ ] Member names + role confirmation written into plan.md 4

## Local-only artifacts (loss risk)

- [ ] `results/before.jsonl` is gitignored and lives on one machine; every
  number is regenerable (~10 min) but back the file up to Drive once Drive
  exists
- [ ] Raw datasets are gitignored and re-fetched per `SHA256SUMS`; the
  SemEval XMLs must never leave members' machines (MS-NC-NoReD licence)

## Deferred (recorded, not dropped)

- [x] How the 4th classifier weight is initialised — recorded Oct 13:
  `src/train/train_transfer.py` keeps the three learned rows and appends the
  conflict row with a `"mean"` init (mean of the learned rows, no RNG);
  `"zeros"` and seeded `"random"` available
- [ ] TRL/LoRA LLM variant (plan.md 3.3 #5) — revisit only after core
  experiments answer the research questions
- [x] Error taxonomy tooling — `src/eval/dump_run.py` + `src/eval/error_diff.py` (fixed/persisting/newly_introduced, key-checked) landed Oct 13; labelling the ~50 errors and picking the final case reviews still need the after-rows
- [ ] SemEval laptops domain — optional transfer extension
- [x] Error taxonomy tooling — `src/eval/dump_run.py` + `src/eval/error_diff.py` (fixed/persisting/newly_introduced, key-checked) landed Oct 13; labelling the ~50 errors and picking the final case reviews still need the after-rows
- [ ] SemEval laptops domain — optional transfer extension
- [ ] Case-study file licence: committed example (`report/case_study.jsonl`) is MAMS-sourced on purpose — SemEval text is MS-NC-NoReD and must stay out of the public repo; Phase-4 SemEval-derived cases stay local-only
