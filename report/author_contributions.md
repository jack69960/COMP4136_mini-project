# Author Contributions

> **Draft status (24 Oct 2026).** Replace the bracketed names and confirm the
> final split with both members before submission. Completed and pending work
> are separated so the table does not claim experiments that have not run.

| Member | Completed work | Pending work |
|---|---|---|
| [Member 1 name] | Dataset acquisition, licence review and SHA256 pinning for MAMS, SemEval-2014 and TweetEval; ATSA XML loader and offset validation; split and label-distribution assertions; metrics module (accuracy, macro-F1, per-class scores, confusion matrix, bootstrap intervals, all-aspects-correct); frozen condition-1/condition-2 runs on MAMS and SemEval; abstract, background survey and experiments drafting. | Error taxonomy over paired before/after dumps; case-study review selection; final table and figure checks. |
| [Member 2 name] | Checkpoint tokenizer and preprocessing; aspect-template construction; canary-token vocabulary guard; MAMS fine-tuning script with epoch checkpoints and validation-based model selection; two-stage four-label transfer script; Colab runbook; case-study demo and methodology drafting. | Three MAMS seed runs; direct and adapted SemEval transfer; TweetEval forgetting sweep; after-side error analysis. |
| [Member 1 name] and [Member 2 name] | Protocol design and review; condition definitions and conflict policy; repository integration; data-policy review; report and presentation planning. | Final proofreading, slide preparation, timed rehearsal and submission. |

The repository history and the completed items in the project task list are the
record for this table. The split follows the working arrangement used
throughout: Member 1 owns data and evaluation, Member 2 owns tokenization,
training and transfer, and both members share protocol, writing and
presentation work.
