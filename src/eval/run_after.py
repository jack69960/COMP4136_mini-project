"""Run condition 3 (after fine-tuning) over a dataset split; append JSONL rows.

The predictor loads a fine-tuned checkpoint dir. MAMS/SemEval use the same
template injection as condition 2, so the before/after comparison
stays confound-free; tweeteval (the forgetting sweep) uses the condition-1
sentence-only input, matching its before-row.

Usage: uv run python -m src.eval.run_after results/checkpoints/mams-seed0 --seed 0 mams
Writes to results/after.jsonl (gitignored), one row per (seed, dataset, split).
"""

import argparse
import re
from collections.abc import Callable
from typing import Any

from src.data.atsa import AtsaRow
from src.eval.before import condition1_text, condition2_text, run_condition
from src.eval.predictor import TorchPredictor
from src.eval.run_before import (
    RESULTS,
    build_row,
    dataset_split,
    extra_row_fields,
    merge_rows,
    score_split,
)

# tweeteval rows have no aspect term: the forgetting sweep mirrors condition 1
TEXT_FOR_DATASET: dict[str, Callable[[AtsaRow], str]] = {
    "mams": condition2_text,
    "semeval": condition2_text,
    "tweeteval": condition1_text,
}


def conflict_diagnostic(rows: list[AtsaRow], text_fn: Callable[[AtsaRow], str], predictor: Any) -> dict:
    """Precision/recall for conflict on the rows excluded from the headline score."""
    golds, preds = run_condition(rows, text_fn, predictor)
    tp = sum(1 for gold, pred in zip(golds, preds) if gold == "conflict" and pred == "conflict")
    fp = sum(1 for gold, pred in zip(golds, preds) if gold != "conflict" and pred == "conflict")
    fn = sum(1 for gold, pred in zip(golds, preds) if gold == "conflict" and pred != "conflict")
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "gold": tp + fn,
        "predicted": tp + fp,
        "tp": tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="fine-tuned checkpoint dir (or hub id)")
    parser.add_argument("dataset", choices=["mams", "semeval", "tweeteval"])
    parser.add_argument("--split", default=None, help="default: test")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="seed of the fine-tune; default: derived from a 'seed<N>' checkpoint dir suffix",
    )
    parser.add_argument("--limit", type=int, default=None, help="cap rows for smoke runs")
    args = parser.parse_args(argv)
    if args.seed is None:
        # mams-seed2/ -> 2: a typo'd --seed must never mislabel a results row
        match = re.search(r"seed(\d+)$", args.checkpoint.rstrip("/"))
        if match is None:
            parser.error(f"cannot derive seed from {args.checkpoint!r}; pass --seed explicitly")
        args.seed = int(match.group(1))
    return args


def main(argv: list[str] | None = None, predictor_factory: Callable[[], Any] | None = None) -> None:
    args = parse_args(argv)
    factory = predictor_factory or (lambda: TorchPredictor(checkpoint=args.checkpoint))
    split = args.split or "test"
    rows, split = dataset_split(args.dataset, split)
    if args.limit:
        rows = rows[: args.limit]
    predictor = factory()
    print(f"{args.dataset}/{split}: {len(rows)} rows from {args.checkpoint} (seed {args.seed}) on {predictor.device}")
    RESULTS.mkdir(exist_ok=True)
    text_fn = TEXT_FOR_DATASET[args.dataset]
    golds, preds, report, ci = score_split(rows, text_fn, predictor)
    row = build_row(3, args.dataset, split, len(rows), report, seed=args.seed)
    if args.dataset == "semeval":
        row["method"] = (
            "adapted_transfer" if "conflict" in getattr(predictor, "labels", ()) else "direct_transfer"
        )
    else:
        row["method"] = "condition3"
    row["checkpoint"] = args.checkpoint
    row.update(extra_row_fields(args.dataset, rows, golds, preds, ci))
    if args.dataset == "semeval" and split == "test" and not args.limit and "conflict" in getattr(predictor, "labels", ()):
        full_rows, _ = dataset_split("semeval", split, include_conflict=True)
        row["conflict_diagnostic"] = conflict_diagnostic(full_rows, text_fn, predictor)
    if args.limit:
        row["limit"] = args.limit
    merge_rows(RESULTS / "after.jsonl", [row])
    print(f"  cond3 acc={row['accuracy']} macro_f1={row['macro_f1']} ci={row['ci_macro_f1']}")


if __name__ == "__main__":
    main()
