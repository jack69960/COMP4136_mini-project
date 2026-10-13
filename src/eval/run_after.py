"""Run condition 3 (after fine-tuning) over a dataset split; append JSONL rows.

The predictor loads a fine-tuned checkpoint dir. MAMS/SemEval use the same
template injection as condition 2 (plan.md 3.3), so the before/after comparison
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
from src.eval.before import condition1_text, condition2_text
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
    golds, preds, report, ci = score_split(rows, TEXT_FOR_DATASET[args.dataset], predictor)
    row = build_row(3, args.dataset, split, len(rows), report, seed=args.seed)
    row["checkpoint"] = args.checkpoint
    row.update(extra_row_fields(args.dataset, rows, golds, preds, ci))
    merge_rows(RESULTS / "after.jsonl", [row])
    print(f"  cond3 acc={row['accuracy']} macro_f1={row['macro_f1']} ci={row['ci_macro_f1']}")


if __name__ == "__main__":
    main()
