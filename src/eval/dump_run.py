"""Dump per-row predictions for error analysis.

Summary rows lose the per-row detail the confusion matrices and the
fixed/persisting/newly-introduced error taxonomy need. One record per
(row, prediction): run identity, sentence_id (the all-aspects grouping key),
text, term, gold, pred, ok.

Usage: uv run python -m src.eval.dump_run before:mams mams --condition 2
       uv run python -m src.eval.dump_run after:mams-seed0 mams --checkpoint results/checkpoints/mams-seed0 --condition 2
Writes results/dump.jsonl (gitignored).
"""

import argparse
import json
from collections.abc import Callable
from typing import Any

from src.data.atsa import AtsaRow
from src.data.tokenize import CHECKPOINT
from src.eval.before import condition1_text, condition2_text, run_condition
from src.eval.predictor import TorchPredictor
from src.eval.run_before import RESULTS, dataset_split

CONDITION_TEXTS: dict[int, Callable[[AtsaRow], str]] = {1: condition1_text, 2: condition2_text}


def dump_rows(
    rows: list[AtsaRow],
    preds: list[str],
    text_fn: Callable[[AtsaRow], str],
    identity: str,
    meta: dict | None = None,
) -> list[dict]:
    """One JSONL-ready record per row: identity, grouping key, inputs, verdict.

    `meta` records the run's dataset/split/condition/limit so a later pairing
    can refuse to mix incomparable dumps instead of silently misaligning.
    """
    if len(rows) != len(preds):
        raise ValueError(f"length mismatch: {len(rows)} rows vs {len(preds)} preds")
    return [
        {
            "run": identity,
            "sentence_id": row.sentence_id,
            "text": text_fn(row),
            "term": row.term,
            "gold": row.polarity,
            "pred": pred,
            "ok": row.polarity == pred,
            **(meta or {}),
        }
        for row, pred in zip(rows, preds)
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("identity", help="run label for the dump, e.g. before:mams / after:mams-seed0")
    parser.add_argument("dataset", choices=["mams", "semeval", "tweeteval"])
    parser.add_argument("--split", default=None, help="default: test")
    parser.add_argument("--condition", type=int, default=2, choices=[1, 2])
    parser.add_argument("--checkpoint", default=None, help="fine-tuned checkpoint dir for after-model dumps (default: frozen base)")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, predictor_factory: Callable[[], Any] | None = None) -> None:
    args = parse_args(argv)
    factory = predictor_factory or (lambda: TorchPredictor(args.checkpoint or CHECKPOINT))
    split = args.split or "test"
    rows, split = dataset_split(args.dataset, split)
    if args.limit:
        rows = rows[: args.limit]
    text_fn = CONDITION_TEXTS[args.condition]
    if args.dataset == "tweeteval" and args.condition != 1:
        raise ValueError("tweeteval has no aspect term: condition 2 needs an ATSA row (use --condition 1)")
    _, preds = run_condition(rows, text_fn, factory())
    meta = {
        "dataset": args.dataset,
        "split": split,
        "condition": args.condition,
        "checkpoint": args.checkpoint,
        "limit": args.limit,
    }
    records = dump_rows(rows, preds, text_fn, args.identity, meta=meta)
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / "dump.jsonl"
    kept = []
    if out_path.exists():
        kept = [line for line in out_path.read_text().splitlines() if json.loads(line)["run"] != args.identity]
    tmp = out_path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(line + "\n" for line in kept + [json.dumps(r) for r in records]))
    tmp.replace(out_path)
    print(f"{args.identity} {args.dataset}/{split}: dumped {len(records)} rows to results/dump.jsonl")


if __name__ == "__main__":
    main()
