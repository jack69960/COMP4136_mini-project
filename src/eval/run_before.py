"""Run conditions 1-2 over a dataset split and append JSONL results rows.

Usage: uv run python -m src.eval.run_before mams --conditions 1 2
Writes to results/before.jsonl (gitignored; one row per dataset/split/condition).
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.data.atsa import AtsaRow
from src.data.mams import load_mams_atsa
from src.data.semeval import load_semeval2014_restaurants
from src.data.tweeteval import load_tweeteval_sentiment
from src.eval.before import condition1_text, condition2_text, run_condition
from src.eval.metrics import bootstrap_ci, evaluate
from src.eval.predictor import TorchPredictor

RESULTS = Path("results")
CONDITION_TEXTS = {1: condition1_text, 2: condition2_text}


def dataset_split(dataset: str, split: str) -> tuple[list[AtsaRow], str]:
    """Load (rows, resolved_split) for one dataset; MAMS uses its own splits.

    SemEval scoring excludes the conflict class (decision B, plan.md 3.3):
    the frozen 3-label model can never emit it, so scoring it only deflates
    macro-F1 and breaks comparability with MAMS. Training keeps all rows.
    """
    loaders = {
        "mams": load_mams_atsa,
        "semeval": load_semeval2014_restaurants,
    }
    if dataset in loaders:
        rows = loaders[dataset](split)
        if dataset == "semeval":
            rows = [r for r in rows if r.polarity != "conflict"]
        return rows, split
    if dataset == "tweeteval":
        # tweeteval rows carry class labels, not aspect terms; wrap for AtsaRow shape
        rows = [
            AtsaRow(sentence_id=i, text=r.text, term=r.text, polarity=r.label, from_offset=0, to_offset=0)
            for i, r in enumerate(load_tweeteval_sentiment(split))
        ]
        return rows, split
    raise ValueError(f"unknown dataset {dataset!r}")


def build_row(condition: int, dataset: str, split: str, n: int, report: dict) -> dict:
    """One JSONL row: identity + rounded headline metrics (CM stays in full reports)."""
    return {
        "condition": condition,
        "dataset": dataset,
        "split": split,
        "n": n,
        "accuracy": round(report["accuracy"], 4),
        "macro_f1": round(report["macro_f1"], 4),
        "per_class": report["per_class"],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["mams", "semeval", "tweeteval"])
    parser.add_argument("--split", default=None, help="default: test (val exists only for mams/tweeteval)")
    parser.add_argument("--conditions", nargs="+", type=int, default=[1, 2], choices=[1, 2])
    parser.add_argument("--limit", type=int, default=None, help="cap rows for smoke runs")
    return parser.parse_args(argv)


def merge_rows(path: Path, new_rows: list[dict]) -> None:
    """Last write wins per (condition, dataset, split): stale rows are dropped.

    Re-running after a fix must never leave the old number in the log next to
    the fresh one; unrelated rows are preserved untouched.
    """
    keys = {(r["condition"], r["dataset"], r["split"]) for r in new_rows}
    kept: list[dict] = []
    if path.exists():
        for line in path.read_text().splitlines():
            old = json.loads(line)
            if (old.get("condition"), old.get("dataset"), old.get("split")) not in keys:
                kept.append(old)
    path.write_text("".join(json.dumps(r) + "\n" for r in kept + new_rows))


def main(argv: list[str] | None = None, predictor_factory: Callable[[], Any] = TorchPredictor) -> None:
    args = parse_args(argv)
    if args.dataset == "tweeteval" and any(c != 1 for c in args.conditions):
        raise ValueError(
            "tweeteval rows have no aspect term: condition 2 needs an ATSA row; "
            "the forgetting sweep is condition 1 only (plan.md 3.3)"
        )
    split = args.split or "test"
    rows, split = dataset_split(args.dataset, split)
    if args.limit:
        rows = rows[: args.limit]
    predictor = predictor_factory()
    print(f"{args.dataset}/{split}: {len(rows)} rows, conditions {args.conditions}, device {predictor.device}")
    RESULTS.mkdir(exist_ok=True)
    new_rows: list[dict] = []
    for condition in args.conditions:
        golds, preds = run_condition(rows, CONDITION_TEXTS[condition], predictor)
        report = evaluate(golds, preds)
        ci = bootstrap_ci(golds, preds)
        row = build_row(condition, args.dataset, split, len(rows), report)
        row["ci_macro_f1"] = [round(ci[0], 4), round(ci[1], 4)]
        new_rows.append(row)
        print(f"  cond{condition}: acc={row['accuracy']} macro_f1={row['macro_f1']} ci={row['ci_macro_f1']}")
    merge_rows(RESULTS / "before.jsonl", new_rows)


if __name__ == "__main__":
    main()
