"""Run conditions 1-2 over a dataset split and append JSONL results rows.

Usage: uv run python -m src.eval.run_before mams --conditions 1 2
Writes to results/before.jsonl (gitignored; one row per dataset/split/condition).
"""

import argparse
import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.data.atsa import AtsaRow
from src.data.mams import load_mams_atsa
from src.data.semeval import load_semeval2014_restaurants
from src.data.tokenize import MODEL_REVISION
from src.data.tweeteval import load_tweeteval_sentiment
from src.eval.before import LABELS, condition1_text, condition2_text, run_condition
from src.eval.metrics import all_aspects_correct, bootstrap_ci, evaluate
from src.eval.predictor import TorchPredictor

RESULTS = Path(__file__).resolve().parents[2] / "results"  # abs: cwd-independent
CONDITION_TEXTS = {1: condition1_text, 2: condition2_text}


def git_sha() -> str | None:
    """Short HEAD SHA for result provenance (None when not a git checkout)."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def dataset_split(
    dataset: str, split: str, include_conflict: bool = False
) -> tuple[list[AtsaRow], str]:
    """Load (rows, resolved_split) for one dataset; MAMS uses its own splits.

    SemEval scoring excludes the conflict class:
    the frozen 3-label model can never emit it, so scoring it only deflates
    macro-F1 and breaks comparability with MAMS. Training keeps all rows.
    """
    loaders = {
        "mams": load_mams_atsa,
        "semeval": load_semeval2014_restaurants,
    }
    if dataset in loaders:
        rows = loaders[dataset](split)
        if dataset == "semeval" and not include_conflict:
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


def build_row(condition: int, dataset: str, split: str, n: int, report: dict, seed: int | None = None) -> dict:
    """One JSONL row: identity + rounded headline metrics (CM stays in full reports)."""
    row = {
        "condition": condition,
        "dataset": dataset,
        "split": split,
        "n": n,
        "accuracy": round(report["accuracy"], 4),
        "macro_f1": round(report["macro_f1"], 4),
        "per_class": report["per_class"],
        "confusion_matrix": report["confusion_matrix"],
        "code_sha": git_sha(),
        "model_revision": MODEL_REVISION,
    }
    if seed is not None:
        row["seed"] = seed  # after-rows: which fine-tune seed produced this
    return row


def score_split(
    rows: list[AtsaRow],
    text_fn: Callable[[AtsaRow], str],
    predictor: Any,
    labels: tuple[str, ...] = LABELS,
) -> tuple[list[str], list[str], dict, tuple[float, float]]:
    """Score one (condition, dataset) slice — the shared before/after pipeline."""
    golds, preds = run_condition(rows, text_fn, predictor)
    groups = [row.sentence_id for row in rows]
    return (
        golds,
        preds,
        evaluate(golds, preds, labels=labels),
        bootstrap_ci(golds, preds, labels=labels, groups=groups),
    )


def extra_row_fields(
    dataset: str,
    rows: list[AtsaRow],
    golds: list[str],
    preds: list[str],
    ci: tuple[float, float],
) -> dict:
    """Row fields both runners log beyond build_row's identity+metrics."""
    fields: dict = {
        "ci_macro_f1": [round(ci[0], 4), round(ci[1], 4)],
        "conflict_predictions": sum(1 for pred in preds if pred == "conflict"),
    }
    if dataset != "tweeteval":  # ATSA-only stricter rate
        fields["all_aspects_correct"] = round(all_aspects_correct([r.sentence_id for r in rows], golds, preds), 4)
    return fields


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["mams", "semeval", "tweeteval"])
    parser.add_argument("--split", default=None, help="default: test (val exists only for mams/tweeteval)")
    parser.add_argument("--conditions", nargs="+", type=int, default=[1, 2], choices=[1, 2])
    parser.add_argument("--limit", type=int, default=None, help="cap rows for smoke runs")
    return parser.parse_args(argv)


def merge_rows(path: Path, new_rows: list[dict]) -> None:
    """Last write wins per run identity: stale rows are dropped.

    Identity is (condition, method, dataset, split, seed): `condition` for the
    before/after conditions, `method` for baselines such as tfidf_lr, so a
    rerun never leaves the old number next to the fresh one and unrelated rows
    (including other methods and seeds) are preserved untouched.
    """
    keys = {
        (r.get("condition"), r.get("method"), r["dataset"], r["split"], r.get("seed"), r.get("limit"))
        for r in new_rows
    }
    kept: list[dict] = []
    if path.exists():
        for line in path.read_text().splitlines():
            old = json.loads(line)
            old_key = (old.get("condition"), old.get("method"), old.get("dataset"), old.get("split"), old.get("seed"), old.get("limit"))
            if old_key not in keys:
                kept.append(old)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in kept + new_rows))
    tmp.replace(path)


def main(argv: list[str] | None = None, predictor_factory: Callable[[], Any] = TorchPredictor) -> None:
    args = parse_args(argv)
    if args.dataset == "tweeteval" and any(c != 1 for c in args.conditions):
        raise ValueError(
            "tweeteval rows have no aspect term: condition 2 needs an ATSA row; "
            "the forgetting sweep is condition 1 only"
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
        golds, preds, report, ci = score_split(rows, CONDITION_TEXTS[condition], predictor)
        row = build_row(condition, args.dataset, split, len(rows), report)
        row.update(extra_row_fields(args.dataset, rows, golds, preds, ci))
        if args.limit:
            row["limit"] = args.limit
        new_rows.append(row)
        print(f"  cond{condition}: acc={row['accuracy']} macro_f1={row['macro_f1']} ci={row['ci_macro_f1']}")
    merge_rows(RESULTS / "before.jsonl", new_rows)


if __name__ == "__main__":
    main()
