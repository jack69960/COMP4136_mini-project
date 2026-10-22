"""Before/after error diff.

Consumes the per-row dumps from `src/eval/dump_run.py` (positional pairing is
safe because both runs iterate the same loader order; a key mismatch raises
rather than silently misaligning). Classifies each pair as fixed, persisting,
newly introduced or correct.

Usage: uv run python -m src.eval.error_diff --before before:mams --after after:mams-seed0 [--out taxonomy.jsonl]
"""

import argparse
import json
from pathlib import Path

from src.eval.dump_run import RESULTS
from src.eval.metrics import paired_bootstrap_ci


def classify(before_ok: bool, after_ok: bool) -> str:
    """The plan's fixed/persisting/newly-introduced vocabulary (plus correct)."""
    if before_ok and after_ok:
        return "correct"
    if not before_ok and after_ok:
        return "fixed"
    if not before_ok and not after_ok:
        return "persisting"
    return "newly_introduced"


def _meta(rows: list[dict]) -> set[tuple]:
    """Run metadata tuples recorded by dump_run (legacy dumps have Nones)."""
    keys = ("dataset", "split", "condition", "limit")
    return {tuple(row.get(key) for key in keys) for row in rows}


def diff_runs(before: list[dict], after: list[dict]) -> list[dict]:
    """Pair aligned dumps positionally; key check guards against misalignment."""
    if not before or not after:
        raise ValueError("empty dump side: one identity has no rows (wrong identity or dump file?)")
    if _meta(before) != _meta(after):
        raise ValueError(f"run metadata differs: {_meta(before)} vs {_meta(after)} (same dataset/split/condition/limit?)")
    if len(before) != len(after):
        raise ValueError(f"length mismatch: {len(before)} before vs {len(after)} after rows")
    pairs = []
    for row_before, row_after in zip(before, after):
        key_before = (row_before["sentence_id"], row_before["term"])
        key_after = (row_after["sentence_id"], row_after["term"])
        if key_before != key_after:
            raise ValueError(f"dumps are not aligned at {key_before} vs {key_after}: same dataset/split/condition?")
        pairs.append(
            {
                "sentence_id": row_before["sentence_id"],
                "text": row_before["text"],
                "term": row_before["term"],
                "gold": row_before["gold"],
                "before_pred": row_before["pred"],
                "after_pred": row_after["pred"],
                "status": classify(row_before["ok"], row_after["ok"]),
            }
        )
    return pairs


def summarize(pairs: list[dict]) -> dict:
    """Status counts plus before/after accuracy on the paired rows."""
    summary: dict = {"n": len(pairs)}
    for status in ("correct", "fixed", "persisting", "newly_introduced"):
        summary[status] = sum(1 for p in pairs if p["status"] == status)
    summary["before_acc"] = sum(1 for p in pairs if p["before_pred"] == p["gold"]) / len(pairs)
    summary["after_acc"] = sum(1 for p in pairs if p["after_pred"] == p["gold"]) / len(pairs)
    return summary


def load_identity(path: Path, identity: str) -> list[dict]:
    """Records of one dump run (by its identity label)."""
    rows = []
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if record["run"] == identity:
            rows.append(record)
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True, help="dump identity of the before run, e.g. before:mams")
    parser.add_argument("--after", required=True, help="dump identity of the after run, e.g. after:mams-seed0")
    parser.add_argument("--out", default=None, help="optional JSONL to write the paired taxonomy rows")
    parser.add_argument("--dump", default=None, help="dump file (default: results/dump.jsonl)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    path = Path(args.dump) if args.dump else RESULTS / "dump.jsonl"
    pairs = diff_runs(load_identity(path, args.before), load_identity(path, args.after))
    summary = summarize(pairs)
    low, high = paired_bootstrap_ci(
        [p["gold"] for p in pairs],
        [p["before_pred"] for p in pairs],
        [p["after_pred"] for p in pairs],
        groups=[p["sentence_id"] for p in pairs],
    )
    print(
        f"n={summary['n']} correct={summary['correct']} fixed={summary['fixed']} "
        f"persisting={summary['persisting']} newly_introduced={summary['newly_introduced']} "
        f"| acc {summary['before_acc']:.4f} -> {summary['after_acc']:.4f} "
        f"| delta macro-F1 95% CI [{low:+.4f}, {high:+.4f}]"
    )
    if args.out:
        Path(args.out).write_text("".join(json.dumps(p) + "\n" for p in pairs))
        print(f"paired rows written to {args.out}")


if __name__ == "__main__":
    main()
