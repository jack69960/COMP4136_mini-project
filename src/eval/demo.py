"""Aspect-level demo over a case-study set.

Reads a JSONL case file (one review per line: sentence + aspect list, optional
per-aspect gold) and runs any checkpoint over each aspect through the same
condition-2 template the training used. Prints the aspect-level verdicts; the
table is the case-study exhibit for the report/slides.

Usage: uv run python -m src.eval.demo --checkpoint results/checkpoints/mams-seed0
       (default case file: report/case_study.jsonl; --out writes the table as JSONL)
"""

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.data.atsa import AtsaRow
from src.eval.before import condition2_text
from src.eval.predictor import TorchPredictor

DEFAULT_CASES = Path("report/case_study.jsonl")


@dataclass
class Case:
    sentence: str
    aspects: list[str]
    gold: dict[str, str] | None = None
    source: str = ""


def load_cases(path: Path) -> list[Case]:
    """Parse the case file; a case without aspects is fatal (no targets, no demo)."""
    cases = []
    for line in path.read_text().splitlines():
        record = json.loads(line)
        aspects = record.get("aspects")
        if not aspects:
            raise ValueError(f"case without aspects: {record!r}")
        cases.append(Case(record["sentence"], aspects, record.get("gold"), record.get("source", "")))
    return cases


def demo_cases(cases: list[Case], predictor: Callable[[list[str]], list[str]]) -> list[dict]:
    """One record per (case, aspect): the model's aspect-level verdict (+ gold when given)."""
    pairs = [(case, aspect) for case in cases for aspect in case.aspects]
    texts = [condition2_text(AtsaRow(0, case.sentence, aspect, "", 0, 0)) for case, aspect in pairs]
    preds = predictor(texts)
    if len(preds) != len(pairs):
        raise ValueError(f"length mismatch: {len(pairs)} aspects vs {len(preds)} preds")
    return [
        {
            "sentence": case.sentence,
            "aspect": aspect,
            "gold": case.gold.get(aspect, "") if case.gold else "",
            "pred": pred,
            "source": case.source,
        }
        for (case, aspect), pred in zip(pairs, preds)
    ]


def main(argv: list[str] | None = None, predictor_factory: Callable[[], Any] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None, help="default: the frozen base checkpoint")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--out", type=Path, default=None, help="write the table as JSONL")
    args = parser.parse_args(argv)
    factory = predictor_factory or (lambda: TorchPredictor(args.checkpoint) if args.checkpoint else TorchPredictor())
    cases = load_cases(args.cases)
    predictor = factory()
    labels = getattr(predictor, "labels", None)
    records = demo_cases(cases, predictor)
    if labels and any(r["pred"] not in labels for r in records):
        raise ValueError("a prediction is outside the checkpoint's label set")
    for record in records:
        gold = f" (gold: {record['gold']})" if record["gold"] else ""
        print(f"- {record['sentence']}\n    [ {record['aspect']} ] -> {record['pred']}{gold}")
    if args.out:
        args.out.write_text("".join(json.dumps(r) + "\n" for r in records))
        print(f"table written to {args.out}")


if __name__ == "__main__":
    main()
