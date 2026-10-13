"""Conditions 1-2: frozen-checkpoint inputs over ATSA rows (plan.md 3.3).

Condition 1: sentence only, one prediction per sentence vs each aspect's label.
Condition 2: template-injected sentence + aspect through the frozen model.
The predictor is injected: unit tests use a stub, real runs pass a torch
predictor built from the checkpoint (labels resolved via config.id2label).
"""

from collections.abc import Callable

from src.data.atsa import AtsaRow
from src.data.tokenize import format_aspect_pair, preprocess

LABELS = ("negative", "neutral", "positive")
EXTRA_LABELS = ("conflict",)  # SemEval-only 4th class (two-stage model); 3-label checkpoints never emit it
KNOWN = LABELS + EXTRA_LABELS


def condition1_text(row: AtsaRow) -> str:
    """Sentence only, preprocessed — the aspect string is never shown."""
    return preprocess(row.text)


def condition2_text(row: AtsaRow) -> str:
    """Template-injected pair, preprocessed — identical input shape as condition 3."""
    return preprocess(format_aspect_pair(row.text, row.term))


def normalize_label(raw: str) -> str:
    """Map a config.id2label string to our labels; positional names rejected."""
    label = raw.lower()
    if label not in KNOWN:
        raise ValueError(
            f"unknown label {raw!r}: resolve via config.id2label, never by array position"
        )
    return label


def run_condition(
    rows: list[AtsaRow],
    text_fn: Callable[[AtsaRow], str],
    predict_fn: Callable[[list[str]], list[str]],
) -> tuple[list[str], list[str]]:
    """Return (golds, preds) for one condition; lengths must agree."""
    texts = [text_fn(row) for row in rows]
    preds = list(predict_fn(texts))
    if len(preds) != len(rows):
        raise ValueError(f"length mismatch: {len(rows)} rows vs {len(preds)} preds")
    return [row.polarity for row in rows], preds
