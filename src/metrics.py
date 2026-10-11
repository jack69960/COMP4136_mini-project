"""Metrics: accuracy, macro-F1, per-class scores, confusion matrix, bootstrap
CIs, and the MAMS all-aspects-correct rate (plan.md 3.4). Stdlib only.

Conventions: confusion matrix rows are gold, columns are predictions.
Macro-F1 averages over the union of labels seen in golds or predictions.
"""

import random
from collections import Counter


def evaluate(golds: list[str], preds: list[str]) -> dict:
    """Return accuracy, macro_f1, per_class and confusion_matrix for one run."""
    if len(golds) != len(preds):
        raise ValueError(f"length mismatch: {len(golds)} golds vs {len(preds)} preds")
    labels = sorted(set(golds) | set(preds))
    per_class = {}
    for label in labels:
        tp = sum(1 for g, p in zip(golds, preds) if g == label and p == label)
        fp = sum(1 for g, p in zip(golds, preds) if g != label and p == label)
        fn = sum(1 for g, p in zip(golds, preds) if g == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": tp + fn,
        }
    confusion: dict[str, Counter[str]] = {gold: Counter() for gold in labels}
    for g, p in zip(golds, preds):
        confusion[g][p] += 1
    accuracy = sum(1 for g, p in zip(golds, preds) if g == p) / len(golds)
    macro_f1 = sum(per_class[label]["f1"] for label in labels) / len(labels)
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": {gold: dict(counter) for gold, counter in confusion.items()},
    }


def bootstrap_ci(
    golds: list[str],
    preds: list[str],
    metric: str = "macro_f1",
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """2.5/97.5 percentile bootstrap CI over rows; deterministic for a seed."""
    rng = random.Random(seed)
    n = len(golds)
    values = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        values.append(evaluate([golds[i] for i in idx], [preds[i] for i in idx])[metric])
    values.sort()
    return values[int(0.025 * n_boot)], values[min(int(0.975 * n_boot), n_boot - 1)]


def all_aspects_correct(groups: list[int], golds: list[str], preds: list[str]) -> float:
    """Fraction of sentences (groups) where every aspect row is predicted right."""
    seen: dict[int, list[bool]] = {}
    for group, g, p in zip(groups, golds, preds):
        seen.setdefault(group, []).append(g == p)
    return sum(all(v) for v in seen.values()) / len(seen)
