"""Metrics: accuracy, macro-F1, per-class scores, confusion matrix, bootstrap
CIs, and the MAMS all-aspects-correct rate

Conventions: confusion matrix rows are gold, columns are predictions.
Macro-F1 averages over the union of labels seen in golds or predictions,
unless `labels` pins an explicit scored set (conflict stays a diagnostic).
"""

import random
from collections import Counter, defaultdict
from collections.abc import Iterable


def evaluate(golds: list[str], preds: list[str], labels: Iterable[str] | None = None) -> dict:
    """Return accuracy, macro_f1, per_class and confusion_matrix for one run.

    `labels` pins the macro-F1 label set (e.g. the 3-class SemEval subset when a
    4-label model may also emit conflict). Predicted labels outside that set are
    still counted in the confusion matrix and per_class diagnostics, never in
    the headline macro average.
    """
    if len(golds) != len(preds):
        raise ValueError(f"length mismatch: {len(golds)} golds vs {len(preds)} preds")
    if not golds:
        raise ValueError("cannot evaluate an empty gold/pred list")
    observed = sorted(set(golds) | set(preds))
    macro_labels = sorted(set(labels)) if labels is not None else observed
    all_labels = sorted(set(observed) | set(macro_labels))
    per_class = {}
    for label in all_labels:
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
    confusion: dict[str, Counter[str]] = {gold: Counter() for gold in all_labels}
    for g, p in zip(golds, preds):
        confusion[g][p] += 1
    accuracy = sum(1 for g, p in zip(golds, preds) if g == p) / len(golds)
    macro_f1 = sum(per_class[label]["f1"] for label in macro_labels) / len(macro_labels)
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": {gold: dict(counter) for gold, counter in confusion.items()},
    }


def _bootstrap_indices(n: int, groups: list[int] | None, rng: random.Random, n_boot: int) -> list[list[int]]:
    if groups is None:
        return [[rng.randrange(n) for _ in range(n)] for _ in range(n_boot)]
    if len(groups) != n:
        raise ValueError(f"group length mismatch: {n} rows vs {len(groups)} groups")
    by_group: dict[int, list[int]] = defaultdict(list)
    for i, group in enumerate(groups):
        by_group[group].append(i)
    keys = list(by_group)
    return [[i for group in rng.choices(keys, k=len(keys)) for i in by_group[group]] for _ in range(n_boot)]


def bootstrap_ci(
    golds: list[str],
    preds: list[str],
    metric: str = "macro_f1",
    n_boot: int = 1000,
    seed: int = 0,
    labels: Iterable[str] | None = None,
    groups: list[int] | None = None,
) -> tuple[float, float]:
    """2.5/97.5 percentile bootstrap CI; resamples rows, or whole sentence groups when given."""
    if not golds:
        raise ValueError("cannot bootstrap an empty gold/pred list")
    rng = random.Random(seed)
    values = []
    for idx in _bootstrap_indices(len(golds), groups, rng, n_boot):
        values.append(
            evaluate([golds[i] for i in idx], [preds[i] for i in idx], labels=labels)[metric]
        )
    values.sort()
    return values[int(0.025 * n_boot)], values[min(int(0.975 * n_boot), n_boot - 1)]


def paired_bootstrap_ci(
    golds: list[str],
    preds_before: list[str],
    preds_after: list[str],
    labels: Iterable[str] | None = None,
    groups: list[int] | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """CI for the paired after-minus-before macro-F1 difference."""
    if not (len(golds) == len(preds_before) == len(preds_after)):
        raise ValueError("golds and both prediction lists must have the same length")
    if not golds:
        raise ValueError("cannot bootstrap an empty comparison")
    rng = random.Random(seed)
    values = []
    for idx in _bootstrap_indices(len(golds), groups, rng, n_boot):
        sample_golds = [golds[i] for i in idx]
        before = evaluate(sample_golds, [preds_before[i] for i in idx], labels=labels)["macro_f1"]
        after = evaluate(sample_golds, [preds_after[i] for i in idx], labels=labels)["macro_f1"]
        values.append(after - before)
    values.sort()
    return values[int(0.025 * n_boot)], values[min(int(0.975 * n_boot), n_boot - 1)]


def all_aspects_correct(groups: list[int], golds: list[str], preds: list[str]) -> float:
    """Fraction of sentences (groups) where every aspect row is predicted right."""
    if not (len(groups) == len(golds) == len(preds)):
        raise ValueError("groups, golds and preds must have the same length")
    if not groups:
        raise ValueError("cannot score an empty group list")
    seen: dict[int, list[bool]] = {}
    for group, g, p in zip(groups, golds, preds):
        seen.setdefault(group, []).append(g == p)
    return sum(all(v) for v in seen.values()) / len(seen)
