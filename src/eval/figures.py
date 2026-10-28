"""Build report figures from the aggregated JSONL result rows."""

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "fig"
METHODS = ("Condition 1", "Condition 2", "TF-IDF + LR")
DATASETS = {"mams": "MAMS", "semeval": "SemEval-2014"}
CLASSES = ("negative", "neutral", "positive")
COLORS = ("#4477AA", "#EE6677", "#228833")

# Condition-3 rows carry one of three method tags; the MAMS fine-tune is the
# in-domain row, the two SemEval rows differ by what the checkpoint was trained on.
AFTER_LABELS = {
    "condition3": "Fine-tuned (cond 3)",
    "direct_transfer": "Direct transfer",
    "adapted_transfer": "Adapted transfer",
}
AFTER_ORDER = ("Fine-tuned (cond 3)", "Direct transfer", "Adapted transfer")
PANEL_TITLES = {"mams": "MAMS: in-domain fine-tune", "semeval": "SemEval-2014: transfer"}
AFTER_COLORS = {
    "Condition 2": "#BBBBBB",
    "TF-IDF + LR": "#44AA99",
    "Fine-tuned (cond 3)": "#AA3377",
    "Direct transfer": "#4477AA",
    "Adapted transfer": "#EE7733",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize(before: list[dict[str, Any]], baseline: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    """One test row per dataset and method; baseline seeds are deduplicated."""
    summary: dict[str, dict[str, dict[str, Any]]] = {}
    for dataset in DATASETS:
        summary[dataset] = {}
        for method, condition in (("Condition 1", 1), ("Condition 2", 2)):
            rows = [
                row
                for row in before
                if row.get("dataset") == dataset and row.get("split") == "test" and row.get("condition") == condition
            ]
            if not rows:
                raise ValueError(f"missing {method} row for {dataset}/test")
            summary[dataset][method] = rows[-1]
        rows = [
            row
            for row in baseline
            if row.get("dataset") == dataset and row.get("split") == "test" and row.get("method") == "tfidf_lr"
        ]
        if not rows:
            raise ValueError(f"missing TF-IDF row for {dataset}/test")
        summary[dataset]["TF-IDF + LR"] = min(rows, key=lambda row: row.get("seed", 0))
    return summary


def _mean(values: Sequence[float | None]) -> float | None:
    """Mean of the present values; None when a metric was not logged."""
    present = [value for value in values if value is not None]
    return round(sum(present) / len(present), 4) if present else None


def summarize_after(after: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    """Aggregate condition-3 rows over seeds, one entry per dataset and method.

    Seeds are averaged because three runs of the same configuration are one
    result, not three; the spread is carried as a min-max range rather than a
    bootstrap interval, since a bootstrap over three seeds would overstate
    precision. Limited (smoke) rows are dropped: they are not full runs.
    """
    summary: dict[str, dict[str, dict[str, Any]]] = {}
    for dataset in DATASETS:
        rows = [
            row
            for row in after
            if row.get("dataset") == dataset
            and row.get("split") == "test"
            and row.get("condition") == 3
            and row.get("limit") is None
        ]
        if not rows:
            continue
        by_method: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            by_method.setdefault(row.get("method", "condition3"), []).append(row)
        summary[dataset] = {}
        for method, group in by_method.items():
            label = AFTER_LABELS.get(method, method)
            f1s = [row["macro_f1"] for row in group]
            summary[dataset][label] = {
                "method": method,
                "seeds": sorted(row["seed"] for row in group if row.get("seed") is not None),
                "n": group[0]["n"],
                "accuracy": _mean([row.get("accuracy") for row in group]),
                "macro_f1": _mean(f1s),
                "macro_f1_min": min(f1s),
                "macro_f1_max": max(f1s),
                "all_aspects_correct": _mean([row.get("all_aspects_correct") for row in group]),
            }
    return summary


def _grouped_bars(
    ax: Axes,
    labels: tuple[str, ...],
    series: dict[str, list[float]],
    colors: tuple[str, ...],
    ylabel: str,
    title: str,
    errors: dict[str, tuple[list[float], list[float]]] | None = None,
    legend: bool = True,
) -> None:
    x = np.arange(len(labels))
    width = 0.8 / len(series)
    for offset, (name, values), color in zip(range(len(series)), series.items(), colors):
        positions = x + (offset - (len(series) - 1) / 2) * width
        error = None
        if errors and name in errors:
            error = errors[name]
        ax.bar(positions, values, width, label=name, color=color, yerr=error, capsize=3)
    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.25)
    if legend:
        ax.legend(frameon=False)


def plot_macro_f1(summary: dict[str, dict[str, dict[str, Any]]], out: Path) -> None:
    labels = tuple(DATASETS.values())
    series = {
        method: [summary[dataset][method]["macro_f1"] for dataset in DATASETS]
        for method in METHODS
    }
    errors = {}
    for method in METHODS:
        low, high = zip(*(summary[dataset][method]["ci_macro_f1"] for dataset in DATASETS))
        values = series[method]
        errors[method] = (
            [value - bound for value, bound in zip(values, low)],
            [bound - value for value, bound in zip(values, high)],
        )
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    _grouped_bars(
        ax,
        labels,
        series,
        COLORS,
        "Macro-F1",
        "Headline macro-F1 on the test split (95% bootstrap CI)",
        errors,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def plot_per_class_f1(summary: dict[str, dict[str, dict[str, Any]]], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        series = {
            method: [summary[dataset][method]["per_class"][label]["f1"] for label in CLASSES]
            for method in METHODS
        }
        _grouped_bars(
            ax,
            CLASSES,
            series,
            COLORS,
            "F1",
            f"{DATASETS[dataset]} per-class F1",
            legend=ax is axes[0],
        )
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def plot_accuracy_vs_macro_f1(summary: dict[str, dict[str, dict[str, Any]]], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        series = {
            metric: [summary[dataset][method][key] for method in METHODS]
            for key, metric in (("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"))
        }
        _grouped_bars(
            ax,
            METHODS,
            series,
            ("#CCBB44", "#AA3377"),
            "Score",
            f"{DATASETS[dataset]}: accuracy vs macro-F1",
            legend=ax is axes[0],
        )
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def plot_all_aspects_correct(summary: dict[str, dict[str, dict[str, Any]]], out: Path) -> None:
    labels = tuple(DATASETS.values())
    series = {
        method: [summary[dataset][method]["all_aspects_correct"] for dataset in DATASETS]
        for method in METHODS
    }
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    _grouped_bars(
        ax,
        labels,
        series,
        COLORS,
        "All-aspects-correct rate",
        "Strict ATSA rate: every aspect in a sentence correct",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def write_summary_csv(summary: dict[str, dict[str, dict[str, Any]]], out: Path) -> None:
    fields = ("dataset", "method", "n", "accuracy", "macro_f1", "ci_low", "ci_high", "all_aspects_correct")
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for dataset, methods in summary.items():
            for method, row in methods.items():
                writer.writerow(
                    {
                        "dataset": dataset,
                        "method": method,
                        "n": row["n"],
                        "accuracy": row["accuracy"],
                        "macro_f1": row["macro_f1"],
                        "ci_low": row["ci_macro_f1"][0],
                        "ci_high": row["ci_macro_f1"][1],
                        "all_aspects_correct": row["all_aspects_correct"],
                    }
                )


def _after_methods(after_summary: dict[str, dict[str, dict[str, Any]]], dataset: str) -> list[str]:
    """Condition-3 methods present for a dataset, in a fixed reading order."""
    present = after_summary.get(dataset, {})
    return [label for label in AFTER_ORDER if label in present]


def plot_finetune_transfer(
    summary: dict[str, dict[str, dict[str, Any]]],
    after_summary: dict[str, dict[str, dict[str, Any]]],
    out: Path,
) -> None:
    """Macro-F1 of the frozen, classical and trained models, one panel per dataset.

    The frozen condition-2 row and the TF-IDF floor sit beside the fine-tuned
    (cond 3), direct-transfer and adapted-transfer rows, so the gain from
    training is read against the two references rather than in isolation.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        labels = ["Condition 2", "TF-IDF + LR", *_after_methods(after_summary, dataset)]
        values, lows, highs = [], [], []
        for label in labels:
            if label in after_summary.get(dataset, {}):
                entry = after_summary[dataset][label]
                values.append(entry["macro_f1"])
                lows.append(entry["macro_f1_min"])
                highs.append(entry["macro_f1_max"])
            else:
                values.append(summary[dataset][label]["macro_f1"])
                lows.append(summary[dataset][label]["ci_macro_f1"][0])
                highs.append(summary[dataset][label]["ci_macro_f1"][1])
        x = np.arange(len(labels))
        ax.bar(
            x,
            values,
            0.62,
            color=[AFTER_COLORS[label] for label in labels],
            # clamp at 0: a logged interval that does not bracket its point
            # estimate would otherwise raise on a negative bar length
            yerr=[
                [max(0.0, value - low) for value, low in zip(values, lows)],
                [max(0.0, high - value) for value, high in zip(values, highs)],
            ],
            capsize=3,
        )
        for position, value, high in zip(x, values, highs):
            ax.annotate(
                f"{value:.3f}",
                (position, high),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=7,
            )
        ax.set_xticks(x, labels, rotation=12, ha="right", fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Macro-F1")
        ax.set_title(PANEL_TITLES[dataset], fontsize=10)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Macro-F1 after aspect-aware fine-tuning and transfer", fontsize=11)
    fig.text(
        0.5,
        0.005,
        "Frozen and TF-IDF bars: 95% bootstrap CI. Fine-tuned and transfer bars: mean over seeds, "
        "whiskers = seed min-max.",
        ha="center",
        fontsize=7,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(out, dpi=300)
    plt.close(fig)


def write_after_csv(after_summary: dict[str, dict[str, dict[str, Any]]], out: Path) -> None:
    """Per-method table behind the fine-tune/transfer figure, seeds kept explicit."""
    fields = (
        "dataset",
        "method",
        "seeds",
        "n",
        "accuracy",
        "macro_f1",
        "macro_f1_min",
        "macro_f1_max",
        "all_aspects_correct",
    )
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for dataset, methods in after_summary.items():
            for label, entry in methods.items():
                writer.writerow(
                    {
                        "dataset": dataset,
                        "method": label,
                        "seeds": " ".join(str(seed) for seed in entry["seeds"]),
                        "n": entry["n"],
                        "accuracy": entry["accuracy"],
                        "macro_f1": entry["macro_f1"],
                        "macro_f1_min": entry["macro_f1_min"],
                        "macro_f1_max": entry["macro_f1_max"],
                        "all_aspects_correct": entry["all_aspects_correct"],
                    }
                )


def main() -> None:
    summary = summarize(load_jsonl(RESULTS / "before.jsonl"), load_jsonl(RESULTS / "baseline.jsonl"))
    FIG_DIR.mkdir(exist_ok=True)
    plot_macro_f1(summary, FIG_DIR / "macro_f1.png")
    plot_per_class_f1(summary, FIG_DIR / "per_class_f1.png")
    plot_accuracy_vs_macro_f1(summary, FIG_DIR / "accuracy_vs_macro_f1.png")
    plot_all_aspects_correct(summary, FIG_DIR / "all_aspects_correct.png")
    write_summary_csv(summary, FIG_DIR / "summary.csv")
    print(f"wrote 4 figures and summary.csv to {FIG_DIR}")

    after_path = RESULTS / "after.jsonl"
    if not after_path.exists():
        print(f"{after_path} not found: skipped finetune_transfer.png (run conditions 3-5 first)")
        return
    after_summary = summarize_after(load_jsonl(after_path))
    if not after_summary:
        print(f"{after_path} has no full condition-3 rows: skipped finetune_transfer.png")
        return
    plot_finetune_transfer(summary, after_summary, FIG_DIR / "finetune_transfer.png")
    write_after_csv(after_summary, FIG_DIR / "finetune_transfer.csv")
    print(f"wrote finetune_transfer.png and finetune_transfer.csv to {FIG_DIR}")


if __name__ == "__main__":
    main()
