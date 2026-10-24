"""Build report figures from the aggregated JSONL result rows."""

import csv
import json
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


def main() -> None:
    summary = summarize(load_jsonl(RESULTS / "before.jsonl"), load_jsonl(RESULTS / "baseline.jsonl"))
    FIG_DIR.mkdir(exist_ok=True)
    plot_macro_f1(summary, FIG_DIR / "macro_f1.png")
    plot_per_class_f1(summary, FIG_DIR / "per_class_f1.png")
    plot_accuracy_vs_macro_f1(summary, FIG_DIR / "accuracy_vs_macro_f1.png")
    plot_all_aspects_correct(summary, FIG_DIR / "all_aspects_correct.png")
    write_summary_csv(summary, FIG_DIR / "summary.csv")
    print(f"wrote 4 figures and summary.csv to {FIG_DIR}")


if __name__ == "__main__":
    main()
