"""TF-IDF + Logistic Regression baseline.

Same condition-2 template inputs and the same macro-F1 headline as the
RoBERTa conditions, so its rows sit directly under the model numbers as a
floor. Deterministic given a seed; no GPU. Conflict rows are excluded from
both fit and scoring (the baseline is 3-label; conflict rows are excluded).

Usage: uv run python -m src.train.tfidf_baseline mams --seed 0
Logs to results/baseline.jsonl (gitignored), one row per (dataset, seed).
"""

import argparse

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.data.atsa import AtsaRow
from src.data.mams import load_mams_atsa
from src.data.semeval import load_semeval2014_restaurants
from src.data.tokenize import MODEL_REVISION
from src.eval.before import LABELS as LABELS3
from src.eval.before import condition2_text
from src.eval.metrics import bootstrap_ci, evaluate
from src.eval.run_before import (
    RESULTS,
    dataset_split,
    extra_row_fields,
    git_sha,
    merge_rows,
)
from src.train.train_mams import encode_label

# the locked 3-label order: id2label of the checkpoint, never positional
LABEL_TO_ID = {"negative": 0, "neutral": 1, "positive": 2}
ID_TO_LABEL = {i: label for label, i in LABEL_TO_ID.items()}
LOADERS = {"mams": load_mams_atsa, "semeval": load_semeval2014_restaurants}


def build_matrix(rows: list[AtsaRow], vectorizer: TfidfVectorizer):
    """Fit a TF-IDF over the condition-2 template texts; returns (matrix, fitted)."""
    texts = [condition2_text(row) for row in rows]
    return vectorizer.fit_transform(texts), vectorizer


def label_ids(rows: list[AtsaRow], label_to_id: dict[str, int]) -> list[int]:
    """Row polarities to class ids (conflict rejected: the baseline is 3-label)."""
    return [encode_label(row.polarity, label_to_id) for row in rows]


def make_row(dataset: str, split: str, seed: int, n: int, report: dict) -> dict:
    """One baseline JSONL row: identity + rounded headline metrics."""
    return {
        "method": "tfidf_lr",
        "dataset": dataset,
        "split": split,
        "seed": seed,
        "n": n,
        "accuracy": round(report["accuracy"], 4),
        "macro_f1": round(report["macro_f1"], 4),
        "per_class": report["per_class"],
        "confusion_matrix": report["confusion_matrix"],
        "code_sha": git_sha(),
        "model_revision": MODEL_REVISION,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=sorted(LOADERS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", default="test", help="scored split (train is the fit split)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    train_rows = [r for r in LOADERS[args.dataset]("train") if r.polarity in LABEL_TO_ID]
    test_rows, split = dataset_split(args.dataset, args.split)
    matrix, vectorizer = build_matrix(train_rows, TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True))
    model = LogisticRegression(max_iter=1000, random_state=args.seed).fit(matrix, label_ids(train_rows, LABEL_TO_ID))
    golds = [r.polarity for r in test_rows]
    preds = [ID_TO_LABEL[i] for i in model.predict(vectorizer.transform([condition2_text(r) for r in test_rows]))]
    report = evaluate(golds, preds, labels=LABELS3)
    ci = bootstrap_ci(golds, preds, labels=LABELS3, groups=[r.sentence_id for r in test_rows])
    row = make_row(args.dataset, split, args.seed, len(test_rows), report)
    row.update(extra_row_fields(args.dataset, test_rows, golds, preds, ci))
    merge_rows(RESULTS / "baseline.jsonl", [row])
    print(f"tfidf_lr {args.dataset}/{split} seed={args.seed}: acc={row['accuracy']} macro_f1={row['macro_f1']} ci={row['ci_macro_f1']}")


if __name__ == "__main__":
    main()
