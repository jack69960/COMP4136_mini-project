"""tfidf_baseline.py tests: feature building, label ids, row shape.

Training itself is smoke-tested locally with tiny --limit (fast, CPU).
"""

import unittest

from src.data.atsa import AtsaRow
from src.train.tfidf_baseline import build_matrix, label_ids, make_row


def _row(text: str, term: str, polarity: str) -> AtsaRow:
    return AtsaRow(sentence_id=0, text=text, term=term, polarity=polarity, from_offset=0, to_offset=0)


class TestBuildMatrix(unittest.TestCase):
    def test_uses_condition2_template_and_learns_vocab(self):
        # given rows in all three polarities and diagnostic template words
        # when the TF-IDF matrix is built
        # then features come from the condition-2 template (not bare sentences),
        # the vocabulary exists, and the matrix has one doc per row
        from sklearn.feature_extraction.text import TfidfVectorizer

        rows = [
            _row("the food was great", "food", "positive"),
            _row("the service was slow", "service", "negative"),
            _row("the menu was fine", "menu", "neutral"),
        ]
        matrix, vectorizer = build_matrix(rows, TfidfVectorizer())
        self.assertEqual(matrix.shape[0], 3)
        self.assertGreater(matrix.shape[1], 0)
        self.assertIn("sentiment", vectorizer.vocabulary_)  # template tail present


class TestLabelIds(unittest.TestCase):
    def test_maps_in_checkpoint_order_and_rejects_conflict(self):
        # given rows incl. SemEval-only conflict
        # when ids are resolved against the 3-label map
        # then positive->2, negative->0, and conflict is rejected loudly
        labels = {"negative": 0, "neutral": 1, "positive": 2}
        rows = [_row("t", "a", "positive"), _row("t", "a", "negative")]
        self.assertEqual(label_ids(rows, labels), [2, 0])
        with self.assertRaises(ValueError):
            label_ids([_row("t", "a", "conflict")], labels)


class TestMakeRow(unittest.TestCase):
    def test_row_shape(self):
        # given a scored baseline run
        # when the log row is built
        # then method is tfidf_lr, metrics rounded, per_class preserved
        from sklearn.metrics import accuracy_score, f1_score

        golds = ["positive", "negative", "positive"]
        preds = ["positive", "negative", "negative"]
        report = {
            "accuracy": accuracy_score(golds, preds),
            "macro_f1": f1_score(golds, preds, average="macro"),
            "per_class": {"positive": {"f1": 2 / 3}},
            "confusion_matrix": {},
        }
        row = make_row("mams", "test", 0, 3, report)
        self.assertEqual(row["method"], "tfidf_lr")
        self.assertEqual(row["dataset"], "mams")
        self.assertEqual(row["seed"], 0)
        self.assertEqual(row["n"], 3)
        self.assertEqual(row["per_class"], {"positive": {"f1": 2 / 3}})
        self.assertEqual(row["confusion_matrix"], {})
        self.assertEqual(row["model_revision"], "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7")
