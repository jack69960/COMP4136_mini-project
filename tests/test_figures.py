import unittest

from src.eval.figures import summarize


def row(**overrides):
    base = {
        "dataset": "mams",
        "split": "test",
        "n": 10,
        "accuracy": 0.5,
        "macro_f1": 0.5,
        "per_class": {"negative": {"f1": 0.4}, "neutral": {"f1": 0.5}, "positive": {"f1": 0.6}},
        "ci_macro_f1": [0.4, 0.6],
        "all_aspects_correct": 0.1,
    }
    return base | overrides


class TestSummarize(unittest.TestCase):
    def test_selects_one_row_per_method_and_dataset(self):
        # given frozen rows and duplicate baseline seeds
        before = [
            row(condition=1),
            row(condition=2, macro_f1=0.6),
            row(dataset="semeval", condition=1, n=12, all_aspects_correct=0.7),
            row(dataset="semeval", condition=2, n=12, all_aspects_correct=0.8),
        ]
        baseline = [
            row(method="tfidf_lr", seed=1),
            row(method="tfidf_lr", seed=0),
            row(dataset="semeval", method="tfidf_lr", seed=0, n=12),
            row(dataset="semeval", method="tfidf_lr", seed=1, n=12),
        ]

        # when summarized for plotting
        summary = summarize(before, baseline)

        # then each dataset has the three methods and baseline is seed 0 only
        self.assertEqual(set(summary["mams"]), {"Condition 1", "Condition 2", "TF-IDF + LR"})
        self.assertEqual(summary["mams"]["Condition 2"]["macro_f1"], 0.6)
        self.assertEqual(summary["mams"]["TF-IDF + LR"]["seed"], 0)
        self.assertEqual(summary["semeval"]["Condition 1"]["n"], 12)

    def test_missing_condition_is_an_error(self):
        # given a results log missing condition 2
        before = [row(condition=1)]
        baseline = [row(method="tfidf_lr", seed=0)]

        # when summarized
        # then the gap is reported rather than silently plotted as zero
        with self.assertRaises(ValueError):
            summarize(before, baseline)
