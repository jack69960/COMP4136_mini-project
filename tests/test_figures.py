import tempfile
import unittest
from pathlib import Path

from src.eval.figures import (
    plot_finetune_transfer,
    summarize,
    summarize_after,
    write_after_csv,
)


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


class TestSummarizeAfter(unittest.TestCase):
    def test_averages_seeds_and_keeps_the_seed_range(self):
        # given three cond-3 seeds on mams with different macro-F1
        after = [
            row(condition=3, method="condition3", seed=0, macro_f1=0.60),
            row(condition=3, method="condition3", seed=1, macro_f1=0.63),
            row(condition=3, method="condition3", seed=2, macro_f1=0.66),
        ]

        # when aggregated for plotting
        summary = summarize_after(after)

        # then one entry holds the mean and the min-max range, not one bar per seed
        entry = summary["mams"]["Fine-tuned (cond 3)"]
        self.assertEqual(entry["macro_f1"], 0.63)
        self.assertEqual(entry["macro_f1_min"], 0.60)
        self.assertEqual(entry["macro_f1_max"], 0.66)
        self.assertEqual(entry["seeds"], [0, 1, 2])

    def test_keeps_direct_and_adapted_transfer_apart(self):
        # given both SemEval after-rows, which differ only by method tag
        after = [
            row(dataset="semeval", condition=3, method="direct_transfer", seed=0, macro_f1=0.71),
            row(dataset="semeval", condition=3, method="adapted_transfer", seed=0, macro_f1=0.78),
        ]

        # when aggregated
        summary = summarize_after(after)

        # then they are two separate bars, not one averaged "transfer" bar
        self.assertEqual(summary["semeval"]["Direct transfer"]["macro_f1"], 0.71)
        self.assertEqual(summary["semeval"]["Adapted transfer"]["macro_f1"], 0.78)

    def test_drops_limited_and_non_condition3_rows(self):
        # given a smoke row and a frozen row mixed in with the real run
        after = [
            row(condition=3, method="condition3", seed=0, macro_f1=0.60),
            row(condition=3, method="condition3", seed=0, macro_f1=0.11, limit=3),
            row(condition=2, macro_f1=0.49),
        ]

        # when aggregated
        summary = summarize_after(after)

        # then only the full cond-3 row survives, so a smoke run cannot move a bar
        self.assertEqual(summary["mams"]["Fine-tuned (cond 3)"]["macro_f1"], 0.60)
        self.assertNotIn("semeval", summary)

    def test_missing_all_aspects_correct_is_not_an_error(self):
        # given a row logged without the strict ATSA rate
        after = [row(condition=3, method="condition3", seed=0, all_aspects_correct=None)]

        # when aggregated
        summary = summarize_after(after)

        # then the field is None rather than a crash or a fake zero
        self.assertIsNone(summary["mams"]["Fine-tuned (cond 3)"]["all_aspects_correct"])


class TestFinetuneTransferPlot(unittest.TestCase):
    def setUp(self):
        self.before = [
            row(condition=1),
            row(condition=2, macro_f1=0.50),
            row(dataset="semeval", condition=1, n=12, all_aspects_correct=0.7),
            row(dataset="semeval", condition=2, n=12, macro_f1=0.70, all_aspects_correct=0.7),
        ]
        self.baseline = [
            row(method="tfidf_lr", seed=0, macro_f1=0.62),
            row(dataset="semeval", method="tfidf_lr", seed=0, n=12, macro_f1=0.49),
        ]
        self.after = [
            row(condition=3, method="condition3", seed=0, macro_f1=0.66),
            row(condition=3, method="condition3", seed=1, macro_f1=0.68),
            row(dataset="semeval", condition=3, method="direct_transfer", seed=0, n=12, macro_f1=0.72),
            row(dataset="semeval", condition=3, method="adapted_transfer", seed=0, n=12, macro_f1=0.79),
        ]

    def test_writes_a_png_and_the_matching_csv(self):
        # given frozen, baseline and after rows
        summary = summarize(self.before, self.baseline)
        after_summary = summarize_after(self.after)

        # when the figure and its table are written
        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "finetune_transfer.png"
            csv_path = Path(tmp) / "finetune_transfer.csv"
            plot_finetune_transfer(summary, after_summary, png)
            write_after_csv(after_summary, csv_path)

            # then the image is non-empty and the CSV carries all three trained rows
            self.assertGreater(png.stat().st_size, 1000)
            text = csv_path.read_text()
            self.assertIn("Fine-tuned (cond 3)", text)
            self.assertIn("Direct transfer", text)
            self.assertIn("Adapted transfer", text)
            self.assertIn("0 1", text)  # seeds column for the two-seed mams row
