"""Metrics module tests. Given/when/then, hand-computed expected values."""

import unittest

from src.eval.metrics import all_aspects_correct, bootstrap_ci, evaluate


class TestEvaluate(unittest.TestCase):
    def test_perfect_predictions(self):
        # given identical golds and predictions
        # when evaluated
        # then accuracy and macro-F1 are 1.0
        report = evaluate(["pos", "neg", "neu"], ["pos", "neg", "neu"])
        self.assertEqual(report["accuracy"], 1.0)
        self.assertEqual(report["macro_f1"], 1.0)

    def test_balanced_case_hand_computed(self):
        # given 4 rows where each class gets one hit and one cross-prediction
        # when evaluated
        # then accuracy 0.5 and every per-class F1 is 0.5
        report = evaluate(["a", "a", "b", "b"], ["a", "b", "a", "b"])
        self.assertEqual(report["accuracy"], 0.5)
        self.assertEqual(report["macro_f1"], 0.5)
        for label in ("a", "b"):
            self.assertEqual(report["per_class"][label]["precision"], 0.5)
            self.assertEqual(report["per_class"][label]["recall"], 0.5)
            self.assertEqual(report["per_class"][label]["f1"], 0.5)
            self.assertEqual(report["per_class"][label]["support"], 2)

    def test_macro_f1_exposes_majority_class_problem(self):
        # 90/100 neutral-heavy data: 90 correct neutral, positive and negative
        # fully confused with each other — a case where accuracy alone flatters
        # the model (plan.md 3.4: headline metric is macro-F1, never accuracy)
        golds = ["neutral"] * 90 + ["positive"] * 5 + ["negative"] * 5
        preds = ["neutral"] * 90 + ["negative"] * 5 + ["positive"] * 5
        # when evaluated
        report = evaluate(golds, preds)
        # then accuracy is 0.9 but macro-F1 collapses to 1/3
        self.assertEqual(report["accuracy"], 0.9)
        self.assertAlmostEqual(report["macro_f1"], 1 / 3)
        self.assertEqual(report["per_class"]["neutral"]["f1"], 1.0)
        for label in ("positive", "negative"):
            self.assertEqual(report["per_class"][label]["precision"], 0.0)
            self.assertEqual(report["per_class"][label]["recall"], 0.0)
            self.assertEqual(report["per_class"][label]["f1"], 0.0)

    def test_confusion_matrix_row_is_gold(self):
        # given the same skewed data
        # when the confusion matrix is built
        # then rows are gold, columns are predictions, and it sums to n
        golds = ["neutral"] * 90 + ["positive"] * 5 + ["negative"] * 5
        preds = ["neutral"] * 90 + ["negative"] * 5 + ["positive"] * 5
        matrix = evaluate(golds, preds)["confusion_matrix"]
        self.assertEqual(matrix["neutral"]["neutral"], 90)
        self.assertEqual(matrix["positive"]["negative"], 5)
        self.assertEqual(matrix["negative"]["positive"], 5)
        self.assertEqual(sum(sum(row.values()) for row in matrix.values()), 100)

    def test_absent_class_gets_zero_not_crash(self):
        # given a predicted label that never appears in gold (empty support)
        # when evaluated
        # then its precision is 0.0, recall 0.0, F1 0.0 — no ZeroDivisionError
        report = evaluate(["a", "a"], ["a", "b"])
        self.assertEqual(report["per_class"]["b"], {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0})


    def test_length_mismatch_raises(self):
        # given misaligned gold/pred lengths
        # when evaluated
        # then ValueError, never a silently wrong metric
        with self.assertRaises(ValueError):
            evaluate(["a", "b"], ["a"])


class TestBootstrapCi(unittest.TestCase):
    def test_ci_brackets_point_estimate_and_is_seed_deterministic(self):
        # given the skewed 100-row data and a fixed seed
        # when bootstrapping macro-F1
        golds = ["neutral"] * 90 + ["positive"] * 5 + ["negative"] * 5
        preds = ["neutral"] * 90 + ["negative"] * 5 + ["positive"] * 5
        # then the interval brackets the point estimate and repeats exactly
        low, high = bootstrap_ci(golds, preds)
        point = evaluate(golds, preds)["macro_f1"]
        self.assertLessEqual(low, point)
        self.assertGreaterEqual(high, point)
        self.assertEqual((low, high), bootstrap_ci(golds, preds))


class TestAllAspectsCorrect(unittest.TestCase):
    def test_sentence_counts_correct_only_if_all_its_aspects_are(self):
        # given two sentences of two aspects each, one aspect wrong in group 0
        # when the all-aspects-correct rate is computed
        # then only group 1 counts as correct
        rate = all_aspects_correct(
            groups=[0, 0, 1, 1],
            golds=["pos", "pos", "neg", "neg"],
            preds=["pos", "neg", "neg", "neg"],
        )
        self.assertEqual(rate, 0.5)
