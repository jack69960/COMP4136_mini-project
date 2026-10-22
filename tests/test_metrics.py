"""Metrics module tests. Given/when/then, hand-computed expected values."""

import unittest

from src.eval.metrics import (
    all_aspects_correct,
    bootstrap_ci,
    evaluate,
    paired_bootstrap_ci,
)

LABELS3 = ("negative", "neutral", "positive")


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
        # the model (the headline metric is macro-F1, never accuracy)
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

    def test_explicit_labels_keep_conflict_out_of_macro_f1(self):
        # given gold on the 3-class SemEval subset and a prediction of conflict
        # when the macro label set is pinned to the three scored classes
        # then conflict stays a per-class diagnostic but not a macro denominator
        golds = ["positive", "negative", "neutral", "positive"]
        preds = ["positive", "conflict", "neutral", "negative"]
        unpinned = evaluate(golds, preds)
        pinned = evaluate(golds, preds, labels=LABELS3)
        self.assertIn("conflict", pinned["per_class"])
        self.assertEqual(pinned["per_class"]["conflict"]["support"], 0)
        self.assertAlmostEqual(unpinned["macro_f1"], 0.41666666666666663)
        self.assertAlmostEqual(pinned["macro_f1"], 5 / 9)
        self.assertEqual(set(pinned["confusion_matrix"]), {"negative", "neutral", "positive", "conflict"})

    def test_empty_input_raises(self):
        # given no rows
        # when metrics run
        # then ValueError, not ZeroDivisionError
        with self.assertRaises(ValueError):
            evaluate([], [])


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

    def test_clustered_bootstrap_resamples_sentences(self):
        # given two aspects per sentence
        # when confidence intervals are clustered by sentence
        # then the result is deterministic and still brackets the point estimate
        golds = ["positive", "neutral", "negative", "positive", "neutral", "negative"]
        preds = ["positive", "neutral", "positive", "negative", "neutral", "negative"]
        groups = [0, 0, 1, 1, 2, 2]
        low, high = bootstrap_ci(golds, preds, groups=groups)
        point = evaluate(golds, preds)["macro_f1"]
        self.assertLessEqual(low, point)
        self.assertGreaterEqual(high, point)
        self.assertEqual((low, high), bootstrap_ci(golds, preds, groups=groups))

    def test_clustered_bootstrap_rejects_group_length_mismatch(self):
        with self.assertRaises(ValueError):
            bootstrap_ci(["a", "b"], ["a", "b"], groups=[0])

    def test_empty_bootstrap_raises(self):
        with self.assertRaises(ValueError):
            bootstrap_ci([], [])


class TestPairedBootstrapCi(unittest.TestCase):
    def test_paired_delta_ci_brackets_observed_gain(self):
        # given before/after predictions on the same rows
        # when the paired difference is bootstrapped
        # then the interval is deterministic and brackets the observed gain
        golds = ["positive", "negative", "neutral", "positive"] * 10
        before = ["neutral"] * len(golds)
        after = list(golds)
        low, high = paired_bootstrap_ci(golds, before, after)
        observed = evaluate(golds, after)["macro_f1"] - evaluate(golds, before)["macro_f1"]
        self.assertLessEqual(low, observed)
        self.assertGreaterEqual(high, observed)
        self.assertEqual((low, high), paired_bootstrap_ci(golds, before, after))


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

    def test_empty_groups_raise(self):
        with self.assertRaises(ValueError):
            all_aspects_correct([], [], [])
