"""Before-conditions tests (plan.md 3.3, conditions 1-2). Given/when/then.

The predictor is injected, so these run without model weights. The live
torch predictor is smoke-tested separately, not in unit tests.
"""

import unittest

from src.data.atsa import AtsaRow
from src.data.mams import load_mams_atsa
from src.eval.before import (
    condition1_text,
    condition2_text,
    normalize_label,
    run_condition,
)

ROWS = [
    AtsaRow(0, "I loved the @food but the service was slow", "food", "positive", 13, 17),
    AtsaRow(0, "I loved the @food but the service was slow", "service", "negative", 26, 33),
    AtsaRow(1, "The menu was fine", "menu", "neutral", 4, 8),
]


def stub_predict(texts: list[str]) -> list[str]:
    return ["neutral"] * len(texts)


class TestConditionInputs(unittest.TestCase):
    def test_condition1_is_sentence_only_preprocessed(self):
        # given an aspect row with a handle in the sentence
        # when building the condition-1 input
        # then it is the preprocessed sentence with no aspect appended
        self.assertEqual(condition1_text(ROWS[0]), "I loved the @user but the service was slow")

    def test_condition2_is_preprocessed_template_pair(self):
        # given an aspect row
        # when building the condition-2 input
        # then it is the template injection from src.data.tokenize, preprocessed
        self.assertEqual(
            condition2_text(ROWS[1]),
            "I loved the @user but the service was slow The sentiment towards service is",
        )


class TestNormalizeLabel(unittest.TestCase):
    def test_config_id2label_values_map_case_insensitively(self):
        # given the checkpoint config's id2label strings (e.g. "Negative")
        # when normalized
        # then they map to our lowercase labels
        self.assertEqual(normalize_label("Negative"), "negative")
        self.assertEqual(normalize_label("NEUTRAL"), "neutral")
        self.assertEqual(normalize_label("positive"), "positive")

    def test_positional_names_rejected(self):
        # given array-position names like LABEL_2 (plan.md: never by position)
        # when normalized
        # then ValueError, not a silent mislabel
        with self.assertRaises(ValueError):
            normalize_label("LABEL_2")
        with self.assertRaises(ValueError):
            normalize_label("whatever")


class TestRunCondition(unittest.TestCase):
    def test_golds_and_preds_align(self):
        # given three rows and a stub predictor
        # when the condition runs
        # then golds are the row polarities and preds are the stub outputs
        golds, preds = run_condition(ROWS, condition2_text, stub_predict)
        self.assertEqual(golds, ["positive", "negative", "neutral"])
        self.assertEqual(preds, ["neutral", "neutral", "neutral"])

    def test_wires_into_metrics(self):
        # given the stub outputs on the same rows
        # when scored by the metrics module
        # then accuracy is 1/3 and every prediction counted
        from src.eval.metrics import evaluate

        golds, preds = run_condition(ROWS, condition1_text, stub_predict)
        report = evaluate(golds, preds)
        self.assertAlmostEqual(report["accuracy"], 1 / 3)
        self.assertEqual(sum(sum(r.values()) for r in report["confusion_matrix"].values()), 3)

    def test_predictor_length_mismatch_raises(self):
        # given a predictor returning fewer predictions than rows
        # when the condition runs
        # then ValueError, never silently misaligned golds
        with self.assertRaises(ValueError):
            run_condition(ROWS, condition1_text, lambda texts: ["neutral"])

    def test_real_loader_rows_are_runnable(self):
        # given the first 5 real MAMS test rows
        # when the condition runs with the stub
        # then it completes and golds match the loader
        rows = load_mams_atsa("test")[:5]
        golds, preds = run_condition(rows, condition2_text, stub_predict)
        self.assertEqual(golds, [r.polarity for r in rows])
        self.assertEqual(len(preds), 5)
