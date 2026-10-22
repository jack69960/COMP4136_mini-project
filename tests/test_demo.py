"""demo.py tests: case loading and aspect-level prediction."""

import unittest

from src.eval.demo import Case, demo_cases, load_cases
from tests.stubs import StubPredictor


class TestLoadCases(unittest.TestCase):
    def test_loads_jsonl_with_aspects(self):
        # given a case file with sentences and aspect lists
        # when loaded
        # then one Case per line with aspects and source preserved
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.jsonl"
            path.write_text(
                json.dumps({"sentence": "Great food but slow service.", "aspects": ["food", "service"], "source": "test"})
                + "\n"
            )
            cases = load_cases(path)
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0].sentence, "Great food but slow service.")
        self.assertEqual(cases[0].aspects, ["food", "service"])
        self.assertEqual(cases[0].source, "test")

    def test_missing_aspects_rejected(self):
        # given a case without an aspects list (the demo needs targets)
        # when loaded
        # then ValueError - silently predicting on no aspect is meaningless
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.jsonl"
            path.write_text(json.dumps({"sentence": "no aspects here"}) + "\n")
            with self.assertRaises(ValueError):
                load_cases(path)


class TestMain(unittest.TestCase):
    def test_factory_called_once_and_bad_label_rejected_before_write(self):
        # given a checkpoint whose label set does not contain its own prediction
        # when the demo runs
        # then the model loads once, nothing is written, and ValueError surfaces
        import json
        import tempfile
        from pathlib import Path

        from src.eval import demo

        class BadPredictor:
            labels = ("negative",)
            device = "stub"

            def __call__(self, texts):
                return ["positive"] * len(texts)

        calls = []

        def factory():
            calls.append(1)
            return BadPredictor()

        with tempfile.TemporaryDirectory() as tmp:
            cases = Path(tmp) / "cases.jsonl"
            cases.write_text(json.dumps({"sentence": "great food", "aspects": ["food"]}) + "\n")
            out = Path(tmp) / "out.jsonl"
            with self.assertRaises(ValueError):
                demo.main(["--cases", str(cases), "--out", str(out)], predictor_factory=factory)
            self.assertFalse(out.exists())
        self.assertEqual(len(calls), 1)


class TestDemoCases(unittest.TestCase):
    def test_one_prediction_per_aspect_in_order(self):
        # given two cases and a stub predictor
        # when run
        # then records preserve case order and aspect order, one pred each
        cases = [Case("a", ["food", "service"]), Case("b", ["price"])]
        records = demo_cases(cases, StubPredictor())
        self.assertEqual([(r["sentence"], r["aspect"], r["pred"]) for r in records],
                         [("a", "food", "neutral"), ("a", "service", "neutral"), ("b", "price", "neutral")])
        # default gold empty (case files may omit it)
        self.assertEqual(records[0]["gold"], "")

    def test_gold_preserved_when_present(self):
        cases = [Case("a", ["food"], gold={"food": "positive"})]
        self.assertEqual(demo_cases(cases, StubPredictor())[0]["gold"], "positive")

    def test_dataset_and_prediction_order_stable(self):
        # given a longer case list
        # when run
        # then the number of predictions equals the number of aspects
        cases = [Case("a", ["x", "y", "z"]), Case("b", ["w"])]
        self.assertEqual(len(demo_cases(cases, StubPredictor())), 4)
