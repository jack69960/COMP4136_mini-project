"""run_before.py tests: JSONL row shape and dataset wiring (no model runs)."""

import unittest

from src.eval.run_before import build_row, dataset_split, parse_args


class TestBuildRow(unittest.TestCase):
    def test_row_shape(self):
        # given condition 1 metrics terms
        # when a results row is built
        # then it carries the identifying keys and rounded metrics
        row = build_row(
            condition=1,
            dataset="mams",
            split="test",
            n=1336,
            report={
                "accuracy": 0.4900000001,
                "macro_f1": 0.49123456,
                "per_class": {"neutral": {"f1": 0.5}},
                "confusion_matrix": {"neutral": {"neutral": 100}},
            },
        )
        self.assertEqual(row["condition"], 1)
        self.assertEqual(row["dataset"], "mams")
        self.assertEqual(row["split"], "test")
        self.assertEqual(row["n"], 1336)
        self.assertEqual(row["macro_f1"], 0.4912)
        self.assertEqual(row["accuracy"], 0.49)
        self.assertEqual(row["per_class"], {"neutral": {"f1": 0.5}})
        self.assertNotIn("confusion_matrix", row)  # logged separately, too noisy per class


class TestDatasetSplit(unittest.TestCase):
    def test_known_datasets(self):
        # given the supported dataset names
        # when mapped to loaders
        # then each returns its rows (small slices to stay fast)
        for dataset in ("mams", "semeval", "tweeteval"):
            rows, resolved = dataset_split(dataset, "test")
            self.assertTrue(rows)
            self.assertEqual(resolved, "test")

    def test_unknown_dataset_raises(self):
        with self.assertRaises(ValueError):
            dataset_split("nope", "test")

    def test_semeval_scoring_excludes_conflict(self):
        # given SemEval rows carry a 4th conflict polarity (91 train / 14 test)
        # when rows are prepared for scoring — decision B: 3-class subset, so
        # the frozen 3-label model is never scored on a class it cannot emit
        # then no conflict row reaches the scorer: 3693-91 / 1134-14 rows
        train, _ = dataset_split("semeval", "train")
        test, _ = dataset_split("semeval", "test")
        self.assertTrue(all(r.polarity != "conflict" for r in train))
        self.assertTrue(all(r.polarity != "conflict" for r in test))
        self.assertEqual(len(train), 3693 - 91)
        self.assertEqual(len(test), 1134 - 14)


class TestParseArgs(unittest.TestCase):
    def test_defaults_and_selection(self):
        # given no args
        # when parsed
        # then conditions default to both, split to the dataset's test
        args = parse_args(["mams"])
        self.assertEqual(args.conditions, [1, 2])
        self.assertEqual(args.dataset, "mams")
        # given an explicit condition list
        args = parse_args(["mams", "--conditions", "2", "--split", "val"])
        self.assertEqual(args.conditions, [2])
        self.assertEqual(args.split, "val")


class _StubPredictor:
    """Deterministic stand-in: every text maps to 'neutral'."""

    device = "stub"

    def __call__(self, texts: list[str]) -> list[str]:
        return ["neutral"] * len(texts)


class TestMain(unittest.TestCase):
    def _run(self, argv, seed_lines=()):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from src.eval import run_before

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "before.jsonl"
            if seed_lines:
                out.write_text("".join(json.dumps(r) + "\n" for r in seed_lines))
            with patch.object(run_before, "RESULTS", Path(tmp)):
                run_before.main(argv, predictor_factory=lambda: _StubPredictor())
            return [json.loads(line) for line in out.read_text().splitlines()]

    def test_writes_jsonl_rows_per_condition(self):
        # given a stubbed predictor (no model download) and a temp results dir
        # when main runs conditions 1 and 2 on a 3-row MAMS slice
        # then one JSONL row per condition lands on disk with the right identity
        rows = self._run(["mams", "--split", "test", "--limit", "3"])
        self.assertEqual([r["condition"] for r in rows], [1, 2])
        self.assertTrue(all(r["dataset"] == "mams" and r["n"] == 3 for r in rows))
        self.assertTrue(all(r["split"] == "test" for r in rows))
        self.assertTrue(all("macro_f1" in r and "ci_macro_f1" in r for r in rows))

    def test_rerun_replaces_same_key_keeps_others(self):
        # given an existing results file with a stale row for the same
        # (condition, dataset, split) plus a foreign row
        # when main reruns that combination
        # then the stale row is replaced (last write wins) and the foreign row survives
        stale = {"condition": 1, "dataset": "mams", "split": "test", "n": 999, "macro_f1": 0.0}
        foreign = {"condition": 2, "dataset": "semeval", "split": "test", "n": 1134, "macro_f1": 0.5}
        rows = self._run(["mams", "--split", "test", "--limit", "3", "--conditions", "1"],
                         seed_lines=[stale, foreign])
        mams_rows = [r for r in rows if r["dataset"] == "mams" and r["condition"] == 1]
        self.assertEqual(len(mams_rows), 1)
        self.assertEqual(mams_rows[0]["n"], 3)  # fresh, not the stale n=999
        self.assertIn(foreign, rows)

    def test_tweeteval_rejects_condition_2(self):
        # given TweetEval rows have no aspect term (term is the tweet itself)
        # when main is asked for the template condition
        # then ValueError — a meaningless row must never reach the results log
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from src.eval import run_before

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(run_before, "RESULTS", Path(tmp)), \
                self.assertRaises(ValueError):
            run_before.main(
                ["tweeteval", "--limit", "3"],
                predictor_factory=lambda: _StubPredictor(),
            )
        # and condition 1 alone is accepted (the forgetting sweep)
        rows = self._run(["tweeteval", "--split", "test", "--limit", "3", "--conditions", "1"])
        self.assertEqual([r["condition"] for r in rows], [1])
