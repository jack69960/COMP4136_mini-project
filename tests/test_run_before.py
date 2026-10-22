"""run_before.py tests: JSONL row shape and dataset wiring (no model runs)."""

import unittest

from src.data.atsa import AtsaRow
from src.eval.before import condition2_text
from src.eval.run_before import build_row, dataset_split, merge_rows, parse_args
from tests.stubs import StubPredictor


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
        self.assertEqual(row["confusion_matrix"], {"neutral": {"neutral": 100}})
        self.assertEqual(row["model_revision"], "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7")
        self.assertTrue(row["code_sha"])  # provenance: which commit produced this row

    def test_optional_seed_key(self):
        # given after-rows must record which seed produced them
        # when build_row is called with a seed
        # then the row carries it (and omits it for before-rows)
        report = {"accuracy": 0.5, "macro_f1": 0.5, "per_class": {}, "confusion_matrix": {}}
        self.assertEqual(build_row(3, "mams", "test", 3, report, seed=1)["seed"], 1)
        self.assertNotIn("seed", build_row(1, "mams", "test", 3, report))


class TestMergeRows(unittest.TestCase):
    def test_seed_extends_the_key(self):
        # given rows differing only by seed (same condition/dataset/split)
        # when a fresh row for the same key is merged in
        # then all three survive: each seed is its own experiment, last write wins per seed
        import json
        import tempfile
        from pathlib import Path

        fresh = {"condition": 3, "dataset": "mams", "split": "test", "seed": 0, "n": 3}
        existing = [
            {"condition": 3, "dataset": "mams", "split": "test", "seed": 0, "n": 1},
            {"condition": 3, "dataset": "mams", "split": "test", "seed": 1, "n": 2},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "after.jsonl"
            merge_rows(out, existing)
            merge_rows(out, [fresh])
            kept = [r for r in map(json.loads, out.read_text().splitlines())]
        self.assertEqual([r["n"] for r in kept], [2, 3])  # seed-0 rewritten last, seed-1 untouched

    def test_limit_extends_the_key(self):
        # given a full row and a smoke row for the same run identity
        # when both are merged
        # then they coexist: a smoke run never replaces the full result
        import json
        import tempfile
        from pathlib import Path

        full = {"condition": 1, "dataset": "mams", "split": "test", "n": 1336}
        smoke = {"condition": 1, "dataset": "mams", "split": "test", "n": 256, "limit": 256}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "before.jsonl"
            merge_rows(out, [full])
            merge_rows(out, [smoke])
            kept = [json.loads(line) for line in out.read_text().splitlines()]
        self.assertEqual(len(kept), 2)
        self.assertIn(full, kept)
        self.assertIn(smoke, kept)

    def test_method_extends_the_key(self):
        # given a condition row and a baseline row on the same (dataset, split, seed=0)
        # when both merged (baseline rows carry method, not condition)
        # then they coexist: a rerun of either replaces only its own row
        import json
        import tempfile
        from pathlib import Path

        cond_row = {"condition": 3, "dataset": "mams", "split": "test", "seed": 0, "n": 1336}
        baseline = {"method": "tfidf_lr", "dataset": "mams", "split": "test", "seed": 0, "n": 1120}
        baseline_fresh = {"method": "tfidf_lr", "dataset": "mams", "split": "test", "seed": 0, "n": 999}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "after.jsonl"
            merge_rows(out, [cond_row])
            merge_rows(out, [baseline])
            merge_rows(out, [baseline_fresh])
            kept = [r for r in map(json.loads, out.read_text().splitlines())]
        self.assertEqual(len(kept), 2)
        self.assertIn(cond_row, kept)
        self.assertEqual([r["n"] for r in kept if "method" in r], [999])  # replaced, not duplicated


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
        # when rows are prepared for scoring — conflict is excluded, so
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


class TestScoreSplit(unittest.TestCase):
    def test_returns_aligned_golds_preds_report_and_ci(self):
        # given three MAMS rows and a stub predictor
        # when the slice is scored through the shared helper
        # then golds/preds align with the rows, report has both metrics,
        # and ci is a 2-tuple of floats
        from src.data.mams import load_mams_atsa
        from src.eval.run_before import score_split

        rows = load_mams_atsa("test")[:3]
        golds, preds, report, ci = score_split(rows, condition2_text, StubPredictor())
        self.assertEqual(len(golds), 3)
        self.assertEqual(preds, ["neutral"] * 3)
        self.assertIn("macro_f1", report)
        self.assertIn("accuracy", report)
        self.assertEqual(len(ci), 2)
        self.assertLessEqual(ci[0], ci[1])

    def test_extra_row_fields_atsa_vs_tweeteval(self):
        # given an ATSA dataset and a tweet dataset
        # when the shared extra row fields are built
        # then ATSA rows carry the all-aspects-correct rate too, tweet rows
        # only the CI (grouping by sentence would fake a metric there)
        from src.data.mams import load_mams_atsa
        from src.eval.run_before import extra_row_fields

        rows = load_mams_atsa("test")[:6]
        golds = [r.polarity for r in rows]
        fields = extra_row_fields("mams", rows, golds, ["neutral"] * 6, (0.123456, 0.234567))
        self.assertEqual(fields["ci_macro_f1"], [0.1235, 0.2346])
        self.assertIn("all_aspects_correct", fields)

        tweet_rows = [AtsaRow(i, "t", "t", "neutral", 0, 0) for i in range(3)]
        fields = extra_row_fields("tweeteval", tweet_rows, ["neutral"] * 3, ["neutral"] * 3, (0.1, 0.2))
        self.assertNotIn("all_aspects_correct", fields)
        self.assertEqual(fields["ci_macro_f1"], [0.1, 0.2])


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
                run_before.main(argv, predictor_factory=lambda: StubPredictor())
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
        stale = {"condition": 1, "dataset": "mams", "split": "test", "n": 999, "macro_f1": 0.0, "limit": 3}
        foreign = {"condition": 2, "dataset": "semeval", "split": "test", "n": 1134, "macro_f1": 0.5}
        rows = self._run(["mams", "--split", "test", "--limit", "3", "--conditions", "1"],
                         seed_lines=[stale, foreign])
        mams_rows = [r for r in rows if r["dataset"] == "mams" and r["condition"] == 1]
        self.assertEqual(len(mams_rows), 1)
        self.assertEqual(mams_rows[0]["n"], 3)  # fresh, not the stale n=999
        self.assertIn(foreign, rows)

    def test_limited_run_is_tagged(self):
        # given a smoke run with --limit
        # when it writes results
        # then the row records the limit so the merge key cannot overwrite a full row
        rows = self._run(["mams", "--limit", "3", "--conditions", "1"])
        self.assertEqual(rows[0]["limit"], 3)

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
                predictor_factory=lambda: StubPredictor(),
            )
        # and condition 1 alone is accepted (the forgetting sweep)
        rows = self._run(["tweeteval", "--split", "test", "--limit", "3", "--conditions", "1"])
        self.assertEqual([r["condition"] for r in rows], [1])

    def test_mams_rows_carry_all_aspects_correct(self):
        # given MAMS sentences carry several aspect terms (stricter all-aspects rate)
        # when a before-run scores MAMS
        # then each row also carries the all-aspects-correct rate, grouped by sentence
        rows = self._run(["mams", "--split", "test", "--limit", "12", "--conditions", "1"])
        self.assertIn("all_aspects_correct", rows[0])

    def test_tweeteval_rows_omit_all_aspects_correct(self):
        # given tweeteval rows have one label per tweet (grouping is a no-op there)
        # when the forgetting sweep runs
        # then the row omits the rate (it would just duplicate accuracy)
        rows = self._run(["tweeteval", "--split", "test", "--limit", "3", "--conditions", "1"])
        self.assertNotIn("all_aspects_correct", rows[0])
