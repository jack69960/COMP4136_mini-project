"""error_diff.py tests: fixed / persisting / newly-introduced classification."""

import unittest

from src.eval.error_diff import classify, diff_runs, main, parse_args, summarize


def _rec(ok: bool, gold: str, pred: str, sid: int = 0, term: str = "food") -> dict:
    return {"sentence_id": sid, "text": f"t{sid}", "term": term, "gold": gold, "pred": pred, "ok": ok}


class TestClassify(unittest.TestCase):
    def test_truth_table(self):
        # given the four (before ok, after ok) combinations
        # when classified with the error-taxonomy vocabulary
        # then exactly the documented statuses come back
        self.assertEqual(classify(True, True), "correct")
        self.assertEqual(classify(False, True), "fixed")
        self.assertEqual(classify(False, False), "persisting")
        self.assertEqual(classify(True, False), "newly_introduced")


class TestDiffRuns(unittest.TestCase):
    def test_positional_pairing_with_key_check(self):
        # given aligned before/after dumps (same loader order)
        # when diffed
        # then one record per row carries both predictions and a status
        before = [_rec(True, "positive", "positive"), _rec(False, "negative", "positive"), _rec(False, "neutral", "positive")]
        after = [_rec(True, "positive", "positive"), _rec(True, "negative", "negative"), _rec(False, "neutral", "negative")]
        pairs = diff_runs(before, after)
        self.assertEqual([p["status"] for p in pairs], ["correct", "fixed", "persisting"])
        self.assertEqual(pairs[1]["before_pred"], "positive")
        self.assertEqual(pairs[1]["after_pred"], "negative")

    def test_duplicate_terms_in_one_sentence_are_paired_in_order(self):
        # given a sentence with the same aspect term twice (both dumps, same order)
        # when diffed
        # then positional pairing survives the duplicate key (no false mismatch)
        before = [_rec(False, "positive", "negative", sid=1, term="food"), _rec(False, "negative", "positive", sid=1, term="food")]
        after = [_rec(True, "positive", "positive", sid=1, term="food"), _rec(True, "negative", "negative", sid=1, term="food")]
        pairs = diff_runs(before, after)
        self.assertEqual([p["status"] for p in pairs], ["fixed", "fixed"])

    def test_key_mismatch_raises(self):
        # given dumps that do not align (different dataset/split/condition)
        # when diffed
        # then ValueError - a silently misaligned taxonomy is worse than none
        with self.assertRaises(ValueError):
            diff_runs([_rec(False, "positive", "negative", sid=0, term="food")], [_rec(False, "positive", "negative", sid=1, term="food")])

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            diff_runs([_rec(True, "positive", "positive")], [])

    def test_run_metadata_mismatch_raises(self):
        # given dumps from different datasets/conditions but identical keys
        # when diffed
        # then ValueError, not a silently mixed taxonomy
        before = [_rec(True, "positive", "positive") | {"dataset": "mams", "split": "test", "condition": 2, "limit": None}]
        after = [_rec(True, "positive", "positive") | {"dataset": "mams", "split": "test", "condition": 1, "limit": None}]
        with self.assertRaises(ValueError):
            diff_runs(before, after)

    def test_limited_and_full_dumps_never_pair(self):
        # given one full dump and one smoke dump of the same run
        # when diffed
        # then ValueError: a 4-row smoke dump cannot stand in for the full run
        before = [_rec(True, "positive", "positive") | {"dataset": "mams", "split": "test", "condition": 2, "limit": None}]
        after = [_rec(True, "positive", "positive") | {"dataset": "mams", "split": "test", "condition": 2, "limit": 4}]
        with self.assertRaises(ValueError):
            diff_runs(before, after)


class TestSummarize(unittest.TestCase):
    def test_counts_and_accuracy_delta(self):
        # given mixed statuses
        # when summarized
        # then counts per status plus before/after accuracy are returned
        before = [_rec(True, "positive", "positive"), _rec(False, "negative", "positive"), _rec(False, "neutral", "positive")]
        after = [_rec(True, "positive", "positive"), _rec(True, "negative", "negative"), _rec(False, "neutral", "negative")]
        summary = summarize(diff_runs(before, after))
        self.assertEqual(summary["n"], 3)
        self.assertEqual(summary["correct"], 1)
        self.assertEqual(summary["fixed"], 1)
        self.assertEqual(summary["persisting"], 1)
        self.assertEqual(summary["newly_introduced"], 0)
        self.assertAlmostEqual(summary["before_acc"], 1 / 3)
        self.assertAlmostEqual(summary["after_acc"], 2 / 3)


class TestMain(unittest.TestCase):
    def test_reports_paired_delta_ci(self):
        # given a dump with before and after identities
        # when main pairs them
        # then it prints the paired macro-F1 difference interval
        import contextlib
        import io
        import json
        import tempfile
        from pathlib import Path

        meta = {"dataset": "mams", "split": "test", "condition": 2, "limit": None}
        before = [_rec(False, "negative", "positive") | meta]
        after = [_rec(True, "negative", "negative") | meta]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dump.jsonl"
            path.write_text(
                "".join(json.dumps(record | {"run": run}) + "\n" for run, records in (("b", before), ("a", after)) for record in records)
            )
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                main(["--before", "b", "--after", "a", "--dump", str(path)])
        self.assertIn("delta macro-F1 95% CI", out.getvalue())


class TestParseArgs(unittest.TestCase):
    def test_two_identities(self):
        args = parse_args(["--before", "before:mams", "--after", "after:mams-seed0"])
        self.assertEqual(args.before, "before:mams")
        self.assertEqual(args.after, "after:mams-seed0")
        self.assertIsNone(args.out)

    def test_out_optional(self):
        args = parse_args(["--before", "b", "--after", "a", "--out", "x.jsonl"])
        self.assertEqual(args.out, "x.jsonl")
