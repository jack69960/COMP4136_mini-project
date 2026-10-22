"""dump_run.py tests: per-row prediction dumps for error analysis."""

import unittest

from src.data.atsa import AtsaRow
from src.eval.before import condition2_text
from src.eval.dump_run import dump_rows, parse_args
from tests.stubs import StubPredictor


class TestDumpRows(unittest.TestCase):
    def test_row_shape_carries_grouping_and_correctness(self):
        # given scored rows and their predictions
        # when dumped
        # then each record carries text/term/gold/pred/ok plus sentence_id
        # (the MAMS all-aspects-correct grouping key) and a run identity prefix
        rows = [
            AtsaRow(0, "the food was great", "food", "positive", 0, 0),
            AtsaRow(1, "slow service", "service", "negative", 0, 0),
        ]
        records = dump_rows(rows, ["positive", "positive"], condition2_text, identity="after:mams-seed0")
        self.assertEqual(len(records), 2)
        first = records[0]
        self.assertEqual(first["sentence_id"], 0)
        self.assertEqual(first["text"], "the food was great The sentiment towards food is")  # model input, cond-2 template
        self.assertEqual(first["term"], "food")
        self.assertEqual(first["gold"], "positive")
        self.assertEqual(first["pred"], "positive")
        self.assertTrue(first["ok"])
        self.assertEqual(first["run"], "after:mams-seed0")
        self.assertFalse(records[1]["ok"])  # gold negative, pred positive

    def test_empty_run_dumps_nothing(self):
        self.assertEqual(dump_rows([], [], condition2_text, identity="x"), [])

    def test_length_mismatch_raises(self):
        rows = [AtsaRow(0, "t", "a", "positive", 0, 0)]
        with self.assertRaises(ValueError):
            dump_rows(rows, ["positive", "negative"], condition2_text, identity="x")


class TestParseArgs(unittest.TestCase):
    def test_identity_and_dataset(self):
        # given a run identity and dataset
        # when parsed
        # then identity/dataset/conditions are captured, limit supported
        args = parse_args(["before:mams-seed0", "mams"])
        self.assertEqual(args.identity, "before:mams-seed0")
        self.assertEqual(args.dataset, "mams")
        self.assertEqual(args.condition, 2)
        self.assertIsNone(args.checkpoint)  # default: frozen base checkpoint

    def test_checkpoint_flag_captured(self):
        # given a fine-tuned checkpoint dir
        # when parsed
        # then it is captured for the after-model dump
        args = parse_args(["after:mams-seed0", "mams", "--checkpoint", "results/checkpoints/mams-seed0"])
        self.assertEqual(args.checkpoint, "results/checkpoints/mams-seed0")

    def test_condition_1_allowed(self):
        args = parse_args(["before:tweeteval", "tweeteval", "--condition", "1"])
        self.assertEqual(args.condition, 1)

    def test_bad_condition_rejected(self):
        with self.assertRaises(SystemExit):
            parse_args(["x", "mams", "--condition", "9"])


class TestMain(unittest.TestCase):
    def test_writes_jsonl_dump(self):
        # given a stubbed predictor and temp results dir
        # when main runs on a small MAMS slice
        # then one JSONL record per row lands in results/dump.jsonl
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from src.eval import dump_run

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(dump_run, "RESULTS", Path(tmp)):
                dump_run.main(
                    ["stub:run", "mams", "--limit", "4"],
                    predictor_factory=lambda: StubPredictor(),
                )
            out = Path(tmp) / "dump.jsonl"
            records = [json.loads(line) for line in out.read_text().splitlines()]
        self.assertEqual(len(records), 4)
        self.assertTrue(all(r["run"] == "stub:run" for r in records))
        self.assertTrue(all("pred" in r and "gold" in r and "ok" in r for r in records))
        self.assertTrue(all(r["dataset"] == "mams" and r["split"] == "test" and r["condition"] == 2 for r in records))
        self.assertTrue(all(r["limit"] == 4 for r in records))

    def test_rerun_replaces_same_identity_instead_of_duplicating(self):
        # given a dump already written for one identity
        # when the same identity is re-run
        # then its old records are replaced, not appended as duplicates
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from src.eval import dump_run

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(dump_run, "RESULTS", Path(tmp)):
                dump_run.main(["stub:run", "mams", "--limit", "4"], predictor_factory=lambda: StubPredictor())
                dump_run.main(["stub:run", "mams", "--limit", "4"], predictor_factory=lambda: StubPredictor())
            records = [json.loads(line) for line in (Path(tmp) / "dump.jsonl").read_text().splitlines()]
        self.assertEqual(len(records), 4)

    def test_checkpoint_flag_reaches_the_predictor(self):
        # given --checkpoint for an after-model dump
        # when main builds its default predictor factory
        # then TorchPredictor is constructed with that checkpoint
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from src.eval import dump_run

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(dump_run, "RESULTS", Path(tmp)),
            patch.object(dump_run, "TorchPredictor") as fake_cls,
        ):
            fake_cls.return_value = StubPredictor()
            dump_run.main(["after:mams-seed0", "mams", "--checkpoint", "results/checkpoints/mams-seed0", "--limit", "2"])
        fake_cls.assert_called_once_with("results/checkpoints/mams-seed0")
