"""run_after.py tests: condition-3 rows keyed by seed, checkpoint wiring (no model)."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.eval.run_after import main, parse_args
from tests.stubs import StubPredictor


class TestParseArgs(unittest.TestCase):
    def test_required_checkpoint_and_seed(self):
        # given a checkpoint dir and a seed
        # when parsed
        # then both are required (a row must record which seed produced it)
        args = parse_args(["results/checkpoints/mams-seed0", "mams", "--seed", "0"])
        self.assertEqual(args.checkpoint, "results/checkpoints/mams-seed0")
        self.assertEqual(args.seed, 0)
        self.assertEqual(args.dataset, "mams")
        self.assertIsNone(args.split)  # resolved to "test" in main

    def test_seed_derived_from_checkpoint_dir(self):
        # given the standard per-seed checkpoint dir name (mams-seed<N>)
        # when --seed is omitted
        # then the seed is derived from the dir, so a row can never be
        # mislabelled by a typo'd --seed against the wrong checkpoint
        args = parse_args(["results/checkpoints/mams-seed2", "mams"])
        self.assertEqual(args.seed, 2)
        args = parse_args(["results/checkpoints/mams-seed2/", "semeval"])
        self.assertEqual(args.seed, 2)

    def test_seed_required_without_derivable_name(self):
        # given a checkpoint dir that carries no seed suffix
        # when --seed is omitted
        # then SystemExit: an unlabelled row must never reach the results log
        with self.assertRaises(SystemExit):
            parse_args(["my-checkpoint", "mams"])

    def test_explicit_seed_overrides_dir(self):
        args = parse_args(["results/checkpoints/mams-seed2", "mams", "--seed", "7"])
        self.assertEqual(args.seed, 7)


class TestMain(unittest.TestCase):
    def _run(self, argv):
        from src.eval import run_after

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "after.jsonl"
            with patch.object(run_after, "RESULTS", Path(tmp)):
                main(argv, predictor_factory=lambda: StubPredictor())
            return [json.loads(line) for line in out.read_text().splitlines()]

    def test_writes_seed_keyed_row_with_template_input(self):
        # given a stubbed predictor over a fine-tuned checkpoint
        # when condition 3 runs on a MAMS slice
        # then the row carries condition=3, the seed, and the condition-2 template
        rows = self._run(["results/checkpoints/mams-seed0", "mams", "--seed", "0", "--limit", "3"])
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["condition"], 3)
        self.assertEqual(row["method"], "condition3")
        self.assertEqual(row["seed"], 0)
        self.assertEqual(row["dataset"], "mams")
        self.assertEqual(row["n"], 3)
        self.assertTrue(all("macro_f1" in r for r in rows))
        self.assertIn("all_aspects_correct", row)

    def test_same_seed_rerun_replaces_other_seeds_survive(self):
        # given existing rows for seed 0 and seed 1 on the same key
        # when seed 0 is rerun
        # then only the seed-0 row is replaced (merge key includes the seed)
        from src.eval import run_after

        stale = {
            "condition": 3,
            "method": "condition3",
            "dataset": "mams",
            "split": "test",
            "seed": 0,
            "n": 999,
            "limit": 3,
        }
        other = {
            "condition": 3,
            "method": "condition3",
            "dataset": "mams",
            "split": "test",
            "seed": 1,
            "n": 1336,
            "limit": 3,
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "after.jsonl"
            out.write_text("".join(json.dumps(r) + "\n" for r in [stale, other]))
            with patch.object(run_after, "RESULTS", Path(tmp)):
                main(
                    ["ckpt", "mams", "--seed", "0", "--limit", "3"],
                    predictor_factory=lambda: StubPredictor(),
                )
            kept = [json.loads(line) for line in out.read_text().splitlines()]
        self.assertEqual(len(kept), 2)
        fresh = [r for r in kept if r["seed"] == 0]
        self.assertEqual(fresh[0]["n"], 3)  # not the stale 999
        self.assertIn(other, kept)

    def test_direct_and_adapted_transfer_are_separate_rows(self):
        # given direct (3-label) and adapted (4-label) SemEval runs for one seed
        # when both are merged into the same results file
        # then both survive with distinct method values
        class AdaptedPredictor:
            labels = ("negative", "neutral", "positive", "conflict")
            device = "stub"

            def __call__(self, texts):
                return ["neutral"] * len(texts)

        from src.eval import run_after

        with tempfile.TemporaryDirectory() as tmp, patch.object(run_after, "RESULTS", Path(tmp)):
            main(
                ["results/checkpoints/mams-seed0", "semeval", "--seed", "0"],
                predictor_factory=lambda: StubPredictor(),
            )
            main(
                ["results/checkpoints/transfer-seed0", "semeval", "--seed", "0"],
                predictor_factory=lambda: AdaptedPredictor(),
            )
            rows = [json.loads(line) for line in (Path(tmp) / "after.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertEqual({row["method"] for row in rows}, {"direct_transfer", "adapted_transfer"})

    def test_semeval_four_label_model_logs_conflict_diagnostic(self):
        # given a checkpoint that emits conflict on every SemEval row
        # when the after-run scores the 3-class subset
        # then the headline macro-F1 stays over 3 classes and the excluded
        # conflict rows are measured separately
        class ConflictPredictor:
            labels = ("negative", "neutral", "positive", "conflict")
            device = "stub"

            def __call__(self, texts):
                return ["conflict"] * len(texts)

        from src.eval import run_after

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(run_after, "RESULTS", Path(tmp)):
                main(
                    ["ckpt", "semeval", "--seed", "0"],
                    predictor_factory=lambda: ConflictPredictor(),
                )
            row = json.loads((Path(tmp) / "after.jsonl").read_text().splitlines()[0])
        self.assertEqual(row["macro_f1"], 0.0)
        self.assertEqual(row["conflict_predictions"], 1120)
        self.assertEqual(row["conflict_diagnostic"]["gold"], 14)
        self.assertEqual(row["conflict_diagnostic"]["tp"], 14)

    def test_tweeteval_forgetting_uses_sentence_only_input(self):
        # given the forgetting sweep must match condition 1's sentence-only input
        # when condition 3 runs on tweeteval through the stub
        # then the texts are sentence-only (no template), so before/after is comparable
        predictor = StubPredictor()
        from src.eval import run_after

        with tempfile.TemporaryDirectory() as tmp, patch.object(run_after, "RESULTS", Path(tmp)):
            main(
                ["ckpt", "tweeteval", "--seed", "0", "--limit", "3"],
                predictor_factory=lambda: predictor,
            )
        self.assertTrue(all("The sentiment towards" not in t for t in predictor.texts))
