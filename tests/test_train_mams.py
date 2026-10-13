"""train_mams.py tests: dataset building, label mapping, arg plumbing (no GPU)."""

import unittest
from pathlib import Path

from src.data.atsa import AtsaRow
from src.train.train_mams import (
    build_examples,
    encode_label,
    output_dir_for,
    parse_args,
)


def _row(text: str, term: str, polarity: str) -> AtsaRow:
    return AtsaRow(sentence_id=0, text=text, term=term, polarity=polarity, from_offset=0, to_offset=0)


class _StubTokenizer:
    """Minimal stand-in: fixed-length ids so no vocabulary is loaded."""

    def __call__(self, texts, **kwargs):
        return {
            "input_ids": [[7, 7, 7, 7] for _ in texts],
            "attention_mask": [[1, 1, 1, 1] for _ in texts],
        }


class TestBuildExamples(unittest.TestCase):
    def test_template_inputs_and_label_ids(self):
        # given ATSA rows and the 0/1/2 -> neg/neu/pos map from config.id2label
        # when training examples are built (condition 3 = condition 2's template)
        # then each example carries the preprocessed template text, its mask and the label id
        rows = [
            _row("the food was great", "food", "positive"),
            _row("slow service", "service", "negative"),
            _row("the menu", "menu", "neutral"),
        ]
        examples = build_examples(rows, _StubTokenizer(), {"negative": 0, "neutral": 1, "positive": 2})
        self.assertEqual(len(examples), 3)
        self.assertEqual(examples[0]["labels"], 2)
        self.assertEqual(examples[1]["labels"], 0)
        self.assertEqual(examples[2]["labels"], 1)
        self.assertEqual(examples[0]["input_ids"], [7, 7, 7, 7])
        self.assertEqual(examples[0]["attention_mask"], [1, 1, 1, 1])

    def test_conflict_label_rejected(self):
        # given a SemEval-only polarity appears in what must be a 3-label fit
        # when the label id is resolved
        # then ValueError: conflict belongs to the two-stage Phase 3 model (plan.md 3.2)
        with self.assertRaises(ValueError):
            encode_label("conflict", {"negative": 0, "neutral": 1, "positive": 2})


class TestParseArgs(unittest.TestCase):
    def test_defaults(self):
        # given no args
        # when parsed
        # then locked defaults: seed 0, 3 epochs, lr 2e-5, output dir names the seed
        args = parse_args([])
        self.assertEqual(args.seed, 0)
        self.assertEqual(args.epochs, 3)
        self.assertEqual(args.lr, 2e-5)
        self.assertEqual(args.output_dir, output_dir_for(0))

    def test_seed_scopes_output_dir(self):
        # given a seed
        # when the default output dir is resolved
        # then each seed lands in its own directory (one session per seed, plan.md 3.3)
        args = parse_args(["--seed", "2"])
        self.assertEqual(args.output_dir, Path("results/checkpoints/mams-seed2"))

    def test_resume_flag(self):
        args = parse_args(["--resume-from-checkpoint"])
        self.assertTrue(args.resume_from_checkpoint)
