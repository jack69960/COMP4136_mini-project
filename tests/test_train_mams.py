"""train_mams.py tests: dataset building, label mapping, arg plumbing (no GPU)."""

import unittest
from pathlib import Path
from types import SimpleNamespace

from src.data.atsa import AtsaRow
from src.train.train_mams import (
    build_examples,
    encode_label,
    make_compute_metrics,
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
        # then ValueError: conflict belongs to the two-stage 4-label transfer model
        with self.assertRaises(ValueError):
            encode_label("conflict", {"negative": 0, "neutral": 1, "positive": 2})


class TestComputeMetrics(unittest.TestCase):
    def test_macro_f1_over_three_labels(self):
        # given validation logits and gold label ids
        # when the trainer metric callback scores them
        # then it reports macro-F1 and accuracy over the 3-label map
        import numpy as np

        label_to_id = {"negative": 0, "neutral": 1, "positive": 2}
        compute = make_compute_metrics(label_to_id)
        eval_pred = SimpleNamespace(
            predictions=np.array([[0.1, 0.2, 0.7], [0.6, 0.3, 0.1], [0.2, 0.6, 0.2]]),
            label_ids=np.array([2, 0, 1]),
        )
        metrics = compute(eval_pred)
        self.assertAlmostEqual(metrics["macro_f1"], 1.0)
        self.assertAlmostEqual(metrics["accuracy"], 1.0)

    def test_wrong_predictions_lower_macro_f1(self):
        import numpy as np

        label_to_id = {"negative": 0, "neutral": 1, "positive": 2}
        eval_pred = SimpleNamespace(
            predictions=np.array([[0.7, 0.2, 0.1], [0.6, 0.3, 0.1], [0.6, 0.2, 0.2]]),
            label_ids=np.array([2, 0, 1]),
        )
        metrics = make_compute_metrics(label_to_id)(eval_pred)
        self.assertLess(metrics["macro_f1"], 1.0)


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
        # then each seed lands in its own directory (one session per seed)
        args = parse_args(["--seed", "2"])
        self.assertEqual(args.output_dir, Path("results/checkpoints/mams-seed2"))

    def test_resume_flag(self):
        args = parse_args(["--resume-from-checkpoint"])
        self.assertTrue(args.resume_from_checkpoint)

    def test_limit_scopes_output_to_a_smoke_dir(self):
        # given a smoke run with --limit and no explicit output dir
        # when parsed
        # then it cannot overwrite a real per-seed checkpoint
        args = parse_args(["--limit", "256", "--seed", "0"])
        self.assertEqual(args.output_dir, Path("results/checkpoints/mams-smoke0"))
