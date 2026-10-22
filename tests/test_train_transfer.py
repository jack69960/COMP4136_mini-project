"""train_transfer.py tests: 4-label head expansion.

The pure tensor ops run on tiny in-memory tensors/models, so nothing here
downloads weights.
"""

import unittest
from pathlib import Path

import torch
from transformers import RobertaConfig, RobertaForSequenceClassification

from src.train.train_transfer import (
    attach_head,
    expand_classifier,
    four_label_map,
    parse_args,
)

LABELS3 = ("negative", "neutral", "positive")


class TestFourLabelMap(unittest.TestCase):
    def test_conflict_appended_as_id_3(self):
        # given the 3-label checkpoint order
        # when the training map is built
        # then conflict is the fourth id and the learned rows 0-2 are untouched
        self.assertEqual(four_label_map(LABELS3), {"negative": 0, "neutral": 1, "positive": 2, "conflict": 3})

    def test_conflict_already_present_rejected(self):
        # given a 4-label head expanded twice
        # when the map is built again
        # then ValueError - double expansion would silently renumber labels
        with self.assertRaises(ValueError):
            four_label_map(("negative", "neutral", "positive", "conflict"))


class TestExpandClassifier(unittest.TestCase):
    def test_rows_preserved_and_mean_init(self):
        # given a 3-label classifier weight/bias
        # when expanded with the default "mean" init
        # then the three learned rows are untouched and the conflict row is
        # their mean (a documented init, no RNG to seed)
        weight = torch.arange(6, dtype=torch.float32).reshape(3, 2)
        bias = torch.tensor([0.1, 0.2, 0.3])
        new_weight, new_bias = expand_classifier(weight, bias, "mean")
        self.assertEqual(new_weight.shape, (4, 2))
        self.assertTrue(torch.equal(new_weight[:3], weight))
        self.assertTrue(torch.allclose(new_weight[3], weight.mean(0)))
        self.assertEqual(new_bias.shape, (4,))
        self.assertTrue(torch.equal(new_bias[:3], bias))
        self.assertEqual(new_bias[3].item(), 0.0)

    def test_zeros_init(self):
        weight = torch.ones(3, 2)
        new_weight, new_bias = expand_classifier(weight, bias=torch.zeros(3), init="zeros")
        self.assertTrue(torch.equal(new_weight[3], torch.zeros(2)))
        self.assertEqual(new_bias[3].item(), 0.0)

    def test_random_init_seeded_and_distinct(self):
        weight = torch.ones(3, 4)
        a, _ = expand_classifier(weight, torch.zeros(3), "random", seed=0)
        b, _ = expand_classifier(weight, torch.zeros(3), "random", seed=0)
        c, _ = expand_classifier(weight, torch.zeros(3), "random", seed=1)
        self.assertTrue(torch.equal(a, b))  # same seed reproducible
        self.assertFalse(torch.equal(a, c))  # different seed differs
        self.assertFalse(torch.equal(a[3], torch.zeros(4)))

    def test_unknown_init_rejected(self):
        with self.assertRaises(ValueError):
            expand_classifier(torch.ones(3, 2), torch.zeros(3), "median")


class TestAttachHead(unittest.TestCase):
    def test_tiny_model_head_expands_in_place(self):
        # given a tiny 3-label classifier model (no download)
        # when the 4-label head is attached
        # then out_features is 4, learned rows are kept, config carries the
        # conflict label, and the training map matches
        model = RobertaForSequenceClassification(
            RobertaConfig(vocab_size=100, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, num_labels=3)
        )
        model.config.id2label = {i: label for i, label in enumerate(LABELS3)}
        before = model.classifier.out_proj.weight.detach().clone()
        label_to_id = attach_head(model, init="mean", seed=0)
        self.assertEqual(model.classifier.out_proj.weight.shape[0], 4)
        self.assertTrue(torch.equal(model.classifier.out_proj.weight.detach()[:3], before))
        self.assertEqual(label_to_id, {"negative": 0, "neutral": 1, "positive": 2, "conflict": 3})
        self.assertEqual(model.config.num_labels, 4)
        self.assertEqual(model.num_labels, 4)  # cached on the model at init; the loss math reads it
        self.assertEqual(
            model.config.id2label,
            {0: "negative", 1: "neutral", 2: "positive", 3: "conflict"},
        )  # labels survive the num_labels setter, which would otherwise reset them to LABEL_x
        self.assertEqual(model.config.label2id, {"negative": 0, "neutral": 1, "positive": 2, "conflict": 3})


class TestParseArgs(unittest.TestCase):
    def test_base_is_required(self):
        # given a transfer run with no base checkpoint
        # when parsed
        # then argparse exits instead of silently training a one-stage model
        with self.assertRaises(SystemExit):
            parse_args([])

    def test_limit_scopes_output_to_a_smoke_dir(self):
        args = parse_args(["--base", "mams-seed0", "--limit", "256", "--seed", "1"])
        self.assertEqual(args.output_dir, Path("results/checkpoints/transfer-smoke1"))
