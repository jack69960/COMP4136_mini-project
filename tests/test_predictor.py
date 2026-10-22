"""Predictor tests (stub-free: the tiny live bits run against the real config).

labels_from_config is pure; make_predictor is tested via the real cached
tokenizer/model on a couple of rows (the heavy path is smoke-tested separately).
"""

import unittest
import unittest.mock

from src.data.tokenize import CHECKPOINT
from src.eval.predictor import (
    TorchPredictor,
    labels_from_config,
    resolve_device,
)


class TestLabelsFromConfig(unittest.TestCase):
    def test_checkpoint_config_order(self):
        # given the locked checkpoint's config.id2label
        # when turned into an index-addressable label tuple
        # then labels are resolved from id2label, never by array position
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(CHECKPOINT)
        assert config.id2label is not None
        self.assertEqual(labels_from_config(config.id2label), ("negative", "neutral", "positive"))

    def test_positional_names_rejected(self):
        # given the common LABEL_0/1/2 placeholder (resolving by position is forbidden)
        # when labels are resolved
        # then ValueError, not a silent mislabel
        with self.assertRaises(ValueError):
            labels_from_config({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"})

    def test_conflict_label_accepted_for_two_stage_head(self):
        # given a 4-label two-stage transfer checkpoint (SemEval conflict class)
        # when labels are resolved
        # then conflict is the fourth label; 3-label checkpoints are unchanged
        self.assertEqual(
            labels_from_config({0: "negative", 1: "neutral", 2: "positive", 3: "conflict"}),
            ("negative", "neutral", "positive", "conflict"),
        )

    def test_gap_in_label_ids_rejected(self):
        # given id2label missing an id (e.g. a 2-label checkpoint by mistake)
        # when labels are resolved
        # then ValueError — every id must be present
        with self.assertRaises(ValueError):
            labels_from_config({0: "negative", 2: "positive"})

    def test_non_mapping_rejected(self):
        # given a non-mapping or empty id2label (corrupt config)
        # when labels are resolved
        # then ValueError, not a silent TypeError leak
        with self.assertRaises(ValueError):
            labels_from_config(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            labels_from_config({})
        with self.assertRaises(ValueError):
            labels_from_config(["negative", "neutral"])  # type: ignore[arg-type]


class TestResolveDevice(unittest.TestCase):
    def test_auto_prefers_cuda_then_mps_then_cpu(self):
        # given whatever hardware is present
        # when the device is resolved
        # then it is one of the supported backends, cuda/mps before cpu
        self.assertIn(resolve_device(), ("cuda", "mps", "cpu"))

    def test_priority_is_cuda_over_mps_over_cpu(self):
        # given availability combinations (monkeypatched, no hardware needed)
        # when the device is resolved
        # then the documented priority holds
        with (
            unittest.mock.patch("torch.cuda.is_available", return_value=True),
            unittest.mock.patch("torch.backends.mps.is_available", return_value=True),
        ):
            self.assertEqual(resolve_device(), "cuda")
        with (
            unittest.mock.patch("torch.cuda.is_available", return_value=False),
            unittest.mock.patch("torch.backends.mps.is_available", return_value=True),
        ):
            self.assertEqual(resolve_device(), "mps")
        with (
            unittest.mock.patch("torch.cuda.is_available", return_value=False),
            unittest.mock.patch("torch.backends.mps.is_available", return_value=False),
        ):
            self.assertEqual(resolve_device(), "cpu")


class TestTorchPredictor(unittest.TestCase):
    def test_predicts_a_batch_with_normalized_labels(self):
        # given a predictor over the real checkpoint (cached after first download)
        # when it scores two distinct texts
        # then it returns one valid label per input, in order
        predictor = TorchPredictor()
        assert predictor.config.id2label is not None
        self.assertEqual(labels_from_config(predictor.config.id2label), predictor.labels)
        out = predictor(["the food was great", "the service was terrible"])
        self.assertEqual(len(out), 2)
        self.assertTrue(all(label in predictor.labels for label in out))
