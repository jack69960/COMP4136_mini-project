"""Tokenizer tests. Given/when/then per function.

The last test downloads the real checkpoint tokenizer from the HF hub.
"""

import unittest

from src.data.tokenize import (
    CANARY_ID,
    CANARY_TOKEN,
    CHECKPOINT,
    MODEL_REVISION,
    assert_canary,
    format_aspect_pair,
    load_tokenizer,
    model_kwargs,
    preprocess,
)


class TestModelKwargs(unittest.TestCase):
    def test_hub_checkpoint_is_pinned(self):
        # given the locked hub checkpoint
        # when loader kwargs are built
        # then the recorded revision is passed (an unpinned hub id can move)
        self.assertEqual(model_kwargs(CHECKPOINT), {"revision": MODEL_REVISION})

    def test_local_checkpoint_gets_no_revision(self):
        # given a local fine-tuned checkpoint dir
        # when loader kwargs are built
        # then no revision is forced (local dirs have no Hub revision)
        self.assertEqual(model_kwargs("results/checkpoints/mams-seed0"), {})


class TestPreprocess(unittest.TestCase):
    def test_model_card_rules(self):
        # given text with handles and a link
        # when the model card's preprocess() is applied
        # then handles (length > 1) become @user and http-prefixed tokens become http
        self.assertEqual(preprocess("@scotthamilton is upset that he can't be in canada"), "@user is upset that he can't be in canada")
        self.assertEqual(preprocess("see https://t.co/w9LZm2Zp http://x.co/a"), "see http http")

    def test_at_mention_single_char_and_plain(self):
        # given a lone @ and a longer @-prefixed token
        # when preprocessed
        # then the lone @ stays (length > 1 rule) and ANY longer @-prefixed
        # token collapses to @user — the rule is a blunt prefix check, even for
        # email-style junk (this is the card's actual behavior)
        self.assertEqual(preprocess("@ @ hi @real_email@x.com"), "@ @ hi @user")

    def test_empty_and_double_space_idempotence(self):
        # given edge inputs
        # when preprocessed
        # then structure is preserved, no crash
        self.assertEqual(preprocess(""), "")
        self.assertEqual(preprocess("a  b http"), "a  b http")


class TestFormatAspectPair(unittest.TestCase):
    def test_template_injection(self):
        # given a sentence and an aspect
        # when formatted for the checkpoint as a single sequence
        # then it is sentence + English instruction, not </s></s> pairs
        self.assertEqual(
            format_aspect_pair("I loved the food but the service was slow", "service"),
            "I loved the food but the service was slow The sentiment towards service is",
        )


class TestNoTemplateTruncation(unittest.TestCase):
    def test_atsa_splits_fit_roberta_context(self):
        # given the checkpoint's 512-token context and default right-side truncation
        # when every ATSA row is rendered as the condition-2/3 template input
        # then no row exceeds 512 tokens — else the tail instruction + aspect
        # would be silently cut and cond2 degenerates toward cond1
        from src.data.mams import load_mams_atsa
        from src.data.semeval import load_semeval2014_restaurants

        tokenizer = load_tokenizer()
        rows = (
            load_mams_atsa("train") + load_mams_atsa("val") + load_mams_atsa("test")
            + load_semeval2014_restaurants("train") + load_semeval2014_restaurants("test")
        )
        longest = 0
        for start in range(0, len(rows), 512):
            texts = [preprocess(format_aspect_pair(r.text, r.term)) for r in rows[start : start + 512]]
            batch = tokenizer(texts, truncation=False)
            longest = max(longest, max(len(ids) for ids in batch["input_ids"]))
        self.assertLess(longest, 512, f"longest template input is {longest} tokens")


class TestCanaryGuard(unittest.TestCase):
    def test_missing_canary_fails_loudly(self):
        # given a tokenizer vocab without the marker token (e.g. a BERT or XLM-R
        # tokenizer loaded by mistake: different vocab, ids silently shift)
        # when the guard runs
        # then RuntimeError, not a silent pass (and not an assert: those vanish
        # under python -O)
        with self.assertRaises(RuntimeError):
            assert_canary({"hello": 0, "world": 1})

    def test_canary_at_wrong_id_fails_loudly(self):
        # given the marker token mapped to a different id (shifted vocabulary)
        # when the guard runs
        # then RuntimeError — presence alone is not enough, the id is pinned
        with self.assertRaises(RuntimeError):
            assert_canary({CANARY_TOKEN: 7})
        assert_canary({CANARY_TOKEN: CANARY_ID})

    def test_real_checkpoint_tokenizer_passes(self):
        # given the locked checkpoint's tokenizer from the hub
        # when loaded
        # then the canary exists in its vocab and a pair encodes
        tokenizer = load_tokenizer()
        self.assertIn(CANARY_TOKEN, tokenizer.get_vocab())
        encoded = tokenizer(format_aspect_pair("The food was great", "food"))
        self.assertTrue(encoded["input_ids"])
