"""SemEval-2014 Task 4 restaurants loader tests. Given/when/then per row.

Same ATSA XML shape as MAMS (sentence/text/aspectTerms), but the label set is
four classes: MAMS has no conflict, SemEval does (plan.md 3.2).
"""

import unittest
from collections import Counter

from src.data.semeval import load_semeval2014_restaurants


class TestLoadSemEval2014Restaurants(unittest.TestCase):
    def test_split_sizes_pin_official_counts(self):
        # given the official Train v2.0 and Gold Test files on disk
        # when loaded (flat, one row per aspect term)
        # then term counts and the number of sentences carrying terms pin the
        # task paper: 3693 terms over 2021 sentences, 1134 terms over 606
        # sentences (the remaining sentences have no aspect term and are skipped)
        train = load_semeval2014_restaurants("train")
        test = load_semeval2014_restaurants("test")
        self.assertEqual((len(train), len({r.sentence_id for r in train})), (3693, 2021))
        self.assertEqual((len(test), len({r.sentence_id for r in test})), (1134, 606))
        # and ids stay inside the 3041/800 sentences of each file
        self.assertEqual((max(r.sentence_id for r in train), max(r.sentence_id for r in test)), (3039, 799))

    def test_first_rows_pin_to_known_data(self):
        # given the first sentence of each official file
        # when loaded
        # then the first aspectTerm is preserved exactly
        train = load_semeval2014_restaurants("train")
        self.assertEqual(train[0].text, "But the staff was so horrible to us.")
        self.assertEqual((train[0].term, train[0].polarity), ("staff", "negative"))
        self.assertEqual((train[0].from_offset, train[0].to_offset), (8, 13))
        test = load_semeval2014_restaurants("test")
        self.assertEqual(test[0].text, "The bread is top notch as well.")
        self.assertEqual((test[0].term, test[0].polarity), ("bread", "positive"))
        self.assertEqual((test[0].from_offset, test[0].to_offset), (4, 9))

    def test_char_offsets_slice_to_term(self):
        # given every row of both splits
        # when the text is sliced by the aspect offsets
        # then the slice equals the term
        for split in ("train", "test"):
            for row in load_semeval2014_restaurants(split):
                self.assertEqual(
                    row.text[row.from_offset : row.to_offset],
                    row.term,
                    f"{split} sentence {row.sentence_id}: {row.term!r}",
                )

    def test_conflict_is_a_fourth_class(self):
        # MAMS has no conflict class; SemEval does (plan.md 3.2, 3.3)
        # given the term-level labels of both splits
        # when collected
        polarities = {
            row.polarity
            for split in ("train", "test")
            for row in load_semeval2014_restaurants(split)
        }
        # then
        self.assertEqual(polarities, {"positive", "negative", "neutral", "conflict"})

    def test_term_polarity_distributions_pin_official_counts(self):
        # given both splits
        # when term-level polarities are counted
        # then they pin the fetched files (train: 2164/805/633/91, test: 728/196/196/14)
        train = Counter(row.polarity for row in load_semeval2014_restaurants("train"))
        test = Counter(row.polarity for row in load_semeval2014_restaurants("test"))
        self.assertEqual(train, {"positive": 2164, "negative": 805, "neutral": 633, "conflict": 91})
        self.assertEqual(test, {"positive": 728, "neutral": 196, "negative": 196, "conflict": 14})

    def test_unknown_split_raises(self):
        # given a split that has no file
        # when loaded
        # then it fails loudly, no silent empty list
        with self.assertRaises(KeyError):
            load_semeval2014_restaurants("val")
