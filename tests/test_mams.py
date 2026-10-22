"""MAMS ATSA loader tests. Given/when/then per row."""

import unittest
from collections import Counter
from pathlib import Path

from src.data.atsa import load_atsa_xml
from src.data.mams import load_mams_atsa

DATA = Path("data/raw/mams")


class TestLoadAtsaXmlGuards(unittest.TestCase):
    def test_sentence_without_text_rejected(self):
        # given malformed XML where a sentence has aspects but no <text>
        # when parsed
        # then ValueError, not an assert that vanishes under python -O
        import tempfile

        xml = '<sentences><sentence><aspectTerm term="food" polarity="positive" from="0" to="4"/></sentence></sentences>'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.xml"
            path.write_text(xml)
            with self.assertRaises(ValueError):
                load_atsa_xml(path)


class TestLoadMamsAtsa(unittest.TestCase):
    def test_one_row_per_aspect_term(self):
        # given the train split on disk (11,186 aspect terms, 4,297 sentences)
        # when loaded flat, one row per aspect term
        rows = load_mams_atsa("train")
        # then
        self.assertEqual(len(rows), 11186)
        self.assertEqual(max(row.sentence_id for row in rows), 4296)

    def test_first_row_pins_to_known_data(self):
        # given the raw XML's first sentence
        # when the train split is loaded
        rows = load_mams_atsa("train")
        # then the first aspectTerm is preserved exactly
        self.assertEqual(rows[0].text, "The decor is not special at all but their food and amazing prices make up for it.")
        self.assertEqual(rows[0].term, "decor")
        self.assertEqual(rows[0].polarity, "negative")
        self.assertEqual((rows[0].from_offset, rows[0].to_offset), (4, 9))
        # and the two following aspects of the same sentence share its id
        self.assertEqual([r.sentence_id for r in rows[:3]], [0, 0, 0])
        self.assertEqual([r.term for r in rows[:3]], ["decor", "food", "prices"])

    def test_char_offsets_slice_to_term(self):
        # given every row of every split
        # when the text is sliced by the aspect offsets
        # then the slice equals the term (offsets are char offsets into text)
        for split in ("train", "val", "test"):
            for row in load_mams_atsa(split):
                self.assertEqual(
                    row.text[row.from_offset : row.to_offset],
                    row.term,
                    f"{split} sentence {row.sentence_id}: {row.term!r}",
                )

    def test_label_set_is_exactly_three_classes(self):
        # MAMS has no conflict class
        # given every loaded row
        # when the polarities are collected
        polarities = {
            row.polarity
            for split in ("train", "val", "test")
            for row in load_mams_atsa(split)
        }
        # then
        self.assertEqual(polarities, {"positive", "neutral", "negative"})

    def test_train_label_distribution_matches_plan(self):
        # given the train split
        # when polarities are counted
        counts = Counter(row.polarity for row in load_mams_atsa("train"))
        # then they pin the recorded distribution (45.1/30.2/24.7)
        self.assertEqual(counts, {"neutral": 5042, "positive": 3380, "negative": 2764})

    def test_val_and_test_split_sizes(self):
        # given the val and test splits on disk
        # when loaded
        # then sizes pin the fetched data
        self.assertEqual(len(load_mams_atsa("val")), 1332)
        self.assertEqual(len(load_mams_atsa("test")), 1336)

    def test_missing_split_raises(self):
        # given a split that was never fetched
        # when loaded
        # then FileNotFoundError, not a silent empty list
        with self.assertRaises(FileNotFoundError):
            load_mams_atsa("dev")
