"""TweetEval sentiment loader tests. Given/when/then per row."""

import unittest
from collections import Counter
from pathlib import Path

from src.data.tweeteval import load_tweeteval_sentiment


class TestLoadTweetevalSentiment(unittest.TestCase):
    def test_row_counts_per_split(self):
        # given the three splits fetched into data/raw/tweeteval
        # when loaded
        # then one row per example, text and labels aligned
        self.assertEqual(len(load_tweeteval_sentiment("train")), 45615)
        self.assertEqual(len(load_tweeteval_sentiment("val")), 2000)
        self.assertEqual(len(load_tweeteval_sentiment("test")), 12284)

    def test_first_rows_pin_to_known_data(self):
        # given the first line of each split (quoting differs per file)
        # when loaded
        # then quotes are stripped and the first label is paired correctly
        train = load_tweeteval_sentiment("train")
        self.assertEqual(train[0].text, "QT @user In the original draft of the 7th book, Remus Lupin survived the Battle of Hogwarts. #HappyBirthdayRemusLupin")
        self.assertEqual(train[0].label, "positive")
        val = load_tweeteval_sentiment("val")
        self.assertEqual(val[0].text, "Dark Souls 3 April Launch Date Confirmed With New Trailer: Embrace the darkness.")
        self.assertEqual(val[0].label, "neutral")
        test = load_tweeteval_sentiment("test")
        self.assertEqual(test[0].text, "@user @user what do these '1/2 naked pics' have to do with anything? They're not even like that.")
        self.assertEqual(test[0].label, "neutral")

    def test_no_text_keeps_csv_quoting_artifacts(self):
        # given every row of every split (train/val are CSV-quoted, test is not;
        # quoting is mixed per line even inside one file)
        # when parsed per line
        # then no row keeps wrapping quotes, and internal commas survive
        # (a whole-file csv parse would split unquoted commas into lost columns)
        for split in ("train", "val", "test"):
            rows = load_tweeteval_sentiment(split)
            for row in rows:
                self.assertFalse(row.text.startswith('"'), f"{split}: {row.text[:60]!r}")
            self.assertTrue(any("," in row.text for row in rows), split)

    def test_label_ids_map_to_names_not_array_position(self):
        # given the repo's mapping.txt (0=negative, 1=neutral, 2=positive)
        # when rows are loaded
        # then labels are mapped via the id, matching the model card order
        rows = load_tweeteval_sentiment("train")
        self.assertEqual({row.label for row in rows}, {"negative", "neutral", "positive"})
        for row in rows:
            self.assertEqual(row.label, ("negative", "neutral", "positive")[row.label_id])

    def test_test_distribution_matches_plan(self):
        # given the test split
        # when labels are counted
        # then they pin the recorded split: 48.3% neutral, so accuracy is a weak metric
        counts = Counter(row.label for row in load_tweeteval_sentiment("test"))
        self.assertEqual(counts, {"neutral": 5937, "negative": 3972, "positive": 2375})

    def test_mismatched_text_and_label_counts_raise(self):
        # given a truncated text file next to an intact label file
        # when loaded
        # then ValueError: zip would silently drop the unpaired rows
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            (data_dir / "test_text.txt").write_text("a\nb\n")
            (data_dir / "test_labels.txt").write_text("0\n1\n2\n")
            with self.assertRaises(ValueError):
                load_tweeteval_sentiment("test", data_dir=data_dir)

    def test_missing_split_raises(self):
        # given a split that was never fetched
        # when loaded
        # then FileNotFoundError, not a silent empty list
        with self.assertRaises(FileNotFoundError):
            load_tweeteval_sentiment("dev")
