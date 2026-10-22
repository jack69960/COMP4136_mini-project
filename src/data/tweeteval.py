"""TweetEval sentiment loader (tweet text + polarity label, one row per tweet).

Source: cardiffnlp/tweeteval, datasets/sentiment/{train,val,test}_{text,labels}.txt.
Checksums in data/raw/tweeteval/SHA256SUMS; mapping.txt maps 0/1/2 to
negative/neutral/positive, which matches the checkpoint's label order.

Note the on-disk asymmetry: val_text.txt is CSV-quoted while test_text.txt is
not, and quoting is mixed per line even inside train_text.txt. Each line is
therefore parsed on its own, so unquoted commas keep their line intact.
"""

import csv
from pathlib import Path
from typing import NamedTuple

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw" / "tweeteval"
LABELS = ("negative", "neutral", "positive")


class TweetEvalRow(NamedTuple):
    text: str
    label_id: int
    label: str


def _parse_line(line: str) -> str:
    if line.lstrip().startswith('"'):
        return next(csv.reader([line]))[0].rstrip()
    return line.rstrip()


def load_tweeteval_sentiment(split: str, data_dir: Path = DATA_DIR) -> list[TweetEvalRow]:
    """Load the TweetEval sentiment `split` (train/val/test) as rows."""
    text_path = data_dir / f"{split}_text.txt"
    labels_path = data_dir / f"{split}_labels.txt"
    with open(text_path, encoding="utf-8") as text_file, open(labels_path, encoding="utf-8") as label_file:
        texts = [_parse_line(line) for line in text_file]
        label_ids = [int(line) for line in label_file]
    if len(texts) != len(label_ids):
        raise ValueError(
            f"tweeteval {split}: {len(texts)} text lines vs {len(label_ids)} label lines "
            "(a truncated pair of files must not silently drop rows)"
        )
    return [
        TweetEvalRow(text=text, label_id=label_id, label=LABELS[label_id])
        for text, label_id in zip(texts, label_ids)
    ]
