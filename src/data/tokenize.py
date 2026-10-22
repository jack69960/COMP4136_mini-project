"""Tokenizer utilities for the locked sentiment checkpoint.

- preprocess(): the model card's rule, applied to all three datasets.
- format_aspect_pair(): template injection as a single sequence.
- assert_canary()/load_tokenizer(): `madeupword0000` is an unused placeholder
  slot from the original RoBERTa vocabulary (multiple-of-8 padding), present at
  id 50261 in every RoBERTa-family tokenizer including ours. The guard pins it
  to that id: a wrong-vocabulary tokenizer (e.g. BERT) fails loudly instead of
  silently shifting token ids. Plain RoBERTa shares this exact vocab, so it
  passes the guard — and loading it would be harmless.
"""

from collections.abc import Mapping

from transformers import AutoTokenizer

CHECKPOINT = "cardiffnlp/twitter-roberta-base-sentiment-latest"
MODEL_REVISION = "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7"  # pinned Hub commit
CANARY_TOKEN = "madeupword0000"
CANARY_ID = 50261  # its id in every RoBERTa-family vocab


def model_kwargs(checkpoint: str) -> dict:
    """Pin the Hub checkpoint to its recorded revision; local dirs have none."""
    return {"revision": MODEL_REVISION} if checkpoint == CHECKPOINT else {}


def preprocess(text: str) -> str:
    """Model-card preprocessing: @handles -> @user, http tokens -> http."""
    words = []
    for word in text.split(" "):
        if word.startswith("@") and len(word) > 1:
            word = "@user"
        elif word.startswith("http"):
            word = "http"
        words.append(word)
    return " ".join(words)


def format_aspect_pair(sentence: str, aspect: str) -> str:
    """Template injection: one sequence, identical for conditions 2 and 3."""
    return f"{sentence} The sentiment towards {aspect} is"


def assert_canary(vocab: Mapping[str, int], token: str = CANARY_TOKEN) -> None:
    """Fail loudly if the marker token is missing or mapped to a different id,
    i.e. the wrong vocabulary is loaded and token ids would silently shift."""
    if vocab.get(token) != CANARY_ID:
        raise RuntimeError(
            f"marker token {token!r} is not id {CANARY_ID} in this tokenizer vocab: "
            "wrong vocabulary loaded, token ids would silently shift and break the model"
        )


def load_tokenizer(checkpoint: str = CHECKPOINT):
    """Load the checkpoint tokenizer with the canary guard applied."""
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, **model_kwargs(checkpoint))
    assert_canary(tokenizer.get_vocab())
    return tokenizer
