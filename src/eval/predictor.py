"""Torch predictor over the frozen checkpoint (used by conditions 1-2 runs).

Labels are resolved from config.id2label and normalized (never by array
position, plan.md 3.2); batching keeps MPS/CUDA throughput reasonable.
"""

import torch
from transformers import AutoConfig, AutoModelForSequenceClassification

from src.data.tokenize import CHECKPOINT, load_tokenizer
from src.eval.before import normalize_label


def resolve_device(force: dict | None = None) -> str:
    """Prefer cuda, then Apple MPS, else CPU. `force` monkeypatches availability in tests."""
    avail = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
    } if force is None else force
    for device in ("cuda", "mps"):
        if avail.get(device):
            return device
    return "cpu"


def labels_from_config(id2label: object) -> tuple[str, ...]:
    """Index-addressable normalized labels from config.id2label."""
    if not isinstance(id2label, dict) or not id2label:
        raise ValueError(f"id2label must be a non-empty id->name mapping, got {id2label!r}")
    try:
        return tuple(normalize_label(id2label[i]) for i in range(len(id2label)))
    except KeyError as exc:
        raise ValueError(f"id2label has a gap at id {exc.args[0]!r}") from exc


class TorchPredictor:
    """Predicts one polarity label per text with the frozen checkpoint."""

    def __init__(self, checkpoint: str = CHECKPOINT, device: str | None = None, batch_size: int = 64):
        self.tokenizer = load_tokenizer(checkpoint)
        self.config = AutoConfig.from_pretrained(checkpoint)
        self.labels = labels_from_config(self.config.id2label)
        self.model = AutoModelForSequenceClassification.from_pretrained(checkpoint).eval()
        self.device = device or resolve_device()
        self.model.to(self.device)
        self.batch_size = batch_size

    def __call__(self, texts: list[str]) -> list[str]:
        with torch.no_grad():
            out: list[str] = []
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                encoded = self.tokenizer(batch, padding=True, truncation=True, return_tensors="pt").to(self.device)
                ids = self.model(**encoded).logits.argmax(-1).tolist()
                out += [self.labels[i] for i in ids]
            return out
