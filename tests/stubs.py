"""Shared deterministic stub for runner tests (no model weights)."""


class StubPredictor:
    """Records the texts it sees; always predicts 'neutral'."""

    device = "stub"

    def __init__(self) -> None:
        self.texts: list[str] = []

    def __call__(self, texts: list[str]) -> list[str]:
        self.texts = list(texts)
        return ["neutral"] * len(texts)
