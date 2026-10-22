"""Two-stage transfer: expand a MAMS-fine-tuned 3-label head to 4 labels and
train on SemEval-2014 train.

The head is expanded rather than re-initialised (HF's
ignore_mismatched_sizes would drop the three learned rows). The conflict row
is appended with a RECORDED init: default "mean", the mean of the three
learned rows, which needs no RNG and therefore no seed bookkeeping; "zeros"
and "random" (seeded) are available for comparison. Training keeps all four
labels — conflict rows are excluded from *scoring* only, and
`src/eval/run_after.py` already filters them for evaluation.

Usage: uv run python -m src.train.train_transfer --base results/checkpoints/mams-seed0 --out results/checkpoints/transfer-seed0
Then:  uv run python -m src.eval.run_after results/checkpoints/transfer-seed0 --seed 0 semeval
"""

import argparse
from pathlib import Path

import torch
from transformers import (
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

from src.data.semeval import load_semeval2014_restaurants
from src.data.tokenize import load_tokenizer, model_kwargs
from src.eval.predictor import labels_from_config
from src.train.train_mams import build_examples

CONFLICT = "conflict"


def four_label_map(labels3: tuple[str, ...]) -> dict[str, int]:
    """Training map for the two-stage model: conflict appended as the fourth id."""
    if CONFLICT in labels3:
        raise ValueError("conflict already in labels: the head is expanded twice")
    return {label: i for i, label in enumerate((*labels3, CONFLICT))}


def expand_classifier(
    weight: torch.Tensor,
    bias: torch.Tensor,
    init: str = "mean",
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand a (3, H) head to (4, H); the recorded default init is "mean"."""
    if init == "mean":
        row = weight.mean(dim=0, keepdim=True)
    elif init == "zeros":
        row = torch.zeros(1, weight.shape[1])
    elif init == "random":
        generator = torch.Generator().manual_seed(seed)
        row = torch.empty(1, weight.shape[1])
        torch.nn.init.xavier_uniform_(row, generator=generator)
    else:
        raise ValueError(f"unknown fourth-weight init {init!r}: mean | zeros | random")
    return torch.cat([weight.detach(), row.detach()]), torch.cat([bias.detach(), torch.zeros(1)])


def attach_head(model, init: str = "mean", seed: int = 0) -> dict[str, int]:
    """Expand the model head in place; returns the 4-label training map.

    RoBERTa's classifier head is a RobertaClassificationHead wrapper: the
    actual logits layer is `classifier.out_proj` (nn.Linear(hidden, labels)).
    """
    with torch.no_grad():
        weight, bias = expand_classifier(model.classifier.out_proj.weight, model.classifier.out_proj.bias, init, seed)
        model.classifier.out_proj.weight = torch.nn.Parameter(weight)
        model.classifier.out_proj.bias = torch.nn.Parameter(bias)
    labels = (*labels_from_config(model.config.id2label), CONFLICT)
    model.config.id2label = {i: label for i, label in enumerate(labels)}  # explicit: the num_labels
    model.config.label2id = {label: i for i, label in enumerate(labels)}  # setter resets names to LABEL_x
    model.config.num_labels = len(labels)
    model.num_labels = len(labels)  # cached on the model at init; the loss math reads it
    return four_label_map(labels[:-1])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="3-label base checkpoint (MAMS-fine-tuned or the frozen hub id)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--init-fourth", choices=["mean", "zeros", "random"], default="mean")
    parser.add_argument("--output-dir", type=Path, default=None, help="default: results/checkpoints/transfer-seed{seed}")
    parser.add_argument("--limit", type=int, default=None, help="cap train rows for smoke runs")
    parser.add_argument("--resume-from-checkpoint", action="store_true")
    args = parser.parse_args(argv)
    if args.output_dir is None:
        args.output_dir = (
            Path(f"results/checkpoints/transfer-smoke{args.seed}")
            if args.limit
            else Path(f"results/checkpoints/transfer-seed{args.seed}")
        )
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    tokenizer = load_tokenizer(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(args.base, **model_kwargs(args.base))
    label_to_id = attach_head(model, args.init_fourth, args.seed)
    print(f"head expanded to 4 labels, fourth weight init={args.init_fourth!r}")

    rows = load_semeval2014_restaurants("train")  # all four labels: conflict is trained, not scored
    if args.limit:
        rows = rows[: args.limit]
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.output_dir),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            learning_rate=args.lr,
            seed=args.seed,
            save_strategy="epoch",
            report_to=[],
        ),
        train_dataset=build_examples(rows, tokenizer, label_to_id),
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"transfer checkpoint saved to {args.output_dir}")
    print(f"next: uv run python -m src.eval.run_after {args.output_dir} --seed {args.seed} semeval")


if __name__ == "__main__":
    main()
