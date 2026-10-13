"""Fine-tune the checkpoint on MAMS ATSA train (condition 3, plan.md 3.3).

Same template-injected input as condition 2, so the before/after comparison is
confound-free. Colab-friendly by construction: one seed per session, epoch
checkpoints on disk, resume supported.

Usage: uv run python -m src.train.train_mams --seed 0
Then:  uv run python -m src.eval.run_after results/checkpoints/mams-seed0 --seed 0 mams
"""

import argparse
from pathlib import Path

from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

from src.data.mams import load_mams_atsa
from src.data.tokenize import CHECKPOINT, format_aspect_pair, load_tokenizer, preprocess
from src.eval.before import condition2_text, run_condition
from src.eval.metrics import evaluate
from src.eval.predictor import TorchPredictor, labels_from_config


def output_dir_for(seed: int) -> Path:
    """Per-seed output dir: one seed is one Colab session (plan.md 3.3)."""
    return Path(f"results/checkpoints/mams-seed{seed}")


def encode_label(polarity: str, label_to_id: dict[str, int]) -> int:
    """Polarity string -> class id via config.id2label order (never array position)."""
    try:
        return label_to_id[polarity]
    except KeyError as exc:
        raise ValueError(
            f"unknown polarity {polarity!r} for MAMS training: "
            "conflict is SemEval-only and needs the two-stage Phase 3 model (plan.md 3.2)"
        ) from exc


def build_examples(rows, tokenizer, label_to_id: dict[str, int]) -> list[dict]:
    """Tokenize condition-3 template inputs; returns Trainer-ready dict rows."""
    texts = [preprocess(format_aspect_pair(r.text, r.term)) for r in rows]
    encoded = tokenizer(texts, padding=True, truncation=True)
    return [
        {
            "input_ids": ids,
            "attention_mask": mask,
            "labels": encode_label(row.polarity, label_to_id),
        }
        for row, ids, mask in zip(rows, encoded["input_ids"], encoded["attention_mask"])
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=CHECKPOINT, help="base checkpoint to fine-tune")
    parser.add_argument("--seed", type=int, default=0, help="3 seeds budgeted (plan.md 3.3)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, default=None, help="default: results/checkpoints/mams-seed{seed}")
    parser.add_argument("--limit", type=int, default=None, help="cap train rows for smoke runs")
    parser.add_argument("--resume-from-checkpoint", action="store_true", help="resume the newest checkpoint in output-dir")
    args = parser.parse_args(argv)
    if args.output_dir is None:
        args.output_dir = output_dir_for(args.seed)
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    tokenizer = load_tokenizer(args.checkpoint)
    label_to_id = {
        label: i
        for i, label in enumerate(labels_from_config(AutoConfig.from_pretrained(args.checkpoint).id2label))
    }
    model = AutoModelForSequenceClassification.from_pretrained(args.checkpoint)

    rows = load_mams_atsa("train")
    if args.limit:
        rows = rows[: args.limit]
    train_examples = build_examples(rows, tokenizer, label_to_id)
    val_rows = load_mams_atsa("val")

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
        save_strategy="epoch",
        report_to=[],
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=train_examples)
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    predictor = TorchPredictor(checkpoint=str(args.output_dir))
    golds, preds = run_condition(val_rows, condition2_text, predictor)
    report = evaluate(golds, preds)
    print(
        f"seed {args.seed} saved to {args.output_dir} | val acc={report['accuracy']:.4f} "
        f"macro_f1={report['macro_f1']:.4f} (tune on validation only; test untouched)"
    )
    print(
        f"next: uv run python -m src.eval.run_after {args.output_dir} --seed {args.seed} mams"
    )


if __name__ == "__main__":
    main()
