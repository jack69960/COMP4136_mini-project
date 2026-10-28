# GPU runbook (Windows PowerShell; bash equivalents at the end)

# `uv sync` once, then every command uses --no-sync so the environment is
# never re-resolved mid-experiment. Adjust the path for your machine.

cd path\to\COMP4136_mini-project

uv sync

uv run --no-sync python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

uv run --no-sync python -m src.data.download
uv run --no-sync python -m src.data.download --check

uv run --no-sync python -m src.eval.run_before mams
uv run --no-sync python -m src.eval.run_before semeval
uv run --no-sync python -m src.eval.run_before tweeteval --conditions 1

uv run --no-sync python -m src.train.tfidf_baseline mams
uv run --no-sync python -m src.train.tfidf_baseline mams --seed 1
uv run --no-sync python -m src.train.tfidf_baseline semeval
uv run --no-sync python -m src.train.tfidf_baseline semeval --seed 1

# smoke: writes results/checkpoints/mams-smoke0, never a full row
uv run --no-sync python -m src.train.train_mams --limit 256 --epochs 1 --seed 0

foreach ($seed in 0..2) {
  uv run --no-sync python -m src.train.train_mams --seed $seed
  uv run --no-sync python -m src.eval.run_after "results/checkpoints/mams-seed$seed" mams --seed $seed
  uv run --no-sync python -m src.eval.run_after "results/checkpoints/mams-seed$seed" tweeteval --seed $seed
  uv run --no-sync python -m src.eval.run_after "results/checkpoints/mams-seed$seed" semeval --seed $seed
}

foreach ($seed in 0..2) {
  uv run --no-sync python -m src.train.train_transfer --base "results/checkpoints/mams-seed$seed" --seed $seed
  uv run --no-sync python -m src.eval.run_after "results/checkpoints/transfer-seed$seed" semeval --seed $seed
}

uv run --no-sync python -m src.eval.dump_run before:mams mams --condition 2
uv run --no-sync python -m src.eval.dump_run after:mams-seed0 mams --checkpoint results/checkpoints/mams-seed0 --condition 2
uv run --no-sync python -m src.eval.error_diff --before before:mams --after after:mams-seed0 --out results/error_diff.jsonl

uv run --no-sync python -m src.eval.demo --out results/demo-frozen.jsonl
uv run --no-sync python -m src.eval.demo --checkpoint results/checkpoints/mams-seed0 --out results/demo.jsonl

# figures: writes the four frozen figures + fig/summary.csv; once results/after.jsonl
# exists it also writes fig/finetune_transfer.png + .csv (cond-3, direct-transfer,
# adapted-transfer bars beside the frozen and TF-IDF references)
uv run --no-sync python -m src.eval.figures

uv run --no-sync pytest --cov
uv run --no-sync ruff check .
uv run --no-sync mypy .

# Optional data-size curve (plan 3.3, 2 seeds) has no dedicated command: --limit
# routes checkpoints to results/checkpoints/mams-smoke<seed>/ and tags the row
# with `limit`, so those rows stay out of the tables and figures by design.

# --- bash / Linux GPU box equivalent of the two seed loops ---

# for seed in 0 1 2; do
#   uv run --no-sync python -m src.train.train_mams --seed "$seed"
#   uv run --no-sync python -m src.eval.run_after "results/checkpoints/mams-seed$seed" mams --seed "$seed"
#   uv run --no-sync python -m src.eval.run_after "results/checkpoints/mams-seed$seed" tweeteval --seed "$seed"
#   uv run --no-sync python -m src.eval.run_after "results/checkpoints/mams-seed$seed" semeval --seed "$seed"
# done
#
# for seed in 0 1 2; do
#   uv run --no-sync python -m src.train.train_transfer --base "results/checkpoints/mams-seed$seed" --seed "$seed"
#   uv run --no-sync python -m src.eval.run_after "results/checkpoints/transfer-seed$seed" semeval --seed "$seed"
# done
