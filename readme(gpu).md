cd "C:\Users\jack\Downloads\COMP4136_mini-project-phase1-mams-loader (1)\COMP4136_mini-project"

# 1. Confirm the GPU is active
uv run --no-sync python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

# 2. Confirm the datasets are present and uncorrupted
uv run --no-sync python -m src.data.download --check
Expected: 2.14.1+cu130 True, and OK for every data file.
# 3. Smoke test (256 rows, 1 epoch) — proves training works end to end
uv run --no-sync python -m src.train.train_mams --limit 256 --epochs 1 --seed 0
# 4. Full fine-tune for seed 0 + its three after-evaluations
uv run --no-sync python -m src.train.train_mams --seed 0
uv run --no-sync python -m src.eval.run_after results/checkpoints/mams-seed0 mams --seed 0
uv run --no-sync python -m src.eval.run_after results/checkpoints/mams-seed0 tweeteval --seed 0
uv run --no-sync python -m src.eval.run_after results/checkpoints/mams-seed0 semeval --seed 0
Then the two-stage transfer
0..2 | ForEach-Object {
  uv run --no-sync python -m src.train.train_transfer --base "results/checkpoints/mams-seed$_" --seed $_
  uv run --no-sync python -m src.eval.run_after "results/checkpoints/transfer-seed$_" semeval --seed $_
}
Finally the checks
uv run --no-sync pytest --cov
uv run --no-sync ruff check .
uv run --no-sync mypy .
If you ever set up a fresh clone
git clone https://github.com/jack69960/COMP4136_mini-project.git
cd COMP4136_mini-project
uv sync
uv pip install --python .venv\Scripts\python.exe --force-reinstall --no-deps `
  --index-url https://download.pytorch.org/whl/cu130 "torch==2.14.1+cu130"
uv run --no-sync python -m src.data.download
uv run --no-sync python -m src.data.download --check
Rule of thumb: always use uv run --no-sync on this machine. Plain uv run or uv sync restores the CPU-only torch wheel from uv.lock; if that happens, re-run the CUDA install line.