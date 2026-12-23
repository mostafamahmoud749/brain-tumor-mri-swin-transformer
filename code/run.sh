#!/usr/bin/env bash
# ===========================================================================
# Brain Tumor MRI Swin Transformer — Quick Command Wrapper (`run.sh`)
# ===========================================================================
# Provides short, memorable one-line commands for inference, held-out test
# evaluation (both TTA v2 default and single-view baseline), and model training
# without manually typing long Python paths or hyperparameter flags.

# ---------------------------------------------------------------------------
# Block 1: Strict Bash Safety Mode
# ---------------------------------------------------------------------------
# `-e`: exit immediately on any command failure; `-u`: treat unset variables as
# errors; `-o pipefail`: fail a pipeline if any command inside it fails.
set -euo pipefail

# ---------------------------------------------------------------------------
# Block 2: Resolve Project Root and Active Python Interpreter
# ---------------------------------------------------------------------------
# Determine the absolute folder containing `run.sh` (`code/`) so commands work
# from any working directory, then prefer the local virtual environment
# `.venv/bin/python` before falling back to system `python3` or `python`.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
  PYTHON="$ROOT_DIR/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON="python3"
else
  PYTHON="python"
fi

# ---------------------------------------------------------------------------
# Block 3: Parse Primary Subcommand and Preserve Extra CLI Flags
# ---------------------------------------------------------------------------
# Reads the first positional argument (defaulting to `help` if none is given)
# and shifts it off `$@` so any trailing user flags pass directly to Python.
cmd="${1:-help}"
shift || true

# ---------------------------------------------------------------------------
# Block 4: Subcommand Dispatch Table
# ---------------------------------------------------------------------------
# Maps user-friendly subcommands to their corresponding Python entry points:
#   - predict / run : classify MRI scan(s) in `input_images/` or given path(s)
#   - test / eval   : evaluate checkpoint on 889-scan test set (TTA v2 default)
#   - test-baseline : reproduce single-view baseline evaluation (`--no-tta`)
#   - train         : retrain Swin-Tiny using verified 20-epoch config
#   - train-base    : train larger Swin-Base variant with gradient accumulation
#   - help / *      : display concise CLI usage summary
case "$cmd" in
  predict|run)
    exec "$PYTHON" "$ROOT_DIR/predict.py" "$@"
    ;;
  test|eval)
    exec "$PYTHON" "$ROOT_DIR/evaluate.py" "$@"
    ;;
  test-baseline)
    exec "$PYTHON" "$ROOT_DIR/evaluate.py" --no-tta "$@"
    ;;
  train)
    exec "$PYTHON" "$ROOT_DIR/train.py" \
      --model swin_t \
      --run-name swin_t_bdneuro \
      --epochs 20 --batch-size 32 --grad-accum 1 --lr 1e-4 "$@"
    ;;
  train-base)
    exec "$PYTHON" "$ROOT_DIR/train.py" \
      --model swin_b \
      --run-name swin_b_bdneuro \
      --epochs 20 --batch-size 16 --grad-accum 2 --lr 5e-5 "$@"
    ;;
  *)
    cat <<'EOF'
Usage: ./run.sh <command> [extra args]

Commands:
  predict [path...]   Run model on photos in ./input_images/ (or specific image path)
  test                Evaluate trained model on the 889-scan held-out test set (TTA on)
  test-baseline       Evaluate trained model without TTA (single-view baseline)
  train               Retrain Swin-Tiny (~33 min on Quadro P4000)
  train-base          Train Swin-Base (~1.7 hr on Quadro P4000)
EOF
    ;;
esac
