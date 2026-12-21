#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
  PYTHON="$ROOT_DIR/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON="python3"
else
  PYTHON="python"
fi

cmd="${1:-help}"
shift || true

case "$cmd" in
  predict|run)
    exec "$PYTHON" "$ROOT_DIR/predict.py" "$@"
    ;;
  test|eval)
    exec "$PYTHON" "$ROOT_DIR/evaluate.py" "$@"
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
  test                Evaluate trained model on the 889-scan held-out test set
  train               Retrain Swin-Tiny (~33 min on Quadro P4000)
  train-base          Train Swin-Base (~1.7 hr on Quadro P4000)
EOF
    ;;
esac
