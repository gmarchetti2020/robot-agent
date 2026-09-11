#!/usr/bin/env bash
# Runner script for standalone LeRobot PolicyServer (Async Inference)
set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PYTHON_BIN="/opt/miniconda3/envs/lerobot/bin/python"

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HOME/.cache/huggingface/hub}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-$HOME/.cache/huggingface/modules}"
export KMP_DUPLICATE_LIB_OK=TRUE
export PYTHONUNBUFFERED=1

HOST="${POLICY_SERVER_HOST:-127.0.0.1}"
PORT="${POLICY_SERVER_PORT:-8080}"
FPS="${FPS:-30}"

echo "Starting LeRobot PolicyServer on ${HOST}:${PORT} (FPS: ${FPS})..."
"$PYTHON_BIN" -m lerobot.async_inference.policy_server \
    --host="$HOST" \
    --port="$PORT" \
    --fps="$FPS" \
    "$@"
