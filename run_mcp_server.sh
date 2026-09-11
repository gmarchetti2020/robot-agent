#!/usr/bin/env bash
# Runner script for LeRobot Async Inference MCP Server
set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PYTHON_BIN="/opt/miniconda3/envs/lerobot/bin/python"

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HOME/.cache/huggingface/hub}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-$HOME/.cache/huggingface/modules}"
export KMP_DUPLICATE_LIB_OK=TRUE
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TRANSFORMERS_VERBOSITY=error

TRANSPORT="${1:-sse}"
PORT="${2:-8765}"

echo "Starting LeRobot Async Inference MCP Server (Transport: $TRANSPORT, Port: $PORT)..." >&2

if [ "$TRANSPORT" = "sse" ]; then
    sudo -E "$PYTHON_BIN" "$DIR/lerobot_mcp_server.py" --transport sse --port "$PORT" "${@:3}"
else
    sudo -E "$PYTHON_BIN" "$DIR/lerobot_mcp_server.py" --transport "$TRANSPORT" "${@:2}"
fi
