#!/usr/bin/env bash
# Runner for ADK Web UI
set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
export PATH="/opt/miniconda3/envs/lerobot/bin:$HOME/.local/bin:$PATH"
export PYTHONPATH="$DIR:$PYTHONPATH"

export GOOGLE_CLOUD_PROJECT="gm-nasa-356116"
export GOOGLE_CLOUD_LOCATION="global"
export GOOGLE_GENAI_USE_VERTEXAI="True"
export KMP_DUPLICATE_LIB_OK="TRUE"
export PYTHONUNBUFFERED="1"

PORT="${1:-8000}"

echo "========================================================"
echo " Starting ADK Web UI for LeRobot SO-101 Guardrailed Agent"
echo " Model: Gemini 3.7 Flash | Vertex AI: gm-nasa-356116 (global)"
echo " Accessible at: http://127.0.0.1:$PORT"
echo "========================================================"

adk web --port "$PORT" --host 127.0.0.1 "$DIR"

