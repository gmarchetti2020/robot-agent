#!/usr/bin/env bash
# Runner for the LeRobot Voice Agent front-end.
#
# Captures microphone speech, transcribes it with Gemini, forwards the transcript
# to the (unchanged) Main Agent, and reads the Main Agent's response out loud.
#
# Usage:
#   ./run_voice_agent.sh                 # automatic voice-activity mode
#   ./run_voice_agent.sh --push-to-talk  # press Enter to start/stop each turn
#   ./run_voice_agent.sh --once          # single voice turn then exit
#   ./run_voice_agent.sh --text-fallback # type instead of speaking (debugging)
set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
export PATH="/opt/miniconda3/envs/lerobot/bin:$HOME/.local/bin:$PATH"
export PYTHONPATH="$DIR:$PYTHONPATH"

export GOOGLE_CLOUD_PROJECT="gm-nasa-356116"
export GOOGLE_CLOUD_LOCATION="global"
export GOOGLE_GENAI_USE_VERTEXAI="True"
export KMP_DUPLICATE_LIB_OK="TRUE"
export PYTHONUNBUFFERED="1"

echo "========================================================"
echo " Starting LeRobot Voice Agent"
echo " STT/TTS: Gemini | Robot brain: Main Agent (unchanged)"
echo " Vertex AI: gm-nasa-356116 (global)"
echo "========================================================"

python "$DIR/voice_agent.py" "$@"
