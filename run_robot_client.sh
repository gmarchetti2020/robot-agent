#!/usr/bin/env bash
# Runner script for standalone LeRobot RobotClient (Async Inference)
set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PYTHON_BIN="/opt/miniconda3/envs/lerobot/bin/python"

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HOME/.cache/huggingface/hub}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-$HOME/.cache/huggingface/modules}"
export KMP_DUPLICATE_LIB_OK=TRUE
export PYTHONUNBUFFERED=1

SERVER_ADDRESS="${POLICY_SERVER_ADDRESS:-127.0.0.1:8080}"
POLICY_TYPE="${POLICY_TYPE:-smolvla}"
POLICY_PATH="${POLICY_PATH:-lerobot/smolvla_base}"
POLICY_DEVICE="${POLICY_DEVICE:-mps}"
CLIENT_DEVICE="${CLIENT_DEVICE:-cpu}"
ROBOT_PORT="${LEROBOT_PORT:-/dev/tty.usbmodem5A7A0578611}"
ROBOT_ID="${LEROBOT_ID:-demerzel}"
CALIBRATION_DIR="${LEROBOT_CALIBRATION_DIR:-$HOME/.cache/huggingface/lerobot/calibration/robots/so101_follower}"

echo "Starting LeRobot RobotClient connecting to ${SERVER_ADDRESS} under sudo..."
sudo -E "$PYTHON_BIN" -m lerobot.async_inference.robot_client \
    --server_address="$SERVER_ADDRESS" \
    --policy_type="$POLICY_TYPE" \
    --pretrained_name_or_path="$POLICY_PATH" \
    --policy_device="$POLICY_DEVICE" \
    --client_device="$CLIENT_DEVICE" \
    --robot.type="so101_follower" \
    --robot.id="$ROBOT_ID" \
    --robot.port="$ROBOT_PORT" \
    --robot.calibration_dir="$CALIBRATION_DIR" \
    --actions_per_chunk=50 \
    --chunk_size_threshold=0.5 \
    "$@"
