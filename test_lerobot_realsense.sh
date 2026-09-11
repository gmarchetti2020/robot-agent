#!/usr/bin/env bash
set -e

# 1. Load environment variables from .env if it exists
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/.env" ]; then
  set -a
  source "$SCRIPT_DIR/.env"
  set +a
fi

# 2. Export explicit Hugging Face cache directories to prevent re-downloading
export HF_HOME="${HF_HOME:-/Users/gimarchetti/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HUB_CACHE}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-$HF_HOME/modules}"
export HF_TOKEN="$HF_TOKEN"
export WANDB_API_KEY="$WANDB_API_KEY"
export PYTHONUNBUFFERED=1

# 3. If not root, elevate with sudo -E to preserve all exported environment variables
if [ "$EUID" -ne 0 ]; then
  exec sudo -E "$0" "$@"
fi

LEROBOT_BIN="/opt/miniconda3/envs/lerobot/bin/lerobot-rollout"
CAMERAS='{"right": {"type": "intelrealsense", "serial_number_or_name": "RealSense D435I", "width": 640, "height": 480, "fps": 30, "use_depth": true}, "top": {"type": "opencv", "index_or_path": 0, "width": 640, "height": 480, "fps": 30}}'
RENAME_MAP='{"observation.images.top": "observation.images.cam0", "observation.images.right": "observation.images.cam1"}'

"$LEROBOT_BIN" \
  --policy.path=lerobot/MolmoAct2-SO100_101-LeRobot \
  --policy.device=mps \
  --rename_map="$RENAME_MAP" \
  --robot.type=so101_follower \
  --robot.id=demerzel \
  --robot.calibration_dir="$HF_HOME/lerobot/calibration/robots/so101_follower" \
  --robot.port=/dev/tty.usbmodem5A7A0578611 \
  --robot.cameras="$CAMERAS" \
  --task="Pick up the green bottle by its black grip pads on the sides, and put it in the green container" \
  --duration=180 \
  --display_data=true



