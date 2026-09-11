#!/usr/bin/env bash
set -e

# Load environment variables if .env exists
if [ -f "$(dirname "$0")/.env" ]; then
  set -a
  source "$(dirname "$0")/.env"
  set +a
fi

LEROBOT_BIN="/opt/miniconda3/envs/lerobot/bin/lerobot-rollout"
#CAMERAS='{"top": {"type": "intelrealsense", "serial_number_or_name": "RealSense D435I", "width": 640, "height": 480, "fps": 5}, "wrist": {"type": "opencv", "index_or_path": 1, "width": 640, "height": 480, "fps": 5}}'
CAMERAS='{"top": {"type": "opencv", "index_or_path": 0, "width": 640, "height": 480, "fps": 30}, "right": {"type": "opencv", "index_or_path": 1, "width": 640, "height": 480, "fps": 30}}'
RENAME_MAP='{"observation.images.top": "observation.images.cam0", "observation.images.right": "observation.images.cam1"}'

HF_TOKEN="$HF_TOKEN" "$LEROBOT_BIN" \
  --policy.path=lerobot/MolmoAct2-SO100_101-LeRobot \
  --policy.device=mps \
  --rename_map="$RENAME_MAP" \
  --robot.type=so101_follower \
  --robot.id=demerzel \
  --robot.calibration_dir=/Users/gimarchetti/.cache/huggingface/lerobot/calibration/robots/so101_follower \
  --robot.port=/dev/tty.usbmodem5A7A0578611 \
  --robot.cameras="$CAMERAS" \
  --task="The green bottle is vertical. Pick it up by its black grip pads on the sides, and put it in the green container" \
  --duration=180 \
  --display_data=true

