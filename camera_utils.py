"""
Camera utilities for capturing snapshots from OpenCV camera 0 (workspace)
and OpenCV camera 1 (robot gripper) for multimodal visual validation and verification.
Camera indices and settings are configurable via camera_config.json.
"""

import datetime
import io
import json
import logging
import os
import threading
import time
from typing import Any, Dict, Optional, Tuple
import cv2
from PIL import Image

logger = logging.getLogger(__name__)

# Path to camera configuration file
CONFIG_FILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera_config.json")

DEFAULT_CAMERA_CONFIG: Dict[str, Any] = {
    "workspace_camera_index": 0,
    "gripper_camera_index": 1,
    "fps": 30,
    "width": 640,
    "height": 480,
    "video_output_dir": "outputs",
    # Per-camera capture settings (override the global width/height/fps above).
    # Camera 0 (workspace) defaults to Full HD; camera 1 (gripper) to 640x480.
    "workspace_camera": {
        "width": 1920,
        "height": 1080,
        "fps": 30,
    },
    "gripper_camera": {
        "width": 640,
        "height": 480,
        "fps": 30,
    },
}


def load_camera_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Loads camera configuration from JSON file.
    Falls back to defaults if the file does not exist or fails to parse.
    """
    path = config_path or os.environ.get("CAMERA_CONFIG_PATH") or CONFIG_FILE_PATH
    config = dict(DEFAULT_CAMERA_CONFIG)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                user_config = json.load(f)
                if isinstance(user_config, dict):
                    config.update(user_config)
                    logger.debug(f"Loaded camera config from {path}: {config}")
        except Exception as e:
            logger.warning(f"Could not load camera config from {path}: {e}. Using defaults.")
    else:
        # Create default config file if it does not exist
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(config, f, indent=2)
            logger.info(f"Created default camera config at {path}")
        except Exception as e:
            logger.warning(f"Could not write default camera config to {path}: {e}")

    # Ensure requested/configured fps is an int
    if "fps" in config and config["fps"] is not None:
        config["fps"] = int(round(config["fps"])) if isinstance(config["fps"], float) else int(config["fps"])

    return config


def get_camera_config() -> Dict[str, Any]:
    """Retrieves current camera configuration."""
    return load_camera_config()


def save_camera_config(config: Dict[str, Any], config_path: Optional[str] = None) -> bool:
    """Saves updated camera configuration to JSON file."""
    path = config_path or os.environ.get("CAMERA_CONFIG_PATH") or CONFIG_FILE_PATH
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        logger.info(f"Saved camera config to {path}")
        return True
    except Exception as e:
        logger.error(f"Failed to save camera config to {path}: {e}")
        return False


def get_workspace_camera_index() -> int:
    """Returns the configured index for the workspace overview camera (default 0)."""
    return int(get_camera_config().get("workspace_camera_index", 0))


def get_gripper_camera_index() -> int:
    """Returns the configured index for the robot gripper camera (default 1)."""
    return int(get_camera_config().get("gripper_camera_index", 1))


def _camera_settings(section_key: str) -> Dict[str, int]:
    """
    Returns the (width, height, fps) capture settings for a named camera section
    ('workspace_camera' or 'gripper_camera'), falling back to the global
    width/height/fps values when a per-camera section or field is missing.
    """
    cfg = get_camera_config()
    section = cfg.get(section_key) or {}
    if not isinstance(section, dict):
        section = {}
    width = int(section.get("width", cfg.get("width", 640)))
    height = int(section.get("height", cfg.get("height", 480)))
    raw_fps = section.get("fps", cfg.get("fps", 30))
    fps = int(round(raw_fps)) if isinstance(raw_fps, float) else int(raw_fps)
    return {"width": width, "height": height, "fps": fps}


def get_workspace_camera_settings() -> Dict[str, int]:
    """Capture settings for the workspace camera (Camera 0). Defaults to Full HD 30fps."""
    return _camera_settings("workspace_camera")


def get_gripper_camera_settings() -> Dict[str, int]:
    """Capture settings for the gripper camera (Camera 1). Defaults to 640x480 30fps."""
    return _camera_settings("gripper_camera")


# Standard OpenCV camera indices (resolved from configuration)
WORKSPACE_CAMERA_INDEX: int = get_workspace_camera_index()
GRIPPER_CAMERA_INDEX: int = get_gripper_camera_index()


def get_camera_fps(camera_index: Optional[int] = None, requested_fps: Optional[int] = None) -> int:
    """
    Queries an OpenCV camera for its FPS.
    If requested_fps is provided, it is converted to an int and set on the camera.
    If actual fps returned by the OpenCV camera is a float, it is converted to int.

    Args:
        camera_index: Camera index (defaults to workspace camera index).
        requested_fps: Optional requested FPS (converted to int if provided).

    Returns:
        Actual FPS as an int.
    """
    idx = camera_index if camera_index is not None else get_workspace_camera_index()
    cap = cv2.VideoCapture(idx)
    if not cap.isOpened():
        cfg_fps = get_camera_config().get("fps", 30)
        return int(round(cfg_fps)) if isinstance(cfg_fps, float) else int(cfg_fps)

    try:
        if requested_fps is not None:
            req_int = int(round(requested_fps)) if isinstance(requested_fps, float) else int(requested_fps)
            cap.set(cv2.CAP_PROP_FPS, float(req_int))
        actual = cap.get(cv2.CAP_PROP_FPS)
        if isinstance(actual, float):
            actual = int(round(actual))
        return int(actual)
    finally:
        cap.release()


def capture_camera_frame(
    camera_index: Optional[int] = None,
    warmup_frames: int = 3,
    width: int = 640,
    height: int = 480,
    fps: Optional[int] = None,
) -> Tuple[bool, Optional[Image.Image], Optional[bytes]]:
    """
    Captures a single frame from the specified OpenCV camera index.
    Cleanly opens and closes the camera device to avoid resource locking.

    Args:
        camera_index: Camera index (defaults to configured workspace camera).
        warmup_frames: Number of initial frames to discard to allow auto-exposure.
        width: Desired capture width.
        height: Desired capture height.
        fps: Desired capture FPS (converted to int if provided).

    Returns:
        Tuple of (success: bool, pil_image: Optional[Image], jpeg_bytes: Optional[bytes])
    """
    idx = camera_index if camera_index is not None else get_workspace_camera_index()
    cap = cv2.VideoCapture(idx)
    if not cap.isOpened():
        logger.error(f"Failed to open camera index {idx}")
        return False, None, None

    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        cfg = get_camera_config()
        target_fps = fps if fps is not None else cfg.get("fps")
        if target_fps is not None:
            requested_fps = int(round(target_fps)) if isinstance(target_fps, float) else int(target_fps)
            cap.set(cv2.CAP_PROP_FPS, float(requested_fps))

        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        if isinstance(actual_fps, float):
            actual_fps = int(round(actual_fps))

        # Discard warmup frames for auto-exposure/white-balance stabilization
        for _ in range(warmup_frames):
            cap.read()

        ret, frame = cap.read()
        if not ret or frame is None:
            logger.error(f"Failed to read frame from camera index {idx}")
            return False, None, None

        # Convert BGR (OpenCV) to RGB (PIL)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_frame)

        # Convert to JPEG bytes
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=85)
        jpeg_bytes = buf.getvalue()

        return True, pil_img, jpeg_bytes

    finally:
        cap.release()


def capture_workspace_frame(
    warmup_frames: int = 3,
    width: Optional[int] = None,
    height: Optional[int] = None,
    fps: Optional[int] = None,
) -> Tuple[bool, Optional[Image.Image], Optional[bytes]]:
    """
    Captures a snapshot from OpenCV Workspace Camera (default index 0) overlooking the table.
    Uses the per-camera 'workspace_camera' settings (default Full HD 1920x1080 @ 30fps)
    unless explicit width/height/fps overrides are provided.
    """
    s = get_workspace_camera_settings()
    return capture_camera_frame(
        camera_index=get_workspace_camera_index(),
        warmup_frames=warmup_frames,
        width=width if width is not None else s["width"],
        height=height if height is not None else s["height"],
        fps=fps if fps is not None else s["fps"],
    )


def capture_gripper_frame(
    warmup_frames: int = 3,
    width: Optional[int] = None,
    height: Optional[int] = None,
    fps: Optional[int] = None,
) -> Tuple[bool, Optional[Image.Image], Optional[bytes]]:
    """
    Captures a snapshot from OpenCV Gripper Camera (default index 1) mounted on the robot gripper.
    Uses the per-camera 'gripper_camera' settings (default 640x480 @ 30fps) unless
    explicit width/height/fps overrides are provided.
    """
    s = get_gripper_camera_settings()
    return capture_camera_frame(
        camera_index=get_gripper_camera_index(),
        warmup_frames=warmup_frames,
        width=width if width is not None else s["width"],
        height=height if height is not None else s["height"],
        fps=fps if fps is not None else s["fps"],
    )


def capture_dual_camera_frames(
    warmup_frames: int = 3,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Tuple[Tuple[bool, Optional[Image.Image], Optional[bytes]], Tuple[bool, Optional[Image.Image], Optional[bytes]]]:
    """
    Captures snapshots from both OpenCV Workspace Camera and OpenCV Gripper Camera.
    Each camera uses its own per-camera settings (workspace = Full HD, gripper = 640x480)
    unless explicit width/height overrides are provided.
    Returns ((ws_ok, ws_img, ws_jpeg), (grip_ok, grip_img, grip_jpeg)).
    """
    frame_workspace = capture_workspace_frame(warmup_frames=warmup_frames, width=width, height=height)
    frame_gripper = capture_gripper_frame(warmup_frames=warmup_frames, width=width, height=height)
    return frame_workspace, frame_gripper


class VideoRecorder:
    """
    Thread-safe video recorder that films robot movement using the workspace camera (default index 0)
    during execution and saves the result locally in the outputs directory as an MP4 file.
    """

    def __init__(
        self,
        camera_index: Optional[int] = None,
        output_dir: Optional[str] = None,
        prefix: str = "execution",
        fps: Optional[int] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ):
        cfg = get_camera_config()
        self.camera_index = camera_index if camera_index is not None else get_workspace_camera_index()
        self.output_dir = output_dir or cfg.get("video_output_dir", "outputs")
        self.prefix = prefix
        raw_fps = fps if fps is not None else cfg.get("fps", 20)
        self.fps: int = int(round(raw_fps)) if isinstance(raw_fps, float) else int(raw_fps)
        self.width = int(width or cfg.get("width", 640))
        self.height = int(height or cfg.get("height", 480))

        self.output_path: Optional[str] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._frame_count = 0
        self._error: Optional[str] = None

    def start(self) -> str:
        """Starts background recording thread. Returns the destination output path."""
        os.makedirs(self.output_dir, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.prefix}_{timestamp}.mp4"
        self.output_path = os.path.join(self.output_dir, filename)

        self._stop_event.clear()
        self._frame_count = 0
        self._error = None

        self._thread = threading.Thread(
            target=self._record_loop,
            name=f"VideoRecorder-Cam{self.camera_index}",
            daemon=True,
        )
        self._thread.start()
        logger.info(f"Started video recording from camera {self.camera_index} to '{self.output_path}'")
        return self.output_path

    def _record_loop(self) -> None:
        """Background thread loop capturing frames and writing to MP4."""
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            err = f"VideoRecorder failed to open camera index {self.camera_index}"
            logger.error(err)
            self._error = err
            return

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(self.output_path, fourcc, float(self.fps), (self.width, self.height))
        if not writer.isOpened():
            err = f"VideoRecorder failed to open VideoWriter for {self.output_path}"
            logger.error(err)
            self._error = err
            cap.release()
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, float(self.fps))

        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        if isinstance(actual_fps, float):
            actual_fps = int(round(actual_fps))

        interval = 1.0 / self.fps

        try:
            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                ret, frame = cap.read()
                if ret and frame is not None:
                    if frame.shape[1] != self.width or frame.shape[0] != self.height:
                        frame = cv2.resize(frame, (self.width, self.height))
                    writer.write(frame)
                    self._frame_count += 1
                dt = time.perf_counter() - t0
                sleep_time = interval - dt
                if sleep_time > 0:
                    time.sleep(sleep_time)
        except Exception as e:
            logger.error(f"Error during video recording: {e}", exc_info=True)
            self._error = str(e)
        finally:
            cap.release()
            writer.release()
            logger.info(
                f"Video recording stopped for camera {self.camera_index}. "
                f"Frames written: {self._frame_count}, Output: '{self.output_path}'"
            )

    def stop(self, timeout: float = 5.0) -> Optional[str]:
        """
        Stops background recording thread, finalizes video file, and returns path to MP4.
        Returns None if recording failed or no frames were captured.
        """
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)

        if self.output_path and os.path.exists(self.output_path):
            file_size = os.path.getsize(self.output_path)
            if file_size > 0:
                logger.info(f"Video saved successfully: '{self.output_path}' ({file_size} bytes, {self._frame_count} frames)")
                return self.output_path
            else:
                logger.warning(f"Video file '{self.output_path}' was created but has 0 bytes.")
                return None
        return None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
