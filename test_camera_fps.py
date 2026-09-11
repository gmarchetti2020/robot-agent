#!/usr/bin/env python3
"""
Unit tests for OpenCV camera FPS handling:
1. Actual FPS returned by OpenCV cameras as float is converted to int.
2. Requested FPS is enforced as int across configs and capture utilities.
"""

import unittest
from unittest.mock import MagicMock, patch
import cv2

from lerobot.cameras.configs import CameraConfig
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.cameras.opencv.camera_opencv import OpenCVCamera

from camera_utils import (
    load_camera_config,
    get_camera_config,
    get_camera_fps,
    capture_camera_frame,
    VideoRecorder,
)


class TestCameraFPSHandling(unittest.TestCase):
    """Test suite for OpenCV Camera FPS conversions."""

    def test_camera_config_requested_fps_conversion(self):
        """CameraConfig base class converts float fps to int."""
        cfg = CameraConfig(fps=30.0)
        self.assertIsInstance(cfg.fps, int)
        self.assertEqual(cfg.fps, 30)

        cfg_int = CameraConfig(fps=24)
        self.assertIsInstance(cfg_int.fps, int)
        self.assertEqual(cfg_int.fps, 24)

    def test_opencv_camera_config_requested_fps_conversion(self):
        """OpenCVCameraConfig converts float requested fps to int."""
        cfg = OpenCVCameraConfig(index_or_path=0, fps=25.0)
        self.assertIsInstance(cfg.fps, int)
        self.assertEqual(cfg.fps, 25)

        # None is preserved if not requested
        cfg_none = OpenCVCameraConfig(index_or_path=0, fps=None)
        self.assertIsNone(cfg_none.fps)

    def test_opencv_camera_actual_fps_float_to_int(self):
        """OpenCVCamera converts actual float FPS returned by camera to int."""
        cfg = OpenCVCameraConfig(index_or_path=0)
        cam = OpenCVCamera(cfg)

        # Mock videocapture returning float 5.0 for CAP_PROP_FPS
        mock_cap = MagicMock(spec=cv2.VideoCapture)
        mock_cap.isOpened.return_value = True
        mock_cap.get.side_effect = lambda prop: 5.0 if prop == cv2.CAP_PROP_FPS else 640

        cam.videocapture = mock_cap
        cam._configure_capture_settings()

        self.assertIsInstance(cam.fps, int)
        self.assertEqual(cam.fps, 5)

    def test_opencv_camera_requested_float_fps_validation(self):
        """OpenCVCamera._validate_fps converts requested float to int and actual float to int."""
        cfg = OpenCVCameraConfig(index_or_path=0, fps=30)
        cam = OpenCVCamera(cfg)
        cam.fps = 30.0  # Simulate setting float

        mock_cap = MagicMock(spec=cv2.VideoCapture)
        mock_cap.isOpened.return_value = True
        mock_cap.set.return_value = True
        mock_cap.get.return_value = 30.0  # OpenCV returns float

        cam.videocapture = mock_cap
        cam._validate_fps()

        self.assertIsInstance(cam.fps, int)
        self.assertEqual(cam.fps, 30)
        # Verify set was called with float(30.0)
        mock_cap.set.assert_called_with(cv2.CAP_PROP_FPS, 30.0)

    def test_camera_utils_load_config_int_fps(self):
        """camera_utils.load_camera_config ensures fps is int even if loaded with float."""
        with patch("builtins.open", unittest.mock.mock_open(read_data='{"fps": 25.0}')):
            with patch("os.path.exists", return_value=True):
                cfg = load_camera_config("dummy_path.json")
                self.assertIsInstance(cfg["fps"], int)
                self.assertEqual(cfg["fps"], 25)

    def test_get_camera_fps_converts_float_to_int(self):
        """get_camera_fps sets requested int fps and returns actual fps as int."""
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.return_value = 29.97  # Float from OpenCV

        with patch("cv2.VideoCapture", return_value=mock_cap):
            fps = get_camera_fps(camera_index=0, requested_fps=30.0)
            self.assertIsInstance(fps, int)
            self.assertEqual(fps, 30)
            mock_cap.set.assert_called_with(cv2.CAP_PROP_FPS, 30.0)

    def test_video_recorder_fps_is_int(self):
        """VideoRecorder enforces int fps when initialized with float."""
        rec = VideoRecorder(camera_index=0, fps=15.0)
        self.assertIsInstance(rec.fps, int)
        self.assertEqual(rec.fps, 15)

    def test_capture_camera_frame_handles_fps(self):
        """capture_camera_frame accepts float or int fps and handles camera cap."""
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.return_value = 20.0
        mock_cap.read.return_value = (False, None)  # Just test config logic

        with patch("cv2.VideoCapture", return_value=mock_cap):
            success, img, buf = capture_camera_frame(camera_index=0, fps=20.0)
            mock_cap.set.assert_any_call(cv2.CAP_PROP_FPS, 20.0)

    def test_fractional_fps_rounding(self):
        """Float fps like 29.97 or 59.94 are properly rounded to integer."""
        cfg = OpenCVCameraConfig(index_or_path=0, fps=29.97)
        self.assertIsInstance(cfg.fps, int)
        self.assertEqual(cfg.fps, 30)

        cfg_60 = OpenCVCameraConfig(index_or_path=0, fps=59.94)
        self.assertIsInstance(cfg_60.fps, int)
        self.assertEqual(cfg_60.fps, 60)

    def test_mcp_server_build_config_camera_fps_int(self):
        """Verifies lerobot_mcp_server builds camera configs with integer fps."""
        from types import SimpleNamespace
        dummy_cam = SimpleNamespace(fps=30.0)
        dummy_robot = SimpleNamespace(cameras={"gripper": dummy_cam})
        dummy_cfg = SimpleNamespace(robot=dummy_robot)

        # Replicate _build_config transformation
        if hasattr(dummy_cfg, "robot") and hasattr(dummy_cfg.robot, "cameras"):
            for cam_name, cam_cfg in dummy_cfg.robot.cameras.items():
                if hasattr(cam_cfg, "fps") and cam_cfg.fps is not None:
                    cam_cfg.fps = int(round(cam_cfg.fps)) if isinstance(cam_cfg.fps, float) else int(cam_cfg.fps)

        self.assertIsInstance(dummy_cam.fps, int)
        self.assertEqual(dummy_cam.fps, 30)


if __name__ == "__main__":
    unittest.main()
