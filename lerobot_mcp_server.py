#!/usr/bin/env python
"""
LeRobot MCP Server for controlling the so101_follower robot using MolmoAct2 policy.

Features:
- Programmatic rollout control using lerobot.rollout (RolloutController, build_rollout_context, BaseStrategy).
- Sudo privileged access for Intel RealSense D435I camera on macOS.
- Local model cache preservation using .env environment variables (HF_HOME, HF_HUB_CACHE, etc.).
- Preloads MolmoAct2 policy at startup and remains idle and ready.
- At the end of each task (or upon timeout/failure), resets robot to rest position without stopping serving.
- Stops the robot controller and disconnects hardware only when an explicit 'stop-robot' / stop_robot command is issued.
- Returns 'success', 'timeout', or 'fail: <reason>'.
"""

import os
import sys
import time
import logging
import threading
from typing import Optional, List, Union
from pathlib import Path
import re

# Load .env file before anything else
try:
    from dotenv import load_dotenv
    env_file = Path(__file__).resolve().parent / ".env"
    if env_file.exists():
        load_dotenv(dotenv_path=env_file)
except ImportError:
    pass

# Ensure critical environment variables
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

# Ensure cache directories point to local cache
default_hf_home = os.path.expanduser("~/.cache/huggingface")
hf_home = os.environ.get("HF_HOME", default_hf_home)
os.environ["HF_HOME"] = hf_home
os.environ.setdefault("HF_HUB_CACHE", os.path.join(hf_home, "hub"))
os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(hf_home, "hub"))
os.environ.setdefault("HF_MODULES_CACHE", os.path.join(hf_home, "modules"))

# Setup logging to stderr to prevent stdio transport corruption
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("lerobot_mcp_server")

# Check root privileges for RealSense on macOS
if os.geteuid() != 0:
    logger.warning(
        "Notice: MCP Server is not running as root (UID != 0). "
        "Intel RealSense cameras on macOS typically require sudo access. "
        "Run with 'sudo -E /opt/miniconda3/envs/lerobot/bin/python ...' if camera access fails."
    )

import torch
from mcp.server.fastmcp import FastMCP

# LeRobot imports
import lerobot.scripts.lerobot_rollout
from lerobot.rollout import RolloutConfig, build_rollout_context, create_strategy
from lerobot.rollout.context import RolloutContext
from lerobot.rollout.strategies.base import BaseStrategy
from lerobot.rollout.strategies.core import RolloutStrategy, send_next_action
from lerobot.configs import parser
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.robot_utils import precise_sleep
from camera_utils import get_gripper_camera_index, get_camera_config

register_third_party_plugins()

# Configure OpenCVCamera to ensure float actual FPS is converted to int, and requested FPS is int
try:
    from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
    _original_validate_fps = OpenCVCamera._validate_fps

    def _robust_validate_fps(self):
        if self.fps is not None:
            self.fps = int(round(self.fps)) if isinstance(self.fps, float) else int(self.fps)
        _original_validate_fps(self)
        if isinstance(self.fps, float):
            self.fps = int(round(self.fps))

    OpenCVCamera._validate_fps = _robust_validate_fps
    logger.info("Configured OpenCVCamera with float-to-int conversion for actual fps and int enforcement for requested fps.")
except Exception as patch_cam_err:
    logger.warning(f"Could not hook OpenCVCamera._validate_fps: {patch_cam_err}")

# Configure FeetechMotorsBus with automatic retry for torque enable/disable against transient packet corruption
try:
    from lerobot.motors.feetech.feetech import FeetechMotorsBus
    _original_enable_torque = FeetechMotorsBus.enable_torque
    def _robust_enable_torque(self, motors=None, num_retry=3):
        return _original_enable_torque(self, motors=motors, num_retry=max(num_retry, 3))
    FeetechMotorsBus.enable_torque = _robust_enable_torque

    _original_disable_torque = FeetechMotorsBus.disable_torque
    def _robust_disable_torque(self, motors=None, num_retry=3):
        return _original_disable_torque(self, motors=motors, num_retry=max(num_retry, 3))
    FeetechMotorsBus.disable_torque = _robust_disable_torque
    logger.info("Configured FeetechMotorsBus with automatic write retries (num_retry=3) for torque operations.")
except Exception as patch_err:
    logger.warning(f"Could not patch FeetechMotorsBus torque retries: {patch_err}")

# Initialize FastMCP Server
mcp = FastMCP(
    "lerobot_mcp_server",
    instructions="MCP Server for programmatic rollout execution on SO-101 robot using MolmoAct2 policy.",
)

# --- Single-object task safety limits ---------------------------------------
# Name of the gripper joint on the SO-101 follower (see calibration/robots/so101_follower).
GRIPPER_JOINT_NAME = "gripper"
# Maximum time (seconds) a SINGLE-object task is allowed to run before it is forced
# to finish. Completion is normally detected earlier via the grasp->settle cycle;
# this cap ensures the policy cannot free-run and sweep up additional objects.
SINGLE_TASK_MAX_DURATION_S = 30.0
# Maximum time (seconds) EACH STEP OF A SEQUENCE (num_steps > 1) may run before it is
# forced to finish, unless it settles (completes) earlier. Single, non-sequence tasks
# are NOT affected by this cap.
SEQUENCE_STEP_MAX_DURATION_S = 60.0
# Minimum normalized gripper position change to register an open/close transition
# when detecting a completed grasp cycle.
GRIPPER_MOVE_THRESHOLD = 0.15


def parse_instruction_sequence(instruction: Union[str, List[str]]) -> List[str]:
    """
    Parses a natural language instruction or list into an ordered sequence of discrete robot actions.

    Handles:
    - Lists or JSON array strings: ["step 1", "step 2"]
    - Numbered / bulleted steps: "1. pick up X 2. place it in Y" or "step 1: ... step 2: ..."
    - Semicolon / newline separators: "pick up X; place it in Y"
    - Sequential discourse markers: "first do X, then do Y", "do X and then do Y",
      "do X, next do Y", "do X, after that do Y", "do X, finally do Y", "first do X, second do Y"
    - Preserves single compound verbs within atomic actions, e.g. "pick up X and put it away".
    """
    if isinstance(instruction, (list, tuple)):
        return [str(x).strip() for x in instruction if str(x).strip()]

    text = str(instruction).strip()
    if not text:
        return []

    # Check for JSON array string
    if text.startswith("[") and text.endswith("]"):
        import json
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list) and all(isinstance(x, str) for x in parsed):
                return [x.strip() for x in parsed if x.strip()]
        except Exception:
            pass

    # 1. Numbered / bulleted list (e.g. '1. ... 2. ...', 'step 1: ... step 2: ...')
    numbered_pattern = r"(?:^|\n|\s+)(?:(?:step\s*\d+[:.]?|\d+[\.\)])\s+)"
    matches = list(re.finditer(numbered_pattern, text, flags=re.IGNORECASE))
    if len(matches) > 1:
        parts = [p.strip(" .,;") for p in re.split(numbered_pattern, text, flags=re.IGNORECASE) if p.strip(" .,;")]
        if len(parts) > 1:
            return parts

    # 2. Newline-separated commands
    if "\n" in text:
        lines = [line.strip().lstrip("-*•0123456789. ").strip(" .,;") for line in text.splitlines() if line.strip()]
        if len(lines) > 1:
            return lines

    # 3. Semicolon-separated commands
    if ";" in text:
        parts = [p.strip(" .,;") for p in text.split(";") if p.strip(" .,;")]
        if len(parts) > 1:
            return parts

    # 4. Sequential conjunctions & transition phrases
    seq_split_pattern = (
        r"(?:"
        r"[,;]?\s*\b(?:and\s+then|then|next|after\s+that|afterwards|subsequently|followed\s+by|finally|lastly|second(?:ly)?|third(?:ly)?|fourth(?:ly)?)\b[,:]?\s*"
        r"|[.!?]\s+\b(?:Then|Next|After\s+that|Afterwards|Subsequently|Finally|Lastly|Second(?:ly)?|Third(?:ly)?|Fourth(?:ly)?)\b[,:]?\s*"
        r")"
    )

    # Clean leading 'first', 'firstly', '1.', 'step 1:'
    cleaned_start = re.sub(
        r"^(?:first(?:ly)?|1st|to begin with|first off|step\s*1:?|initially)[,:\s]+",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()

    raw_steps = [s.strip(" .,;") for s in re.split(seq_split_pattern, cleaned_start, flags=re.IGNORECASE) if s.strip(" .,;")]

    filtered = []
    for s in raw_steps:
        # Strip residual leading conjunctions or ordinals
        s = re.sub(
            r"^(?:then|and\s+then|next|after\s+that|afterwards|subsequently|finally|lastly)[,:\s]+",
            "",
            s,
            flags=re.IGNORECASE,
        ).strip(" .,;")
        if s:
            filtered.append(s)

    if len(filtered) > 1:
        return filtered

    return [text]


# Phrases that signal the user explicitly wants the robot to keep operating on
# MULTIPLE / ALL objects (sweep/collect behavior) rather than a single item.
_COLLECT_ALL_PATTERNS = [
    r"\ball\b",
    r"\bevery\b",
    r"\beverything\b",
    r"\beach\b",
    r"\bany\b",
    r"\bboth\b",
    r"\ball of them\b",
    r"\bone by one\b",
    r"\bone at a time\b",
    r"\buntil (?:the )?(?:table|workspace) is (?:clear|empty|clean)\b",
    r"\bclear (?:the|off) (?:the )?(?:table|workspace)\b",
    r"\bclean (?:up|off) (?:the )?(?:table|workspace)\b",
    r"\btidy (?:up )?(?:the )?(?:table|workspace)\b",
    r"\bsort (?:all|the) \w+",
    r"\bkeep (?:going|picking)\b",
    r"\brepeat\b",
    r"\ball the \w+",
    r"\ball \w+ (?:on|from) the (?:table|workspace)\b",
]


def wants_collect_all(command: str) -> bool:
    """
    Returns True only if the instruction explicitly asks the robot to operate on
    multiple / all objects (e.g. 'pick up all the batteries', 'clear the table',
    'put every bottle away'). Otherwise the task is treated as a SINGLE-object task
    that must terminate as soon as the requested item is picked/placed, so the robot
    does not autonomously grab every other object it can see.
    """
    if not command or not isinstance(command, str):
        return False
    text = command.strip().lower()
    return any(re.search(pat, text) for pat in _COLLECT_ALL_PATTERNS)


class RolloutController:
    """
    Programmatic Rollout Controller for LeRobot.
    Manages policy loading, idle serving, task dispatching, rest-position resetting,
    and clean teardown.
    """

    def __init__(self):
        self.ctx: Optional[RolloutContext] = None
        self.strategy: Optional[BaseStrategy] = None
        self.shutdown_event = threading.Event()
        self.lock = threading.RLock()
        self.is_initialized = False
        self.init_error: Optional[str] = None
        # Grip-hold state: when active, the gripper joint in every dispatched action
        # is clamped to `_grip_hold_value` so a held tool/probe is never dropped
        # between steps. Installed by _install_grip_hold() and removed by _remove_grip_hold().
        self._grip_hold_active: bool = False
        self._grip_hold_value: Optional[float] = None
        self._orig_send_action = None

    def _read_gripper_position(self) -> Optional[float]:
        """Reads the current gripper joint position from the latest observation."""
        try:
            obs = self.ctx.hardware.robot_wrapper.get_observation()
            for key in (f"{GRIPPER_JOINT_NAME}.pos", GRIPPER_JOINT_NAME, f"{GRIPPER_JOINT_NAME}.position"):
                if key in obs:
                    return float(obs[key])
        except Exception as e:
            logger.warning(f"Could not read gripper position for grip-hold: {e}")
        return None

    def _gripper_is_closed(self) -> bool:
        """
        Best-effort check of whether the gripper is currently closed (grasping something).
        SO-101 `gripper.pos` is a normalized 0-100 position where ~0 is fully closed and
        ~100 is fully open. Returns True if the gripper appears substantially closed.
        Defaults to False if unknown, so a hold_grip task will engage the clamp on grasp.
        """
        pos = self._read_gripper_position()
        if pos is None:
            return False
        # Normalized 0-100: treat < 35 as "closed". (Higher = more open.)
        return pos < 35.0

    def _install_grip_hold(self) -> None:
        """
        Clamps the gripper CLOSED at its current position for every action sent to the
        robot, so a held tool (e.g. ultrasound probe) is not released between steps.
        Wraps robot_wrapper.send_action to overwrite the gripper joint value.
        """
        robot = self.ctx.hardware.robot_wrapper
        if self._orig_send_action is not None:
            return  # already installed
        self._grip_hold_value = self._read_gripper_position()
        if self._grip_hold_value is None:
            logger.warning("Grip-hold requested but current gripper position is unknown; probe may not be held.")
            return
        self._grip_hold_active = True
        self._orig_send_action = robot.send_action
        grip_keys = (f"{GRIPPER_JOINT_NAME}.pos", GRIPPER_JOINT_NAME, f"{GRIPPER_JOINT_NAME}.position")

        def _clamped_send_action(action):
            try:
                if self._grip_hold_active and self._grip_hold_value is not None and isinstance(action, dict):
                    for gk in grip_keys:
                        if gk in action:
                            action[gk] = self._grip_hold_value
                            break
            except Exception as e:
                logger.warning(f"Grip-hold clamp error (sending unmodified action): {e}")
            return self._orig_send_action(action)

        robot.send_action = _clamped_send_action
        logger.info(f"Grip-hold ENABLED: clamping gripper closed at position {self._grip_hold_value:.4f} across all steps.")

    def _refresh_grip_hold_value(self) -> None:
        """Re-reads the closed gripper position (e.g. after the tool is grasped) so the
        clamp holds at the actual grasped position rather than a stale one."""
        if not self._grip_hold_active:
            return
        val = self._read_gripper_position()
        if val is not None:
            self._grip_hold_value = val

    def _engage_grip_hold_at(self, closed_value: float) -> None:
        """
        Engages the gripper clamp at a specific CLOSED command value, installing the
        send_action wrapper if needed. Used to lock the grip the instant a grasp is
        detected during a tool-holding task, so the policy cannot subsequently reopen
        the fingers (which would drop the held tool).
        """
        self._grip_hold_value = float(closed_value)
        if self._orig_send_action is None:
            robot = self.ctx.hardware.robot_wrapper
            self._orig_send_action = robot.send_action
            grip_keys = (f"{GRIPPER_JOINT_NAME}.pos", GRIPPER_JOINT_NAME, f"{GRIPPER_JOINT_NAME}.position")

            def _clamped_send_action(action):
                try:
                    if self._grip_hold_active and self._grip_hold_value is not None and isinstance(action, dict):
                        for gk in grip_keys:
                            if gk in action:
                                action[gk] = self._grip_hold_value
                                break
                except Exception as e:
                    logger.warning(f"Grip-hold clamp error (sending unmodified action): {e}")
                return self._orig_send_action(action)

            robot.send_action = _clamped_send_action
        self._grip_hold_active = True
        logger.info(f"Grip-hold ENGAGED on grasp: clamping gripper closed at command value {self._grip_hold_value:.4f}.")

    def _remove_grip_hold(self) -> None:
        """Removes the gripper clamp, restoring normal action dispatch."""
        self._grip_hold_active = False
        self._grip_hold_value = None
        try:
            if self._orig_send_action is not None and self.ctx and self.ctx.hardware:
                self.ctx.hardware.robot_wrapper.send_action = self._orig_send_action
        except Exception as e:
            logger.warning(f"Error removing grip-hold wrapper: {e}")
        finally:
            self._orig_send_action = None

    def initialize(self):
        """Preloads MolmoAct2 policy and connects robot hardware, then remains idle."""
        with self.lock:
            if self.is_initialized:
                return

            logger.info("Initializing LeRobot Controller & Loading MolmoAct2 Policy...")
            calibration_path = os.path.join(
                os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
                "lerobot/calibration/robots/so101_follower",
            )

            configured_fps = get_camera_config().get("fps", 30)
            gripper_fps = int(round(configured_fps)) if isinstance(configured_fps, float) else int(configured_fps)

            args = [
                "--policy.path=lerobot/MolmoAct2-SO100_101-LeRobot",
                "--policy.device=mps",
                '--rename_map={"observation.images.top": "observation.images.cam0", "observation.images.gripper": "observation.images.cam1"}',
                "--robot.type=so101_follower",
                "--robot.id=demerzel",
                f"--robot.calibration_dir={calibration_path}",
                "--robot.port=/dev/tty.usbmodem5A7A0578611",
                f'--robot.cameras={{"top": {{"type": "intelrealsense", "serial_number_or_name": "RealSense D435I", "width": 640, "height": 480, "fps": 30, "use_depth": true}}, "gripper": {{"type": "opencv", "index_or_path": {get_gripper_camera_index()}, "width": 640, "height": 480, "fps": {gripper_fps}}}}}',
                "--task=idle",
                "--duration=180",
                "--display_data=false",
            ]

            try:
                from contextlib import redirect_stdout

                with redirect_stdout(sys.stderr):
                    @parser.wrap()
                    def _build_config(cfg: RolloutConfig):
                        if hasattr(cfg, "robot") and hasattr(cfg.robot, "cameras"):
                            for cam_name, cam_cfg in cfg.robot.cameras.items():
                                if hasattr(cam_cfg, "fps") and cam_cfg.fps is not None:
                                    cam_cfg.fps = int(round(cam_cfg.fps)) if isinstance(cam_cfg.fps, float) else int(cam_cfg.fps)
                        return cfg

                    old_argv = sys.argv
                    sys.argv = ["lerobot_mcp_server.py"] + args
                    try:
                        cfg = _build_config()
                    finally:
                        sys.argv = old_argv

                    logger.info("Config parsed successfully. Assembling rollout context...")

                    max_init_attempts = 3
                    for attempt in range(1, max_init_attempts + 1):
                        try:
                            self.shutdown_event.clear()
                            self.ctx = build_rollout_context(cfg, self.shutdown_event)
                            self.strategy = create_strategy(cfg.strategy)
                            self.strategy.setup(self.ctx)

                            self.is_initialized = True
                            self.init_error = None
                            logger.info("MolmoAct2 Policy and SO-101 Robot loaded successfully. Controller is IDLE and ready.")
                            break
                        except Exception as init_attempt_err:
                            if attempt < max_init_attempts:
                                logger.warning(
                                    f"Initialization attempt {attempt}/{max_init_attempts} failed ({init_attempt_err}). "
                                    f"Retrying in 2 seconds..."
                                )
                                time.sleep(2.0)
                            else:
                                raise init_attempt_err
            except Exception as e:
                err_msg = str(e)
                logger.error(f"Failed to initialize robot controller: {err_msg}", exc_info=True)
                if "Torque_Enable" in err_msg or "Incorrect status packet" in err_msg:
                    logger.error(
                        "\n" + "=" * 70 + "\n"
                        "HARDWARE / POWER DIAGNOSTIC FOR MOTOR STATUS ERROR:\n"
                        "1. External Power Supply:\n"
                        "   Ensure the external 7.4V - 12V DC power brick to the robot arm is plugged in\n"
                        "   and powered ON. (USB 5V can power logic registers but brownouts when torque is enabled).\n"
                        "2. Servo Daisy-Chain Cable:\n"
                        "   Inspect the 3-pin cable connecting Motor 1 (shoulder_pan) to Motor 2 (shoulder_lift).\n"
                        "   Ensure the plug is firmly seated and wires are not loose or pinched.\n"
                        "3. Power-cycle the controller board and retry.\n"
                        + "=" * 70 + "\n"
                    )
                self.init_error = err_msg
                self.is_initialized = False

    def set_task(self, task: str) -> None:
        """Sets the active task instruction for the inference engine."""
        if not self.ctx:
            return
        logger.info(f"Setting active task instruction: '{task}'")
        self.ctx.runtime.cfg.task = task
        if hasattr(self.ctx.policy.inference, "_task"):
            self.ctx.policy.inference._task = task

    def reset_policy_state(self) -> None:
        """
        Clears the policy action buffer and interpolator state WITHOUT moving the physical robot.
        Used between sequential action steps so the arm stays in position.
        """
        try:
            if self.ctx and self.ctx.policy and hasattr(self.ctx.policy.inference, "reset"):
                self.ctx.policy.inference.reset()

            if self.strategy and hasattr(self.strategy, "_interpolator") and self.strategy._interpolator:
                self.strategy._interpolator.reset()
        except Exception as e:
            logger.warning(f"Warning during policy state reset: {e}", exc_info=True)

    def reset(self) -> None:
        """
        Resets the robot to its initial/rest position and clears policy state,
        leaving hardware connected and staying warm for subsequent tasks.

        An explicit reset also RELEASES any tool-holding grip clamp (the probe is
        released and the arm returns to rest).
        """
        logger.info("Resetting robot to rest position and clearing policy hidden state...")
        try:
            # An explicit reset means the held tool should be released.
            self._remove_grip_hold()
            if self.ctx and self.ctx.hardware:
                # Return smoothly to initial recorded pose
                RolloutStrategy._return_to_initial_position(self.ctx.hardware, duration_s=2.0, fps=50)

            self.reset_policy_state()
            logger.info("Robot successfully reset to rest position.")
        except Exception as e:
            logger.warning(f"Warning during robot reset: {e}", exc_info=True)

    def execute_task(
        self,
        command: Union[str, List[str]],
        duration_seconds: float = 60.0,
        max_timeout_seconds: float = 300.0,
        return_to_rest: bool = True,
        hold_grip: bool = False,
        grip_already_held: bool = False,
    ) -> str:
        """
        Executes a task command on the robot.

        If the command contains a sequence of actions (e.g. 'first pick up object A and put it away, then pick up object B and put it away'),
        the controller executes each action in sequence without returning to the rest position between steps,
        carrying out the entire sequence continuously before returning to rest at the end.

        If `hold_grip` is True (e.g. tool-holding skills like an ultrasound scan), the
        gripper is kept CLOSED on the held object across the entire task. Whether the
        clamp engages immediately or on grasp is decided by `grip_already_held`:
          - grip_already_held=True: the tool is ALREADY grasped (e.g. a scan step after
            pickup) -> clamp immediately so the tool is never dropped.
          - grip_already_held=False: this task must first GRASP the tool (e.g. the pickup
            step) -> keep the gripper FREE to open/close, then engage the clamp the instant
            a grasp is detected. This ensures the gripper can open to grasp even if it was
            resting closed.

        Returns immediately with 'success' as soon as the motion completes or target duration is reached.

        Returns:
            'success' - if action(s) complete successfully
            'timeout' - if total execution exceeds 5 minutes (300 seconds)
            'fail: <details>' - if an error occurs
        """
        # Handle string command edge cases
        if isinstance(command, str):
            clean_cmd = command.strip().lower()
            # Handle explicit stop-robot command
            if clean_cmd in ("stop-robot", "stop_robot", "stop"):
                logger.info(f"Received stop command: '{command}'. Stopping robot controller.")
                return self.stop()

            # Handle explicit reset-robot command
            if clean_cmd in ("reset-robot", "reset_robot", "reset", "home"):
                logger.info(f"Received reset command: '{command}'. Resetting robot position.")
                self.reset()
                return "Robot reset to rest position"

            # Handle explicit restart-robot command
            if clean_cmd in ("restart-robot", "restart_robot", "restart"):
                logger.info(f"Received restart command: '{command}'. Restarting robot controller.")
                return self.restart()

        if not self.is_initialized:
            self.initialize()
            if not self.is_initialized:
                return f"fail: Robot controller not initialized: {self.init_error}"

        steps = parse_instruction_sequence(command)
        if not steps:
            return "fail: Empty task command"

        num_steps = len(steps)
        if num_steps > 1:
            logger.info(f"Detected sequence of {num_steps} actions to execute continuously without resting between steps: {steps}")
        else:
            logger.info(f"Executing single task command: '{steps[0]}'")

        with self.lock:
            global_start_time = time.perf_counter()
            timed_out = False
            executed_steps = 0

            try:
                engine = self.strategy._engine
                cfg = self.ctx.runtime.cfg
                robot = self.ctx.hardware.robot_wrapper
                interpolator = self.strategy._interpolator

                control_interval = interpolator.get_control_interval(cfg.fps)
                engine.resume()

                # Tool-holding skills (hold_grip): decide when to clamp based on whether the
                # tool is ALREADY held (grip_already_held), as determined upstream by the
                # agent's gripper-camera check — NOT a raw gripper-position guess (an empty
                # gripper can rest closed, which must still be free to open and grasp).
                #  - grip_already_held=True  -> clamp immediately (tool already in hand).
                #  - grip_already_held=False -> keep gripper FREE; engage the clamp the instant
                #    a grasp is detected, so the gripper can open to grasp even if resting closed.
                if hold_grip:
                    if grip_already_held:
                        self._install_grip_hold()
                        logger.info("hold_grip: tool already held -> clamp engaged immediately.")
                    else:
                        # Ensure no stale clamp blocks the gripper from opening to grasp.
                        if self._grip_hold_active or self._orig_send_action is not None:
                            self._remove_grip_hold()
                        logger.info("hold_grip: tool not yet held -> gripper free; clamp engages automatically on grasp.")
                else:
                    # A non-hold_grip task (e.g. an explicit put-back/release step) must be
                    # able to OPEN the gripper. If a grip clamp is lingering from a previous
                    # tool-holding step, remove it so the tool can be released.
                    if self._grip_hold_active or self._orig_send_action is not None:
                        logger.info("Releasing lingering grip-hold clamp for a non-hold_grip task (allows gripper to open).")
                        self._remove_grip_hold()

                for step_idx, step_cmd in enumerate(steps):
                    elapsed_global = time.perf_counter() - global_start_time
                    remaining_timeout = max_timeout_seconds - elapsed_global
                    if remaining_timeout <= 0:
                        logger.warning(f"Task exceeded max timeout ({max_timeout_seconds}s) before step {step_idx + 1}. Timing out.")
                        timed_out = True
                        break

                    logger.info(f"Executing step {step_idx + 1}/{num_steps}: '{step_cmd}' (remaining budget: {remaining_timeout:.1f}s)")

                    # Check if step is an explicit reset instruction
                    if step_cmd.strip().lower() in ("return to rest", "return to rest position", "reset to rest", "go to rest"):
                        logger.info(f"Step {step_idx + 1} requested explicit return to rest position.")
                        self.reset()
                        executed_steps += 1
                        continue

                    # Update active task instruction
                    self.set_task(step_cmd)

                    # For subsequent steps in a sequence:
                    # Clear policy inference buffers and interpolator so the new task conditions cleanly
                    # on current observation and arm pose, WITHOUT moving the physical arm to rest.
                    if step_idx > 0:
                        self.reset_policy_state()
                        precise_sleep(0.3)
                        # For tool-holding skills, re-assert the closed grip after the buffer
                        # reset so the held probe is never released at the step boundary.
                        if hold_grip:
                            self._refresh_grip_hold_value()

                    # Determine whether THIS step is a single-object task or an explicit
                    # multi/all-object (collect/sweep) task. A single-object task must
                    # terminate as soon as the requested item is picked/placed so the
                    # robot does not autonomously grab every other object it can see.
                    # Tool-holding (hold_grip) skills are NOT pick-and-place: never apply
                    # single-object grasp->release termination to them.
                    collect_all = wants_collect_all(step_cmd) or hold_grip

                    if collect_all:
                        # Explicit multi/all-object task: allow the policy to keep operating
                        # for the full requested duration (bounded by the global timeout).
                        step_target_duration = min(duration_seconds, remaining_timeout)
                    else:
                        # Single-object task: cap the running window tightly so the policy
                        # cannot free-run and sweep up extra objects. Completion is normally
                        # detected by the grasp->settle cycle below well before this cap.
                        step_target_duration = min(duration_seconds, remaining_timeout, SINGLE_TASK_MAX_DURATION_S)

                    # Sequence steps (num_steps > 1) are additionally capped at
                    # SEQUENCE_STEP_MAX_DURATION_S (1 minute) each — unless the step settles
                    # (completes) earlier. Single, non-sequence tasks keep their own timing
                    # and are NOT affected by this cap.
                    if num_steps > 1:
                        step_target_duration = min(step_target_duration, SEQUENCE_STEP_MAX_DURATION_S)

                    step_start_time = time.perf_counter()
                    prev_action = None
                    stable_cycles = 0
                    min_task_duration = 1.0  # Allow at least ~1s of motion before checking stabilization

                    # Single-object completion tracking: a task is considered complete once
                    # the arm has performed a grasp cycle (gripper closed then opened/settled)
                    # and the arm has come to rest. This prevents the policy from continuing
                    # on to additional objects after the requested item has been handled.
                    grasp_engaged = False        # gripper closed at some point (item grasped)
                    grasp_released = False        # gripper subsequently opened (item placed/released)
                    gripper_key = GRIPPER_JOINT_NAME
                    # Track the gripper value range observed this step so grasp/release
                    # detection is independent of the action scale (deg / normalized / raw).
                    gripper_min = None
                    gripper_max = None
                    gripper_open_ref = None      # gripper value at step start (assumed open)

                    while not self.shutdown_event.is_set():
                        loop_start = time.perf_counter()
                        step_elapsed = loop_start - step_start_time
                        total_elapsed = loop_start - global_start_time

                        # Check 5-minute hard global timeout (300s)
                        if total_elapsed >= max_timeout_seconds:
                            logger.warning(f"Task exceeded max global timeout ({max_timeout_seconds}s) during step {step_idx + 1}. Timing out.")
                            timed_out = True
                            break

                        # Check step target duration
                        if step_elapsed >= step_target_duration:
                            logger.info(f"Step {step_idx + 1} target duration reached ({step_target_duration}s). Finishing step.")
                            break

                        # Get and process observation
                        obs = robot.get_observation()
                        obs_processed = self.strategy._process_observation_and_notify(self.ctx.processors, obs)

                        # Handle warmup if torch.compile is enabled
                        if self.strategy._handle_warmup(cfg.use_torch_compile, loop_start, control_interval):
                            continue

                        # Predict and send next action
                        action_dict = send_next_action(obs_processed, obs, self.ctx, interpolator)
                        self.strategy._log_telemetry(obs_processed, action_dict, self.ctx.runtime)

                        # Track gripper open/close transitions to recognize a completed
                        # grasp cycle for single-object tasks. Detection is scale-independent:
                        # the gripper starts OPEN (reference), a grasp is a large deviation from
                        # that reference, and a release is a return toward the open reference.
                        if action_dict is not None and gripper_key in action_dict:
                            gval = float(action_dict.get(gripper_key, 0.0))
                            if gripper_open_ref is None:
                                gripper_open_ref = gval
                            gripper_min = gval if gripper_min is None else min(gripper_min, gval)
                            gripper_max = gval if gripper_max is None else max(gripper_max, gval)
                            gripper_span = (gripper_max - gripper_min)
                            # Require a meaningful amount of gripper travel this step before
                            # interpreting transitions (filters out sensor/action jitter).
                            if gripper_span > 1e-6:
                                # How far the current value is from the OPEN reference, as a
                                # fraction of the total travel observed this step.
                                dev_from_open = abs(gval - gripper_open_ref) / gripper_span
                                if not grasp_engaged:
                                    # Grasp: gripper has moved substantially away from open.
                                    if dev_from_open >= (1.0 - GRIPPER_MOVE_THRESHOLD):
                                        grasp_engaged = True
                                        logger.info(f"Step {step_idx + 1}: grasp detected (gripper closed).")
                                        # For tool-holding tasks, ENGAGE the clamp now at the
                                        # grasped-closed command value so the policy can never
                                        # reopen the fingers and drop the tool afterwards.
                                        if hold_grip and not self._grip_hold_active:
                                            self._engage_grip_hold_at(gval)
                                elif not grasp_released:
                                    # Release: gripper has returned close to the open reference.
                                    # (Not applicable while the clamp is active for hold_grip.)
                                    if dev_from_open <= GRIPPER_MOVE_THRESHOLD:
                                        grasp_released = True
                                        logger.info(f"Step {step_idx + 1}: release detected (gripper reopened after grasp).")

                        # For a single-object task, a completed grasp->release cycle means the
                        # requested item has been picked up and put down. Stop immediately so the
                        # policy does NOT continue on to grab other objects on the table.
                        if (not collect_all) and grasp_engaged and grasp_released:
                            logger.info(
                                f"Step {step_idx + 1}: single-object pick-and-place cycle complete "
                                f"at {step_elapsed:.2f}s. Halting step so the robot does not pick up other objects."
                            )
                            break

                        # Check for action completion / stabilization
                        if action_dict is not None and step_elapsed >= min_task_duration:
                            if prev_action is not None:
                                max_joint_delta = max(
                                    abs(action_dict.get(k, 0.0) - prev_action.get(k, 0.0))
                                    for k in action_dict.keys()
                                )
                                if max_joint_delta < 0.003:  # Joint movement settled
                                    stable_cycles += 1
                                    settle_target = int(cfg.fps * 1.0)  # Settled for 1 full second
                                    if stable_cycles >= settle_target:
                                        # For a single-object task, only treat a settle as
                                        # completion once a grasp cycle has occurred (item was
                                        # actually handled). This stops the policy from either
                                        # idling forever or wandering to the next object.
                                        if collect_all or grasp_engaged:
                                            reason = (
                                                "grasp cycle complete and arm stabilized"
                                                if grasp_engaged else "arm stabilized"
                                            )
                                            logger.info(
                                                f"Step {step_idx + 1} motion completion detected ({reason}) "
                                                f"at {step_elapsed:.2f}s. Stopping this step so the robot does "
                                                f"not proceed to other objects."
                                            )
                                            break
                                else:
                                    stable_cycles = 0
                            prev_action = action_dict.copy()

                        # Sleep to maintain control frequency
                        dt = time.perf_counter() - loop_start
                        if (sleep_t := control_interval - dt) > 0:
                            precise_sleep(sleep_t)

                    if timed_out or self.shutdown_event.is_set():
                        break

                    executed_steps += 1

                    # For tool-holding skills, update the clamp to the actual grasped
                    # gripper position after the first step (which acquires the tool), so
                    # the probe is held firmly at its real grasp position thereafter.
                    if hold_grip:
                        self._refresh_grip_hold_value()

                    if step_idx < num_steps - 1:
                        logger.info(
                            f"Step {step_idx + 1}/{num_steps} ('{step_cmd}') finished in {step_elapsed:.2f}s. "
                            f"Robot arm remains in position (NOT returning to rest) to carry out the whole sequence continuously."
                        )

                if timed_out:
                    return "timeout"

                if self.shutdown_event.is_set():
                    return "fail: Execution aborted due to shutdown event"

                total_time = time.perf_counter() - global_start_time
                logger.info(
                    f"Successfully completed {executed_steps}/{num_steps} step(s) for command '{command}' in {total_time:.2f}s. Returning 'success'."
                )
                return "success"

            except Exception as e:
                logger.error(f"Error during execution of task '{command}': {e}", exc_info=True)
                return f"fail: {str(e)}"
            finally:
                if hold_grip and not timed_out and not self.shutdown_event.is_set():
                    # Tool-holding skill completed normally: KEEP the probe held. Do NOT
                    # return to rest or open the gripper. The grip clamp remains active so
                    # the tool stays gripped until an explicit release/removal, reset, or
                    # stop command. Only clear policy buffers (arm stays in place).
                    logger.info(
                        "Tool-holding skill finished: keeping the probe gripped (no rest/release). "
                        "Grip-hold remains active until an explicit removal/reset/stop."
                    )
                    self.reset_policy_state()
                else:
                    # Standard behavior: release the grip clamp (if any) and either return
                    # to rest (default / on timeout / error) or just clear policy buffers.
                    self._remove_grip_hold()
                    if return_to_rest or timed_out:
                        self.reset()
                    else:
                        self.reset_policy_state()

    def stop(self) -> str:
        """
        Explicitly stops the robot controller, returns robot to rest position,
        tears down strategy, and disconnects hardware.
        """
        with self.lock:
            if not self.is_initialized:
                return "Robot controller is already stopped."

            logger.info("Stopping robot controller and tearing down hardware...")
            try:
                self.reset()
            except Exception:
                pass

            self.shutdown_event.set()
            if self.strategy and self.ctx:
                try:
                    self.strategy.teardown(self.ctx)
                except Exception as e:
                    logger.warning(f"Error during strategy teardown: {e}")

            self.is_initialized = False
            self.ctx = None
            self.strategy = None
            logger.info("Robot controller stopped and hardware disconnected.")
            return "Robot controller stopped and hardware disconnected"

    def restart(self) -> str:
        """
        Restarts the robot controller:
        1. Resets the robot arm smoothly to the rest position.
        2. Disconnects robot hardware and cameras.
        3. Offloads the MolmoAct2 policy from memory.
        4. Reloads the MolmoAct2 policy and reconnects all robot hardware.
        """
        with self.lock:
            logger.info(
                "Restarting robot controller: resetting to rest, disconnecting hardware, offloading policy, and reloading..."
            )

            # 1. Reset robot to rest position if currently initialized
            if self.is_initialized and self.ctx:
                try:
                    self.reset()
                except Exception as e:
                    logger.warning(f"Warning during robot reset prior to restart: {e}")

            # 2. Teardown strategy and disconnect hardware
            self.shutdown_event.set()
            if self.strategy and self.ctx:
                try:
                    self.strategy.teardown(self.ctx)
                except Exception as e:
                    logger.warning(f"Error during strategy teardown on restart: {e}")

            # 3. Offload policy and free memory
            self.ctx = None
            self.strategy = None
            self.is_initialized = False

            import gc
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()

            logger.info("Hardware disconnected and policy offloaded. Now re-initializing controller & policy...")

            # 4. Reload policy and reconnect robot hardware
            self.initialize()

            if self.is_initialized:
                msg = (
                    "Robot successfully restarted: reset to rest position, "
                    "hardware disconnected, policy offloaded, policy reloaded, and robot reconnected."
                )
                logger.info(msg)
                return msg
            else:
                err = f"fail: Robot restart teardown completed, but failed to re-initialize: {self.init_error}"
                logger.error(err)
                return err


controller = RolloutController()


@mcp.tool()
def execute_robot_task(
    command: str,
    duration_seconds: float = 60.0,
    return_to_rest: bool = True,
    hold_grip: bool = False,
    grip_already_held: bool = False,
) -> str:
    """
    Executes a physical robot command on the so101_follower robot using the preloaded MolmoAct2 policy.

    If the command contains a sequence of actions (e.g. 'first pick up object A and put it away, then pick up object B and put it away'),
    the controller executes each action in sequence without returning to the rest position between steps,
    carrying out the entire sequence continuously before returning to rest at the end.

    SINGLE-OBJECT vs COLLECT-ALL: Each action is treated as a SINGLE-object task and stops as
    soon as the requested item has been picked up / placed (detected via the gripper grasp->release
    cycle). The robot will NOT autonomously proceed to grab other objects it can see. Only when the
    instruction explicitly asks for multiple / all objects (e.g. 'pick up all the batteries',
    'clear the table', 'put every bottle away') does the policy continue operating across objects.

    Args:
        command: The natural language instruction describing the robot action(s) to perform.
                 Can be a single action or a sequence of actions.
                 Special command 'stop-robot' will safely stop and disconnect the controller.
                 Special command 'reset-robot' will reset the robot arm to rest position.
                 Special command 'restart-robot' will reset, disconnect, offload, reload, and reconnect.
        duration_seconds: Maximum planned task duration per step in seconds (defaults to 60.0s).
                          For single-object tasks the step also stops right after the pick-and-place
                          cycle completes and is capped to a short safety window; it does not wait
                          for the full duration. Collect-all tasks may use the full duration.
        return_to_rest: Whether to return to rest position at the conclusion of the execution (defaults to True).
                        If False, the robot arm will remain in its final position.
        hold_grip: For tool-holding skills (e.g. an ultrasound scan), keep the gripper CLOSED
                   on the held tool/probe across all steps so it is never dropped between steps.
                   The tool is kept gripped (no return-to-rest, no release) until an explicit
                   reset/stop or release instruction. Defaults to False.
        grip_already_held: Only meaningful with hold_grip=True. If True, the tool is already
                   grasped and the clamp engages immediately. If False (e.g. a pickup step),
                   the gripper stays free to open and grasp, and the clamp engages the instant
                   a grasp is detected. Defaults to False.

    Returns:
        'success' if the action(s) completed as requested,
        'timeout' if execution exceeded 5 minutes (300s),
        'fail: <reason>' if execution failed or encountered an error.
    """
    logger.info(
        f"Tool call execute_robot_task received with command: '{command}', "
        f"duration_seconds: {duration_seconds}, return_to_rest: {return_to_rest}, "
        f"hold_grip: {hold_grip}, grip_already_held: {grip_already_held}"
    )
    result = controller.execute_task(
        command=command,
        duration_seconds=duration_seconds,
        max_timeout_seconds=300.0,
        return_to_rest=return_to_rest,
        hold_grip=hold_grip,
        grip_already_held=grip_already_held,
    )
    if result is None:
        return "fail: Controller returned None"
    return str(result)


@mcp.tool()
def stop_robot() -> str:
    """
    Safely stops the robot controller, returns the arm to its rest position,
    and disconnects all robot hardware and camera streams.
    """
    logger.info("Tool call stop_robot received.")
    return controller.stop()


@mcp.tool()
def reset_robot() -> str:
    """
    Smoothly returns the robot arm to its initial rest position and clears policy state,
    keeping the controller alive and ready for subsequent tasks.
    """
    logger.info("Tool call reset_robot received.")
    if not controller.is_initialized:
        return "Robot controller is not initialized."
    controller.reset()
    return "Robot reset to rest position"


@mcp.tool()
def restart_robot() -> str:
    """
    Restarts the robot: resets the robot arm to the rest position,
    disconnects robot hardware and cameras, offloads the policy from memory,
    then reloads the MolmoAct2 policy and reconnects all robot hardware.
    """
    logger.info("Tool call restart_robot received.")
    return controller.restart()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="LeRobot MolmoAct2 MCP Server")
    parser.add_argument("--preload", action="store_true", default=True, help="Preload policy and hardware immediately at startup (default: True)")
    parser.add_argument("--no-preload", action="store_false", dest="preload", help="Do not preload at startup")
    parser.add_argument("--transport", default="sse", choices=["stdio", "sse"], help="MCP transport protocol (default: sse)")
    parser.add_argument("--host", default="127.0.0.1", help="Host for SSE transport (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port for SSE transport (default: 8765)")
    args = parser.parse_args()

    logger.info(f"Starting LeRobot MCP Server (transport: {args.transport}, host: {args.host}, port: {args.port}, preload: {args.preload})...")

    # Preload model at startup if enabled
    if args.preload:
        try:
            controller.initialize()
        except Exception as e:
            logger.error(f"Startup preload error: {e}")

    # Run FastMCP server
    if args.transport == "sse":
        mcp.settings.host = args.host
        mcp.settings.port = args.port
        logger.info(f"Running MCP server with SSE transport on http://{args.host}:{args.port}/sse ...")
        mcp.run(transport="sse")
    else:
        logger.info("Running MCP server with stdio transport...")
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
