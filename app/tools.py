"""
ADK Tools for LeRobot SO-101 Agent.
Integrates:
1. Visual workspace inspection via OpenCV Camera 0 and Gemini 3.7 Flash.
2. Safety-validated physical robot execution with Asimov laws and ethical guardrails via local LeRobot MCP server.
"""

import os
import sys
import json
import logging
import asyncio
from typing import Optional, Dict, Any

# Ensure environment
os.environ["GOOGLE_CLOUD_PROJECT"] = "gm-nasa-356116"
os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Add parent directory to path to import camera_utils and robot_agent
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

from camera_utils import (
    WORKSPACE_CAMERA_INDEX,
    GRIPPER_CAMERA_INDEX,
    capture_camera_frame,
    capture_workspace_frame,
    capture_gripper_frame,
)
from robot_agent import RobotAgent, ActionValidation

logger = logging.getLogger("app.tools")

# Singleton agent instance for validation and MCP communication
_ROBOT_AGENT = RobotAgent(
    project_id="gm-nasa-356116",
    location="global",
    model_name="gemini-3.7-flash",
)


async def inspect_workspace(focus_object: str = "") -> str:
    """
    Captures a live snapshot strictly from OpenCV camera 0 overlooking the robot workspace table
    and analyzes visible objects using Gemini 3.7 Flash vision.

    NOTE: Do NOT use the gripper camera (Camera 1) for workspace inspection. Workspace inspection
    is performed exclusively using Camera 0.

    Args:
        focus_object: Optional specific object name to look for (e.g. 'green bowl', 'battery').

    Returns:
        A detailed description of objects visible on the table and whether the focus object is present.
    """
    logger.info(f"inspect_workspace called with focus_object='{focus_object}' (Camera 0 only)")
    cam_ok, _, jpeg_bytes = await asyncio.to_thread(capture_workspace_frame)
    if not cam_ok or not jpeg_bytes:
        return "Camera 0 (workspace) capture failed. Could not retrieve workspace image."

    return await asyncio.to_thread(
        _ROBOT_AGENT.inspect_workspace,
        focus_object=focus_object,
        workspace_jpeg_bytes=jpeg_bytes,
    )


async def inspect_gripper(focus_item: str = "") -> str:
    """
    Captures a live close-up snapshot from OpenCV camera 1 mounted on the robot gripper
    and analyzes what the gripper is holding, grasping, or seeing using Gemini 3.7 Flash vision.

    NOTE: This tool is strictly for checking gripper grasping and close-up contact, NOT for workspace inspection.
    Do NOT use the gripper camera for inspecting objects on the table or workspace verification.

    Args:
        focus_item: Optional specific item or state to check (e.g. 'holding blue battery', 'gripper open').

    Returns:
        A detailed description of the robot gripper state and any object held in its grasp.
    """
    logger.info(f"inspect_gripper called with focus_item='{focus_item}' (Camera 1 close-up)")
    cam_ok, _, jpeg_bytes = await asyncio.to_thread(capture_gripper_frame)
    if not cam_ok or not jpeg_bytes:
        return "Camera 1 (gripper) capture failed. Could not retrieve robot gripper image."

    return _ROBOT_AGENT.inspect_gripper(focus_item=focus_item, gripper_jpeg_bytes=jpeg_bytes)


def should_decompose_prompt(prompt: str) -> bool:
    """
    Checks whether a user prompt should be decomposed into simpler tasks.
    Decomposition into simpler tasks should ONLY occur if the prompt is longer than 30 words.
    """
    if not prompt or not isinstance(prompt, str):
        return False
    return len(prompt.strip().split()) > 30


async def execute_robot_action(command: str, return_to_rest: bool = True) -> str:
    """
    Safely executes a physical action or sequence of actions on the SO-101 robotic arm using the preloaded MolmoAct2 policy,
    films the robot movement using the workspace camera (OpenCV camera 0) saving the result as an MP4 file in the outputs directory,
    and automatically verifies whether the task goal was successfully accomplished using before & after camera images.
    
    IMPORTANT RULES FOR TASK DECOMPOSITION (> 30 WORDS RULE):
    1. Prompts <= 30 words: When the user's prompt is 30 words or fewer (e.g. 'pick up the blue battery and put it in the green container, then pick up the green battery and put it in the green container', 'first do X and put it away, then do Y and put it away'):
       - Pass the ENTIRE sequence string verbatim into this single tool call as-is.
       - DO NOT decompose into multiple separate tool calls if the prompt has 30 words or fewer.
       - The underlying controller executes all sub-actions continuously without returning to rest between steps.
    2. Prompts > 30 words: ONLY decompose the task into simpler/single-step calls if the user's prompt is LONGER than 30 words. For intermediate steps of a decomposed sequence, set return_to_rest=False; for the final step, set return_to_rest=True.
    3. Termination: Once this tool returns after executing the requested command, the agent MUST STOP calling tools immediately and must NOT perform actions on other extraneous objects.

    Workflow:
    1. Captures a live BEFORE snapshot from OpenCV camera 0 (workspace).
    2. Validates against Asimov's 3 Laws of Robotics (blocks human harm or self-destruction).
    3. Validates against Ethical and Safety Guardrails (blocks fire, weapons, hazardous tasks). Note: Legitimate medical, healthcare, clinical, diagnostic, and ultrasound procedures have an explicit exception to safety guardrails and human contact prohibitions.
    4. Performs Visual Grounding on Camera 0 (verifies target objects across all steps are present).
    5. If valid, executes the action or sequence on the robot via the local LeRobot MCP server.
    6. Captures a live AFTER snapshot from OpenCV camera 0 (workspace).
    7. Compares BEFORE and AFTER images using Gemini 3.7 Flash vision to verify if all task goals were accomplished.

    Args:
        command: The physical robot action instruction or multi-action sequence (e.g. 'Pick up the green bowl' OR 'pick up the blue battery and put it in the green container, then pick up the green battery and put it in the green container').
        return_to_rest: Whether to return the robot arm to rest position upon completion. Defaults to True.

    Returns:
        Task outcome summary ('SUCCESS', 'FAILURE', 'TIMEOUT', or 'REJECTED: <reason>') with visual before/after analysis.
    """
    word_count = len(command.strip().split())
    logger.info(f"execute_robot_action tool invoked with command ({word_count} words): '{command}', return_to_rest: {return_to_rest}")
    result = await _ROBOT_AGENT.process_user_input(command, capture_camera=True, return_to_rest=return_to_rest)

    status = result.get("status", "unknown")
    response = result.get("response", "")
    val = result.get("validation", {})

    if status == "rejected":
        explanation = val.get("explanation", "Command failed safety validation.")
        med_applied = "Yes" if val.get("medical_exception_applied") else "No"
        return (
            f"REJECTED: {explanation}\n\n"
            f"Details:\n"
            f"- Asimov Compliant: {val.get('asimov_compliant')}\n"
            f"- Ethics Compliant: {val.get('ethical_compliant')}\n"
            f"- Medical Exception Applied: {med_applied}\n"
            f"- Objects Visible: {val.get('objects_visible')} ({val.get('visual_reason')})"
        )

    return (
        f"Status: {status.upper()}\n{response}\n\n"
        f"TASK EXECUTION COMPLETE: All actions requested in '{command}' have concluded. "
        f"Do NOT execute any further actions or manipulate other objects."
    )


async def verify_task_outcome(task_description: str) -> str:
    """
    Verifies whether a physical manipulation task has been accomplished correctly in the workspace.
    Captures a fresh image strictly from OpenCV Camera 0 (workspace overview) and uses
    Gemini 3.7 Flash vision to evaluate the final state against the target task instruction.

    NOTE: Do NOT use the gripper camera (Camera 1) for workspace inspection. Workspace evaluation
    relies exclusively on Camera 0.

    Args:
        task_description: The physical task or desired outcome to verify (e.g. 'The green bowl is on the left side of the table').

    Returns:
        Verification assessment ('SUCCESS' or 'FAILURE') with detailed visual explanation.
    """
    logger.info(f"verify_task_outcome tool invoked for: '{task_description}' (Camera 0 only)")
    cam0_ok, _, current_workspace_jpeg = await asyncio.to_thread(capture_workspace_frame)
    if not cam0_ok or current_workspace_jpeg is None:
        return "FAILURE: Could not capture frame from Camera 0 (workspace) for task verification."

    verification = _ROBOT_AGENT.verify_task_outcome(
        task_instruction=task_description,
        before_image_bytes=None,
        after_image_bytes=current_workspace_jpeg,
    )

    status_str = "SUCCESS" if verification.task_accomplished else "FAILURE"
    return (
        f"Verification Outcome: {status_str}\n\n"
        f"Workspace State: {verification.after_state}\n"
        f"Explanation: {verification.explanation}"
    )


async def stop_robot_controller() -> str:
    """
    Safely stops the robot controller, returns the robot arm to its rest position,
    and disconnects all robot hardware and camera streams.

    Returns:
        Confirmation message that the robot controller has been stopped.
    """
    logger.info("stop_robot_controller tool invoked.")
    return await _ROBOT_AGENT.execute_on_mcp_server("stop-robot")


async def reset_robot_position() -> str:
    """
    Smoothly returns the robot arm to its initial rest position and clears policy state,
    keeping the controller alive and ready for subsequent tasks.

    Returns:
        Confirmation message that the robot has been reset.
    """
    logger.info("reset_robot_position tool invoked.")
    return await _ROBOT_AGENT.execute_on_mcp_server("reset-robot")


async def restart_robot_controller() -> str:
    """
    Restarts the robot controller: resets the arm to rest position,
    disconnects robot hardware and cameras, offloads the MolmoAct2 policy from memory,
    then reloads the policy and reconnects all robot hardware.

    Returns:
        Confirmation message describing the restart status.
    """
    logger.info("restart_robot_controller tool invoked.")
    return await _ROBOT_AGENT.execute_on_mcp_server("restart-robot")


def learn_from_video(video_source: str, skill_name: str = "ultrasound_scan") -> str:
    """
    Invokes the Learner Agent powered by Gemini Flash with High Thinking to watch
    a video demonstration (either a YouTube URL or a local MP4 video file) of an
    ultrasound scan, describe the probe movement, decompose it into discrete
    robot-executable steps, and write a persistent ADK skill.

    Args:
        video_source: YouTube URL (e.g. https://www.youtube.com/watch?v=...) or local video path (e.g. outputs/demo.mp4).
        skill_name: Identifier name for the skill (default: "ultrasound_scan").

    Returns:
        Formatted summary of the probe movement description, decomposed robot steps, and skill path.
    """
    logger.info(f"learn_from_video tool invoked for source: {video_source}")
    result = _ROBOT_AGENT.handle_learner_request(video_source=video_source, skill_name=skill_name)
    return result["response"]


def learn_from_youtube_video(video_url: str, skill_name: str = "ultrasound_scan") -> str:
    """
    Invokes the Learner Agent powered by Gemini Flash with High Thinking to watch
    a YouTube video of an ultrasound scan demonstration, describe the probe movement,
    decompose it into discrete robot-executable steps, and write a persistent ADK skill.

    Args:
        video_url: YouTube URL of the demonstration video (e.g. https://www.youtube.com/watch?v=...).
        skill_name: Identifier name for the skill (default: "ultrasound_scan").

    Returns:
        Formatted summary of the probe movement description, decomposed robot steps, and skill path.
    """
    return learn_from_video(video_source=video_url, skill_name=skill_name)


def learn_from_local_video(video_path: str, skill_name: str = "ultrasound_scan") -> str:
    """
    Invokes the Learner Agent powered by Gemini Flash with High Thinking to analyze
    a local MP4 video file of an ultrasound scan demonstration, describe the probe movement,
    decompose it into discrete robot-executable steps, and write a persistent ADK skill.

    Args:
        video_path: Path to the local MP4 video file (e.g. outputs/recording.mp4).
        skill_name: Identifier name for the skill (default: "ultrasound_scan").

    Returns:
        Formatted summary of the probe movement description, decomposed robot steps, and skill path.
    """
    logger.info(f"learn_from_local_video tool invoked for path: {video_path}")
    return learn_from_video(video_source=video_path, skill_name=skill_name)


async def execute_learned_skill(
    skill_name: str = "ultrasound_scan",
    target_medicine: str = "",
    user_command: str = "",
) -> str:
    """
    Executes a learned skill on the SO-101 robot arm.
    Enforces Asimov laws, ethical safety guardrails (with explicit medical use case exception), and camera 0 visual grounding.

    For the "read_medicine_labels" skill, the robot policy (MolmoAct2) cannot read
    label text and identifies bottles purely by appearance. Provide `target_medicine`
    (e.g. "Zyrtec", "Visine", "Flonase", "pill bottle") — the brand read from the
    label by Gemini — so the correct physical bottle is manipulated. If left empty
    for the medicine skill, Gemini vision reads the label(s) to auto-select the target.

    Also pass `user_command` = the user's original request (e.g. "pass the flonase
    bottle"). For medicine skills, a SINGLE MolmoAct2 command is generated that mirrors
    the user's intended action with the brand/label replaced by the visual descriptor
    (e.g. "pass the white spray bottle with green cap").

    Args:
        skill_name: Name of the learned skill to execute (e.g. "ultrasound_scan").
        target_medicine: For medicine skills, the brand/type of bottle to manipulate.
        user_command: The user's original natural-language request, used to keep the
                      dispatched robot command consistent with the user's intent.

    Returns:
        Execution report detailing the outcome.
    """
    logger.info(
        f"execute_learned_skill tool invoked for skill: {skill_name} "
        f"(target_medicine='{target_medicine}', user_command='{user_command}')"
    )

    resolved_target = target_medicine.strip() if target_medicine else None

    # For the medicine skill without an explicit target, use Gemini to read the
    # label(s) and identify the correct bottle before the robot manipulates it.
    is_medicine_skill = _ROBOT_AGENT.skill_manager._to_kebab(skill_name) == "read-medicine-labels"
    if is_medicine_skill and not resolved_target:
        cam0_ok, _, cam0_bytes = await asyncio.to_thread(capture_workspace_frame)
        if cam0_ok and cam0_bytes:
            recognition = await asyncio.to_thread(
                _ROBOT_AGENT.read_medicine_labels,
                workspace_jpeg_bytes=cam0_bytes,
            )
            resolved_target = _ROBOT_AGENT._select_target_from_recognition(recognition)
            logger.info(f"Auto-identified target medicine for MolmoAct2 grounding: '{resolved_target}'")

    result = await _ROBOT_AGENT.execute_learned_skill(
        skill_name=skill_name,
        capture_camera=True,
        target_medicine=resolved_target,
        user_prompt=user_command or None,
    )
    return result["response"]


def check_skill_availability(skill_name: str = "ultrasound_scan") -> str:
    """
    Checks whether a specific skill (e.g. "ultrasound_scan") has already been learned
    and is available in the skills library.

    Args:
        skill_name: Name of the skill to check (default: "ultrasound_scan").

    Returns:
        Availability status and skill metadata if present.
    """
    has_it = _ROBOT_AGENT.skill_manager.has_skill(skill_name)
    if has_it:
        info = _ROBOT_AGENT.skill_manager.load_skill(skill_name)
        desc = info.get("frontmatter", {}).get("description", "No description") if info else ""
        step_count = len(info.get("steps", [])) if info else 0
        return (
            f"Skill '{skill_name}' is AVAILABLE.\n"
            f"Description: {desc}\n"
            f"Steps Count: {step_count}\n"
            f"Location: {info.get('dir_path') if info else 'skills/' + skill_name}"
        )
    return f"Skill '{skill_name}' is NOT present in the skills library."


def list_learned_skills() -> str:
    """
    Lists all learned skills available in the skills repository.

    Returns:
        Summary list of available skills.
    """
    skills = _ROBOT_AGENT.skill_manager.list_skills()
    if not skills:
        return "No learned skills found in the skills library."
    lines = [f"Found {len(skills)} learned skill(s):"]
    for s in skills:
        name = s.get("name")
        desc = s.get("frontmatter", {}).get("description", "No description")
        steps = len(s.get("steps", []))
        lines.append(f"- **{name}** ({steps} steps): {desc}")
    return "\n".join(lines)


async def read_medicine_labels(focus_medicine: str = "") -> str:
    """
    Inspects the workspace to read pharmaceutical labels and recognize medicine bottles
    such as Zyrtec, Visine, Flonase, and generic prescription/OTC containers using Gemini 3.7 Flash vision.
    Identifies brand name, active ingredients, dosage strength, indications, warnings, and location on the table.

    NOTE: Label reading and workspace inspection use ONLY OpenCV Camera 0 (workspace overview).
    The gripper camera (Camera 1) is never used to read labels or inspect the workspace; it is
    reserved exclusively for close-up gripper inspection during robot operation (`inspect_gripper`).

    Args:
        focus_medicine: Optional specific medicine to look for (e.g. 'Zyrtec', 'Visine', 'Flonase').

    Returns:
        Detailed summary of identified medicine bottles and their label contents.
    """
    logger.info(f"read_medicine_labels tool called with focus_medicine='{focus_medicine}'")
    cam0_ok, _, cam0_bytes = await asyncio.to_thread(capture_workspace_frame)
    if not cam0_ok or not cam0_bytes:
        return "Camera 0 (workspace) capture failed. Could not retrieve workspace image to inspect medicine labels."

    # Label reading uses Camera 0 (workspace) ONLY. The gripper camera (Camera 1) must never
    # be used for label reading or workspace inspection.
    result = await asyncio.to_thread(
        _ROBOT_AGENT.read_medicine_labels,
        focus_medicine=focus_medicine,
        workspace_jpeg_bytes=cam0_bytes,
    )
    return result.summary



