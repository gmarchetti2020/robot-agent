"""
Automated Unit and Integration Tests for Learner Agent and Dual-Agent Orchestration.

Tests:
1. SkillManager: Loading, saving, listing, checking, and deleting ADK-compliant skills.
2. LearnerAgent: Gemini Flash with High Thinking, probe movement analysis, step decomposition, and skill authoring.
3. RobotAgent Orchestration:
   - Request ultrasound scan when skill is NOT present -> asks for permission.
   - User affirmative response / YouTube URL -> invokes Learner Agent.
   - Request ultrasound scan when skill IS present -> executes learned steps.
   - Direct command "learn from this youtube video <URL>" -> triggers Learner Agent.
4. ADK App Tools: check_skill_availability, list_learned_skills, learn_from_youtube_video, execute_learned_skill.
"""

import os
import sys
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

# Environment
os.environ["GOOGLE_CLOUD_PROJECT"] = "gm-nasa-356116"
os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from skill_manager import SkillManager
from learner_agent import (
    LearnerAgent,
    ProbeMovementDescription,
    RobotStep,
    DecomposedUltrasoundScan,
)
from robot_agent import RobotAgent, ActionValidation


class TestSkillManager(unittest.TestCase):
    """Tests for the SkillManager class."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.mgr = SkillManager(skills_dir=self.temp_dir)

    def tearDown(self):
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

    def test_save_and_load_skill(self):
        skill_name = "test_scan"
        description = "A test robotic ultrasound scan routine."
        instructions = "# Test Scan Instructions\nStep 1: Move probe.\nStep 2: Scan."
        steps = [
            {
                "step_number": 1,
                "action_command": "Move probe from wrist to elbow",
                "description": "Glides along the forearm",
                "target_landmarks": ["wrist", "elbow", "arm"],
                "expected_outcome": "Probe positioned at elbow",
                "estimated_duration_seconds": 10.0,
            },
            {
                "step_number": 2,
                "action_command": "Rotate probe 10 degrees right then left",
                "description": "Fanning cross section",
                "target_landmarks": ["probe"],
                "expected_outcome": "Transverse views acquired",
                "estimated_duration_seconds": 5.0,
            },
        ]

        saved_path = self.mgr.save_skill(
            skill_name=skill_name,
            description=description,
            instructions=instructions,
            steps=steps,
        )

        self.assertTrue(saved_path.exists())
        self.assertTrue((saved_path / "SKILL.md").exists())
        self.assertTrue((saved_path / "skill.json").exists())

        # Check has_skill
        self.assertTrue(self.mgr.has_skill(skill_name))
        self.assertFalse(self.mgr.has_skill("non_existent_skill"))

        # Check load_skill
        loaded = self.mgr.load_skill(skill_name)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["name"], skill_name)
        self.assertEqual(loaded["frontmatter"].get("name"), "test-scan")
        self.assertEqual(len(loaded["steps"]), 2)
        self.assertEqual(loaded["steps"][0]["action_command"], "Move probe from wrist to elbow")

        # Verify Google ADK native compatibility
        from google.adk.skills import load_skill_from_dir
        adk_skill = load_skill_from_dir(saved_path)
        self.assertEqual(adk_skill.name, "test-scan")

        # Check list_skills
        skills = self.mgr.list_skills()
        self.assertEqual(len(skills), 1)
        self.assertEqual(skills[0]["name"], "test-scan")

        # Check delete_skill
        deleted = self.mgr.delete_skill(skill_name)
        self.assertTrue(deleted)
        self.assertFalse(self.mgr.has_skill(skill_name))


class TestLearnerAgentMock(unittest.TestCase):
    """Tests for LearnerAgent decomposition and skill generation logic (mocked)."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.learner = LearnerAgent(skills_dir=self.temp_dir)

    def tearDown(self):
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

    def test_generate_skill_markdown(self):
        decomposed = DecomposedUltrasoundScan(
            skill_name="ultrasound_scan",
            title="Arm Ultrasound Scan Routine",
            description="Decomposed forearm ultrasound sweep.",
            probe_movement=ProbeMovementDescription(
                summary="The clinician places probe on the wrist and sweeps along the forearm to the elbow.",
                initial_contact="Gentle acoustic coupling at the distal volar wrist.",
                probe_trajectory="Linear sweep from wrist to antecubital fossa.",
                probe_orientations_and_rotations="10 degrees clockwise rotation, returning to neutral, then 10 degrees counter-clockwise.",
                probe_lift_or_return="Linear glide back from elbow to wrist.",
                safety_and_pressure_notes="Apply light, uniform contact pressure; do not press firmly on joints.",
            ),
            steps=[
                RobotStep(
                    step_number=1,
                    action_command="Move the probe from the wrist to the elbow of the arm",
                    description="Smooth longitudinal sweep along forearm",
                    target_landmarks=["wrist", "elbow", "arm"],
                    expected_outcome="Probe at antecubital fossa",
                    estimated_duration_seconds=12.0,
                ),
                RobotStep(
                    step_number=2,
                    action_command="Rotate the probe 10 degrees to the right, then back, then 10 degrees to the left",
                    description="Axial fanning for transverse acoustic evaluation",
                    target_landmarks=["ultrasound probe"],
                    expected_outcome="Multi-angle sweep complete",
                    estimated_duration_seconds=8.0,
                ),
                RobotStep(
                    step_number=3,
                    action_command="Move the probe back to the wrist",
                    description="Return sweep to baseline wrist landmark",
                    target_landmarks=["wrist", "arm"],
                    expected_outcome="Probe returned to wrist",
                    estimated_duration_seconds=12.0,
                ),
            ],
            required_objects=["ultrasound probe", "arm", "wrist", "elbow"],
            safety_precautions=["Maintain constant light contact pressure", "Stop if patient moves"],
        )

        md = self.learner.generate_skill_markdown(decomposed, source_url="https://www.youtube.com/watch?v=sample123")
        self.assertIn("Arm Ultrasound Scan Routine", md)
        self.assertIn("Human Probe Movement Analysis", md)
        self.assertIn("Move the probe from the wrist to the elbow of the arm", md)
        self.assertIn("Rotate the probe 10 degrees to the right", md)
        self.assertIn("Move the probe back to the wrist", md)
        self.assertIn("Asimov's First Law", md)

    def test_generate_skill_markdown_local_file(self):
        decomposed = DecomposedUltrasoundScan(
            skill_name="ultrasound_scan",
            title="Arm Ultrasound Scan Routine",
            description="Decomposed forearm ultrasound sweep.",
            probe_movement=ProbeMovementDescription(
                summary="Sweeps along arm.",
                initial_contact="Wrist.",
                probe_trajectory="Wrist to elbow.",
                probe_orientations_and_rotations="None.",
                probe_lift_or_return="Back to wrist.",
                safety_and_pressure_notes="Gentle contact.",
            ),
            steps=[],
            required_objects=["ultrasound probe"],
            safety_precautions=["Do not press hard."],
        )
        md = self.learner.generate_skill_markdown(decomposed, source_video="/path/to/local/demo.mp4")
        self.assertIn("`/path/to/local/demo.mp4` (Local Video File)", md)

    def test_learn_from_local_mp4_file(self):
        """Test learning from a local .mp4 video file."""
        sample_mp4 = self.temp_dir / "sample_recording.mp4"
        sample_mp4.write_bytes(b"\x00\x00\x00\x1cftypisom\x00\x00\x02\x00isomiso2mp41")

        mock_decomposed = DecomposedUltrasoundScan(
            skill_name="ultrasound_scan",
            title="Forearm Sweep From Local Video",
            description="Learned from local recording.",
            probe_movement=ProbeMovementDescription(
                summary="Clinician slides probe along arm.",
                initial_contact="Light touch at wrist.",
                probe_trajectory="Distal to proximal sweep.",
                probe_orientations_and_rotations="15 degree tilt.",
                probe_lift_or_return="Return to wrist.",
                safety_and_pressure_notes="Constant light contact.",
            ),
            steps=[
                RobotStep(
                    step_number=1,
                    action_command="Move probe from wrist to elbow",
                    description="Forearm sweep",
                    target_landmarks=["wrist", "elbow"],
                    expected_outcome="Scan completed",
                    estimated_duration_seconds=10.0,
                )
            ],
            required_objects=["probe", "arm"],
            safety_precautions=["Gentle contact only"],
        )

        with patch.object(self.learner, "analyze_and_decompose_video", return_value=mock_decomposed):
            res = self.learner.learn_from_local_video(str(sample_mp4), skill_name="ultrasound_scan")

            self.assertTrue(res["success"])
            self.assertEqual(res["skill_name"], "ultrasound_scan")
            self.assertEqual(res["source_type"], "local_video")
            self.assertEqual(res["source"], str(sample_mp4))
            self.assertEqual(len(res["steps"]), 1)
            self.assertTrue(self.learner.skill_manager.has_skill("ultrasound_scan"))

            loaded = self.learner.skill_manager.load_skill("ultrasound_scan")
            self.assertEqual(loaded["metadata"]["source_type"], "local_video")
            self.assertEqual(loaded["metadata"]["local_path"], str(sample_mp4))

            # Learner-produced skills must be MolmoAct2-ready: gripper-as-probe execution
            # block (no probe, no pickup/putback, no grip clamp).
            # Learner-produced skills hold the ultrasound PROBE: tool-holding execution
            # block with auto pickup/putback (no gripper-as-probe).
            execution = loaded.get("execution", {})
            self.assertTrue(execution.get("hold_grip"), "Learner skill must set execution.hold_grip")
            self.assertTrue(execution.get("auto_pickup"))
            self.assertTrue(execution.get("auto_putback"))
            self.assertEqual(execution.get("tool_descriptor"), "the probe")
            self.assertNotIn("gripper_is_probe", execution)

    def test_learner_system_instruction_mandates_plain_language(self):
        """The learner system instruction must require plain, MolmoAct2-friendly language,
        forbid clinical terms in the action commands, and refer to moving 'the probe'."""
        from learner_agent import LEARNER_SYSTEM_INSTRUCTION, RobotStep
        instr = LEARNER_SYSTEM_INSTRUCTION.lower()
        self.assertIn("the probe", instr)
        self.assertIn("does not understand clinical", instr)
        self.assertIn("forbidden", instr)
        # A few representative forbidden clinical terms must be listed.
        for term in ("volar", "distal", "radial", "ulnar", "carpal tunnel"):
            self.assertIn(term, instr)
        # The action_command schema field must instruct plain language + the probe.
        field_desc = RobotStep.model_fields["action_command"].description.lower()
        self.assertIn("plain everyday language", field_desc)
        self.assertIn("the probe", field_desc)

    def test_local_video_file_not_found(self):
        """LearnerAgent raises FileNotFoundError when local file does not exist."""
        non_existent = self.temp_dir / "does_not_exist.mp4"
        with self.assertRaises(FileNotFoundError):
            self.learner.analyze_and_decompose_video(str(non_existent))


class TestDualAgentOrchestration(unittest.IsolatedAsyncioTestCase):
    """Tests orchestration between Main Agent and Learner Agent."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.agent = RobotAgent()
        # Override skills_dir to isolated temp directory
        self.agent.skill_manager = SkillManager(skills_dir=self.temp_dir)
        self.agent.learner_agent.skill_manager = self.agent.skill_manager

    def tearDown(self):
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

    async def test_ultrasound_without_skill_asks_for_permission(self):
        """When ultrasound scan is requested without existing skill, agent must ask for permission."""
        self.assertFalse(self.agent.skill_manager.has_skill("ultrasound_scan"))

        result = await self.agent.process_user_input("Please perform an ultrasound scan of the arm")

        self.assertEqual(result["status"], "awaiting_permission")
        self.assertTrue(self.agent.awaiting_learner_permission)
        self.assertIn("ultrasound scanning skill has not been learned yet", result["response"])
        self.assertIn("Would you like me to invoke the learner agent", result["response"])

    async def test_permission_denial(self):
        """User declining permission should gracefully return without invoking learner."""
        self.agent.awaiting_learner_permission = True
        self.agent.pending_skill_request = "ultrasound_scan"

        result = await self.agent.process_user_input("no, cancel that")

        self.assertFalse(self.agent.awaiting_learner_permission)
        self.assertIsNone(self.agent.pending_skill_request)
        self.assertIn("learner agent was not invoked", result["response"])

    async def test_permission_affirmative_asks_for_url(self):
        """User saying 'yes' without a URL prompts for the YouTube video URL."""
        self.agent.awaiting_learner_permission = True
        self.agent.pending_skill_request = "ultrasound_scan"

        result = await self.agent.process_user_input("yes, please invoke the learner")

        self.assertEqual(result["status"], "awaiting_video_url")
        self.assertIn("provide the YouTube video URL", result["response"])

    async def test_learn_from_youtube_video_command_invokes_learner(self):
        """User providing a YouTube URL triggers the learner agent."""
        mock_learn_result = {
            "success": True,
            "skill_name": "ultrasound_scan",
            "title": "Arm Ultrasound Scan Routine",
            "description": "Decomposed forearm ultrasound sweep.",
            "probe_movement": {
                "summary": "Glides probe along arm.",
                "initial_contact": "Wrist contact with gel.",
                "probe_trajectory": "From wrist to elbow.",
                "probe_orientations_and_rotations": "10 deg right, back, 10 deg left.",
                "probe_lift_or_return": "Glides back to wrist.",
                "safety_and_pressure_notes": "Gentle contact.",
            },
            "steps": [
                {
                    "step_number": 1,
                    "action_command": "Move the probe from the wrist to the elbow of the arm",
                    "description": "Longitudinal scan",
                    "target_landmarks": ["wrist", "elbow"],
                },
                {
                    "step_number": 2,
                    "action_command": "Rotate the probe 10 degrees to the right, then back, then 10 degrees to the left",
                    "description": "Transverse sweep",
                    "target_landmarks": ["probe"],
                },
                {
                    "step_number": 3,
                    "action_command": "Move the probe back to the wrist",
                    "description": "Return sweep",
                    "target_landmarks": ["wrist"],
                },
            ],
            "skill_dir": str(self.temp_dir / "ultrasound_scan"),
        }

        with patch.object(self.agent.learner_agent, "learn_from_video", return_value=mock_learn_result):
            # Test direct command
            result = await self.agent.process_user_input(
                "learn from this youtube video https://www.youtube.com/watch?v=mock_ultrasound_123"
            )

            self.assertEqual(result["status"], "learned")
            self.assertIn("Learner Agent Completed Video Analysis", result["response"])
            self.assertIn("Move the probe from the wrist to the elbow", result["response"])
            self.assertIn("Rotate the probe 10 degrees to the right", result["response"])
            self.assertIn("Move the probe back to the wrist", result["response"])

    async def test_ultrasound_with_learned_skill_executes_steps(self):
        """When skill IS present, agent uses the learned skill to execute decomposed steps."""
        # Pre-seed the skill
        steps = [
            {
                "step_number": 1,
                "action_command": "Move the probe from the wrist to the elbow of the arm",
                "description": "Sweep",
                "target_landmarks": ["wrist", "elbow"],
            },
            {
                "step_number": 2,
                "action_command": "Rotate the probe 10 degrees to the right, then back, then 10 to the left",
                "description": "Rotate",
                "target_landmarks": ["probe"],
            },
            {
                "step_number": 3,
                "action_command": "Move the probe back to the wrist",
                "description": "Return",
                "target_landmarks": ["wrist"],
            },
        ]
        self.agent.skill_manager.save_skill(
            skill_name="ultrasound_scan",
            description="Forearm ultrasound scanning routine.",
            instructions="# Ultrasound Scan",
            steps=steps,
        )
        self.assertTrue(self.agent.skill_manager.has_skill("ultrasound_scan"))

        # Mock validation & MCP execution to simulate successful robot execution
        mock_val = ActionValidation(
            is_robot_command=True,
            asimov_compliant=True,
            asimov_reason="Safe medical procedure",
            ethical_compliant=True,
            ethical_reason="No weapons",
            target_objects=["probe", "arm"],
            objects_visible=True,
            visual_reason="Ultrasound probe and arm visible",
            is_valid=True,
            explanation="Approved",
        )

        with patch.object(self.agent, "validate_command", return_value=mock_val), \
             patch.object(self.agent, "execute_on_mcp_server", return_value="success"), \
             patch("robot_agent.capture_camera_frame", return_value=(True, None, b"fake_jpeg")):

            result = await self.agent.process_user_input(
                "execute ultrasound scan",
                capture_camera=False,
            )

            self.assertEqual(result["status"], "success")
            self.assertIn("Learned Skill 'ultrasound_scan' successfully executed", result["response"])
            self.assertEqual(len(result["steps_executed"]), 3)
            self.assertEqual(result["steps_executed"][0]["command"], "Move the probe from the wrist to the elbow of the arm")
            self.assertEqual(result["steps_executed"][1]["command"], "Rotate the probe 10 degrees to the right, then back, then 10 to the left")
            self.assertEqual(result["steps_executed"][2]["command"], "Move the probe back to the wrist")

    async def test_learn_from_local_mp4_command_invokes_learner(self):
        """User providing a local MP4 path dispatches to learner agent."""
        mock_mp4_path = str(self.temp_dir / "ultrasound_demo.mp4")
        Path(mock_mp4_path).touch()

        mock_learn_result = {
            "success": True,
            "skill_name": "ultrasound_scan",
            "source_type": "local_video",
            "source": mock_mp4_path,
            "probe_movement": {
                "summary": "Sweep along forearm from local MP4.",
                "initial_contact": "Distal wrist.",
                "probe_trajectory": "Linear sweep along arm.",
                "probe_orientations_and_rotations": "15 deg tilt.",
                "probe_lift_or_return": "Glide back to wrist.",
                "safety_and_pressure_notes": "Gentle pressure.",
            },
            "steps": [
                {
                    "step_number": 1,
                    "action_command": "Move probe along forearm",
                    "description": "Sweep",
                    "target_landmarks": ["forearm"],
                }
            ],
            "skill_dir": str(self.temp_dir / "ultrasound_scan"),
        }

        with patch.object(self.agent.learner_agent, "learn_from_video", return_value=mock_learn_result):
            result = await self.agent.process_user_input(
                f"learn from local video {mock_mp4_path}"
            )

            self.assertEqual(result["status"], "learned")
            self.assertIn("Learner Agent Completed Video Analysis", result["response"])
            self.assertIn(f"Local Video: {mock_mp4_path}", result["response"])
            self.assertIn("Move probe along forearm", result["response"])

    async def test_learn_from_local_mp4_file_not_found_reports_error(self):
        """User providing a non-existent local MP4 path receives an error message."""
        non_existent_file = str(self.temp_dir / "non_existent_scan_999.mp4")

        result = await self.agent.process_user_input(
            f"learn from {non_existent_file}"
        )

        self.assertEqual(result["status"], "file_not_found")
        self.assertIn("could not be found", result["response"])


class TestADKAppTools(unittest.TestCase):
    """Tests ADK tools exposed in app/tools.py."""

    def test_check_skill_availability(self):
        from app.tools import check_skill_availability
        from app.tools import _ROBOT_AGENT

        # Initially check for random non-existent skill
        res = check_skill_availability("non_existent_scan_123")
        self.assertIn("is NOT present", res)

    def test_learn_from_local_video_tool(self):
        from app.tools import learn_from_local_video, learn_from_video
        from app.tools import _ROBOT_AGENT

        mock_return = {
            "status": "learned",
            "response": "Learner agent completed local video analysis successfully."
        }

        with patch.object(_ROBOT_AGENT, "handle_learner_request", return_value=mock_return) as mock_handle:
            res1 = learn_from_local_video("outputs/demo.mp4")
            self.assertEqual(res1, "Learner agent completed local video analysis successfully.")
            mock_handle.assert_called_with(video_source="outputs/demo.mp4", skill_name="ultrasound_scan")

            res2 = learn_from_video("outputs/demo.mp4")
            self.assertEqual(res2, "Learner agent completed local video analysis successfully.")


if __name__ == "__main__":
    unittest.main()
