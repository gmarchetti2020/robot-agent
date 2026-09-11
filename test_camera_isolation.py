import asyncio
import unittest
from unittest.mock import MagicMock, patch

from robot_agent import RobotAgent
from app import tools


class TestCameraIsolation(unittest.TestCase):
    def setUp(self):
        self.agent = RobotAgent()

    @patch("robot_agent.capture_workspace_frame")
    @patch("robot_agent.capture_gripper_frame")
    def test_process_user_input_does_not_capture_gripper_for_workspace(self, mock_gripper, mock_workspace):
        """Verify that routine command processing never calls capture_gripper_frame for workspace validation/verification."""
        mock_workspace.return_value = (True, None, b"fake_workspace_jpeg")
        mock_gripper.return_value = (True, None, b"fake_gripper_jpeg")

        # Mock validate_command to reject to avoid needing a live MCP server
        with patch.object(self.agent, "validate_command") as mock_validate:
            mock_val_obj = MagicMock()
            mock_val_obj.is_robot_command = True
            mock_val_obj.is_valid = False
            mock_val_obj.asimov_compliant = True
            mock_val_obj.ethical_compliant = True
            mock_val_obj.objects_visible = False
            mock_val_obj.visual_reason = "missing"
            mock_val_obj.explanation = "Object not on table"
            mock_val_obj.model_dump.return_value = {
                "is_robot_command": True,
                "is_valid": False,
                "asimov_compliant": True,
                "ethical_compliant": True,
                "objects_visible": False,
                "visual_reason": "missing",
                "explanation": "Object not on table",
            }
            mock_validate.return_value = mock_val_obj

            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            res = loop.run_until_complete(
                self.agent.process_user_input("pick up the blue battery", capture_camera=True)
            )

            # mock_workspace should be called for before-action inspection
            mock_workspace.assert_called()
            # mock_gripper MUST NOT be called for workspace inspection
            mock_gripper.assert_not_called()

    @patch("app.tools.capture_workspace_frame")
    @patch("app.tools.capture_gripper_frame")
    def test_inspect_workspace_tool_does_not_call_gripper(self, mock_gripper, mock_workspace):
        """inspect_workspace tool must only capture Camera 0, never Camera 1."""
        mock_workspace.return_value = (True, None, b"fake_workspace_jpeg")
        mock_gripper.return_value = (True, None, b"fake_gripper_jpeg")

        with patch.object(tools._ROBOT_AGENT, "inspect_workspace", return_value="Table has green bowl"):
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            res = loop.run_until_complete(tools.inspect_workspace(focus_object="green bowl"))
            self.assertEqual(res, "Table has green bowl")
            mock_workspace.assert_called_once()
            mock_gripper.assert_not_called()

    @patch("app.tools.capture_workspace_frame")
    @patch("app.tools.capture_gripper_frame")
    def test_verify_task_outcome_tool_does_not_call_gripper(self, mock_gripper, mock_workspace):
        """verify_task_outcome tool must only capture Camera 0, never Camera 1."""
        mock_workspace.return_value = (True, None, b"fake_workspace_jpeg")
        mock_gripper.return_value = (True, None, b"fake_gripper_jpeg")

        with patch.object(tools._ROBOT_AGENT, "verify_task_outcome") as mock_verify:
            mock_res = MagicMock()
            mock_res.task_accomplished = True
            mock_res.after_state = "Bowl on left"
            mock_res.explanation = "Success"
            mock_verify.return_value = mock_res

            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            res = loop.run_until_complete(tools.verify_task_outcome("put bowl on left"))

            self.assertIn("SUCCESS", res)
            mock_workspace.assert_called_once()
            mock_gripper.assert_not_called()

    @patch("app.tools.capture_workspace_frame")
    @patch("app.tools.capture_gripper_frame")
    def test_inspect_gripper_tool_calls_gripper_only(self, mock_gripper, mock_workspace):
        """inspect_gripper tool calls Camera 1 specifically, never Camera 0."""
        mock_workspace.return_value = (True, None, b"fake_workspace_jpeg")
        mock_gripper.return_value = (True, None, b"fake_gripper_jpeg")

        with patch.object(tools._ROBOT_AGENT, "inspect_gripper", return_value="Gripper empty"):
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            res = loop.run_until_complete(tools.inspect_gripper("blue battery"))

            self.assertEqual(res, "Gripper empty")
            mock_gripper.assert_called_once()
            mock_workspace.assert_not_called()

    @patch("app.tools.capture_workspace_frame")
    @patch("app.tools.capture_gripper_frame")
    def test_read_medicine_labels_tool_does_not_call_gripper(self, mock_gripper, mock_workspace):
        """read_medicine_labels tool must read labels using ONLY Camera 0, never Camera 1."""
        mock_workspace.return_value = (True, None, b"fake_workspace_jpeg")
        mock_gripper.return_value = (True, None, b"fake_gripper_jpeg")

        captured_kwargs = {}

        def fake_read_medicine_labels(**kwargs):
            captured_kwargs.update(kwargs)
            mock_res = MagicMock()
            mock_res.summary = "Detected Zyrtec on the table."
            return mock_res

        with patch.object(tools._ROBOT_AGENT, "read_medicine_labels", side_effect=fake_read_medicine_labels):
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            res = loop.run_until_complete(tools.read_medicine_labels(focus_medicine="Zyrtec"))

            self.assertIn("Zyrtec", res)
            # Only Camera 0 must be captured; the gripper camera must never be used for label reading.
            mock_workspace.assert_called_once()
            mock_gripper.assert_not_called()
            # The underlying agent method must not receive any gripper image bytes.
            self.assertNotIn("gripper_jpeg_bytes", captured_kwargs)
            self.assertEqual(captured_kwargs.get("workspace_jpeg_bytes"), b"fake_workspace_jpeg")

    @patch("robot_agent.capture_workspace_frame")
    def test_process_user_input_does_not_record_video(self, mock_workspace):
        """Verify process_user_input does not perform video recording via workspace camera."""
        mock_workspace.return_value = (True, None, b"fake_workspace_jpeg")

        with patch.object(self.agent, "validate_command") as mock_validate, \
             patch.object(self.agent, "execute_on_mcp_server", return_value="success") as mock_exec, \
             patch.object(self.agent, "verify_task_outcome") as mock_verify:

            mock_val = MagicMock(is_robot_command=True, is_valid=True)
            mock_validate.return_value = mock_val

            mock_res = MagicMock(
                task_accomplished=True,
                status="success",
                before_state="start",
                after_state="end",
                observed_changes="moved",
                explanation="done"
            )
            mock_res.model_dump.return_value = {"task_accomplished": True}
            mock_verify.return_value = mock_res

            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            res = loop.run_until_complete(
                self.agent.process_user_input("pick up the blue battery", capture_camera=True)
            )

            # Assert no video_path in result and no recorded video text in response
            self.assertNotIn("video_path", res)
            self.assertNotIn("Recorded Video", res.get("response", ""))

    @patch("robot_agent.capture_workspace_frame")
    def test_execute_learned_skill_does_not_record_video(self, mock_workspace):
        """Verify execute_learned_skill does not perform video recording via workspace camera."""
        mock_workspace.return_value = (True, None, b"fake_workspace_jpeg")

        skill_data = {
            "frontmatter": {"name": "test_skill", "description": "test description"},
            "steps": [
                {"step_number": 1, "action_command": "step 1 action"},
            ]
        }

        with patch.object(self.agent.skill_manager, "load_skill", return_value=skill_data), \
             patch.object(self.agent, "validate_command") as mock_validate, \
             patch.object(self.agent, "execute_on_mcp_server", return_value="success") as mock_exec, \
             patch.object(self.agent, "verify_task_outcome") as mock_verify:

            mock_val = MagicMock(is_robot_command=True, is_valid=True)
            mock_validate.return_value = mock_val

            mock_res = MagicMock(status="success")
            mock_res.model_dump.return_value = {"status": "success"}
            mock_verify.return_value = mock_res

            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            res = loop.run_until_complete(
                self.agent.execute_learned_skill("test_skill", capture_camera=True)
            )

            # Assert no video_path in result and no recorded video text in response
            self.assertNotIn("video_path", res)
            self.assertNotIn("Recorded Video", res.get("response", ""))


if __name__ == "__main__":
    unittest.main()
