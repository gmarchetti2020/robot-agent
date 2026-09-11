"""
Unit Tests for Action Sequence Parsing and Continuous Rollout Execution.

Verifies:
1. Instruction sequence parsing across natural language patterns, ordinals, discourse markers,
   numbered lists, semicolons, and JSON arrays.
2. Compound intra-action phrases (e.g., 'pick up X and put it away') are preserved atomically.
3. RolloutController.reset_policy_state clears policy/interpolator state without moving hardware.
4. RolloutController.reset moves hardware to rest position.
5. RolloutController.execute_task executes sequences continuously:
   - Does NOT return to rest position between intermediate steps.
   - Only returns to rest at the end if return_to_rest=True.
   - Preserves arm position if return_to_rest=False.
"""

import unittest
from unittest.mock import MagicMock, patch
import time

from lerobot_mcp_server import parse_instruction_sequence, wants_collect_all, RolloutController, mcp


class TestInstructionSequenceParsing(unittest.TestCase):
    def test_user_requested_example(self):
        cmd = "first pick up object A and put it away, then pick up object B and put it away"
        steps = parse_instruction_sequence(cmd)
        self.assertEqual(steps, ["pick up object A and put it away", "pick up object B and put it away"])

    def test_user_battery_sequence(self):
        cmd = "pick up the blue battery and put it in the green container, then pick up the green battery and put it in the green container"
        steps = parse_instruction_sequence(cmd)
        self.assertEqual(
            steps,
            [
                "pick up the blue battery and put it in the green container",
                "pick up the green battery and put it in the green container",
            ],
        )

    def test_user_requested_example_with_trailing_period(self):
        cmd = "first pick up object A and put it away, then pick up object B and put it away."
        steps = parse_instruction_sequence(cmd)
        self.assertEqual(steps, ["pick up object A and put it away", "pick up object B and put it away"])

    def test_single_compound_action_not_split(self):
        cmd = "pick up the green bowl and place it on the plate"
        steps = parse_instruction_sequence(cmd)
        self.assertEqual(steps, ["pick up the green bowl and place it on the plate"])

    def test_simple_atomic_action(self):
        cmd = "wave hello"
        steps = parse_instruction_sequence(cmd)
        self.assertEqual(steps, ["wave hello"])

    def test_and_then_conjunction(self):
        cmd = "pick up the cube and place it in the box, and then pick up the sphere"
        steps = parse_instruction_sequence(cmd)
        self.assertEqual(steps, ["pick up the cube and place it in the box", "pick up the sphere"])

    def test_then_without_comma(self):
        cmd = "first pick up object A and put it away then pick up object B and put it away"
        steps = parse_instruction_sequence(cmd)
        self.assertEqual(steps, ["pick up object A and put it away", "pick up object B and put it away"])

    def test_next_and_after_that(self):
        cmd = "first grasp the cup, next lift it up, after that put it on the table"
        steps = parse_instruction_sequence(cmd)
        self.assertEqual(steps, ["grasp the cup", "lift it up", "put it on the table"])

    def test_sentence_transitions_with_periods(self):
        cmd = "First do X. Then do Y. Finally do Z."
        steps = parse_instruction_sequence(cmd)
        self.assertEqual(steps, ["do X", "do Y", "do Z"])

    def test_numbered_steps(self):
        cmd = "1. Pick up object A. 2. Put it away. 3. Pick up object B."
        steps = parse_instruction_sequence(cmd)
        self.assertEqual(steps, ["Pick up object A", "Put it away", "Pick up object B"])

    def test_step_colon_format(self):
        cmd = "Step 1: grasp probe. Step 2: scan arm. Step 3: release probe."
        steps = parse_instruction_sequence(cmd)
        self.assertEqual(steps, ["grasp probe", "scan arm", "release probe"])

    def test_semicolon_separated(self):
        cmd = "pick up the green bowl; pick up the red cup; place them in the bin"
        steps = parse_instruction_sequence(cmd)
        self.assertEqual(steps, ["pick up the green bowl", "pick up the red cup", "place them in the bin"])

    def test_newline_separated(self):
        cmd = "pick up object A\nput it away\npick up object B"
        steps = parse_instruction_sequence(cmd)
        self.assertEqual(steps, ["pick up object A", "put it away", "pick up object B"])

    def test_json_array_string(self):
        cmd = '["pick up object A", "pick up object B"]'
        steps = parse_instruction_sequence(cmd)
        self.assertEqual(steps, ["pick up object A", "pick up object B"])

    def test_python_list_input(self):
        cmd = ["step 1", "step 2", "step 3"]
        steps = parse_instruction_sequence(cmd)
        self.assertEqual(steps, ["step 1", "step 2", "step 3"])

    def test_ordinals_first_second_third(self):
        cmd = "first, pick up object A, second, pick up object B, third, pick up object C"
        steps = parse_instruction_sequence(cmd)
        self.assertEqual(steps, ["pick up object A", "pick up object B", "pick up object C"])


class TestRolloutControllerSequenceExecution(unittest.TestCase):
    def setUp(self):
        self.controller = RolloutController()
        self.controller.is_initialized = True

        # Mock context and hardware
        self.mock_ctx = MagicMock()
        self.mock_strategy = MagicMock()
        self.mock_interpolator = MagicMock()
        self.mock_policy_inference = MagicMock()
        self.mock_hardware = MagicMock()
        self.mock_robot = MagicMock()

        self.mock_ctx.hardware = self.mock_hardware
        self.mock_ctx.hardware.robot_wrapper = self.mock_robot
        self.mock_ctx.policy.inference = self.mock_policy_inference
        self.mock_ctx.runtime.cfg.fps = 30
        self.mock_ctx.runtime.cfg.use_torch_compile = False
        self.mock_ctx.processors = MagicMock()

        self.mock_strategy._engine = MagicMock()
        self.mock_strategy._interpolator = self.mock_interpolator
        self.mock_strategy._interpolator.get_control_interval.return_value = 0.001
        self.mock_strategy._handle_warmup.return_value = False

        self.controller.ctx = self.mock_ctx
        self.controller.strategy = self.mock_strategy

    def test_reset_policy_state_does_not_move_hardware(self):
        with patch("lerobot_mcp_server.RolloutStrategy._return_to_initial_position") as mock_return:
            self.controller.reset_policy_state()
            mock_return.assert_not_called()
            self.mock_policy_inference.reset.assert_called_once()
            self.mock_interpolator.reset.assert_called_once()

    def test_reset_moves_hardware_and_clears_policy(self):
        with patch("lerobot_mcp_server.RolloutStrategy._return_to_initial_position") as mock_return:
            self.controller.reset()
            mock_return.assert_called_once_with(self.mock_hardware, duration_s=2.0, fps=50)
            self.mock_policy_inference.reset.assert_called_once()
            self.mock_interpolator.reset.assert_called_once()

    @patch("lerobot_mcp_server.send_next_action")
    @patch("lerobot_mcp_server.RolloutStrategy._return_to_initial_position")
    def test_sequence_execution_does_not_reset_between_steps(self, mock_return_to_rest, mock_send_action):
        mock_send_action.return_value = {"joint_1": 0.0}

        # Sequence with 2 steps
        cmd = "first pick up object A and put it away, then pick up object B and put it away"

        # Track task assignments and resets
        task_history = []

        def track_set_task(task):
            task_history.append(task)
            self.mock_ctx.runtime.cfg.task = task

        self.controller.set_task = track_set_task

        # Run with very short duration per step (0.01s) so it finishes immediately
        result = self.controller.execute_task(
            command=cmd,
            duration_seconds=0.01,
            max_timeout_seconds=5.0,
            return_to_rest=True,
        )

        self.assertEqual(result, "success")
        # Ensure both tasks were executed in sequence
        self.assertEqual(task_history, ["pick up object A and put it away", "pick up object B and put it away"])
        # Ensure _return_to_initial_position was called EXACTLY ONCE (at the end of the whole sequence, NOT between steps)
        self.assertEqual(mock_return_to_rest.call_count, 1)

    @patch("lerobot_mcp_server.send_next_action")
    @patch("lerobot_mcp_server.RolloutStrategy._return_to_initial_position")
    def test_sequence_execution_with_return_to_rest_false(self, mock_return_to_rest, mock_send_action):
        mock_send_action.return_value = {"joint_1": 0.0}

        cmd = "first pick up object A and put it away, then pick up object B and put it away"

        result = self.controller.execute_task(
            command=cmd,
            duration_seconds=0.01,
            max_timeout_seconds=5.0,
            return_to_rest=False,
        )

        self.assertEqual(result, "success")
        # return_to_rest=False means arm never returns to rest
        self.assertEqual(mock_return_to_rest.call_count, 0)

    @patch("lerobot_mcp_server.send_next_action")
    @patch("lerobot_mcp_server.RolloutStrategy._return_to_initial_position")
    def test_battery_sequence_continuous_execution(self, mock_return_to_rest, mock_send_action):
        mock_send_action.return_value = {"joint_1": 0.0}

        cmd = "pick up the blue battery and put it in the green container, then pick up the green battery and put it in the green container"

        task_history = []

        def track_set_task(task):
            task_history.append(task)
            self.mock_ctx.runtime.cfg.task = task

        self.controller.set_task = track_set_task

        result = self.controller.execute_task(
            command=cmd,
            duration_seconds=0.01,
            max_timeout_seconds=5.0,
            return_to_rest=True,
        )

        self.assertEqual(result, "success")
        self.assertEqual(
            task_history,
            [
                "pick up the blue battery and put it in the green container",
                "pick up the green battery and put it in the green container",
            ],
        )
        # Ensure _return_to_initial_position was called ONLY ONCE at the very end
        self.assertEqual(mock_return_to_rest.call_count, 1)

    @patch("lerobot_mcp_server.send_next_action")
    @patch("lerobot_mcp_server.RolloutStrategy._return_to_initial_position")
    def test_single_object_task_stops_after_grasp_release_cycle(self, mock_return_to_rest, mock_send_action):
        """A single-item pick-and-place must halt right after the gripper grasp->release cycle,
        NOT run for the full duration (which would let the policy grab other objects)."""
        # Simulate a grasp cycle via the gripper joint: open(0) -> closed(1) held -> open(0).
        # Non-gripper joints keep moving so the arm never 'settles'; only the grasp->release
        # detector should terminate the step.
        gripper_sequence = (
            [0.0] * 3      # approaching, gripper open
            + [1.0] * 3    # gripper closed (grasp)
            + [0.0] * 3    # gripper opened again (release/place)
            + [0.0] * 50   # would keep going if not halted
        )
        call_state = {"i": 0}

        def action_gen(*args, **kwargs):
            i = call_state["i"]
            call_state["i"] += 1
            g = gripper_sequence[i] if i < len(gripper_sequence) else 0.0
            # elbow_flex always changes so the 'settle' path can't be what stops us.
            return {"gripper": g, "elbow_flex": float(i)}

        mock_send_action.side_effect = action_gen
        self.controller.set_task = lambda task: setattr(self.mock_ctx.runtime.cfg, "task", task)

        result = self.controller.execute_task(
            command="pick up the blue battery",
            duration_seconds=120.0,        # long duration; must NOT be reached
            max_timeout_seconds=300.0,
            return_to_rest=True,
        )

        self.assertEqual(result, "success")
        # It must have stopped shortly after the release (well under the ~13-step cycle + margin),
        # proving it did not free-run for the full duration grabbing other objects.
        self.assertLessEqual(call_state["i"], 20, "Single-object task should halt right after the grasp->release cycle")
        mock_return_to_rest.assert_called_once()

    @patch("lerobot_mcp_server.SINGLE_TASK_MAX_DURATION_S", 0.05)
    @patch("lerobot_mcp_server.send_next_action")
    @patch("lerobot_mcp_server.RolloutStrategy._return_to_initial_position")
    def test_single_object_task_capped_when_no_grasp_detected(self, mock_return_to_rest, mock_send_action):
        """If no grasp is ever detected, a single-object task is still bounded by the short
        single-task cap (never the full 120s), so the policy cannot sweep the table.
        (The cap is patched to 0.05s here purely to keep the unit test fast.)"""
        # Arm keeps moving, gripper never closes -> no grasp cycle, no settle.
        call_state = {"i": 0}

        def action_gen(*args, **kwargs):
            call_state["i"] += 1
            return {"gripper": 0.0, "elbow_flex": float(call_state["i"])}

        mock_send_action.side_effect = action_gen
        self.controller.set_task = lambda task: setattr(self.mock_ctx.runtime.cfg, "task", task)

        start = time.perf_counter()
        result = self.controller.execute_task(
            command="pick up the blue battery",
            duration_seconds=120.0,       # long duration; must be overridden by the single-task cap
            max_timeout_seconds=300.0,
            return_to_rest=True,
        )
        elapsed = time.perf_counter() - start

        self.assertEqual(result, "success")
        # Must be bounded by the short single-task cap, not the 120s duration.
        self.assertLess(elapsed, 5.0)

    @patch("lerobot_mcp_server.send_next_action")
    @patch("lerobot_mcp_server.RolloutStrategy._return_to_initial_position")
    def test_hold_grip_keeps_probe_and_does_not_return_to_rest(self, mock_return_to_rest, mock_send_action):
        """Tool-holding (hold_grip) sequence must keep the gripper clamped closed across all
        steps and NOT return to rest at the end (probe stays held)."""
        mock_send_action.return_value = {"gripper": 0.0, "elbow_flex": 0.0}

        # Simulate a grasped-probe gripper position and record what is sent to the robot.
        self.mock_robot.get_observation.return_value = {"gripper.pos": 0.85, "elbow_flex.pos": 0.0}
        sent_actions = []
        self.mock_robot.send_action = MagicMock(side_effect=lambda a: sent_actions.append(a))

        self.controller.set_task = lambda task: setattr(self.mock_ctx.runtime.cfg, "task", task)

        result = self.controller.execute_task(
            command="glide the probe distally; tilt the probe proximally",
            duration_seconds=0.02,
            max_timeout_seconds=5.0,
            return_to_rest=True,          # even so, hold_grip must override and keep it held
            hold_grip=True,
        )

        self.assertEqual(result, "success")
        # hold_grip must prevent the end-of-sequence return-to-rest / release.
        mock_return_to_rest.assert_not_called()
        # The grip clamp must remain active after the sequence (probe still held).
        self.assertTrue(self.controller._grip_hold_active)

    @patch("lerobot_mcp_server.send_next_action")
    @patch("lerobot_mcp_server.RolloutStrategy._return_to_initial_position")
    def test_hold_grip_clamps_gripper_value_on_send(self, mock_return_to_rest, mock_send_action):
        """While holding, every action sent to the robot must have the gripper joint clamped
        to the held (closed) position, even if the policy tries to open it."""
        # Policy tries to OPEN the gripper (value 0.0), but the held position is 0.85.
        mock_send_action.return_value = {"gripper": 0.0}
        self.mock_robot.get_observation.return_value = {"gripper.pos": 0.85}
        sent = []
        self.mock_robot.send_action = MagicMock(side_effect=lambda a: sent.append(dict(a) if isinstance(a, dict) else a))
        self.controller.set_task = lambda task: setattr(self.mock_ctx.runtime.cfg, "task", task)

        # Install the clamp and send an action that tries to open the gripper.
        self.controller._install_grip_hold()
        self.assertTrue(self.controller._grip_hold_active)
        self.assertAlmostEqual(self.controller._grip_hold_value, 0.85)
        self.mock_robot.send_action({"gripper.pos": 0.0, "elbow_flex.pos": 0.1})
        self.assertEqual(sent[-1]["gripper.pos"], 0.85, "Gripper must be clamped to the held closed position")

        # Explicit reset releases the clamp.
        self.controller.reset()
        self.assertFalse(self.controller._grip_hold_active)


class TestAgentSequentialPromptingAndTools(unittest.TestCase):
    def test_agent_instruction_decomposition_rules(self):
        from app.agent import AGENT_INSTRUCTION

        # Must explicitly mention not decomposing sequence <= 30 words
        self.assertIn("DO NOT decompose", AGENT_INSTRUCTION)
        self.assertIn("30 words or fewer", AGENT_INSTRUCTION)
        self.assertIn("LONGER than 30 words", AGENT_INSTRUCTION)

        # Must explicitly mandate stopping and not manipulating extraneous objects
        self.assertIn("STOP CALLING TOOLS IMMEDIATELY", AGENT_INSTRUCTION)
        self.assertIn("extraneous objects", AGENT_INSTRUCTION)

    def test_execute_robot_action_signature_and_docstring(self):
        import inspect
        from app.tools import execute_robot_action

        sig = inspect.signature(execute_robot_action)
        self.assertIn("command", sig.parameters)
        self.assertIn("return_to_rest", sig.parameters)
        self.assertEqual(sig.parameters["return_to_rest"].default, True)

        doc = execute_robot_action.__doc__
        self.assertIn("30 words", doc)
        self.assertIn("LONGER than 30 words", doc)

    def test_should_decompose_prompt(self):
        from app.tools import should_decompose_prompt as tools_should_decompose
        from robot_agent import should_decompose_prompt as agent_should_decompose

        for should_decompose in (tools_should_decompose, agent_should_decompose):
            # 25-word user battery prompt -> False (should NOT decompose)
            battery_cmd = "pick up the blue battery and put it in the green container, then pick up the green battery and put it in the green container"
            self.assertEqual(len(battery_cmd.split()), 25)
            self.assertFalse(should_decompose(battery_cmd))

            # Exactly 30 words -> False
            thirty_words = " ".join(["word"] * 30)
            self.assertEqual(len(thirty_words.split()), 30)
            self.assertFalse(should_decompose(thirty_words))

            # 31 words -> True (longer than 30 words)
            thirty_one_words = " ".join(["word"] * 31)
            self.assertEqual(len(thirty_one_words.split()), 31)
            self.assertTrue(should_decompose(thirty_one_words))

            # Empty or invalid inputs -> False
            self.assertFalse(should_decompose(""))
            self.assertFalse(should_decompose(None))


class TestFastMCPToolDefinition(unittest.TestCase):
    def test_execute_robot_task_tool_signature(self):
        # Verify tool is registered on FastMCP
        tool_names = [t.name for t in mcp._tool_manager.list_tools()]
        self.assertIn("execute_robot_task", tool_names)

    def test_execute_robot_task_has_hold_grip_param(self):
        import inspect
        from lerobot_mcp_server import execute_robot_task, RolloutController
        sig = inspect.signature(execute_robot_task.fn if hasattr(execute_robot_task, "fn") else execute_robot_task)
        self.assertIn("hold_grip", sig.parameters)
        # execute_task must also accept hold_grip
        self.assertIn("hold_grip", inspect.signature(RolloutController.execute_task).parameters)


class TestUltrasoundHoldGripDispatch(unittest.IsolatedAsyncioTestCase):
    """The ultrasound skill must dispatch every step with hold_grip=True and never
    return to rest, so the probe is held throughout and not dropped between steps."""

    def _make_agent(self):
        from robot_agent import RobotAgent, ActionValidation
        agent = RobotAgent()
        agent.validate_command = MagicMock(return_value=ActionValidation(
            is_robot_command=True, asimov_compliant=True, asimov_reason="ok",
            ethical_compliant=True, ethical_reason="ok", target_objects=["ultrasound probe"],
            objects_visible=True, visual_reason="visible", is_valid=True,
            explanation="ok", is_medical_use_case=True, medical_exception_applied=True))
        return agent

    @patch("robot_agent.genai.Client")
    async def test_ultrasound_scan_steps_hold_grip_putback_releases(self, mock_client_cls):
        from unittest.mock import AsyncMock
        mock_client_cls.return_value = MagicMock()
        agent = self._make_agent()
        skill = agent.skill_manager.load_skill("ultrasound_scan")
        if not skill or not skill.get("execution", {}).get("hold_grip"):
            self.skipTest("ultrasound_scan skill with hold_grip not present")

        # Probe already held -> no pickup step.
        agent.is_holding_tool = MagicMock(return_value=True)
        calls = []

        async def fake_exec(command, return_to_rest=True, hold_grip=False):
            calls.append({"cmd": command, "return_to_rest": return_to_rest, "hold_grip": hold_grip})
            return "success"

        agent.execute_on_mcp_server = AsyncMock(side_effect=fake_exec)
        res = await agent.execute_learned_skill("ultrasound_scan", capture_camera=False)
        self.assertEqual(res["status"], "success")

        # All steps EXCEPT the final putback must hold the grip and not rest.
        scan_and_pickup = calls[:-1]
        putback = calls[-1]
        self.assertTrue(all(c["hold_grip"] is True for c in scan_and_pickup),
                        "All scan steps must hold the grip")
        self.assertTrue(all(c["return_to_rest"] is False for c in scan_and_pickup),
                        "Scan steps must never return to rest (probe stays held)")
        # The putback step releases the grip and returns to rest.
        self.assertFalse(putback["hold_grip"], "Putback step must release the grip")
        self.assertTrue(putback["return_to_rest"], "Putback step must return to rest")
        self.assertIn("probe", putback["cmd"].lower())
        self.assertNotIn("medicine bottle", putback["cmd"].lower())

    @patch("robot_agent.genai.Client")
    async def test_ultrasound_prepends_pickup_when_not_holding(self, mock_client_cls):
        from unittest.mock import AsyncMock
        mock_client_cls.return_value = MagicMock()
        agent = self._make_agent()
        skill = agent.skill_manager.load_skill("ultrasound_scan")
        if not skill or not skill.get("execution", {}).get("auto_pickup"):
            self.skipTest("ultrasound_scan auto_pickup not configured")

        agent.is_holding_tool = MagicMock(return_value=False)  # NOT holding -> must pick up
        cmds = []

        async def fake_exec(command, return_to_rest=True, hold_grip=False):
            cmds.append(command)
            return "success"

        agent.execute_on_mcp_server = AsyncMock(side_effect=fake_exec)
        res = await agent.execute_learned_skill("ultrasound_scan", capture_camera=False)
        self.assertEqual(res["status"], "success")
        # First dispatched command must be the pickup, last must be the putback.
        self.assertIn("pick up", cmds[0].lower())
        self.assertIn("probe", cmds[0].lower())
        self.assertIn("back", cmds[-1].lower())
        agent.is_holding_tool.assert_called_once()

    @patch("robot_agent.genai.Client")
    async def test_ultrasound_skips_pickup_when_already_holding(self, mock_client_cls):
        from unittest.mock import AsyncMock
        mock_client_cls.return_value = MagicMock()
        agent = self._make_agent()
        skill = agent.skill_manager.load_skill("ultrasound_scan")
        if not skill or not skill.get("execution", {}).get("auto_pickup"):
            self.skipTest("ultrasound_scan auto_pickup not configured")

        agent.is_holding_tool = MagicMock(return_value=True)  # already holding -> no pickup
        cmds = []

        async def fake_exec(command, return_to_rest=True, hold_grip=False):
            cmds.append(command)
            return "success"

        agent.execute_on_mcp_server = AsyncMock(side_effect=fake_exec)
        res = await agent.execute_learned_skill("ultrasound_scan", capture_camera=False)
        self.assertEqual(res["status"], "success")
        # No pickup step: first command is the first scan step, not a pickup.
        self.assertNotIn("pick up", cmds[0].lower())
        # Putback still appended.
        self.assertIn("back", cmds[-1].lower())


class TestCollectAllIntentDetection(unittest.TestCase):
    """Single-object tasks must stop after one item; only explicit multi/all requests continue."""

    def test_single_object_tasks_are_not_collect_all(self):
        single_object_commands = [
            "pick up the blue battery",
            "pick up the green battery and put it in the green container",
            "grab the red cube",
            "move the walnut to the bowl",
            "place the bottle on the plate",
            "pick up object A and put it away",
        ]
        for cmd in single_object_commands:
            self.assertFalse(
                wants_collect_all(cmd),
                f"'{cmd}' should be treated as a SINGLE-object task (must stop after one item)",
            )

    def test_explicit_collect_all_tasks_detected(self):
        collect_all_commands = [
            "pick up all the batteries",
            "pick up every battery and put them in the container",
            "clear the table",
            "clean up the workspace",
            "put every bottle away",
            "sort all the cubes by color",
            "pick up all the items on the table",
            "move each block into the bin",
            "keep picking up objects until the table is clear",
            "tidy up the table",
            "put both batteries in the container",
        ]
        for cmd in collect_all_commands:
            self.assertTrue(
                wants_collect_all(cmd),
                f"'{cmd}' should be detected as an explicit collect-all task",
            )

    def test_empty_and_invalid_inputs(self):
        self.assertFalse(wants_collect_all(""))
        self.assertFalse(wants_collect_all(None))


if __name__ == "__main__":
    unittest.main()

