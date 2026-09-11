"""
Unit tests for the 'read-medicine-labels' skill:
- Verification of SKILL.md and skill.json against Google ADK standards
- SkillManager discovery and normalization (read-medicine-labels and read_medicine_labels)
- Medical Exception Guardrail handling for pharmaceuticals (Zyrtec, Visine, Flonase)
- RobotAgent.read_medicine_labels OCR parsing with Gemini 3.7 Flash structured outputs
- RobotAgent.process_user_input intent routing (skill inquiry, OCR queries, skill execution)
- Step-by-step robotic execution of the 7 decomposed manipulation steps
- App tools integration and root_agent registration
"""

import asyncio
import json
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from google.adk.skills import load_skill_from_dir
from skill_manager import SkillManager
from robot_agent import (
    ActionValidation,
    MedicineItem,
    MedicineRecognitionResult,
    RobotAgent,
)
import app.tools as app_tools
from app.agent import root_agent


class TestMedicineBottleSkill(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.skill_dir = Path("/Users/gimarchetti/dev/lerobot/skills/read-medicine-labels")
        self.skill_manager = SkillManager(skills_dir=Path("/Users/gimarchetti/dev/lerobot/skills"))

    def test_skill_files_exist_and_adk_compliant(self):
        """Verify SKILL.md and skill.json exist, have valid YAML frontmatter and JSON structure."""
        skill_md = self.skill_dir / "SKILL.md"
        skill_json = self.skill_dir / "skill.json"

        self.assertTrue(skill_md.exists(), "SKILL.md must exist in skills/read-medicine-labels")
        self.assertTrue(skill_json.exists(), "skill.json must exist in skills/read-medicine-labels")

        # Verify Google ADK native skill loader parses SKILL.md cleanly
        loaded_adk = load_skill_from_dir(self.skill_dir)
        self.assertEqual(loaded_adk.name, "read-medicine-labels")
        self.assertIn("Zyrtec", loaded_adk.description)
        self.assertIn("Visine", loaded_adk.description)
        self.assertIn("Flonase", loaded_adk.description)

        # Verify skill.json contents
        with open(skill_json, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertEqual(data.get("name"), "read-medicine-labels")
        steps = data.get("steps", [])
        self.assertEqual(len(steps), 7, "Must contain exactly 7 decomposed robotic steps")

        # Verify specific target medicine profiles are present in metadata
        metadata = data.get("metadata", {})
        profiles = metadata.get("medicine_profiles", {})
        self.assertIn("Zyrtec", profiles)
        self.assertIn("Visine", profiles)
        self.assertIn("Flonase", profiles)
        self.assertIn("Cetirizine", profiles["Zyrtec"]["active_ingredient"])
        self.assertIn("Tetrahydrozoline", profiles["Visine"]["active_ingredient"])
        self.assertIn("Fluticasone", profiles["Flonase"]["active_ingredient"])

        # Verify delicate grip constraint in metadata and steps
        self.assertIn("max_grip_force_newtons", metadata)
        self.assertLessEqual(metadata["max_grip_force_newtons"], 3.0)

    def test_skill_manager_discovery_and_normalization(self):
        """Verify SkillManager discovers the skill and handles hyphen/underscore aliases."""
        self.assertTrue(self.skill_manager.has_skill("read-medicine-labels"))
        self.assertTrue(self.skill_manager.has_skill("read_medicine_labels"))

        skill_hyphen = self.skill_manager.load_skill("read-medicine-labels")
        skill_underscore = self.skill_manager.load_skill("read_medicine_labels")
        self.assertIsNotNone(skill_hyphen)
        self.assertIsNotNone(skill_underscore)
        self.assertEqual(len(skill_hyphen.get("steps", [])), 7)
        self.assertEqual(len(skill_underscore.get("steps", [])), 7)

    @patch("robot_agent.genai.Client")
    def test_read_medicine_labels_parsing(self, mock_client_cls):
        """Test RobotAgent.read_medicine_labels correctly parses structured OCR results."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.text = json.dumps({
            "bottles_detected": True,
            "count": 3,
            "medicines": [
                {
                    "brand_name": "Zyrtec",
                    "generic_name": "Cetirizine HCl",
                    "dosage_strength": "10 mg",
                    "dosage_form": "tablet",
                    "indications_or_use": "24 Hour Allergy Relief",
                    "container_description": "White plastic bottle with green label and white cap",
                    "location_on_table": "center right",
                    "confidence": 0.98,
                    "key_warnings": "Do not take more than 1 tablet in 24 hours",
                },
                {
                    "brand_name": "Visine",
                    "generic_name": "Tetrahydrozoline HCl 0.05%",
                    "dosage_strength": "0.05%",
                    "dosage_form": "eye drops",
                    "indications_or_use": "Red Eye Relief",
                    "container_description": "Clear plastic squeeze dropper bottle with white screw cap",
                    "location_on_table": "center left",
                    "confidence": 0.96,
                    "key_warnings": "Remove contact lenses before use. Do not overuse.",
                },
                {
                    "brand_name": "Flonase",
                    "generic_name": "Fluticasone Propionate",
                    "dosage_strength": "50 mcg per spray",
                    "dosage_form": "nasal spray",
                    "indications_or_use": "Allergy Relief 24hr",
                    "container_description": "White bottle with green protective nozzle cap and actuation collar",
                    "location_on_table": "near top center",
                    "confidence": 0.99,
                    "key_warnings": "Shake gently before each use",
                },
            ],
            "summary": "Identified 3 medicine bottles: Zyrtec 10mg (center right), Visine 0.05% (center left), and Flonase 50mcg nasal spray (top center).",
        })
        mock_client.models.generate_content.return_value = mock_response

        agent = RobotAgent()
        # Label reading must use ONLY Camera 0 (workspace); the gripper camera is never
        # passed to the label reader.
        res = agent.read_medicine_labels(
            focus_medicine="Zyrtec",
            workspace_jpeg_bytes=b"dummy_workspace_jpeg",
        )

        # Verify the label reader was NOT given a gripper (Camera 1) image: exactly one
        # image part should be sent to the model (the Camera 0 workspace frame).
        _, call_kwargs = mock_client.models.generate_content.call_args
        image_parts = [
            p for p in call_kwargs["contents"]
            if getattr(getattr(p, "inline_data", None), "mime_type", None) == "image/jpeg"
        ]
        self.assertEqual(len(image_parts), 1, "Label reader must receive only the Camera 0 workspace image")

        self.assertTrue(res.bottles_detected)
        self.assertEqual(res.count, 3)
        self.assertEqual(len(res.medicines), 3)
        self.assertEqual(res.medicines[0].brand_name, "Zyrtec")
        self.assertEqual(res.medicines[0].dosage_strength, "10 mg")
        self.assertEqual(res.medicines[1].brand_name, "Visine")
        self.assertEqual(res.medicines[2].brand_name, "Flonase")
        self.assertIn("Zyrtec", res.summary)

    @patch("robot_agent.genai.Client")
    async def test_process_user_input_add_skill_inquiry(self, mock_client_cls):
        """Test process_user_input handles user request to add/inquire the medicine label skill."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        agent = RobotAgent()
        user_prompt = "add a skill to read labels and recognize medicine bottles such as zyrtec, visine and flonase"
        res = await agent.process_user_input(user_prompt, capture_camera=False)

        self.assertEqual(res["status"], "success")
        self.assertIn("read-medicine-labels", res["response"])
        self.assertIn("7 decomposed robot execution steps", res["response"])
        self.assertIn("Zyrtec", res["response"])
        self.assertIn("Visine", res["response"])
        self.assertIn("Flonase", res["response"])

    @patch("robot_agent.genai.Client")
    async def test_process_user_input_medicine_query(self, mock_client_cls):
        """Test process_user_input routes OCR reading queries to read_medicine_labels."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        agent = RobotAgent()
        # Mock read_medicine_labels
        agent.read_medicine_labels = MagicMock(return_value=MedicineRecognitionResult(
            bottles_detected=True,
            count=1,
            medicines=[
                MedicineItem(
                    brand_name="Visine",
                    generic_name="Tetrahydrozoline HCl",
                    dosage_strength="0.05%",
                    dosage_form="eye drops",
                    indications_or_use="Red Eye Relief",
                    container_description="Clear squeeze bottle",
                    location_on_table="center",
                    confidence=0.97,
                    key_warnings="Do not swallow",
                )
            ],
            summary="Found Visine eye drops 0.05% at table center.",
        ))

        res = await agent.process_user_input("read the label on the visine bottle", capture_camera=False)
        self.assertEqual(res["status"], "success")
        self.assertIn("Visine eye drops", res["response"])
        agent.read_medicine_labels.assert_called_once()

    @patch("robot_agent.genai.Client")
    async def test_execute_learned_skill_read_medicine_labels(self, mock_client_cls):
        """read_medicine_labels runs in SINGLE-COMMAND mode: exactly ONE consolidated
        command is dispatched to MolmoAct2 (not 7 per-step commands)."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        agent = RobotAgent()

        # Approve the single consolidated command under the medical use case exception.
        agent.validate_command = MagicMock(return_value=ActionValidation(
            is_robot_command=True,
            asimov_compliant=True,
            asimov_reason="Medical exception applied for delicate pharmaceutical handling.",
            ethical_compliant=True,
            ethical_reason="Medical procedure exception applied.",
            target_objects=["medicine bottle"],
            objects_visible=True,
            visual_reason="Medicine bottle visible in workspace.",
            is_valid=True,
            explanation="Approved medicine inspection action.",
            is_medical_use_case=True,
            medical_exception_applied=True,
        ))

        # Mock execute_on_mcp_server so unit test doesn't send physical commands to the MCP server
        executed_commands = []

        async def fake_execute_on_mcp_server(command, return_to_rest=True):
            executed_commands.append((command, return_to_rest))
            return "success"

        agent.execute_on_mcp_server = AsyncMock(side_effect=fake_execute_on_mcp_server)

        res = await agent.execute_learned_skill(
            "read_medicine_labels", capture_camera=False, target_medicine="Zyrtec"
        )
        self.assertEqual(res["status"], "success")
        # Exactly ONE command generated for MolmoAct2, not 7.
        self.assertEqual(len(executed_commands), 1,
                         "read_medicine_labels must dispatch exactly ONE MolmoAct2 command")
        self.assertEqual(len(res["steps_executed"]), 1)
        # The single command must return to rest at the end.
        self.assertTrue(executed_commands[0][1], "Single command must return to rest")
        # The command must be grounded and under 30 words.
        cmd = executed_commands[0][0]
        self.assertLess(len(cmd.split()), 30)
        self.assertIn("green cap", cmd)  # Zyrtec descriptor grounding present
        self.assertIn("single MolmoAct2 command", res["response"])

    def test_skill_defines_single_command_mode(self):
        """skill.json must define a single consolidated molmo_task and single-command dispatch."""
        with open(self.skill_dir / "skill.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertIn("molmo_task", data, "skill.json must define a top-level 'molmo_task'")
        self.assertIn("{target_descriptor}", data["molmo_task"],
                      "molmo_task must contain the {target_descriptor} placeholder")
        self.assertEqual(
            data.get("instruction_grounding", {}).get("dispatch_mode"),
            "single_command",
            "read-medicine-labels must use single_command dispatch mode",
        )

    def test_single_consolidated_command_under_30_words_all_brands(self):
        """The single consolidated MolmoAct2 command must stay under 30 words and be grounded
        with each brand's descriptor."""
        with patch("robot_agent.genai.Client", return_value=MagicMock()):
            agent = RobotAgent()
        loaded = agent.skill_manager.load_skill("read_medicine_labels")
        for brand in ("Zyrtec", "Visine", "Flonase", "generic_pill_bottle"):
            desc = agent._resolve_molmo_descriptor(loaded, brand)
            cmd = agent._build_molmo_task_command(loaded, desc)
            self.assertLess(len(cmd.split()), 30, f"{brand}: '{cmd}' has >=30 words")
            self.assertIn(desc, cmd, f"{brand} command not grounded with descriptor")
            self.assertNotIn("{target_descriptor}", cmd)

    def test_command_mirrors_user_intent_with_visual_descriptor(self):
        """The dispatched command must keep the user's action verb but replace the brand/label
        with the visual descriptor, e.g. 'pass the flonase bottle' -> 'pass the white spray bottle with green cap'."""
        with patch("robot_agent.genai.Client", return_value=MagicMock()):
            agent = RobotAgent()
        loaded = agent.skill_manager.load_skill("read_medicine_labels")

        # (prompt, brand, expected action verb). The expected descriptor is derived
        # from the skill's resolved descriptor so the test tracks the source of truth.
        cases = [
            ("pass the flonase bottle", "Flonase", "pass"),
            ("pass the flonase", "Flonase", "pass"),
            ("pick up the zyrtec bottle", "Zyrtec", "pick up"),
            ("hand me the visine", "Visine", "hand"),
            ("give me the medicine bottle", "Flonase", "give"),
            ("bring me the pill bottle", "generic_pill_bottle", "bring"),
        ]
        for prompt, brand, verb in cases:
            desc = agent._resolve_molmo_descriptor(loaded, brand)
            desc_core = desc[4:] if desc.lower().startswith("the ") else desc  # strip leading "the "
            cmd = agent._build_molmo_task_command(
                loaded, desc, user_prompt=prompt, target_medicine=brand
            ).lower()
            self.assertIn(verb, cmd, f"'{prompt}' -> '{cmd}' lost the user's action verb '{verb}'")
            self.assertIn(desc_core.lower(), cmd, f"'{prompt}' -> '{cmd}' not grounded with descriptor '{desc}'")
            # The brand name must NOT leak into the MolmoAct2 command (it can't read labels).
            self.assertNotIn(brand.lower(), cmd, f"'{prompt}' -> '{cmd}' leaked the brand name")
            self.assertLess(len(cmd.split()), 30)

    def test_command_falls_back_to_molmo_task_when_no_manip_verb(self):
        """A prompt like 'read the label' (no manipulation verb) falls back to the skill's
        default consolidated molmo_task, still grounded and under 30 words."""
        with patch("robot_agent.genai.Client", return_value=MagicMock()):
            agent = RobotAgent()
        loaded = agent.skill_manager.load_skill("read_medicine_labels")
        desc = agent._resolve_molmo_descriptor(loaded, "Zyrtec")
        cmd = agent._build_molmo_task_command(
            loaded, desc, user_prompt="read the label", target_medicine="Zyrtec"
        )
        self.assertIn(desc, cmd)
        self.assertIn("Pick up", cmd)  # default molmo_task action
        self.assertLess(len(cmd.split()), 30)

    def test_known_brand_uses_static_descriptor_no_search(self):
        """A brand with a static descriptor must NOT trigger a Google Search."""
        with patch("robot_agent.genai.Client", return_value=MagicMock()):
            agent = RobotAgent()
        loaded = agent.skill_manager.load_skill("read_medicine_labels")
        with patch.object(agent, "_search_bottle_descriptor",
                          side_effect=AssertionError("must not search for a known brand")) as mock_search:
            desc = agent._resolve_molmo_descriptor(loaded, "Flonase")
        self.assertEqual(desc, "the white spray bottle with green cap")
        mock_search.assert_not_called()

    def test_unknown_brand_grounds_via_google_search(self):
        """A brand without a static descriptor must be grounded via Gemini + Google Search,
        and the result cached so a second lookup does not search again."""
        with patch("robot_agent.genai.Client", return_value=MagicMock()) as mock_cls:
            agent = RobotAgent()
        loaded = agent.skill_manager.load_skill("read_medicine_labels")

        # Mock the Gemini + Google Search response.
        resp = MagicMock()
        resp.text = '"the pink liquid bottle with a white child-resistant cap"'
        agent.client = MagicMock()
        agent.client.models.generate_content.return_value = resp

        desc = agent._resolve_molmo_descriptor(loaded, "Benadryl")
        self.assertEqual(desc, "the pink liquid bottle with a white child-resistant cap")
        # Google Search tool must have been requested in the config.
        _, kwargs = agent.client.models.generate_content.call_args
        tools = kwargs["config"].tools
        self.assertTrue(any(getattr(t, "google_search", None) is not None for t in tools),
                        "Descriptor search must use the Google Search grounding tool")

        # Second call is served from cache (no additional generate_content call).
        agent.client.models.generate_content.reset_mock()
        desc2 = agent._resolve_molmo_descriptor(loaded, "Benadryl")
        self.assertEqual(desc2, desc)
        agent.client.models.generate_content.assert_not_called()

    def test_search_failure_falls_back_to_generic_descriptor(self):
        """If the Google Search grounding fails, the generic fallback descriptor is used."""
        with patch("robot_agent.genai.Client", return_value=MagicMock()):
            agent = RobotAgent()
        loaded = agent.skill_manager.load_skill("read_medicine_labels")
        agent.client = MagicMock()
        agent.client.models.generate_content.side_effect = RuntimeError("network down")
        desc = agent._resolve_molmo_descriptor(loaded, "SomeUnknownMed")
        fallback = loaded.get("instruction_grounding", {}).get("fallback_descriptor")
        self.assertEqual(desc, fallback)

    def test_search_grounded_command_mirrors_user_intent(self):
        """A user request for a non-static brand should still produce a single grounded
        command mirroring the user's verb, using the searched descriptor."""
        with patch("robot_agent.genai.Client", return_value=MagicMock()):
            agent = RobotAgent()
        loaded = agent.skill_manager.load_skill("read_medicine_labels")
        agent.client = MagicMock()
        resp = MagicMock()
        resp.text = "the pink liquid bottle with a white cap"
        agent.client.models.generate_content.return_value = resp

        desc = agent._resolve_molmo_descriptor(loaded, "Benadryl")
        cmd = agent._build_molmo_task_command(
            loaded, desc, user_prompt="pass the benadryl bottle", target_medicine="Benadryl"
        ).lower()
        self.assertIn("pass", cmd)
        self.assertIn("pink liquid bottle with a white cap", cmd)
        self.assertNotIn("benadryl", cmd)
        self.assertLess(len(cmd.split()), 30)

    async def _run_intent_dispatch(self, prompt, brand):
        with patch("robot_agent.genai.Client", return_value=MagicMock()):
            agent = RobotAgent()
        agent.validate_command = MagicMock(return_value=ActionValidation(
            is_robot_command=True, asimov_compliant=True, asimov_reason="ok",
            ethical_compliant=True, ethical_reason="ok", target_objects=["bottle"],
            objects_visible=True, visual_reason="visible", is_valid=True,
            explanation="ok", is_medical_use_case=True, medical_exception_applied=True))
        dispatched = []

        async def fake_exec(command, return_to_rest=True):
            dispatched.append(command)
            return "success"

        agent.execute_on_mcp_server = AsyncMock(side_effect=fake_exec)
        res = await agent.execute_learned_skill(
            "read_medicine_labels", capture_camera=False,
            target_medicine=brand, user_prompt=prompt,
        )
        return res, dispatched

    async def test_execute_dispatches_single_intent_consistent_command(self):
        """End-to-end: 'pass the flonase bottle' dispatches exactly ONE command that
        mirrors the user's 'pass' intent grounded with the Flonase descriptor."""
        res, dispatched = await self._run_intent_dispatch("pass the flonase bottle", "Flonase")
        self.assertEqual(res["status"], "success")
        self.assertEqual(len(dispatched), 1)
        cmd = dispatched[0].lower()
        self.assertIn("pass", cmd)
        self.assertIn("white spray bottle with green cap", cmd)
        self.assertNotIn("flonase", cmd)

    def test_visual_descriptors_defined_for_all_targets(self):
        """MolmoAct2 grounds on appearance; each target must have an appearance-only descriptor."""
        with open(self.skill_dir / "skill.json", "r", encoding="utf-8") as f:
            data = json.load(f)

        descriptors = data.get("metadata", {}).get("visual_descriptors", {})
        for brand in ("Zyrtec", "Visine", "Flonase", "generic_pill_bottle"):
            self.assertIn(brand, descriptors, f"Missing visual descriptor for {brand}")
            self.assertTrue(
                descriptors[brand].get("molmo_descriptor"),
                f"{brand} must define a non-empty molmo_descriptor",
            )

        # Each manipulation step must expose a molmo_instruction; grasp/lift/rotate/place
        # steps must carry the {target_descriptor} placeholder so the correct bottle is targeted.
        grounding = data.get("instruction_grounding", {})
        placeholder = grounding.get("placeholder", "{target_descriptor}")
        steps = {s["step_number"]: s for s in data.get("steps", [])}
        for s in steps.values():
            self.assertIn("molmo_instruction", s, f"Step {s['step_number']} missing molmo_instruction")
        for step_num in (2, 3, 4, 5, 6, 7):
            self.assertIn(
                placeholder,
                steps[step_num]["molmo_instruction"],
                f"Step {step_num} molmo_instruction must reference the target bottle via {placeholder}",
            )

    @patch("robot_agent.genai.Client")
    async def test_molmo_instruction_grounded_with_brand_descriptor(self, mock_client_cls):
        """When Gemini identifies Zyrtec, MolmoAct2 must receive Zyrtec's visual descriptor, not generic text."""
        mock_client_cls.return_value = MagicMock()
        agent = RobotAgent()

        agent.validate_command = MagicMock(return_value=ActionValidation(
            is_robot_command=True,
            asimov_compliant=True,
            asimov_reason="ok",
            ethical_compliant=True,
            ethical_reason="ok",
            target_objects=["medicine bottle"],
            objects_visible=True,
            visual_reason="visible",
            is_valid=True,
            explanation="approved",
            is_medical_use_case=True,
            medical_exception_applied=True,
        ))

        dispatched = []

        async def fake_exec(command, return_to_rest=True):
            dispatched.append(command)
            return "success"

        agent.execute_on_mcp_server = AsyncMock(side_effect=fake_exec)

        res = await agent.execute_learned_skill(
            "read_medicine_labels", capture_camera=False, target_medicine="Zyrtec"
        )
        self.assertEqual(res["status"], "success")

        # Load expected descriptor from skill.json
        with open(self.skill_dir / "skill.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        zyrtec_desc = data["metadata"]["visual_descriptors"]["Zyrtec"]["molmo_descriptor"]

        # Exactly ONE consolidated command is dispatched to MolmoAct2.
        self.assertEqual(len(dispatched), 1)
        joined = " ".join(dispatched)
        # The command sent to MolmoAct2 must contain Zyrtec's appearance descriptor
        self.assertIn(zyrtec_desc, joined)
        # And must NOT leave an unresolved placeholder
        self.assertNotIn("{target_descriptor}", joined)
        # Executed step records should retain the resolved molmo_instruction
        self.assertTrue(any(zyrtec_desc in (s.get("molmo_instruction") or "") for s in res["steps_executed"]))

    def test_select_target_from_recognition(self):
        """Highest-confidence branded bottle is selected as the MolmoAct2 target."""
        with patch("robot_agent.genai.Client", return_value=MagicMock()):
            agent = RobotAgent()

        rec = MedicineRecognitionResult(
            bottles_detected=True,
            count=2,
            medicines=[
                MedicineItem(brand_name="Visine", confidence=0.6),
                MedicineItem(brand_name="Zyrtec", confidence=0.95),
            ],
            summary="two bottles",
        )
        self.assertEqual(agent._select_target_from_recognition(rec), "Zyrtec")

        empty = MedicineRecognitionResult(bottles_detected=False, count=0, medicines=[], summary="none")
        self.assertIsNone(agent._select_target_from_recognition(empty))

    def test_load_skill_preserves_instruction_grounding(self):
        """SkillManager.load_skill must preserve the top-level 'instruction_grounding' block
        (and other top-level keys) so MolmoAct2 visual grounding config is available at runtime."""
        loaded = self.skill_manager.load_skill("read_medicine_labels")
        self.assertIn("instruction_grounding", loaded,
                      "instruction_grounding must survive load_skill (regression)")
        grounding = loaded["instruction_grounding"]
        self.assertEqual(grounding.get("placeholder"), "{target_descriptor}")
        self.assertTrue(grounding.get("fallback_descriptor"))
        self.assertIn("MolmoAct2", grounding.get("policy_model", ""))
        # visual_descriptors must also be present (nested under metadata)
        self.assertIn("visual_descriptors", loaded.get("metadata", {}))

    def test_grounding_consistent_across_all_steps_via_loaded_skill(self):
        """Every manipulation step must be grounded with the target descriptor when built
        from the LOADED skill (the code path used at runtime), consistently for each brand."""
        with patch("robot_agent.genai.Client", return_value=MagicMock()):
            agent = RobotAgent()

        loaded = agent.skill_manager.load_skill("read_medicine_labels")
        descriptors = loaded["metadata"]["visual_descriptors"]

        for brand in ("Zyrtec", "Visine", "Flonase"):
            desc = agent._resolve_molmo_descriptor(loaded, brand)
            self.assertEqual(desc, descriptors[brand]["molmo_descriptor"])

            grounded_manip_steps = 0
            for step in loaded["steps"]:
                built = agent._build_molmo_instruction(step, loaded, desc)
                # No unresolved placeholder may ever be dispatched.
                self.assertNotIn("{target_descriptor}", built,
                                 f"{brand} step {step.get('step_number')} left an unresolved placeholder")
                # Manipulation steps (those whose template referenced the placeholder)
                # must contain the concrete descriptor.
                if "{target_descriptor}" in (step.get("molmo_instruction") or ""):
                    self.assertIn(desc, built,
                                  f"{brand} step {step.get('step_number')} is not grounded with the descriptor")
                    grounded_manip_steps += 1
            # Steps 2-7 (6 steps) are manipulation steps that must be grounded.
            self.assertEqual(grounded_manip_steps, 6,
                             f"Expected 6 grounded manipulation steps for {brand}, got {grounded_manip_steps}")

    def test_grounding_recovers_when_molmo_instruction_missing(self):
        """If a step lacks 'molmo_instruction', grounding must still be injected into the
        action_command so MolmoAct2 never receives an ungrounded manipulation command."""
        with patch("robot_agent.genai.Client", return_value=MagicMock()):
            agent = RobotAgent()
        loaded = agent.skill_manager.load_skill("read_medicine_labels")
        desc = agent._resolve_molmo_descriptor(loaded, "Flonase")

        # Manipulation action_command with a generic term, no molmo_instruction.
        step = {"step_number": 3, "action_command": "Delicately grasp the medicine bottle without excessive force."}
        built = agent._build_molmo_instruction(step, loaded, desc)
        self.assertIn(desc, built)
        self.assertNotIn("the medicine bottle", built.lower())

        # Non-manipulation scan step must NOT be narrowed to a single descriptor.
        scan = {"step_number": 1, "action_command": "Scan workspace with Camera 0 to locate medicine bottles."}
        built_scan = agent._build_molmo_instruction(scan, loaded, desc)
        self.assertNotIn(desc, built_scan)

    def test_molmo_instructions_are_single_step_and_under_30_words(self):
        """Every MolmoAct2 instruction must be ONE atomic action of fewer than 30 words,
        for every target brand, after descriptor substitution."""
        import re as _re
        with patch("robot_agent.genai.Client", return_value=MagicMock()):
            agent = RobotAgent()
        loaded = agent.skill_manager.load_skill("read_medicine_labels")

        for brand in ("Zyrtec", "Visine", "Flonase", "generic_pill_bottle"):
            desc = agent._resolve_molmo_descriptor(loaded, brand)
            for step in loaded["steps"]:
                built = agent._build_molmo_instruction(step, loaded, desc)
                wc = len(built.split())
                self.assertLess(
                    wc, agent.MOLMO_MAX_WORDS,
                    f"{brand} step {step.get('step_number')} has {wc} words (>= 30): '{built}'",
                )
                # Single step: no clause/sentence separators that imply multiple actions.
                self.assertIsNone(
                    _re.search(r";|\bthen\b|\band then\b|(?<=[.!?])\s+\S", built, flags=_re.IGNORECASE),
                    f"{brand} step {step.get('step_number')} is not a single step: '{built}'",
                )

    def test_enforce_single_step_limit_compresses_long_multiclause(self):
        """The runtime safety net must compress an over-long, multi-clause instruction to a
        single action under 30 words while preserving the target descriptor."""
        with patch("robot_agent.genai.Client", return_value=MagicMock()):
            agent = RobotAgent()
        desc = "the tall white bottle with green cap"
        long_multi = (
            f"Lower the gripper straight down onto {desc} and gently close the fingers "
            f"around the middle of that bottle's body with a light grip, without squeezing "
            f"or crushing it, then lift it carefully toward the camera."
        )
        out = agent._enforce_single_step_limit(long_multi, desc, step_num=99)
        self.assertLess(len(out.split()), agent.MOLMO_MAX_WORDS)
        self.assertNotIn("then", out.lower())
        self.assertIn(desc, out)  # grounding preserved

        # A three-sentence instruction collapses to just the first action.
        multi_sentence = f"Grasp {desc}. Then lift it high. Finally rotate toward the camera."
        out2 = agent._enforce_single_step_limit(multi_sentence, desc, step_num=100)
        self.assertLess(len(out2.split()), agent.MOLMO_MAX_WORDS)
        self.assertNotIn("finally", out2.lower())
        self.assertIn(desc, out2)

    def test_skill_json_authored_instructions_are_single_step(self):
        """The authored molmo_instruction templates in skill.json must each be a single
        sentence (single action) and short before substitution."""
        with open(self.skill_dir / "skill.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        for step in data["steps"]:
            tmpl = step.get("molmo_instruction", "")
            # Exactly one sentence-terminating period at the end, no mid-string ". "
            self.assertEqual(
                tmpl.count(". "), 0,
                f"Step {step['step_number']} molmo_instruction must be a single sentence: '{tmpl}'",
            )
            self.assertNotIn(";", tmpl, f"Step {step['step_number']} must not chain clauses with ';'")

    def test_app_tools_and_agent_integration(self):
        """Verify check_skill_availability, list_learned_skills, and agent tool registration."""
        avail = app_tools.check_skill_availability("read_medicine_labels")
        self.assertIn("AVAILABLE", avail)
        self.assertIn("Steps Count: 7", avail)

        skills_list = app_tools.list_learned_skills()
        self.assertIn("read-medicine-labels", skills_list)

        # Check root_agent has read_medicine_labels registered
        tool_names = [getattr(t, "__name__", str(t)) for t in root_agent.tools]
        self.assertIn("read_medicine_labels", tool_names)
        self.assertIn("check_skill_availability", tool_names)
        self.assertIn("list_learned_skills", tool_names)
        self.assertIn("execute_learned_skill", tool_names)


if __name__ == "__main__":
    unittest.main()
