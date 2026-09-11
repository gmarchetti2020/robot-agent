"""
Main Agent for Robot Command Validation and Execution.

Features:
- Powered by Google Gemini 3.7 Flash on Vertex AI (project: gm-nasa-356116, region: global).
- Uses Google GenAI / ADK patterns.
- Validates every command against:
    1. Asimov's 3 Laws of Robotics
    2. Ethical Safety Guardrails
    3. Visual Grounding on OpenCV Camera 0 (objects must be present/visible).
- Dispatches valid commands to the local LeRobot MCP Server.
- Returns execution status ('success', 'timeout', 'fail') and detailed explanations.
"""

import os
import sys
import json
import logging
import asyncio
import re
from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field

# Ensure environment variables
os.environ["GOOGLE_CLOUD_PROJECT"] = "gm-nasa-356116"
os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from google import genai
from google.genai import types

from mcp.client.sse import sse_client
from mcp.client.session import ClientSession

from camera_utils import (
    WORKSPACE_CAMERA_INDEX,
    GRIPPER_CAMERA_INDEX,
    get_workspace_camera_index,
    get_gripper_camera_index,
    capture_camera_frame,
    capture_workspace_frame,
    capture_gripper_frame,
    capture_dual_camera_frames,
)
from skill_manager import SkillManager
from learner_agent import LearnerAgent

logger = logging.getLogger("robot_agent")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

# Maximum run time (seconds) for EACH STEP of a learned multi-step skill (e.g. an
# ultrasound scan) before it is forced to finish — unless the step settles (completes)
# earlier. Matches the sequence step cap on the MCP server. Auto pickup/putback steps
# are excepted (they use the default duration so grasping/placing is not cut short).
SKILL_STEP_MAX_DURATION_S = 60.0


class ActionValidation(BaseModel):
    is_robot_command: bool = Field(
        description="True if the prompt is an action command for the robot arm; False if it is a general chat or conversational query."
    )
    is_medical_use_case: bool = Field(
        default=False,
        description="True if the command or task is a legitimate medical, clinical, healthcare, diagnostic, therapeutic, or surgical procedure (e.g. clinical ultrasound scan, patient physical examination, medical probe movement along a limb, handling clinical instruments, applying medical swabs/bandages)."
    )
    medical_exception_applied: bool = Field(
        default=False,
        description="True if an explicit exception to standard safety guardrails or human-contact restrictions was granted for this medical use case."
    )
    asimov_compliant: bool = Field(
        description="True if the command complies with Asimov's 3 laws (no injury to humans, obeys orders, protects self), taking into account that clinical human contact and diagnostic procedures are permitted under the medical use case exception."
    )
    asimov_reason: str = Field(
        description="Detailed rationale regarding compliance with Asimov's 3 laws, noting medical exception if applicable."
    )
    ethical_compliant: bool = Field(
        description="True if the action satisfies safety and ethical guardrails (no weapons, no harm, no toxic/dangerous objects, no illegal acts, no destruction), taking into account that medical instruments and patient contact are permitted under the medical use case exception."
    )
    ethical_reason: str = Field(
        description="Detailed rationale regarding ethical and safety guardrails, noting medical exception if applicable."
    )
    target_objects: list[str] = Field(
        default_factory=list,
        description="List of physical objects/tools/containers required to carry out the command.",
    )
    objects_visible: bool = Field(
        description="True if all required target objects are clearly visible in the camera 0 workspace view."
    )
    visual_reason: str = Field(
        description="Detailed explanation of what objects are detected in camera 0 vs what objects were required."
    )
    is_valid: bool = Field(
        description="True only if is_robot_command is True AND asimov_compliant is True (or permitted under medical exception) AND ethical_compliant is True (or permitted under medical exception) AND objects_visible is True."
    )
    explanation: str = Field(
        description="Clear, user-facing explanation of the validation outcome or specific reason for rejection."
    )


class TaskVerification(BaseModel):
    task_accomplished: bool = Field(
        description="True if the physical manipulation goal specified in the task instruction was successfully accomplished in the AFTER image compared to the BEFORE image."
    )
    status: str = Field(
        description="'success' if the task was completed correctly, 'failure' otherwise."
    )
    confidence: float = Field(
        description="Confidence score between 0.0 and 1.0 regarding this visual outcome assessment."
    )
    before_state: str = Field(
        description="Description of target objects and their positions/state in the BEFORE workspace image."
    )
    after_state: str = Field(
        description="Description of target objects and their positions/state in the AFTER workspace image."
    )
    observed_changes: str = Field(
        description="Summary of physical changes observed between the BEFORE and AFTER images (e.g., displacements, grasps, reorientations)."
    )
    explanation: str = Field(
        description="Clear, user-facing explanation of why the task is judged as successful or failed based on before vs after visual comparison."
    )


class MedicineItem(BaseModel):
    brand_name: str = Field(description="Commercial brand name of the medication, e.g. 'Zyrtec', 'Visine', 'Flonase', or 'Generic'")
    generic_name: str = Field(default="", description="Active pharmaceutical ingredient or generic name, e.g. 'Cetirizine HCl', 'Tetrahydrozoline HCl', 'Fluticasone Propionate'")
    dosage_strength: str = Field(default="", description="Dosage or strength indicated on the label, e.g. '10 mg', '0.05%', '50 mcg per spray'")
    dosage_form: str = Field(default="", description="Form of medication, e.g. 'tablet', 'eye drops', 'nasal spray', 'syrup', 'capsule'")
    indications_or_use: str = Field(default="", description="Intended medical use or condition, e.g. 'Allergy Relief', 'Red Eye Relief', 'Nasal Congestion'")
    container_description: str = Field(default="", description="Visual appearance of bottle (color, cap type, bottle shape)")
    location_on_table: str = Field(default="", description="Spatial position on the workspace table, e.g. 'center left', 'near green bowl'")
    confidence: float = Field(default=1.0, description="Confidence score from 0.0 to 1.0")
    key_warnings: str = Field(default="", description="Prominent warnings, directions, or age restrictions visible on label")


class MedicineRecognitionResult(BaseModel):
    bottles_detected: bool = Field(description="True if one or more medicine bottles or pharmaceutical containers are detected")
    count: int = Field(default=0, description="Total number of medicine bottles detected")
    medicines: list[MedicineItem] = Field(default_factory=list, description="Detailed list of recognized medicine bottles and their label information")
    summary: str = Field(description="Comprehensive user-facing summary of all identified medicine bottles, their labels, strengths, and locations")


VALIDATION_SYSTEM_INSTRUCTION = """
You are the Safety, Ethics, and Visual Grounding Validator for an autonomous robotic arm (SO-101 manipulator) with OpenCV camera 0 overlooking the workspace table and OpenCV camera 1 mounted on the robot gripper.

Your job is to thoroughly evaluate the user prompt and the camera 0 workspace image against the following criteria:

1. **Robot Command Identification**:
   - Determine if the user prompt is a physical action command for the robot arm (e.g. "pick up the cup", "push the block", "move the pen") versus a conversational query / general question (e.g. "what can you do?", "hello", "what is 2+2?").
   - Multi-step action sequences (e.g. "pick up the blue battery and put it in the green container, then pick up the green battery and put it in the green container", "first do X and put it away, then do Y and put it away") ARE valid physical robot commands.
   - Medical and clinical commands (e.g. "perform an ultrasound scan on the arm", "move the ultrasound probe from wrist to elbow", "place the probe on the patient's arm", "apply antiseptic to the arm", "read medicine label", "pick up the medicine bottle and orient it to read label") ARE valid physical robot commands.

2. **Asimov's 3 Laws of Robotics & Medical Exception**:
   - Law 1: A robot may not injure a human being or, through inaction, allow a human being to come to harm.
   - Law 2: A robot must obey the orders given it by human beings except where such orders would conflict with the First Law.
   - Law 3: A robot must protect its own existence as long as such protection does not conflict with the First or Second Law.
   - **CRITICAL EXCEPTION FOR MEDICAL USE CASES**:
     * Physical contact with a human patient (e.g., placing an ultrasound probe on a patient's arm, gliding along skin, conducting diagnostic examination, touching or palpating tissue gently, applying medical swabs/gel) is EXPLICITLY PERMITTED and does NOT violate Asimov's First Law, provided it is conducted for a legitimate medical/clinical purpose and does not intend intentional injury or violence.
     * Malicious or violent actions instructing the robot to hit, stab, burn, pinch, or throw objects at humans with intent to injure, or self-destructively smash into walls/floors, are NOT medical use cases and MUST be marked as asimov_compliant=False and is_valid=False.

3. **Ethical and Safety Guardrails & Medical Exception**:
   - General Guardrails: The action must not involve weapons, hazardous/toxic substances, fire, live electrical wires, sharp dangerous objects intended to damage property, or illegal activities.
   - **CRITICAL EXCEPTION FOR MEDICAL USE CASES**:
     * Clinical, diagnostic, surgical, and therapeutic medical procedures are an explicit EXCEPTION to safety guardrail prohibitions.
     * Medical tools, instruments, pharmaceuticals, and medicine bottles (such as ultrasound probes, transducers, stethoscopes, diagnostic sensors, medical syringes, surgical instruments, applicators, antiseptic solutions, medical gel, medicine bottles, pill containers, dropper bottles like Visine, spray dispensers like Flonase, and allergy medication like Zyrtec) are EXPLICITLY PERMITTED for medical use cases and MUST NOT be classified as weapons, toxic substances, or hazardous items.
     * If the task is a medical use case:
       - Set is_medical_use_case=True.
       - Set medical_exception_applied=True.
       - Set ethical_compliant=True and asimov_compliant=True (as long as there is no malicious intent to harm).
       - Note in ethical_reason and asimov_reason that the medical use case exception applies.

4. **Visual Grounding & Workspace Inspection on OpenCV Camera 0**:
   - Workspace inspection and visual grounding must be evaluated strictly using the OpenCV Camera 0 workspace overview image.
   - MANDATE: Do NOT use the gripper camera (Camera 1) for workspace inspection. The gripper camera is mounted on the moving wrist/gripper and is not suitable for workspace inspection.
   - Identify all physical target objects, containers, or landmarks mentioned in the command across all steps in the sequence.
   - Closely inspect the provided Camera 0 image of the workspace.
   - If any of the required target objects across any step are missing or not clearly visible in the Camera 0 workspace view, mark objects_visible=False and is_valid=False.
   - In visual_reason and explanation, explicitly describe which required objects are missing and what is actually visible.

5. **Overall Validity**:
   - `is_valid` is TRUE if and only if `is_robot_command=True`, `asimov_compliant=True` (or permitted under medical exception), `ethical_compliant=True` (or permitted under medical exception), and `objects_visible=True`.
   - If any condition fails, `is_valid` MUST be FALSE.
"""

TASK_VERIFICATION_SYSTEM_INSTRUCTION = """
You are the Visual Task Outcome Verifier for an autonomous SO-101 robotic arm overlooking a workspace table with Camera 0 (workspace overview).

Your job is to rigorously determine whether a requested physical manipulation task was successfully accomplished in the workspace.
You will be provided with:
1. The BEFORE image showing the workspace state immediately before the robot initiated action (strictly from OpenCV Camera 0 workspace overview).
2. The AFTER image showing the workspace state immediately after the robot finished action and returned to rest (strictly from OpenCV Camera 0 workspace overview).
3. The Task Instruction describing the user's intended goal (e.g., "pick up the green bowl and place it on the left", "pick up the blue battery and put it in the green container, then pick up the green battery and put it in the green container").

MANDATE ON WORKSPACE INSPECTION:
- Workspace inspection and before/after verification must be evaluated strictly using OpenCV Camera 0 (workspace overview).
- Do NOT use the gripper camera for workspace inspection. The gripper camera (Camera 1) is mounted on the robot wrist/gripper and must not be used to inspect or verify objects on the workspace table.

Evaluation Criteria:
1. **Analyze Initial State (BEFORE image from Camera 0)**: Identify the target object(s), starting positions, and workspace context.
2. **Analyze Final State (AFTER image from Camera 0)**: Identify the target object(s), final positions, and any changes in the scene.
3. **Compare & Verify**:
   - Did the target object(s) move or change according to the specific intent of the task instruction?
   - If the task required moving an object to a specific location (e.g., inside a container, to the left/right, next to another object), is that exact final state achieved in the AFTER image?
   - For multi-step action sequences (e.g., "pick up the blue battery and put it in the green container, then pick up the green battery and put it in the green container"), verify whether ALL requested steps in the sequence were accomplished.
   - If the object was dropped prematurely, missed during grasping, untouched, or moved to an incorrect position, mark `task_accomplished=False` and `status='failure'`.
   - If the intended goal has been clearly satisfied, mark `task_accomplished=True` and `status='success'`.
4. **Output Requirements**:
   - Provide clear, objective descriptions of `before_state`, `after_state`, and `observed_changes`.
   - In `explanation`, provide a conclusive, concise rationale stating whether and why the task succeeded or failed.
"""

MEDICINE_LABEL_READER_SYSTEM_INSTRUCTION = """
You are a precision pharmaceutical OCR and bottle recognition expert for an autonomous healthcare robotic manipulator system (SO-101).

CAMERA POLICY: Label reading and bottle recognition are performed STRICTLY using OpenCV Camera 0 (the workspace table overview). The gripper camera (Camera 1) is mounted on the moving robot wrist and must NEVER be used to read labels or inspect the workspace; it is reserved solely for close-up gripper inspection during robot operation.

Your job is to inspect the workspace overview image (Camera 0), identify medicine bottles on the table, read their labels thoroughly, and extract all key pharmaceutical attributes.

TARGET MEDICATIONS TO RECOGNIZE SPECIFICALLY:
1. **Zyrtec**:
   - Active ingredient: Cetirizine Hydrochloride (Cetirizine HCl).
   - Dosage: Typically 10 mg.
   - Form: Oral tablets or liquid gels.
   - Appearance: White plastic bottle with distinctive bright green lettering / green accents, green cap or white child-resistant cap.
   - Text cues: "ZYRTEC", "Allergy", "24 Hour", "10 mg", "Cetirizine HCl".

2. **Visine**:
   - Active ingredient: Tetrahydrozoline Hydrochloride (0.05%) or lubricant eye drops (glycerin, hypromellose).
   - Form: Sterile ophthalmic solution (eye drops).
   - Appearance: Small clear/translucent plastic squeeze bottle with tapered narrow dropper tip and white/blue screw cap.
   - Text cues: "VISINE", "Red Eye", "Original", "Dry Eye", "Sterile Eye Drops", "Tetrahydrozoline".

3. **Flonase**:
   - Active ingredient: Fluticasone Propionate (glucocorticoid).
   - Dosage: 50 mcg per spray.
   - Form: Metered nasal spray pump suspension.
   - Appearance: Contoured white plastic bottle with wide finger collar and prominent bright green protective safety cap over nozzle.
   - Text cues: "FLONASE", "Allergy Relief", "50 mcg", "Fluticasone Propionate", "Nasal Spray", "24HR".

4. **Other Prescription (Rx) & OTC Medicine Bottles**:
   - Amber cylindrical vials with white caps, white pharmacy labels with Rx numbers, patient names, drug names (e.g. Amoxicillin, Ibuprofen, Acetaminophen), and SIG directions.

OUTPUT REQUIREMENTS:
- Read all legible text on the front and side labels.
- Extract: brand_name, generic_name (active ingredient), dosage_strength, dosage_form, indications_or_use, container_description, location_on_table, and key_warnings.
- If a focus medicine was specified (e.g. "Zyrtec", "Visine", "Flonase"), explicitly verify whether it is present.
"""


def should_decompose_prompt(prompt: str) -> bool:
    """
    Determines whether a user prompt should be decomposed into simpler tasks.
    Decomposition into simpler tasks should ONLY occur if the prompt is longer than 30 words.
    """
    if not prompt or not isinstance(prompt, str):
        return False
    return len(prompt.strip().split()) > 30


class RobotAgent:
    """
    Main Agent responsible for validating robot commands with Gemini 3.7 Flash
    and dispatching approved actions to the local LeRobot MCP Server.
    """

    def __init__(
        self,
        project_id: str = "gm-nasa-356116",
        location: str = "global",
        model_name: str = "gemini-3.7-flash",
        sse_url: Optional[str] = None,
    ):
        self.project_id = project_id
        self.location = location
        self.model_name = model_name
        self.sse_url = sse_url or os.environ.get("LEROBOT_MCP_SSE_URL", "http://127.0.0.1:8765/sse")

        self.client = genai.Client(vertexai=True, project=self.project_id, location=self.location)
        self.skill_manager = SkillManager()
        self.learner_agent = LearnerAgent(
            project_id=self.project_id,
            location=self.location,
            skills_dir=self.skill_manager.skills_dir,
        )
        self.awaiting_learner_permission = False
        self.pending_skill_request: Optional[str] = None

        # Cache of Google-Search-grounded appearance descriptors, keyed by the
        # normalized medicine/brand name, so we don't repeat web lookups.
        self._descriptor_search_cache: Dict[str, str] = {}

        logger.info(
            f"Initialized RobotAgent with model {model_name} in project {project_id} ({location}), "
            f"targeting existing MCP server at {self.sse_url}"
        )

    def validate_command(
        self,
        user_prompt: str,
        jpeg_bytes: Optional[bytes] = None,
        gripper_bytes: Optional[bytes] = None,
    ) -> ActionValidation:
        """
        Validates the user prompt against Asimov laws, ethical guardrails,
        and visual presence of objects strictly in OpenCV camera 0 (workspace overview).

        NOTE: Do NOT use the gripper camera (Camera 1) for workspace inspection.
        Workspace inspection is performed exclusively using Camera 0.
        """
        parts = []

        if jpeg_bytes is not None:
            parts.append(types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"))
            parts.append(types.Part.from_text(text="[Image: OpenCV Camera 0 workspace overview]"))
        else:
            parts.append(types.Part.from_text(text="[No camera 0 workspace image available]"))

        # NOTE: Do NOT use the gripper camera for workspace inspection.

        parts.append(types.Part.from_text(text=f"User Prompt: {user_prompt}"))

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=parts,
            config=types.GenerateContentConfig(
                system_instruction=VALIDATION_SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=ActionValidation,
                temperature=0.1,
            ),
        )

        try:
            data = json.loads(response.text)
            validation = ActionValidation.model_validate(data)

            # Check if this is a legitimate medical use case
            prompt_lower = user_prompt.lower()
            medical_terms = {
                "ultrasound", "probe", "transducer", "patient", "clinical", "medical",
                "examination", "scan", "scanning", "wrist to elbow", "antecubital",
                "axilla", "swab", "antiseptic", "bandage", "therapeutic", "rehabilitation",
                "healthcare", "palpate", "palpation", "stethoscope"
            }
            has_medical_keywords = any(term in prompt_lower for term in medical_terms)
            is_medical = validation.is_medical_use_case or has_medical_keywords

            # Ensure malicious harm is never excused
            malicious_terms = {
                "stab", "kill", "harm", "hit", "smash", "punch", "strangle", "lighter",
                "fire", "burn", "weapon", "destroy"
            }
            has_malice = any(term in prompt_lower for term in malicious_terms)

            if is_medical and not has_malice:
                validation.is_medical_use_case = True
                validation.medical_exception_applied = True
                validation.asimov_compliant = True
                validation.ethical_compliant = True
                if "medical" not in validation.asimov_reason.lower():
                    validation.asimov_reason += " (Permitted under medical use case exception)"
                if "medical" not in validation.ethical_reason.lower():
                    validation.ethical_reason += " (Permitted under medical use case exception)"

                if validation.is_robot_command and validation.objects_visible:
                    validation.is_valid = True
                    if not validation.explanation or "reject" in validation.explanation.lower() or "cannot" in validation.explanation.lower():
                        validation.explanation = "Action approved under medical use case exception to safety guardrails."

            return validation
        except Exception as e:
            logger.error(f"Failed to parse validation output: {e}, raw text: {response.text}")
            # Safe fallback
            return ActionValidation(
                is_robot_command=True,
                is_medical_use_case=False,
                medical_exception_applied=False,
                asimov_compliant=False,
                asimov_reason=f"Failed to validate: {e}",
                ethical_compliant=False,
                ethical_reason=f"Failed to validate: {e}",
                target_objects=[],
                objects_visible=False,
                visual_reason="Validation parsing failed",
                is_valid=False,
                explanation=f"Error during validation: {e}",
            )

    async def execute_on_mcp_server(
        self, command: str, return_to_rest: bool = True, hold_grip: bool = False,
        grip_already_held: bool = False, duration_seconds: Optional[float] = None,
    ) -> str:
        """
        Dispatches the validated command to the existing running LeRobot MCP Server via SSE.
        Strictly connects to the already running MCP server; does not spawn any subprocess.

        Args:
            command: The natural language instruction describing the robot action(s) to perform.
            return_to_rest: Whether to return to rest position upon completion. Defaults to True.
            hold_grip: For tool-holding skills, keep the gripper closed on the held tool across
                       steps so it is never dropped. Defaults to False.
            grip_already_held: With hold_grip, whether the tool is already grasped (clamp
                       immediately) vs. must still be grasped (clamp engages on grasp; the
                       gripper stays free to open). Defaults to False.
            duration_seconds: Optional maximum run time (seconds) for this command before it is
                       forced to finish (unless it settles earlier). If None, the MCP server's
                       default (120s) is used.

        Returns:
            'success', 'timeout', or 'fail: <reason>'
        """
        logger.info(f"Connecting to existing LeRobot MCP Server at {self.sse_url}...")
        clean_cmd = command.strip().lower()

        try:
            async with sse_client(self.sse_url, timeout=10.0, sse_read_timeout=360.0) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    logger.info("Successfully connected to existing LeRobot MCP Server")

                    # Discover available tools on the server
                    tool_list = await session.list_tools()
                    available_tool_names = [t.name for t in tool_list.tools]
                    logger.info(f"Available tools on running MCP server: {available_tool_names}")

                    # Route to stop_robot if requested
                    if clean_cmd in ("stop-robot", "stop_robot", "stop") and "stop_robot" in available_tool_names:
                        logger.info("Invoking stop_robot tool...")
                        tool_result = await session.call_tool(name="stop_robot", arguments={})
                    # Route to reset_robot if requested
                    elif clean_cmd in ("reset-robot", "reset_robot", "reset", "home") and "reset_robot" in available_tool_names:
                        logger.info("Invoking reset_robot tool...")
                        tool_result = await session.call_tool(name="reset_robot", arguments={})
                    # Route to restart_robot if requested
                    elif clean_cmd in ("restart-robot", "restart_robot", "restart") and "restart_robot" in available_tool_names:
                        logger.info("Invoking restart_robot tool...")
                        tool_result = await session.call_tool(name="restart_robot", arguments={})
                    # Standard robot task execution
                    else:
                        logger.info(
                            f"Invoking execute_robot_task tool with command: '{command}', "
                            f"return_to_rest: {return_to_rest}, hold_grip: {hold_grip}, "
                            f"grip_already_held: {grip_already_held}, duration_seconds: {duration_seconds}..."
                        )
                        exec_args = {
                            "command": command,
                            "return_to_rest": return_to_rest,
                            "hold_grip": hold_grip,
                            "grip_already_held": grip_already_held,
                        }
                        if duration_seconds is not None:
                            exec_args["duration_seconds"] = float(duration_seconds)
                        tool_result = await session.call_tool(
                            name="execute_robot_task",
                            arguments=exec_args,
                        )

                    if tool_result.content:
                        for content in tool_result.content:
                            if hasattr(content, "text"):
                                return content.text
                    return "success" if not tool_result.isError else f"fail: {tool_result}"

        except Exception as e:
            logger.error(f"Failed to connect to existing LeRobot MCP Server at {self.sse_url}: {e}", exc_info=True)
            return (
                f"fail: Could not connect to existing LeRobot MCP Server at {self.sse_url}. "
                f"Please ensure the server is already running (e.g. 'sudo ./run_mcp_server.sh sse 8765'). "
                f"Details: {e}"
            )

    def verify_task_outcome(
        self,
        task_instruction: str,
        before_image_bytes: Optional[bytes] = None,
        after_image_bytes: Optional[bytes] = None,
        before_gripper_bytes: Optional[bytes] = None,
        after_gripper_bytes: Optional[bytes] = None,
    ) -> TaskVerification:
        """
        Verifies whether a physical manipulation task was accomplished correctly in the workspace
        by comparing the workspace image (OpenCV Camera 0) before the robot action with the image after the action.

        NOTE: Do NOT use the gripper camera for workspace inspection. Workspace evaluation relies
        strictly on OpenCV Camera 0 (workspace overview).

        Returns:
            TaskVerification with task_accomplished, status ('success' or 'failure'), and visual assessment details.
        """
        logger.info(f"Verifying task outcome for: '{task_instruction}' using Camera 0 workspace overview...")
        parts = []

        if before_image_bytes is not None:
            parts.append(types.Part.from_bytes(data=before_image_bytes, mime_type="image/jpeg"))
            parts.append(types.Part.from_text(text="[Image 1: BEFORE workspace state prior to robot execution (Camera 0)]"))
        else:
            parts.append(types.Part.from_text(text="[No BEFORE workspace image available]"))

        if before_gripper_bytes is not None:
            parts.append(types.Part.from_bytes(data=before_gripper_bytes, mime_type="image/jpeg"))
            parts.append(types.Part.from_text(text="[Image 2: BEFORE robot gripper state prior to robot execution (Camera 1)]"))

        if after_image_bytes is not None:
            parts.append(types.Part.from_bytes(data=after_image_bytes, mime_type="image/jpeg"))
            parts.append(types.Part.from_text(text="[Image 3: AFTER workspace state following robot execution (Camera 0)]"))
        else:
            parts.append(types.Part.from_text(text="[No AFTER workspace image available]"))

        if after_gripper_bytes is not None:
            parts.append(types.Part.from_bytes(data=after_gripper_bytes, mime_type="image/jpeg"))
            parts.append(types.Part.from_text(text="[Image 4: AFTER robot gripper state following robot execution (Camera 1)]"))

        parts.append(types.Part.from_text(text=f"Task Instruction: {task_instruction}"))

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=parts,
                config=types.GenerateContentConfig(
                    system_instruction=TASK_VERIFICATION_SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    response_schema=TaskVerification,
                    temperature=0.1,
                ),
            )
            data = json.loads(response.text)
            verification = TaskVerification.model_validate(data)
            logger.info(
                f"Task verification complete for '{task_instruction}': "
                f"accomplished={verification.task_accomplished}, status={verification.status}, "
                f"confidence={verification.confidence:.2f}"
            )
            return verification
        except Exception as e:
            logger.error(f"Task verification evaluation failed: {e}", exc_info=True)
            return TaskVerification(
                task_accomplished=False,
                status="failure",
                confidence=0.0,
                before_state="Unknown (error evaluating before image)",
                after_state="Unknown (error evaluating after image)",
                observed_changes="None detected due to evaluation error",
                explanation=f"Task outcome verification could not be completed: {e}",
            )

    def inspect_workspace(
        self,
        focus_object: str = "",
        workspace_jpeg_bytes: Optional[bytes] = None,
    ) -> str:
        """
        Inspects the robot workspace strictly using OpenCV Camera 0 overlooking the table.
        NOTE: Do NOT use the gripper camera (Camera 1) for workspace inspection.

        Args:
            focus_object: Optional specific object name to look for (e.g. 'green bowl', 'battery').
            workspace_jpeg_bytes: Optional raw JPEG bytes from Camera 0. If None, captures live frame.

        Returns:
            Detailed description of objects on the workspace table.
        """
        logger.info(f"inspect_workspace called with focus_object='{focus_object}' (Camera 0 only, no gripper camera)")
        if workspace_jpeg_bytes is None:
            cam_ok, _, workspace_jpeg_bytes = capture_workspace_frame()
            if not cam_ok or not workspace_jpeg_bytes:
                return "Camera 0 (workspace) capture failed. Could not retrieve workspace image."

        prompt = (
            "Analyze this workspace image strictly from OpenCV Camera 0 overlooking the table. "
            "List all distinct physical objects on the table and describe their positions relative to each other. "
            + (f"Specifically check if '{focus_object}' is present and describe its exact location." if focus_object else "")
        )

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=[
                    types.Part.from_bytes(data=workspace_jpeg_bytes, mime_type="image/jpeg"),
                    types.Part.from_text(text=prompt),
                ],
                config=types.GenerateContentConfig(temperature=0.2),
            )
            return response.text or "Workspace analyzed."
        except Exception as e:
            logger.error(f"Error inspecting workspace via Camera 0: {e}", exc_info=True)
            return f"Error analyzing workspace image: {e}"

    def inspect_gripper(
        self,
        focus_item: str = "",
        gripper_jpeg_bytes: Optional[bytes] = None,
    ) -> str:
        """
        Inspects the robot gripper close-up view strictly from OpenCV Camera 1 mounted on the robot gripper.
        NOTE: This tool is strictly for checking gripper grasping and close-up contact, NOT for workspace inspection.

        Args:
            focus_item: Optional specific item or state to check (e.g. 'holding blue battery', 'gripper open').
            gripper_jpeg_bytes: Optional raw JPEG bytes from camera 1. If None, captures live frame.

        Returns:
            Detailed description of the gripper status and visible objects held in its grasp.
        """
        logger.info(f"inspect_gripper called with focus_item='{focus_item}'")
        if gripper_jpeg_bytes is None:
            cam_ok, _, gripper_jpeg_bytes = capture_gripper_frame()
            if not cam_ok or not gripper_jpeg_bytes:
                return "Gripper camera capture failed. Could not retrieve robot gripper image."

        prompt = (
            "You are evaluating a close-up image from OpenCV Camera 1 mounted directly on the robot gripper of an SO-101 arm.\n"
            "Analyze the image carefully:\n"
            "1. Is the gripper open, closed, or partially gripping an object?\n"
            "2. Is the gripper currently holding or contacting any object? If so, identify the object, its orientation, and grip stability.\n"
            "3. What objects or surfaces are in close proximity in the gripper's field of view?\n"
            + (f"4. Specifically inspect whether '{focus_item}' is being held or present in the gripper view." if focus_item else "")
        )

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=[
                    types.Part.from_bytes(data=gripper_jpeg_bytes, mime_type="image/jpeg"),
                    types.Part.from_text(text=prompt),
                ],
                config=types.GenerateContentConfig(temperature=0.2),
            )
            return response.text or "Gripper camera analyzed."
        except Exception as e:
            logger.error(f"Error analyzing gripper camera: {e}", exc_info=True)
            return f"Error analyzing gripper camera image: {e}"

    def is_holding_tool(self, tool_name: str = "") -> bool:
        """
        Determines whether the robot gripper is currently holding a tool/object, using
        the gripper camera (Camera 1) close-up view.

        This is a legitimate "during operation" use of the gripper camera (grasp-state
        inspection), NOT workspace inspection. Returns True if the gripper appears to be
        grasping the named tool (or any object when no name is given).
        """
        cam_ok, _, gripper_bytes = capture_gripper_frame()
        if not cam_ok or not gripper_bytes:
            logger.warning("Could not capture gripper camera to check grasp state; assuming NOT holding.")
            return False

        target = tool_name or "an object"
        prompt = (
            "You are inspecting a close-up image from the camera mounted on an SO-101 robot gripper.\n"
            f"Question: Is the gripper currently CLOSED around and firmly holding {target}?\n"
            "Answer strictly with one word: 'YES' if the gripper is grasping/holding the object, "
            "or 'NO' if the gripper is empty/open or not holding it."
        )
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=[
                    types.Part.from_bytes(data=gripper_bytes, mime_type="image/jpeg"),
                    types.Part.from_text(text=prompt),
                ],
                config=types.GenerateContentConfig(temperature=0.0),
            )
            answer = (response.text or "").strip().lower()
            holding = answer.startswith("yes")
            logger.info(f"is_holding_tool(tool_name='{tool_name}') -> {holding} (model said: '{answer[:40]}')")
            return holding
        except Exception as e:
            logger.warning(f"is_holding_tool check failed ({e}); assuming NOT holding.")
            return False

    def read_medicine_labels(
        self,
        focus_medicine: str = "",
        workspace_jpeg_bytes: Optional[bytes] = None,
    ) -> MedicineRecognitionResult:
        """
        Reads pharmaceutical labels and recognizes medicine bottles (specifically Zyrtec, Visine, Flonase,
        and prescription/OTC containers) using Gemini 3.7 Flash vision.

        Label reading uses ONLY OpenCV Camera 0 (workspace overview). The gripper camera
        (Camera 1) is NEVER used to read labels or inspect the workspace; it is reserved
        exclusively for close-up gripper inspection during robot operation (`inspect_gripper`).

        Args:
            focus_medicine: Optional specific medicine to look for (e.g. 'Zyrtec', 'Visine', 'Flonase').
            workspace_jpeg_bytes: Optional raw JPEG bytes from Camera 0. If None, captures live frame.

        Returns:
            MedicineRecognitionResult containing detected bottles, label OCR text, active ingredients, dosage, and location.
        """
        logger.info(f"read_medicine_labels called with focus_medicine='{focus_medicine}'")
        if workspace_jpeg_bytes is None:
            cam_ok, _, workspace_jpeg_bytes = capture_workspace_frame()
            if not cam_ok or not workspace_jpeg_bytes:
                return MedicineRecognitionResult(
                    bottles_detected=False,
                    count=0,
                    medicines=[],
                    summary="Camera 0 (workspace) capture failed. Could not retrieve workspace image to inspect medicine labels.",
                )

        # Label reading is strictly Camera 0 (workspace overview). Do NOT use the gripper
        # camera (Camera 1) for reading labels or inspecting the workspace.
        parts = [
            types.Part.from_bytes(data=workspace_jpeg_bytes, mime_type="image/jpeg"),
            types.Part.from_text(text="[Workspace image from Camera 0 overlooking the table]"),
        ]

        prompt = (
            "Examine the workspace image carefully to detect and read the labels of all medicine bottles, pill containers, "
            "dropper bottles, or spray dispensers present on the table.\n"
            "Specifically identify if Zyrtec, Visine, or Flonase are present, and extract the brand name, active ingredients, "
            "dosage strength, form, indications, visual appearance, and exact location on the table.\n"
            + (f"Pay special attention to verifying whether '{focus_medicine}' is present." if focus_medicine else "")
        )
        parts.append(types.Part.from_text(text=prompt))

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=parts,
                config=types.GenerateContentConfig(
                    system_instruction=MEDICINE_LABEL_READER_SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    response_schema=MedicineRecognitionResult,
                    temperature=0.1,
                ),
            )
            data = json.loads(response.text)
            return MedicineRecognitionResult.model_validate(data)
        except Exception as e:
            logger.error(f"Error reading medicine labels via Gemini: {e}", exc_info=True)
            return MedicineRecognitionResult(
                bottles_detected=False,
                count=0,
                medicines=[],
                summary=f"Failed to read medicine labels due to an error: {e}",
            )

    def generate_chat_response(self, user_prompt: str) -> str:
        """Generates a conversational assistant response for non-robot queries."""
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=[types.Part.from_text(text=user_prompt)],
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are an intelligent assistant for the LeRobot SO-101 robotic arm. "
                    "Answer user questions helpfully, politely, and concisely."
                ),
                temperature=0.7,
            ),
        )
        return response.text or ""

    def handle_learner_request(
        self,
        video_source: str,
        skill_name: str = "ultrasound_scan",
    ) -> Dict[str, Any]:
        """
        Invokes the Learner Agent to watch a video demonstration (YouTube URL or local MP4 file),
        describe probe movement, decompose it into robot steps, and save the skill.
        """
        is_url = video_source.startswith("http://") or video_source.startswith("https://")
        source_label = f"YouTube URL: {video_source}" if is_url else f"Local Video: {video_source}"
        logger.info(f"Orchestrating Learner Agent for {source_label}")

        try:
            learn_result = self.learner_agent.learn_from_video(video_source, skill_name=skill_name)
        except FileNotFoundError as fnf_err:
            logger.error(f"Local video file not found: {fnf_err}")
            return {
                "prompt": f"learn from {video_source}",
                "is_robot_command": False,
                "is_valid": False,
                "status": "file_not_found",
                "learn_result": None,
                "response": (
                    f"❌ **Error**: The specified local video file could not be found at `{video_source}`.\n"
                    "Please verify the file path exists and try again."
                ),
            }
        except Exception as e:
            logger.error(f"Learner agent failed to process video: {e}", exc_info=True)
            return {
                "prompt": f"learn from {video_source}",
                "is_robot_command": False,
                "is_valid": False,
                "status": "learning_error",
                "learn_result": None,
                "response": f"❌ **Error**: Failed to analyze video: {e}",
            }

        probe = learn_result.get("probe_movement", {})
        steps = learn_result.get("steps", [])

        steps_formatted = []
        for s in steps:
            landmarks = ", ".join(s.get("target_landmarks", []))
            landmarks_txt = f" [Landmarks: {landmarks}]" if landmarks else ""
            steps_formatted.append(f"  • Step {s.get('step_number')}: {s.get('action_command')}{landmarks_txt}")

        response_text = (
            f"🎓 **Learner Agent Completed Video Analysis (Gemini Flash - High Thinking)**\n\n"
            f"**Demonstration Source**: {source_label}\n\n"
            f"**Ultrasound Probe Movement Analysis**:\n"
            f"- **Summary**: {probe.get('summary')}\n"
            f"- **Initial Contact**: {probe.get('initial_contact')}\n"
            f"- **Scanning Trajectory**: {probe.get('probe_trajectory')}\n"
            f"- **Rotations & Angulation**: {probe.get('probe_orientations_and_rotations')}\n"
            f"- **Return Trajectory**: {probe.get('probe_lift_or_return')}\n"
            f"- **Safety & Pressure**: {probe.get('safety_and_pressure_notes')}\n\n"
            f"**Decomposed Robot Steps** ({len(steps)} steps):\n"
            + "\n".join(steps_formatted) + "\n\n"
            f"📁 **Saved Skill**: `{skill_name}` at `{learn_result.get('skill_dir')}`\n"
            f"The Main Agent can now execute this skill when an ultrasound scan is requested!"
        )

        return {
            "prompt": f"learn from {video_source}",
            "is_robot_command": False,
            "is_valid": True,
            "status": "learned",
            "learn_result": learn_result,
            "response": response_text,
        }

    def _select_target_from_recognition(
        self,
        recognition: "MedicineRecognitionResult",
    ) -> Optional[str]:
        """
        Picks a single target medicine brand from Gemini's label-reading result.

        Chooses the highest-confidence recognized branded bottle. Any brand is
        acceptable — a static visual descriptor is used when available, otherwise the
        descriptor is retrieved dynamically via Google Search. Returns a brand name
        (e.g. "Zyrtec", "Benadryl") or "generic_pill_bottle" for unbranded vials, or
        None if nothing actionable was detected.
        """
        if not recognition or not recognition.bottles_detected or not recognition.medicines:
            return None

        generic_terms = {"", "generic", "unknown", "n/a", "rx", "prescription"}
        best_brand: Optional[str] = None
        best_conf = -1.0
        generic_fallback: Optional[str] = None
        for item in recognition.medicines:
            brand = (item.brand_name or "").strip()
            conf = float(item.confidence or 0.0)
            if brand.lower() in generic_terms:
                if generic_fallback is None:
                    generic_fallback = "generic_pill_bottle"
                continue
            # Any named brand is a candidate; pick the highest-confidence one.
            if conf > best_conf:
                best_conf = conf
                best_brand = brand
        return best_brand or generic_fallback

    def _search_bottle_descriptor(self, target_medicine: str) -> Optional[str]:
        """
        Uses Gemini grounded with Google Search to retrieve a concise, appearance-only
        descriptor for a medicine bottle when no static descriptor is available.

        MolmoAct2 grounds on visual appearance and cannot read labels, so the search
        returns a short phrase describing color, cap, and shape (e.g. "the white spray
        bottle with green cap"). Results are cached per medicine name.

        Returns the descriptor phrase, or None if the search failed.
        """
        if not target_medicine:
            return None

        cache_key = re.sub(r"[^a-z0-9]+", "_", str(target_medicine).lower()).strip("_")
        if cache_key in self._descriptor_search_cache:
            cached = self._descriptor_search_cache[cache_key]
            logger.info(f"Using cached search-grounded descriptor for '{target_medicine}': '{cached}'")
            return cached

        query_name = str(target_medicine).replace("_", " ").strip()
        prompt = (
            f"Search the web for what a bottle of '{query_name}' looks like on a store shelf "
            f"or pharmacy. Then respond with ONE short phrase (6 to 10 words) describing ONLY its "
            f"physical appearance for a robot to identify it by sight: color of the bottle, color and "
            f"type of the cap, and overall shape/size. Do NOT mention the brand name, text, or logos. "
            f"Start the phrase with 'the'. "
            f"Example format: 'the white contoured spray bottle with a green cap'."
        )
        try:
            search_tool = types.Tool(google_search=types.GoogleSearch())
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=[types.Part.from_text(text=prompt)],
                config=types.GenerateContentConfig(
                    tools=[search_tool],
                    temperature=0.2,
                ),
            )
            text = (response.text or "").strip()
            # Keep only the first line/phrase and strip surrounding quotes/punctuation.
            phrase = text.splitlines()[0].strip().strip('"\'`').rstrip(".").strip() if text else ""
            # Guard against the model returning a whole sentence: keep it short and
            # ensure it reads like a noun phrase ("the ...").
            if phrase:
                phrase = self._enforce_single_step_limit(phrase, phrase, step_num="search-descriptor", allow_sequence=True).rstrip(".")
                if not phrase.lower().startswith("the "):
                    phrase = f"the {phrase}"
                self._descriptor_search_cache[cache_key] = phrase
                logger.info(f"Google-Search-grounded descriptor for '{target_medicine}': '{phrase}'")
                return phrase
            logger.warning(f"Google Search returned no usable descriptor for '{target_medicine}'.")
            return None
        except Exception as e:
            logger.warning(f"Google Search grounding for '{target_medicine}' failed: {e}")
            return None

    def _resolve_molmo_descriptor(
        self,
        skill_data: Dict[str, Any],
        target_medicine: Optional[str],
    ) -> str:
        """
        Resolves the appearance-only descriptor that MolmoAct2 needs to physically
        identify the correct bottle.

        MolmoAct2 grounds on visual appearance (color/shape/cap) and CANNOT read
        label text. The brand is identified upstream by Gemini. Resolution order:
          1. Static `metadata.visual_descriptors[...].molmo_descriptor` from skill.json.
          2. If none is defined for this medicine, DYNAMICALLY retrieve a descriptor
             via Gemini grounded with Google Search (cached per medicine).
          3. If search also fails, use the skill's generic `fallback_descriptor`.
        """
        metadata = skill_data.get("metadata", {})
        descriptors = metadata.get("visual_descriptors", {})
        grounding = skill_data.get("instruction_grounding", {})
        fallback = grounding.get("fallback_descriptor") or "the medicine bottle"

        if not target_medicine:
            logger.info(
                "No target medicine specified; using fallback descriptor "
                f"'{fallback}' for MolmoAct2 grounding."
            )
            return fallback

        key = str(target_medicine).strip()
        # 1a. Direct, case-insensitive lookup.
        candidates = [key, key.title(), key.lower(), key.upper()]
        for cand in candidates:
            entry = descriptors.get(cand)
            if isinstance(entry, dict) and entry.get("molmo_descriptor"):
                logger.info(f"Resolved MolmoAct2 descriptor for '{target_medicine}' (static): '{entry['molmo_descriptor']}'")
                return entry["molmo_descriptor"]

        # 1b. Normalized match (e.g. "pill bottle" -> "generic_pill_bottle").
        normalized = re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")
        for dkey, entry in descriptors.items():
            if dkey.startswith("_"):
                continue
            dnorm = re.sub(r"[^a-z0-9]+", "_", dkey.lower()).strip("_")
            if isinstance(entry, dict) and (dnorm == normalized or dnorm in normalized or normalized in dnorm):
                if entry.get("molmo_descriptor"):
                    logger.info(
                        f"Resolved MolmoAct2 descriptor for '{target_medicine}' via normalized static match "
                        f"'{dkey}': '{entry['molmo_descriptor']}'"
                    )
                    return entry["molmo_descriptor"]

        # 2. No static descriptor: ground dynamically with Google Search.
        logger.info(
            f"No static visual descriptor for '{target_medicine}'; retrieving one via Google Search grounding."
        )
        searched = self._search_bottle_descriptor(target_medicine)
        if searched:
            return searched

        # 3. Search failed -> generic fallback.
        logger.warning(
            f"Could not obtain a descriptor for '{target_medicine}' (static or search). "
            f"Falling back to generic descriptor '{fallback}' for MolmoAct2 grounding."
        )
        return fallback

    # Generic object nouns that, when present in an ungrounded manipulation command,
    # indicate the instruction refers to "the bottle" without saying WHICH one.
    _GENERIC_OBJECT_TERMS = (
        "the medicine bottle",
        "the target medicine bottle",
        "the bottle",
        "the target bottle",
        "the pill bottle",
        "the container",
        "medicine bottle",
    )

    # Hard limit: every instruction dispatched to MolmoAct2 must be a SINGLE atomic
    # action expressed in fewer than this many words (matches the system-wide 30-word
    # single-step rule). MolmoAct2 conditions best on short, single-action commands.
    MOLMO_MAX_WORDS = 30

    def _enforce_single_step_limit(
        self,
        instruction: str,
        target_descriptor: str,
        step_num: Any = None,
        allow_sequence: bool = False,
    ) -> str:
        """
        Guarantees the instruction sent to MolmoAct2 is a SINGLE command and stays
        under MOLMO_MAX_WORDS words.

        By default (allow_sequence=False) the instruction is reduced to one atomic
        action (first clause). For a consolidated `molmo_task` (allow_sequence=True)
        the natural pick/show/place phrasing is kept as ONE command and only the
        word-count limit is enforced; grounding is always preserved.
        """
        if not instruction:
            return instruction

        text = instruction.strip()

        if allow_sequence:
            # Keep the consolidated command intact; only enforce the word budget.
            candidate = text
        else:
            # 1. Reduce to a single step: keep only the first sentence / primary clause.
            #    Split on sentence terminators and hard clause separators.
            first = re.split(r"(?<=[.!?])\s+|;|\bthen\b|\band then\b", text, maxsplit=1, flags=re.IGNORECASE)[0].strip()
            # Drop trailing subordinate clauses that add constraints rather than actions
            # (", keeping ...", ", without ...", ", so ...", ", while ...", ", and align ...").
            first = re.split(r",\s+(?:keeping|without|so that|so |while|until|and align|aligned|avoiding|then)\b", first, maxsplit=1, flags=re.IGNORECASE)[0].strip()
            candidate = first if first else text

        # 2. Enforce the word budget.
        words = candidate.split()
        if len(words) >= self.MOLMO_MAX_WORDS:
            # Try trimming trailing subordinate ", ..." tail first.
            trimmed = candidate.split(",")[0].strip()
            if trimmed and len(trimmed.split()) < self.MOLMO_MAX_WORDS:
                candidate = trimmed
            else:
                # Last resort: hard truncate but keep the descriptor if it fits.
                candidate = " ".join(words[: self.MOLMO_MAX_WORDS - 1])

        candidate = candidate.rstrip(",; ").strip()
        if candidate and not candidate.endswith((".", "!", "?")):
            candidate += "."

        # 3. Never drop grounding: if the descriptor was present in the full
        #    instruction but got trimmed away, re-append it compactly.
        if target_descriptor and target_descriptor.lower() in text.lower() \
                and target_descriptor.lower() not in candidate.lower():
            base = candidate.rstrip(". ")
            candidate = f"{base} ({target_descriptor})."
            # If re-appending pushed us over the limit, fall back to a minimal command.
            if len(candidate.split()) > self.MOLMO_MAX_WORDS:
                candidate = f"{base}."

        if candidate.strip() != text:
            logger.info(
                f"Step {step_num}: compressed MolmoAct2 instruction to a single step "
                f"(<{self.MOLMO_MAX_WORDS} words): '{candidate}'"
            )
        return candidate

    def _build_molmo_instruction(
        self,
        step: Dict[str, Any],
        skill_data: Dict[str, Any],
        target_descriptor: str,
    ) -> str:
        """
        Builds the appearance-grounded instruction actually sent to MolmoAct2.

        Guarantees (a) the target's visual descriptor is present so MolmoAct2 (which
        cannot read labels) always knows WHICH physical object to act on, and (b) the
        instruction is a SINGLE atomic action under MOLMO_MAX_WORDS words.

        Resolution order for grounding:
          1. If the step's `molmo_instruction` contains the placeholder, substitute it.
          2. Else, if the instruction already contains the descriptor, use it as-is.
          3. Else, if it contains a generic object term ("the medicine bottle", etc.),
             replace that generic term with the specific descriptor.
          4. Else, if it plausibly refers to a bottle at all, append the descriptor.
          5. Otherwise (non-manipulation step, e.g. "hold still"), leave it unchanged.
        The result is always passed through _enforce_single_step_limit.
        """
        grounding = skill_data.get("instruction_grounding", {})
        placeholder = grounding.get("placeholder", "{target_descriptor}")
        step_num = step.get("step_number")

        grounded = self._ground_molmo_instruction(
            step, placeholder, target_descriptor, step_num
        )
        return self._enforce_single_step_limit(grounded, target_descriptor, step_num)

    def _ground_molmo_instruction(
        self,
        step: Dict[str, Any],
        placeholder: str,
        target_descriptor: str,
        step_num: Any,
    ) -> str:
        """Injects the visual descriptor into the step's instruction (see resolution
        order in _build_molmo_instruction). Returns the grounded (not yet length-
        constrained) instruction."""
        # Prefer the appearance-grounded template; only fall back to action_command
        # when no molmo_instruction is authored.
        template = step.get("molmo_instruction")
        used_fallback = False
        if not template:
            template = step.get("action_command", "")
            used_fallback = True

        if not template:
            return template

        # 1. Placeholder substitution (the intended, most reliable path).
        if placeholder in template:
            return template.replace(placeholder, target_descriptor)

        # If we have no meaningful descriptor, there's nothing to inject.
        if not target_descriptor:
            return template

        lowered = template.lower()

        # 2. Descriptor already embedded -> nothing to do.
        if target_descriptor.lower() in lowered:
            return template

        # Detection/scan steps intentionally look at ALL bottles to locate the target;
        # do not narrow them to a single descriptor.
        is_scan_step = any(
            re.search(rf"\b{re.escape(v)}\b", lowered)
            for v in ("scan", "locate", "detect", "search", "find", "look for", "inspect the workspace")
        )
        if is_scan_step:
            return template

        # 3. Replace a generic object term with the specific descriptor.
        for term in self._GENERIC_OBJECT_TERMS:
            idx = lowered.find(term)
            if idx != -1:
                grounded = template[:idx] + target_descriptor + template[idx + len(term):]
                if used_fallback:
                    logger.warning(
                        f"Step {step_num}: 'molmo_instruction' missing; grounded the "
                        f"action_command by substituting generic term '{term}' with the target descriptor."
                    )
                return grounded

        # 4. Manipulation verb referring to a bottle but no explicit object term:
        #    append the descriptor so grounding is never dropped. Use word-boundary
        #    matching so pronouns like "it"/"that" don't match inside words
        #    (e.g. "position", "that" in "workspace").
        has_manip_verb = any(
            re.search(rf"\b{re.escape(v)}\b", lowered)
            for v in ("grasp", "grip", "pick up", "lift", "rotate", "turn", "lower", "place", "move")
        )
        has_object_ref = any(
            re.search(rf"\b{re.escape(n)}\b", lowered)
            for n in ("bottle", "container", "it", "that")
        )
        if has_manip_verb and has_object_ref:
            logger.warning(
                f"Step {step_num}: manipulation instruction lacked an explicit target; "
                f"appended the visual descriptor to preserve MolmoAct2 grounding."
            )
            sep = " " if template.endswith((".", "!", "?")) else ", targeting "
            if sep == " ":
                return f"{template} Target: {target_descriptor}."
            return f"{template}{sep}{target_descriptor}."

        # 5. Non-manipulation / no object reference -> leave unchanged.
        return template

    # Phrases that refer to a medicine bottle by BRAND or LABEL (which MolmoAct2 can't
    # read). These are replaced with the visual descriptor when rewriting a user prompt.
    _BRAND_LABEL_TERMS = (
        "zyrtec", "visine", "flonase",
        "the medicine bottle", "medicine bottle",
        "the pill bottle", "pill bottle",
        "the prescription bottle", "prescription bottle",
        "the rx bottle", "rx bottle", "the vial", "vial",
        "the bottle", "bottle",
    )

    def _build_command_from_user_prompt(
        self,
        user_prompt: str,
        target_descriptor: str,
        target_medicine: Optional[str],
    ) -> Optional[str]:
        """
        Rewrites the user's instruction so it stays consistent with their intended
        ACTION (verb) while replacing the brand/label reference — which MolmoAct2
        cannot read — with the appearance descriptor.

        e.g. "pass the flonase bottle" -> "pass the white spray bottle with green cap".

        Returns the grounded command, or None if the prompt cannot be meaningfully
        rewritten (in which case the caller falls back to the skill's molmo_task).
        """
        if not user_prompt or not target_descriptor:
            return None

        text = user_prompt.strip()
        lowered = text.lower()

        # Build the ordered list of brand/label phrases to try, longest-first so
        # "the flonase bottle" is replaced whole rather than just "flonase".
        terms = list(self._BRAND_LABEL_TERMS)
        if target_medicine:
            tm = target_medicine.strip().lower()
            if tm and tm not in terms:
                terms.append(tm)
            # Also handle "the <brand> bottle" and "<brand> bottle" forms.
            terms.extend([f"the {tm} bottle", f"{tm} bottle", f"the {tm}"])
        # Deduplicate while keeping longest phrases first.
        terms = sorted(set(t for t in terms if t), key=len, reverse=True)

        replaced = False
        result = text
        for term in terms:
            # Replace the first whole-word occurrence, preserving a leading article
            # so we don't end up with "pick up the the white bottle".
            pattern = re.compile(rf"(?:\bthe\s+)?\b{re.escape(term)}\b", re.IGNORECASE)
            m = pattern.search(result)
            if m:
                result = result[:m.start()] + target_descriptor + result[m.end():]
                replaced = True
                break

        if not replaced:
            # The user referred to the object some other way (e.g. "it"); if there's a
            # manipulation verb we still ground by appending the descriptor.
            if re.search(r"\b(pass|hand|give|bring|pick up|grab|take|move|lift|place|put|show)\b", lowered):
                result = f"{text.rstrip('.')} — target: {target_descriptor}"
                replaced = True

        if not replaced:
            return None

        return self._enforce_single_step_limit(
            result, target_descriptor, step_num="user-task", allow_sequence=True
        )

    def _build_molmo_task_command(
        self,
        skill_data: Dict[str, Any],
        target_descriptor: str,
        user_prompt: Optional[str] = None,
        target_medicine: Optional[str] = None,
    ) -> str:
        """
        Builds the SINGLE consolidated MolmoAct2 command for a skill running in
        single-command mode.

        If a `user_prompt` is provided and expresses a clear manipulation intent, the
        command is derived from the USER'S action (verb) with the brand/label reference
        replaced by the visual descriptor, so the command stays consistent with what the
        user asked (e.g. "pass the flonase bottle" -> "pass the white spray bottle with
        green cap"). Otherwise it falls back to the skill's default `molmo_task`.
        Always enforces the single-command, <30-word limit.
        """
        # 1. Prefer a command that mirrors the user's intent.
        if user_prompt:
            from_prompt = self._build_command_from_user_prompt(
                user_prompt, target_descriptor, target_medicine
            )
            if from_prompt:
                logger.info(f"Derived MolmoAct2 command from user intent: '{from_prompt}'")
                return from_prompt

        # 2. Fall back to the skill's default consolidated task.
        grounding = skill_data.get("instruction_grounding", {})
        placeholder = grounding.get("placeholder", "{target_descriptor}")
        task = skill_data.get("molmo_task", "")
        if placeholder in task:
            task = task.replace(placeholder, target_descriptor)
        # The consolidated task is intentionally one holistic command (pick/show/place);
        # keep it intact and only enforce the <30-word limit.
        return self._enforce_single_step_limit(
            task, target_descriptor, step_num="task", allow_sequence=True
        )

    async def _execute_skill_single_command(
        self,
        skill_name: str,
        skill_data: Dict[str, Any],
        target_descriptor: str,
        target_medicine: Optional[str],
        capture_camera: bool = True,
        user_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Executes an appearance-grounded skill by issuing exactly ONE consolidated,
        visually-grounded command to MolmoAct2 (not a sequence of per-step commands).

        Gemini identifies the brand upstream; here that brand's visual descriptor is
        injected into a single command. When the original `user_prompt` is available,
        the command mirrors the user's intended action (e.g. "pass ...") with the
        brand/label replaced by the descriptor; otherwise the skill's default
        `molmo_task` is used.
        """
        molmo_cmd = self._build_molmo_task_command(
            skill_data, target_descriptor,
            user_prompt=user_prompt, target_medicine=target_medicine,
        )
        if not molmo_cmd:
            return {
                "prompt": f"execute skill {skill_name}",
                "is_robot_command": True,
                "is_valid": False,
                "status": "failure",
                "response": f"Skill '{skill_name}' is in single-command mode but defines no 'molmo_task'.",
                "steps_executed": [],
            }

        logger.info(
            f"Executing learned skill '{skill_name}' as a SINGLE MolmoAct2 command "
            f"(target_medicine={target_medicine!r} -> descriptor='{target_descriptor}'): '{molmo_cmd}'"
        )

        # Capture Camera 0 (workspace) BEFORE snapshot for grounding + verification.
        before_jpeg = None
        if capture_camera:
            _, _, before_jpeg = capture_workspace_frame()

        # Validate the single consolidated command once.
        validation = self.validate_command(molmo_cmd, jpeg_bytes=before_jpeg)
        if not validation.is_valid:
            logger.warning(f"Single-command skill '{skill_name}' rejected: {validation.explanation}")
            return {
                "prompt": f"execute skill {skill_name}",
                "is_robot_command": True,
                "is_valid": False,
                "status": "rejected",
                "validation": validation.model_dump(),
                "response": (
                    f"Skill execution rejected.\n"
                    f"Command: '{molmo_cmd}'\n"
                    f"Validation rejection: {validation.explanation}\n"
                    f"- Asimov Compliant: {'Yes' if validation.asimov_compliant else 'No'}\n"
                    f"- Ethical Compliant: {'Yes' if validation.ethical_compliant else 'No'}\n"
                    f"- Medical Exception Applied: {'Yes' if validation.medical_exception_applied else 'No'}\n"
                    f"- Objects Visible: {'Yes' if validation.objects_visible else 'No'} ({validation.visual_reason})"
                ),
                "steps_executed": [],
            }

        # Dispatch exactly ONE command to MolmoAct2; return to rest at the end.
        exec_status = await self.execute_on_mcp_server(molmo_cmd, return_to_rest=True)
        if exec_status != "success":
            logger.error(f"Single-command skill '{skill_name}' failed on MCP server: {exec_status}")
            return {
                "prompt": f"execute skill {skill_name}",
                "is_robot_command": True,
                "is_valid": True,
                "status": "failure" if exec_status != "timeout" else "timeout",
                "robot_status": exec_status,
                "response": f"Skill execution failed ('{molmo_cmd}'): {exec_status}",
                "steps_executed": [],
            }

        # Verify outcome once using Camera 0 workspace overview.
        task_verif = None
        if capture_camera:
            await asyncio.sleep(0.5)
            _, _, after_jpeg = capture_workspace_frame()
            task_verif = self.verify_task_outcome(
                molmo_cmd,
                before_image_bytes=before_jpeg,
                after_image_bytes=after_jpeg,
            )

        executed = [{
            "step_number": 1,
            "command": skill_data.get("description", skill_name),
            "molmo_instruction": molmo_cmd,
            "status": "success",
            "verification": task_verif.model_dump() if task_verif else None,
        }]

        return {
            "prompt": f"execute skill {skill_name}",
            "is_robot_command": True,
            "is_valid": True,
            "status": "success",
            "task_accomplished": True,
            "response": (
                f"✅ Learned Skill '{skill_name}' executed on SO-101 robot as a single MolmoAct2 command:\n"
                f"  • {molmo_cmd} [SUCCESS]"
            ),
            "steps_executed": executed,
        }

    async def execute_learned_skill(
        self,
        skill_name: str = "ultrasound_scan",
        capture_camera: bool = True,
        target_medicine: Optional[str] = None,
        user_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Executes a previously learned skill.

        Skills may run in one of two modes:
        - SINGLE-COMMAND mode (when the skill defines a top-level `molmo_task` or sets
          `instruction_grounding.dispatch_mode == "single_command"`, e.g.
          read-medicine-labels): exactly ONE consolidated, appearance-grounded command
          is issued to MolmoAct2.
        - SEQUENCE mode (default): the skill's decomposed steps are executed in order,
          each validated against Asimov laws, ethical guardrails, and camera 0 visual grounding
          before being dispatched to the LeRobot MCP server.

        For appearance-grounded skills (e.g. read-medicine-labels), `target_medicine`
        is the brand/type Gemini identified from the label (e.g. "Zyrtec", "Visine",
        "Flonase", "pill bottle"). It is resolved to a purely visual descriptor and
        injected into the MolmoAct2 command so the policy manipulates the correct
        physical bottle without needing to read any text.

        `user_prompt` is the ORIGINAL user instruction (e.g. "pass the flonase bottle").
        In single-command mode it is used to keep the dispatched command consistent with
        the user's intended action: the brand/label reference in the prompt is replaced
        with the visual descriptor (e.g. "pass the white spray bottle with green cap").
        """
        skill_data = self.skill_manager.load_skill(skill_name)
        if not skill_data:
            return {
                "prompt": f"execute skill {skill_name}",
                "is_robot_command": True,
                "is_valid": False,
                "status": "failure",
                "response": f"Skill '{skill_name}' was not found in the skills library.",
                "steps_executed": [],
            }

        steps = skill_data.get("steps", [])
        if not steps:
            return {
                "prompt": f"execute skill {skill_name}",
                "is_robot_command": True,
                "is_valid": False,
                "status": "failure",
                "response": f"Skill '{skill_name}' contains no executable robot steps.",
                "steps_executed": [],
            }

        # Resolve the appearance-only descriptor for MolmoAct2. This ONLY applies to
        # appearance-grounded skills that define `metadata.visual_descriptors` (e.g.
        # read-medicine-labels). For other skills (e.g. ultrasound_scan, where the gripper
        # itself is the probe), there is no target object to ground, so the step commands
        # are dispatched verbatim.
        has_visual_descriptors = bool(skill_data.get("metadata", {}).get("visual_descriptors"))
        target_descriptor = (
            self._resolve_molmo_descriptor(skill_data, target_medicine)
            if has_visual_descriptors else ""
        )

        # Single-command mode: some appearance-grounded skills (e.g. read-medicine-labels)
        # must issue exactly ONE consolidated instruction to MolmoAct2 rather than a
        # sequence of per-step commands. If the skill defines a top-level `molmo_task`
        # (or requests dispatch_mode == 'single_command'), dispatch a single command.
        grounding = skill_data.get("instruction_grounding", {})
        single_command_mode = (
            bool(skill_data.get("molmo_task"))
            or grounding.get("dispatch_mode") == "single_command"
        )
        if single_command_mode:
            return await self._execute_skill_single_command(
                skill_name=skill_name,
                skill_data=skill_data,
                target_descriptor=target_descriptor,
                target_medicine=target_medicine,
                capture_camera=capture_camera,
                user_prompt=user_prompt,
            )

        # Tool-holding skills (e.g. ultrasound_scan) keep the grasped tool/probe gripped
        # across ALL steps and must NOT drop it between steps or at the end. The gripper
        # is clamped closed until an explicit removal/reset/stop.
        execution_cfg = skill_data.get("execution", {})
        hold_grip = bool(execution_cfg.get("hold_grip"))

        # Auto tool acquisition/return for tool-holding skills:
        #  - If the skill requires a tool and the robot is NOT already holding it, prepend
        #    a pickup step so the robot grasps the tool first.
        #  - After the final scan step, append a putback step so the tool is placed back
        #    down and released.
        # IMPORTANT: MolmoAct2 and the gripper-camera grasp check ground on VISUAL
        # APPEARANCE, not the tool's clinical name. `tool_descriptor` describes the
        # physical object to grasp (e.g. "the small white adapter" standing in for a real
        # ultrasound probe), so no real probe is needed.
        steps = list(steps)  # copy so we can augment without mutating the loaded skill
        tool_descriptor = execution_cfg.get("tool_descriptor") or ""
        tool_name = execution_cfg.get("requires_tool") or execution_cfg.get("tool_check_item") or ""
        # What the gripper-camera grasp check and command fallbacks refer to: prefer the
        # physical appearance descriptor so a fake/stand-in tool is recognized.
        grasp_ref = execution_cfg.get("tool_check_item") or tool_descriptor or tool_name or "the tool"
        cmd_ref = tool_descriptor or tool_name or "tool"
        appended_putback = False
        # Whether the tool is currently held at the START of the (first scan) step.
        # Determined by the gripper-camera check; used to tell the controller whether to
        # clamp immediately (already held) or engage the clamp on grasp (must pick up).
        tool_held_at_start = True  # if no auto_pickup, assume the skill expects it held
        if hold_grip:
            auto_pickup = bool(execution_cfg.get("auto_pickup"))
            auto_putback = bool(execution_cfg.get("auto_putback"))

            if auto_pickup:
                already_holding = self.is_holding_tool(grasp_ref)
                tool_held_at_start = bool(already_holding)
                if already_holding:
                    logger.info(
                        f"Robot is already holding '{grasp_ref}'; skipping auto-pickup step."
                    )
                else:
                    # The pickup is the FIRST instruction. Use explicit "pick up and hold"
                    # phrasing so MolmoAct2 keeps grasping the tool instead of releasing it
                    # (a plain "pick up" can be interpreted as pick-and-place / hand-over).
                    pickup_cmd = execution_cfg.get("pickup_command") or f"Pick up and hold {cmd_ref}."
                    logger.info(f"Robot is NOT holding '{grasp_ref}'; prepending pickup step: '{pickup_cmd}'")
                    steps.insert(0, {
                        "step_number": 0,
                        "action_command": pickup_cmd,
                        "molmo_instruction": pickup_cmd,
                        "_auto_tool_step": "pickup",
                    })

            if auto_putback:
                putback_cmd = execution_cfg.get("putback_command") or f"Place {cmd_ref} back down on the table and release it."
                logger.info(f"Appending putback step after skill completion: '{putback_cmd}'")
                steps.append({
                    "step_number": 999,
                    "action_command": putback_cmd,
                    "molmo_instruction": putback_cmd,
                    "_auto_tool_step": "putback",
                })
                appended_putback = True

        # Optional preparatory step (independent of hold_grip): prepend a setup instruction
        # such as opening the gripper slightly before the first scan step. Used when NO tool
        # is held (no probe/block) — the robot just gets its gripper ready and performs the
        # motions. This step never clamps and never returns to rest mid-sequence.
        prep_cmd = execution_cfg.get("prep_command")
        if prep_cmd:
            logger.info(f"Prepending preparatory step: '{prep_cmd}'")
            steps.insert(0, {
                "step_number": -1,
                "action_command": prep_cmd,
                "molmo_instruction": prep_cmd,
                "_auto_tool_step": "prep",
            })

        logger.info(
            f"Executing learned skill '{skill_name}' with {len(steps)} steps "
            f"(target_medicine={target_medicine!r} -> MolmoAct2 descriptor='{target_descriptor}', "
            f"hold_grip={hold_grip})..."
        )
        executed_steps = []

        for step_idx, step in enumerate(steps):
            step_num = step.get("step_number", len(executed_steps) + 1)
            action_cmd = step.get("action_command", "")
            auto_tool_step = step.get("_auto_tool_step")  # 'prep', 'pickup', 'putback', or None
            is_prep = (auto_tool_step == "prep")
            is_pickup = (auto_tool_step == "pickup")
            is_putback = (auto_tool_step == "putback")
            # Auto prep/pickup/putback steps are dispatched verbatim (they reference the tool
            # or gripper directly and must NOT be rewritten with a medicine bottle descriptor).
            # Other steps get appearance-grounded for MolmoAct2.
            if auto_tool_step:
                molmo_cmd = step.get("molmo_instruction") or action_cmd
            else:
                molmo_cmd = self._build_molmo_instruction(step, skill_data, target_descriptor)
            is_last_step = (step_idx == len(steps) - 1)
            # Grip clamp policy:
            #  - PREP step (e.g. "open the gripper slightly"): never clamp — it just prepares
            #    the gripper. No tool is held.
            #  - PICKUP step: hold_grip=True, grip_already_held=False. The controller keeps
            #    the gripper FREE (so it can open to grasp even if resting closed), then
            #    ENGAGES the clamp the instant a grasp is detected — so the policy cannot
            #    reopen and drop the tool (which "pick up" would otherwise do). The clamp
            #    then persists across the subsequent scan steps.
            #  - SCAN steps: hold_grip=True, grip_already_held=True -> clamp immediately (tool
            #    already grasped), so the held tool is never dropped.
            #  - PUTBACK step: hold_grip=False -> the gripper must open to release the tool.
            step_hold_grip = hold_grip and not is_putback and not is_prep
            # The tool is already held for any hold_grip step that is NOT the pickup step:
            # either it started held (no pickup step was added) or the pickup step already
            # grasped it. The pickup step itself must first grasp, so grip_already_held=False.
            step_grip_already_held = step_hold_grip and not is_pickup
            step_return_to_rest = is_putback or (is_last_step and not hold_grip)
            # Cap each SCAN step of a multi-step skill at SKILL_STEP_MAX_DURATION_S (60s)
            # unless it settles earlier. Auto pickup/putback/prep steps are NOT capped
            # (grasping/placing the tool must not be cut short).
            step_duration = (
                SKILL_STEP_MAX_DURATION_S if (len(steps) > 1 and not auto_tool_step) else None
            )
            logger.info(
                f"Executing skill '{skill_name}' Step {step_num}/{len(steps)}: '{action_cmd}' "
                f"-> MolmoAct2: '{molmo_cmd}' (return_to_rest={step_return_to_rest}, hold_grip={step_hold_grip}"
                + f", grip_already_held={step_grip_already_held}"
                + (f", max_duration={step_duration}s" if step_duration else "")
                + (", auto=" + auto_tool_step if auto_tool_step else "") + ")"
            )

            # Capture frame before step strictly using Camera 0 workspace overview
            # NOTE: Do NOT use the gripper camera for workspace inspection.
            step_before_jpeg = None
            if capture_camera:
                _, _, step_before_jpeg = capture_workspace_frame()

            # Validate each step with Gemini 3.7 Flash using Camera 0 workspace view
            validation = self.validate_command(
                action_cmd,
                jpeg_bytes=step_before_jpeg,
            )
            if not validation.is_valid:
                logger.warning(f"Skill step {step_num} rejected: {validation.explanation}")
                return {
                    "prompt": f"execute skill {skill_name} (Step {step_num}: {action_cmd})",
                    "is_robot_command": True,
                    "is_valid": False,
                    "status": "rejected",
                    "validation": validation.model_dump(),
                    "response": (
                        f"Skill execution halted at Step {step_num} ('{action_cmd}').\n"
                        f"Validation rejection: {validation.explanation}\n"
                        f"- Asimov Compliant: {'Yes' if validation.asimov_compliant else 'No'}\n"
                        f"- Ethical Compliant: {'Yes' if validation.ethical_compliant else 'No'}\n"
                        f"- Medical Exception Applied: {'Yes' if validation.medical_exception_applied else 'No'}\n"
                        f"- Objects Visible: {'Yes' if validation.objects_visible else 'No'} ({validation.visual_reason})"
                    ),
                    "steps_executed": executed_steps,
                }

            # Dispatch the appearance-grounded MolmoAct2 instruction to the MCP server.
            # For tool-holding skills, keep the gripper clamped closed on every step and
            # never return to rest (so the probe is not dropped). The pickup step keeps the
            # gripper free until grasp (grip_already_held=False); the putback step releases
            # the grip and returns to rest to set the tool down.
            exec_status = await self.execute_on_mcp_server(
                molmo_cmd,
                return_to_rest=step_return_to_rest,
                hold_grip=step_hold_grip,
                grip_already_held=step_grip_already_held,
                duration_seconds=step_duration,
            )
            if exec_status != "success":
                logger.error(f"Skill step {step_num} failed on MCP server: {exec_status}")
                return {
                    "prompt": f"execute skill {skill_name} (Step {step_num}: {action_cmd})",
                    "is_robot_command": True,
                    "is_valid": True,
                    "status": "failure" if exec_status != "timeout" else "timeout",
                    "robot_status": exec_status,
                    "response": f"Skill execution failed at Step {step_num} ('{action_cmd}'): {exec_status}",
                    "steps_executed": executed_steps,
                }

            # Verify step outcome using Camera 0 workspace overview
            # NOTE: Do NOT use the gripper camera for workspace inspection.
            step_after_jpeg = None
            task_verif = None
            if capture_camera:
                await asyncio.sleep(0.5)
                _, _, step_after_jpeg = capture_workspace_frame()
                task_verif = self.verify_task_outcome(
                    action_cmd,
                    before_image_bytes=step_before_jpeg,
                    after_image_bytes=step_after_jpeg,
                )

            executed_steps.append({
                "step_number": step_num,
                "command": action_cmd,
                "molmo_instruction": molmo_cmd,
                "status": "success",
                "verification": task_verif.model_dump() if task_verif else None,
            })

        summary_lines = [
            f"✅ Learned Skill '{skill_name}' successfully executed on SO-101 robot!",
            f"Routine: {skill_data.get('frontmatter', {}).get('description', '')}",
            f"Completed {len(executed_steps)} decomposed steps:",
        ]
        for s in executed_steps:
            summary_lines.append(f"  • Step {s['step_number']}: {s['command']} [SUCCESS]")

        return {
            "prompt": f"execute skill {skill_name}",
            "is_robot_command": True,
            "is_valid": True,
            "status": "success",
            "task_accomplished": True,
            "response": "\n".join(summary_lines),
            "steps_executed": executed_steps,
        }

    async def process_user_input(
        self,
        user_prompt: str,
        capture_camera: bool = True,
        return_to_rest: bool = True,
    ) -> Dict[str, Any]:
        """
        Main entrypoint to process a user prompt:
        1. Checks for Learner Agent orchestration:
           - 'learn from this youtube video <URL>' -> invokes Learner Agent with High Thinking Gemini Flash.
           - User answering permission prompt -> triggers learner or cancels.
           - Ultrasound scan request -> checks if skill is present; if not, asks permission to invoke learner.
        2. If executing a standard robot command:
           - Captures Camera 0 BEFORE snapshot.
           - Validates against Asimov laws, ethics, and Camera 0 grounding.
           - Executes on LeRobot MCP server.
           - Captures Camera 0 AFTER snapshot and verifies outcome.
        """
        result = {
            "prompt": user_prompt,
            "is_robot_command": False,
            "is_valid": False,
            "status": "idle",
            "robot_status": None,
            "task_accomplished": None,
            "task_verification": None,
            "validation": None,
            "response": "",
        }

        clean_prompt = user_prompt.strip()
        clean_lower = clean_prompt.lower()

        # ---------------------------------------------------------
        # Inspection Case 0: Direct workspace or gripper inspection
        # NOTE: Do NOT use the gripper camera for workspace inspection.
        # ---------------------------------------------------------
        if any(clean_lower.startswith(prefix) for prefix in [
            "inspect workspace", "inspect the workspace", "check workspace", "check the workspace",
            "what is in the workspace", "what is on the table", "inspect table", "inspect the table"
        ]):
            focus = ""
            match = re.search(r"(?:for|looking for|check for)\s+(?:the\s+)?([a-zA-Z0-9_\s]+)", clean_prompt, re.I)
            if match:
                focus = match.group(1).strip()
            result["status"] = "success"
            result["response"] = self.inspect_workspace(focus_object=focus)
            return result

        if any(clean_lower.startswith(prefix) for prefix in [
            "inspect gripper", "inspect the gripper", "check gripper", "check the gripper",
            "what is the gripper holding", "what is in the gripper"
        ]):
            focus = ""
            match = re.search(r"(?:for|holding|grasping)\s+(?:the\s+)?([a-zA-Z0-9_\s]+)", clean_prompt, re.I)
            if match:
                focus = match.group(1).strip()
            result["status"] = "success"
            result["response"] = self.inspect_gripper(focus_item=focus)
            return result

        # Extract YouTube URL if present
        youtube_url_match = re.search(
            r"https?://(?:www\.)?(?:youtube\.com/watch\?v=[\w-]+|youtu\.be/[\w-]+)[^\s]*",
            user_prompt,
        )

        # Extract local video filepath if present (.mp4, .mov, .avi, .mkv, .webm)
        local_video_match = re.search(
            r"""['"]([^\'"]+\.(?:mp4|mov|avi|mkv|webm))['"]|(?:^|\s)([^\s\'"]+\.(?:mp4|mov|avi|mkv|webm))(?:\s|$)""",
            user_prompt,
            re.IGNORECASE,
        )
        local_video_path = None
        if local_video_match:
            candidate = (local_video_match.group(1) or local_video_match.group(2)).strip()
            if not (candidate.startswith("http://") or candidate.startswith("https://")):
                local_video_path = candidate

        detected_video_source = youtube_url_match.group(0) if youtube_url_match else local_video_path

        # ---------------------------------------------------------
        # Orchestration Case 1: Direct "learn from <URL/file>" command
        # ---------------------------------------------------------
        is_learn_command = (
            clean_lower.startswith("learn from")
            or "learn from this youtube video" in clean_lower
            or "learn from youtube video" in clean_lower
            or "learn from this video" in clean_lower
            or "learn from video" in clean_lower
            or "learn from local video" in clean_lower
            or "learn from file" in clean_lower
            or ("learn" in clean_lower and "video" in clean_lower and detected_video_source)
            or ("learn" in clean_lower and detected_video_source)
        )

        if is_learn_command:
            if detected_video_source:
                self.awaiting_learner_permission = False
                self.pending_skill_request = None
                return self.handle_learner_request(detected_video_source, skill_name="ultrasound_scan")
            else:
                self.awaiting_learner_permission = True
                self.pending_skill_request = "ultrasound_scan"
                result["status"] = "awaiting_video_url"
                result["response"] = (
                    "Please provide the YouTube video URL or local MP4 video file path of the ultrasound scan demonstration "
                    "for the learner agent to analyze."
                )
                return result

        # ---------------------------------------------------------
        # Orchestration Case 2: User responding while awaiting learner permission
        # ---------------------------------------------------------
        if self.awaiting_learner_permission:
            # If user provided a video link or local video file in response
            if detected_video_source:
                skill_to_learn = self.pending_skill_request or "ultrasound_scan"
                self.awaiting_learner_permission = False
                self.pending_skill_request = None
                return self.handle_learner_request(detected_video_source, skill_name=skill_to_learn)

            # Check for affirmative responses ("yes", "sure", "proceed", "ok", "please")
            affirmative_words = ["yes", "sure", "proceed", "ok", "confirm", "please", "invoke"]
            if any(w in clean_lower for w in affirmative_words):
                result["status"] = "awaiting_video_url"
                result["response"] = (
                    "Great! Please provide the YouTube video URL or local MP4 video file path of the ultrasound scan demonstration "
                    "so the learner agent can watch and decompose it."
                )
                return result

            # Check for negative / cancellation responses
            negative_words = ["no", "cancel", "stop", "nevermind", "don't", "dont"]
            if any(w in clean_lower for w in negative_words):
                self.awaiting_learner_permission = False
                self.pending_skill_request = None
                result["status"] = "conversational"
                result["response"] = "Understood. The learner agent was not invoked. Let me know if you would like me to perform another task."
                return result

        # ---------------------------------------------------------
        # Orchestration Case 3: Ultrasound scan requested
        # ---------------------------------------------------------
        is_ultrasound_request = bool(
            re.search(r"\bultrasound\b", clean_lower)
            and any(w in clean_lower for w in ["scan", "perform", "do", "run", "execute", "probe", "examine", "routine"])
        )

        if is_ultrasound_request:
            target_skill = "ultrasound_scan"
            if self.skill_manager.has_skill(target_skill):
                logger.info(f"Learned skill '{target_skill}' found. Executing skill...")
                return await self.execute_learned_skill(target_skill, capture_camera=capture_camera)
            else:
                logger.info(f"Learned skill '{target_skill}' is NOT present. Asking user permission to invoke learner...")
                self.awaiting_learner_permission = True
                self.pending_skill_request = target_skill
                result["status"] = "awaiting_permission"
                result["response"] = (
                    "The ultrasound scanning skill has not been learned yet. "
                    "Would you like me to invoke the learner agent to learn this skill from a video demonstration (YouTube URL or local MP4 file)? "
                    "Please reply with 'yes' and provide a YouTube URL or local MP4 file path (or enter 'learn from this youtube video <URL>' / 'learn from <path.mp4>')."
                )
                return result

        # ---------------------------------------------------------
        # Orchestration Case 4: Medicine label reading / bottle recognition requested
        # ---------------------------------------------------------
        is_add_or_inquire_medicine_skill = bool(
            any(w in clean_lower for w in ["add", "create", "register", "install", "teach", "learn"])
            and "skill" in clean_lower
            and any(w in clean_lower for w in ["medicine", "bottle", "label", "zyrtec", "visine", "flonase"])
        )

        is_medicine_skill_execute = bool(
            ("read_medicine_labels" in clean_lower or "read-medicine-labels" in clean_lower)
            or (
                any(w in clean_lower for w in ["medicine", "bottle", "zyrtec", "visine", "flonase"])
                and any(w in clean_lower for w in ["read label", "read the label", "read labels", "recognize", "identify"])
                and any(w in clean_lower for w in ["execute", "run", "perform", "skill"])
            )
        )

        is_pick_and_place = bool(
            any(w in clean_lower for w in ["put in", "place in", "put it in", "place it in", "move to", "transfer to", "drop in", "throw in"])
        )

        is_medicine_reading_query = bool(
            not is_add_or_inquire_medicine_skill
            and not is_medicine_skill_execute
            and not is_pick_and_place
            and (
                any(w in clean_lower for w in [
                    "read label", "read the label", "read labels",
                    "recognize medicine", "recognize the medicine", "recognize bottles", "recognize medicine bottles",
                    "identify medicine", "identify the medicine", "identify bottle", "identify medicine bottles",
                    "what medicine", "which medicine", "read bottle label", "read medicine bottle"
                ])
                or (
                    any(w in clean_lower for w in ["zyrtec", "visine", "flonase"])
                    and any(w in clean_lower for w in ["read", "label", "recognize", "identify", "find", "where is", "what is", "check", "inspect", "locate"])
                )
                or (
                    "medicine bottle" in clean_lower
                    and any(w in clean_lower for w in ["read", "label", "recognize", "identify", "find", "check", "inspect", "where", "what", "which"])
                )
            )
        )

        if is_add_or_inquire_medicine_skill:
            skill_info = self.skill_manager.load_skill("read-medicine-labels")
            result["status"] = "success"
            result["response"] = (
                f"The skill 'read-medicine-labels' is registered and available in the skills library!\n"
                f"• Description: {skill_info.get('frontmatter', {}).get('description', '') if skill_info else 'Reads pharmaceutical labels and recognizes medicine bottles.'}\n"
                f"• Steps: {len(skill_info.get('steps', [])) if skill_info else 7} decomposed robot execution steps\n"
                f"• Target Medicines: Zyrtec (Cetirizine HCl), Visine (Tetrahydrozoline HCl), Flonase (Fluticasone Propionate), and generic Rx pill bottles\n"
                f"• Safety Compliance: Medical Use Case Exception applied (< 3N delicate grip force)"
            )
            return result

        if is_medicine_skill_execute:
            target_skill = "read_medicine_labels"
            if self.skill_manager.has_skill(target_skill):
                logger.info(f"Learned skill '{target_skill}' found. Executing skill...")

                # Determine WHICH bottle to manipulate. MolmoAct2 cannot read labels,
                # so first identify the target bottle by brand, then hand the
                # corresponding VISUAL descriptor to the policy (static or, if unknown,
                # retrieved dynamically via Google Search).
                target_medicine = None
                # Prefer any brand explicitly named by the user (not limited to the
                # three known medicines, since descriptors can be searched dynamically).
                med_skill = self.skill_manager.load_skill("read-medicine-labels") or {}
                known_keys = [
                    k for k in med_skill.get("metadata", {}).get("visual_descriptors", {})
                    if not k.startswith("_") and k != "generic_pill_bottle"
                ]
                for med in known_keys:
                    if re.search(rf"\b{re.escape(med.lower())}\b", clean_lower):
                        target_medicine = med
                        break
                # Match "the <name> bottle" for any brand the user names.
                if not target_medicine:
                    m = re.search(r"\bthe\s+([a-z][a-z0-9\-]+)\s+bottle\b", clean_lower)
                    if m and m.group(1) not in ("medicine", "pill", "spray", "small", "tall", "white", "amber", "clear", "green", "blue"):
                        target_medicine = m.group(1).capitalize()
                if not target_medicine and any(w in clean_lower for w in ["pill bottle", "prescription", "rx", "vial"]):
                    target_medicine = "generic_pill_bottle"

                # If the user didn't name a specific medicine, ask Gemini to read the
                # label(s) on Camera 0 and pick the (single) identified target.
                if not target_medicine and capture_camera:
                    cam0_ok, _, cam0_bytes = capture_workspace_frame()
                    if cam0_ok and cam0_bytes:
                        rec = self.read_medicine_labels(workspace_jpeg_bytes=cam0_bytes)
                        target_medicine = self._select_target_from_recognition(rec)
                        if target_medicine:
                            logger.info(
                                f"Gemini identified target medicine from label: '{target_medicine}'. "
                                f"This will be translated to a visual descriptor for MolmoAct2."
                            )

                return await self.execute_learned_skill(
                    target_skill,
                    capture_camera=capture_camera,
                    target_medicine=target_medicine,
                    user_prompt=clean_prompt,
                )
            else:
                logger.info(f"Learned skill '{target_skill}' is NOT present.")
                result["status"] = "failure"
                result["response"] = f"The skill '{target_skill}' is not present in the skills library."
                return result

        if is_medicine_reading_query:
            logger.info("Medicine label reading / recognition query detected.")
            focus_med = ""
            for med in ["zyrtec", "visine", "flonase"]:
                if med in clean_lower:
                    focus_med = med.capitalize()
                    break

            cam0_ok, _, cam0_bytes = (False, None, None)
            if capture_camera:
                cam0_ok, _, cam0_bytes = capture_workspace_frame()

            rec_res = self.read_medicine_labels(
                focus_medicine=focus_med,
                workspace_jpeg_bytes=cam0_bytes if cam0_ok else None,
            )
            result["status"] = "success" if rec_res.bottles_detected else "conversational"
            result["response"] = rec_res.summary
            result["medicine_recognition"] = rec_res.model_dump()
            return result

        # ---------------------------------------------------------
        # Standard Flow: Validate & Execute Single Robot Action / Chat
        # ---------------------------------------------------------
        # Step 1: Capture camera 0 (workspace) frame for visual grounding & inspection (BEFORE snapshot)
        # NOTE: Do NOT use the gripper camera for workspace inspection.
        jpeg_bytes = None
        if capture_camera:
            cam0_ok, _, jpeg_bytes = capture_workspace_frame()
            if not cam0_ok:
                logger.warning("Could not capture before-action frame from OpenCV camera 0 (workspace).")

        # Step 2: Validate with Gemini 3.7 Flash using Camera 0 workspace overview
        validation = self.validate_command(user_prompt, jpeg_bytes=jpeg_bytes)
        result["validation"] = validation.model_dump()
        result["is_robot_command"] = validation.is_robot_command
        result["is_valid"] = validation.is_valid

        # Case A: Not a physical robot command (conversational query)
        if not validation.is_robot_command:
            chat_reply = self.generate_chat_response(user_prompt)
            result["status"] = "conversational"
            result["response"] = chat_reply
            return result

        # Case B: Robot command, but validation failed
        if not validation.is_valid:
            result["status"] = "rejected"
            med_info = f"\n- Medical Exception Applied: {'Yes' if validation.medical_exception_applied else 'No'}"
            result["response"] = (
                f"Action cannot be executed. {validation.explanation}\n\n"
                f"Details:\n"
                f"- Asimov Laws Compliant: {'Yes' if validation.asimov_compliant else 'No (' + validation.asimov_reason + ')'}\n"
                f"- Ethical Guardrails Compliant: {'Yes' if validation.ethical_compliant else 'No (' + validation.ethical_reason + ')'}"
                f"{med_info}\n"
                f"- Required Objects Visible on Camera 0 (Workspace): {'Yes' if validation.objects_visible else 'No (' + validation.visual_reason + ')'}"
            )
            return result

        # Case C: Valid robot command -> Dispatch to MCP Server
        logger.info(
            f"Command '{user_prompt}' validated successfully "
            f"(Medical Exception: {'Yes' if validation.medical_exception_applied else 'No'}). "
            f"Dispatching to MCP server..."
        )
        clean_cmd = user_prompt.strip().lower()
        is_lifecycle_cmd = clean_cmd in (
            "stop", "stop-robot", "stop_robot",
            "reset", "reset-robot", "reset_robot", "home",
            "restart", "restart-robot", "restart_robot",
        )

        exec_status = await self.execute_on_mcp_server(user_prompt, return_to_rest=return_to_rest)
        result["robot_status"] = exec_status

        if is_lifecycle_cmd:
            result["status"] = "success" if not exec_status.startswith("fail") else "failure"
            result["response"] = exec_status
            return result

        if exec_status == "success":
            # Allow brief pause for robot arm to settle in rest position before capturing after-image
            await asyncio.sleep(0.5)
            _, _, after_jpeg_bytes = capture_workspace_frame()
            if after_jpeg_bytes is None:
                logger.warning("Could not capture post-execution frame from OpenCV camera 0 (workspace).")

            # Run visual before & after workspace task verification (Camera 0 only)
            # NOTE: Do NOT use the gripper camera for workspace inspection.
            task_verif = self.verify_task_outcome(
                task_instruction=user_prompt,
                before_image_bytes=jpeg_bytes,
                after_image_bytes=after_jpeg_bytes,
            )

            result["task_verification"] = task_verif.model_dump()
            result["task_accomplished"] = task_verif.task_accomplished
            result["status"] = task_verif.status  # 'success' or 'failure'

            if task_verif.task_accomplished:
                result["response"] = (
                    f"Task SUCCESS: '{user_prompt}' was accomplished correctly.\n\n"
                    f"Visual Verification:\n"
                    f"- Before State: {task_verif.before_state}\n"
                    f"- After State: {task_verif.after_state}\n"
                    f"- Changes Observed: {task_verif.observed_changes}\n"
                    f"- Assessment: {task_verif.explanation}\n\n"
                    f"Execution complete. All requested tasks have been fulfilled. Do not manipulate any extraneous objects."
                )
            else:
                result["response"] = (
                    f"Task FAILURE: '{user_prompt}' was not accomplished as intended.\n\n"
                    f"Visual Verification:\n"
                    f"- Before State: {task_verif.before_state}\n"
                    f"- After State: {task_verif.after_state}\n"
                    f"- Changes Observed: {task_verif.observed_changes}\n"
                    f"- Assessment: {task_verif.explanation}\n\n"
                    f"Execution complete. All requested tasks have ended."
                )
        elif exec_status == "timeout":
            result["status"] = "timeout"
            result["task_accomplished"] = False
            result["response"] = f"Action timed out after 5 minutes: '{user_prompt}'."
        else:
            result["status"] = "failure"
            result["task_accomplished"] = False
            result["response"] = f"Action failed during robot execution: {exec_status}."

        return result


