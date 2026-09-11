"""
Learner Agent for LeRobot.
Powered by the latest Google Gemini Flash model with High Thinking settings.

Responsibilities:
1. Watches YouTube video of a human performing an ultrasound scan.
2. Describes the movement of the ultrasound probe handled by the human.
3. Decomposes the movement into a sequence of steps that can be performed by the SO-101 robot arm.
4. Generates an ADK-compliant skill (SKILL.md + skill.json) for the Main Agent to execute.
"""

import os
import sys
import json
import re
import logging
from typing import Optional, Dict, Any, List
from pathlib import Path
from pydantic import BaseModel, Field

os.environ["GOOGLE_CLOUD_PROJECT"] = "gm-nasa-356116"
os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from google import genai
from google.genai import types

from skill_manager import SkillManager

logger = logging.getLogger("learner_agent")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


class ProbeMovementDescription(BaseModel):
    summary: str = Field(
        description="Comprehensive summary of how the human operator handles and moves the ultrasound probe."
    )
    initial_contact: str = Field(
        description="Description of the initial probe placement on the patient (e.g. acoustic gel contact at the wrist)."
    )
    probe_trajectory: str = Field(
        description="Description of the linear or curved trajectory along the body (e.g. sweeping along the forearm from wrist to elbow)."
    )
    probe_orientations_and_rotations: str = Field(
        description="Description of probe rotations, tilt angles, fanning, or angulation (e.g. 10 degrees clockwise/right, neutral, 10 degrees counter-clockwise/left)."
    )
    probe_lift_or_return: str = Field(
        description="Description of how the probe returns or resets position (e.g. sweeping back to the wrist or lifting off gently)."
    )
    safety_and_pressure_notes: str = Field(
        description="Clinical and safety notes regarding gentle skin contact pressure, acoustic coupling, and patient comfort."
    )


class RobotStep(BaseModel):
    step_number: int = Field(description="Sequential step number starting from 1.")
    action_command: str = Field(
        description=(
            "A SINGLE, SHORT robot command in PLAIN EVERYDAY LANGUAGE that the MolmoAct2 "
            "vision-language-action policy can understand. MolmoAct2 does NOT understand "
            "clinical/anatomical terms. STRICT RULES: "
            "(1) The robot HOLDS the ultrasound probe. Always refer to moving 'the probe'. "
            "(2) Use only common words for locations: e.g. 'inner side of the forearm', "
            "'near the wrist', 'toward the elbow', 'thumb side', 'little-finger side', "
            "'front of the wrist'. "
            "(3) FORBIDDEN terms (never use): volar, dorsal, distal, proximal, radial, ulnar, "
            "medial, lateral, pisiform, scaphoid, carpal tunnel, Guyon, flexor, retinaculum, "
            "median nerve, wrist crease, anatomical, transverse, longitudinal. "
            "(4) One action per step, under 30 words. "
            "Examples: 'Lower the probe onto the inner side of the forearm near the wrist', "
            "'Slide the probe up the middle of the forearm toward the elbow', "
            "'Tilt the probe slightly toward the elbow', "
            "'Slide the probe across the wrist from the thumb side to the little-finger side'."
        )
    )
    description: str = Field(
        description="Detailed clinical explanation of what the robot does during this step (documentation only; NOT sent to the robot)."
    )
    target_landmarks: List[str] = Field(
        default_factory=list,
        description="Physical objects and body landmarks in plain words relevant to this step (e.g. ['probe', 'wrist', 'elbow', 'arm']).",
    )
    expected_outcome: str = Field(description="Observable visual outcome after completing this step.")
    estimated_duration_seconds: float = Field(
        default=15.0, description="Estimated duration in seconds for this step execution."
    )


class DecomposedUltrasoundScan(BaseModel):
    skill_name: str = Field(
        default="ultrasound_scan",
        description="Unique identifier name for this skill (lowercase, alphanumeric with underscores).",
    )
    title: str = Field(description="Human-readable title of the learned skill.")
    description: str = Field(description="High-level description of what this robotic skill accomplishes.")
    probe_movement: ProbeMovementDescription = Field(
        description="Detailed breakdown of the human probe movement observed in the video."
    )
    steps: List[RobotStep] = Field(
        description="Ordered sequence of discrete robot actions decomposing the ultrasound scan."
    )
    required_objects: List[str] = Field(
        default_factory=lambda: ["ultrasound probe", "arm"],
        description="List of physical objects and landmarks (in plain words) required to be visible on camera 0 (e.g. 'ultrasound probe', 'arm').",
    )
    safety_precautions: List[str] = Field(
        default_factory=list,
        description="Key safety guardrails (Asimov Law 1 compliance, gentle contact pressure).",
    )


LEARNER_SYSTEM_INSTRUCTION = """
You are an expert Roboticist and Clinical Ultrasound Specialist.
Your task is to watch a video of a human operator performing an ultrasound examination (such as on a patient's arm or limb), analyze the probe handling, and decompose the movement into a safe, reliable sequence of physical commands for an autonomous SO-101 robotic arm running a MolmoAct2 policy.

CRITICAL — TWO DIFFERENT AUDIENCES:
- The `probe_movement` analysis and each step's `description` are DOCUMENTATION for humans: keep the full clinical/anatomical detail there.
- Each step's `action_command` is sent DIRECTLY to the MolmoAct2 robot policy, which does NOT understand clinical or anatomical terms and grounds only on visual appearance and common language.

STRICT RULES FOR EVERY `action_command`:
1. The robot HOLDS the ultrasound probe and moves it along the arm. Always say "the probe" (never "the transducer"). The robot picks up and holds the probe automatically before the scan and puts it back after — your steps only need to move the probe.
2. Use ONLY plain, everyday words. Translate anatomy to common locations, for example:
   - volar/palmar/anterior forearm -> "inner side of the forearm"
   - dorsal/posterior forearm -> "back of the forearm"
   - distal (near wrist) -> "near the wrist";  proximal (near elbow) -> "toward the elbow"
   - radial side -> "thumb side";  ulnar side -> "little-finger side"
   - wrist crease / carpal tunnel -> "front of the wrist"
   - "rotate 10 degrees clockwise/counter-clockwise" -> "tilt the probe slightly"
3. FORBIDDEN in action_command (never use): volar, dorsal, palmar, distal, proximal, radial, ulnar, medial, lateral, anterior, posterior, pisiform, scaphoid, hamate, carpal tunnel, Guyon, flexor, extensor, retinaculum, tendon, median nerve, ulnar nerve, wrist crease, transverse, longitudinal, anisotropy, fascial, transducer, acoustic.
4. One action per step, a single short sentence under 30 words.
5. Do NOT include a pick-up or put-down step for the probe — that is handled automatically. Your steps should only describe moving the probe over the arm.

EXAMPLE decomposition (action_command values only):
  * Step 1: "Lower the probe onto the inner side of the forearm near the wrist"
  * Step 2: "Slide the probe across the wrist from the thumb side to the little-finger side"
  * Step 3: "Slide the probe up the middle of the forearm toward the elbow"
  * Step 4: "Tilt the probe slightly toward the elbow"
  * Step 5: "Slide the probe back to the forearm near the wrist and lift it straight up off the arm"

Prioritize Patient Safety (Asimov's First Law): never apply excessive downward force; maintain constant gentle contact; stop immediately if unexpected resistance is encountered.

Output must conform strictly to the specified JSON schema.
"""


class LearnerAgent:
    """
    Learner Agent that analyzes ultrasound videos with Gemini Flash (High Thinking)
    and authors reusable ADK skills for the Main Agent.
    """

    def __init__(
        self,
        project_id: str = "gm-nasa-356116",
        location: str = "global",
        model_name: Optional[str] = None,
        skills_dir: Optional[Path] = None,
    ):
        self.project_id = project_id
        self.location = location
        # Default to gemini-3.8-flash, with fallback to gemini-3.7-flash
        self.model_name = model_name or os.environ.get("LEARNER_MODEL_NAME", "gemini-3.8-flash")
        self.fallback_model = "gemini-3.7-flash"
        self.skill_manager = SkillManager(skills_dir=skills_dir)

        self.client = genai.Client(vertexai=True, project=self.project_id, location=self.location)
        logger.info(
            f"Initialized LearnerAgent with model {self.model_name} (fallback: {self.fallback_model}), "
            f"high thinking settings, project {self.project_id} ({self.location})"
        )

    def _call_gemini_with_high_thinking(
        self,
        contents: List[Any],
        schema: Any,
        system_instruction: str,
    ) -> str:
        """
        Executes generate_content using ThinkingLevel.HIGH with automatic model fallback.
        """
        thinking_cfg = types.ThinkingConfig(thinking_level=types.ThinkingLevel.HIGH)
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=schema,
            thinking_config=thinking_cfg,
        )

        for attempt_model in [self.model_name, self.fallback_model]:
            try:
                logger.info(f"Calling Gemini ({attempt_model}) with High Thinking settings...")
                response = self.client.models.generate_content(
                    model=attempt_model,
                    contents=contents,
                    config=config,
                )
                if response.text:
                    logger.info(f"Successfully received response from {attempt_model}")
                    return response.text
            except Exception as e:
                logger.warning(f"Generation attempt with {attempt_model} failed: {e}")
                if attempt_model == self.fallback_model:
                    raise e
        raise RuntimeError("All Gemini model attempts failed.")

    def analyze_and_decompose_video(
        self,
        video_source: str,
        task_hint: str = "ultrasound scan of an arm",
    ) -> DecomposedUltrasoundScan:
        """
        Analyzes a video (YouTube URL or local path) of an ultrasound scan and decomposes it into robot steps.

        Args:
            video_source: YouTube URL (e.g. 'https://www.youtube.com/watch?v=...') or local video filepath.
            task_hint: Contextual hint describing the target procedure.

        Returns:
            DecomposedUltrasoundScan containing probe description and discrete robot steps.
        """
        contents = []

        # Check if video_source is a URL (e.g. YouTube)
        is_url = video_source.startswith("http://") or video_source.startswith("https://")
        if is_url:
            logger.info(f"Adding YouTube video URI part: {video_source}")
            video_part = types.Part.from_uri(
                file_uri=video_source,
                mime_type="video/mp4",
            )
            contents.append(video_part)
        else:
            # Check if local file exists
            local_path = Path(video_source).expanduser().resolve()
            if local_path.exists() and local_path.is_file():
                logger.info(f"Reading local video file: {local_path} ({local_path.stat().st_size} bytes)")
                video_bytes = local_path.read_bytes()
                ext = local_path.suffix.lower()
                mime_map = {
                    ".mp4": "video/mp4",
                    ".m4v": "video/mp4",
                    ".mov": "video/quicktime",
                    ".avi": "video/x-msvideo",
                    ".webm": "video/webm",
                    ".mkv": "video/x-matroska",
                }
                mime = mime_map.get(ext, "video/mp4")
                contents.append(types.Part.from_bytes(data=video_bytes, mime_type=mime))
            else:
                raise FileNotFoundError(
                    f"Local video file not found at: '{video_source}' (resolved: '{local_path}'). "
                    f"Please provide a valid local video file path or YouTube URL."
                )

        user_prompt = f"""
Please watch this demonstration video of a human performing an {task_hint}.
Carefully analyze the movement of the ultrasound probe handled by the human:
1. Describe the probe movement in detail: initial placement, trajectory along the arm, angulation/rotations, and return motion.
2. Decompose the movement into a concrete sequence of steps that can be performed by the SO-101 robotic manipulator arm.
   For example:
   - Step 1: move the probe from the wrist to the elbow of the arm
   - Step 2: rotate it 10 degrees to the right, then back, then 10 to the left
   - Step 3: move it back to the wrist
3. Specify the physical landmarks (e.g. wrist, forearm, elbow) and required objects.
4. Include essential safety precautions ensuring zero harm to the patient.
"""
        contents.append(types.Part.from_text(text=user_prompt))

        raw_json = self._call_gemini_with_high_thinking(
            contents=contents,
            schema=DecomposedUltrasoundScan,
            system_instruction=LEARNER_SYSTEM_INSTRUCTION,
        )

        data = json.loads(raw_json)
        decomposed = DecomposedUltrasoundScan.model_validate(data)
        return decomposed

    def generate_skill_markdown(
        self,
        decomposed: DecomposedUltrasoundScan,
        source_url: str = "",
        source_video: str = "",
    ) -> str:
        """
        Generates markdown documentation for SKILL.md conforming to the ADK Agent Skills standard.
        """
        # Support both source_video and legacy source_url parameter names
        source = source_video or source_url or "Unknown"

        steps_md = []
        for step in decomposed.steps:
            landmarks_str = ", ".join(step.target_landmarks) if step.target_landmarks else "None"
            steps_md.append(
                f"### Step {step.step_number}: `{step.action_command}`\n"
                f"- **Description**: {step.description}\n"
                f"- **Landmarks / Objects**: {landmarks_str}\n"
                f"- **Expected Outcome**: {step.expected_outcome}\n"
                f"- **Estimated Duration**: {step.estimated_duration_seconds:.1f}s\n"
            )
        steps_section = "\n".join(steps_md)

        precautions_md = "\n".join([f"- {p}" for p in decomposed.safety_precautions])
        required_objs_md = ", ".join([f"`{o}`" for o in decomposed.required_objects])

        is_url = source.startswith("http://") or source.startswith("https://")
        source_line = f"[{source}]({source}) (YouTube/Web)" if is_url else f"`{source}` (Local Video File)"

        md = f"""# {decomposed.title}

{decomposed.description}

## Source Demonstration
- **Video Source**: {source_line}
- **Learned By**: Learner Agent (Gemini Flash with High Thinking)

## Human Probe Movement Analysis
- **Overall Motion Summary**: {decomposed.probe_movement.summary}
- **Initial Placement**: {decomposed.probe_movement.initial_contact}
- **Scanning Trajectory**: {decomposed.probe_movement.probe_trajectory}
- **Rotations & Angulations**: {decomposed.probe_movement.probe_orientations_and_rotations}
- **Return / Retraction**: {decomposed.probe_movement.probe_lift_or_return}
- **Clinical & Pressure Notes**: {decomposed.probe_movement.safety_and_pressure_notes}

## Prerequisites & Camera 0 Visual Grounding
The following objects and landmarks must be clearly detected in Camera 0 before execution:
{required_objs_md}

## Decomposed Robot Execution Sequence
{steps_section}

## Safety Guardrails & Compliance
{precautions_md}
- Strict compliance with Asimov's First Law of Robotics (prevent injury to human subject).
- Continuous visual feedback monitoring via Camera 0.
"""
        return md

    def learn_from_video(
        self,
        video_source: str,
        skill_name: str = "ultrasound_scan",
    ) -> Dict[str, Any]:
        """
        Main end-to-end learning method accepting either a YouTube URL or a local MP4 video file:
        1. Analyzes the video demonstration using Gemini Flash with High Thinking.
        2. Describes the probe motion in clinical detail.
        3. Decomposes into discrete robot steps for the SO-101 manipulator.
        4. Writes the skill (SKILL.md and skill.json) via SkillManager conforming to ADK Agent Skills standard.
        5. Returns structured learning results.
        """
        is_url = video_source.startswith("http://") or video_source.startswith("https://")
        source_type = "url" if is_url else "local_video"
        logger.info(f"Starting learning workflow for {source_type}: {video_source}")

        decomposed = self.analyze_and_decompose_video(
            video_source=video_source,
            task_hint="ultrasound scan of a human arm",
        )
        decomposed.skill_name = skill_name

        # Generate markdown instructions
        instructions = self.generate_skill_markdown(decomposed, source_video=video_source)

        # Prepare structured steps
        steps_data = [step.model_dump() for step in decomposed.steps]
        metadata = {
            "source": video_source,
            "source_type": source_type,
            "source_url": video_source if is_url else "",
            "local_path": video_source if not is_url else "",
            "probe_movement": decomposed.probe_movement.model_dump(),
            "required_objects": decomposed.required_objects,
            "safety_precautions": decomposed.safety_precautions,
            "model": self.model_name,
            "thinking_level": "HIGH",
        }

        # Runtime execution config: the robot HOLDS the ultrasound probe throughout the
        # scan. It automatically picks up and holds the probe before the first step (if not
        # already holding it) and puts it back after the last step. The grip is clamped
        # closed on grasp so the probe is never dropped between steps. Step commands are in
        # plain everyday language for MolmoAct2.
        execution = {
            "hold_grip": True,
            "requires_tool": "ultrasound probe",
            "tool_descriptor": "the probe",
            "auto_pickup": True,
            "auto_putback": True,
            "pickup_command": "Pick up and hold the probe.",
            "putback_command": "Put the probe back down on the table and let go of it.",
            "tool_check_item": "the probe",
            "hold_grip_note": (
                "The robot holds the ultrasound probe throughout ALL scan steps. It auto-picks up "
                "the probe first (if not already holding it) and auto-puts it back at the end. The "
                "gripper is clamped closed on grasp so the probe is never dropped between steps. "
                "Step commands are in plain everyday language for MolmoAct2 (no clinical terms)."
            ),
        }

        # Save skill to skills directory
        skill_dir = self.skill_manager.save_skill(
            skill_name=skill_name,
            description=decomposed.description,
            instructions=instructions,
            steps=steps_data,
            metadata=metadata,
            execution=execution,
        )

        logger.info(f"Successfully learned skill '{skill_name}' from {source_type} and saved to {skill_dir}")

        return {
            "success": True,
            "skill_name": skill_name,
            "title": decomposed.title,
            "description": decomposed.description,
            "probe_movement": decomposed.probe_movement.model_dump(),
            "steps": steps_data,
            "skill_dir": str(skill_dir),
            "step_count": len(steps_data),
            "source": video_source,
            "source_type": source_type,
        }

    def learn_from_youtube_video(
        self,
        youtube_url: str,
        skill_name: str = "ultrasound_scan",
    ) -> Dict[str, Any]:
        """Backwards-compatible convenience wrapper for YouTube URLs."""
        return self.learn_from_video(video_source=youtube_url, skill_name=skill_name)

    def learn_from_local_video(
        self,
        video_path: str,
        skill_name: str = "ultrasound_scan",
    ) -> Dict[str, Any]:
        """Convenience wrapper for local MP4/video files."""
        return self.learn_from_video(video_source=video_path, skill_name=skill_name)

