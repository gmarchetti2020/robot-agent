# Walkthrough: Learner Agent Implementation & Video-to-Skill Decomposition

We have successfully implemented the **Learner Agent Architecture** specified in [`learner spec.md`](file:///Users/gimarchetti/dev/lerobot/learner%20spec.md). The system decomposes video demonstrations into structured, discrete, and safety-guardrailed robot actions saved as persistent **Google ADK Skills** (`SKILL.md` + `skill.json`), orchestrating seamlessly with the primary robot control agent.

---

## Architecture Overview

```mermaid
flowchart TD
    User([User / Clinician])
    MainAgent["Main Robot Agent<br/>(gemini-3.7-flash)"]
    SkillMgr["SkillManager<br/>(skills/ & google.adk.skills)"]
    Learner["Learner Agent<br/>(gemini-3.8-flash High Thinking)"]
    YouTube["YouTube / Video Feed<br/>(Clinical Ultrasound)"]
    MCP["Robot MCP Client / Physical Arm"]

    User -->|"perform ultrasound scan"| MainAgent
    MainAgent -->|"check_skill_availability"| SkillMgr

    alt Skill Available
        SkillMgr -->|Loads SKILL.md / skill.json| MainAgent
        MainAgent -->|"Executes Steps (Camera 0 Grounded)"| MCP
    else Skill Absent
        MainAgent -->|"Prompts: 'Learned skill not present. Invoke learner?'"| User
        User -->|"Yes, learn from URL"| MainAgent
        MainAgent -->|"learn_from_youtube_video(url)"| Learner
        Learner -->|Direct Ingestion & High Thinking| YouTube
        Learner -->|Movement Description + Decomposition| SkillMgr
        SkillMgr -->|Saves SKILL.md + skill.json| SkillMgr
        SkillMgr -->|Returns Skill| MainAgent
        MainAgent -->|"Executes Decomposed Actions"| MCP
    end
```

---

## Key Components Implemented

### 1. Learner Agent ([`learner_agent.py`](file:///Users/gimarchetti/dev/lerobot/learner_agent.py))
- **Model**: Powered by latest `gemini-3.8-flash` with automatic fallback to `gemini-3.7-flash` via the official Google GenAI SDK.
- **High Thinking Mode**: Configured with `thinking_budget=2048` (`ThinkingConfig`) to deeply reason through kinematic velocities, spatial landmarks, contact force, and probe orientations.
- **Two-Stage Decomposition**:
  1. **Clinical Analysis (`ProbeMovementDescription`)**: Trajectory, contact pressure, tilt/roll angles, anatomical landmarks (e.g. medial epicondyle, basilic vein), and acoustic coupling.
  2. **Discrete Robot Plan (`DecomposedUltrasoundScan` & `RobotStep`)**: Sequenced robot-executable steps with coordinate frames grounded in camera space (`Camera 0`).
- **Asimov Guardrails**: Strict enforcement of patient safety constraints, emergency stop thresholds, speed limits ($\le 20$ mm/s), and contact force limits ($\le 5$ N).

### 2. ADK-Compliant Skill Manager ([`skill_manager.py`](file:///Users/gimarchetti/dev/lerobot/skill_manager.py))
- Saves skills under `skills/<skill-name>/` containing:
  - `SKILL.md`: Standard markdown format with YAML frontmatter conforming to Google ADK (`name: <kebab-case>`, `description`).
  - `skill.json`: Machine-readable structured step definitions with landmarks and validation criteria.
- Fully compatible with `google.adk.skills.load_skill_from_dir()`.

### 3. Dual-Agent Orchestration ([`robot_agent.py`](file:///Users/gimarchetti/dev/lerobot/robot_agent.py))
- Integrates the Learner Agent into the primary agent's execution loop.
- Supports direct learning command: `"learn from this youtube video <URL>"`.
- Gated execution: When a skill is absent, requests clinician permission before invoking the learner.
- Executes steps sequentially when present with real-time feedback.

### 4. ADK Tool Integration ([`app/tools.py`](file:///Users/gimarchetti/dev/lerobot/app/tools.py) & [`app/agent.py`](file:///Users/gimarchetti/dev/lerobot/app/agent.py))
Registered 4 new ADK tools into the root agent:
- `learn_from_youtube_video(video_url, skill_name)`
- `execute_learned_skill(skill_name)`
- `check_skill_availability(skill_name)`
- `list_learned_skills()`

---

## Live Verification & Testing

### 1. Live Vertex AI Learning Test
Executed live against public ultrasound examination video `https://www.youtube.com/watch?v=Li24tMuHx2w`:
- Analyzed video directly using Vertex AI `types.Part.from_uri(file_uri=..., mime_type="video/mp4")`.
- Synthesized and saved [`skills/ultrasound-scan/SKILL.md`](file:///Users/gimarchetti/dev/lerobot/skills/ultrasound-scan/SKILL.md) and [`skills/ultrasound-scan/skill.json`](file:///Users/gimarchetti/dev/lerobot/skills/ultrasound-scan/skill.json).
- Verified Google ADK loader with:
  ```bash
  python -c "from google.adk.skills import load_skill_from_dir; from pathlib import Path; print(load_skill_from_dir(Path('skills/ultrasound-scan')))"
  ```
  Result: `Skill(name='ultrasound-scan', ...)` loaded cleanly.

### 2. Automated Test Suite ([`test_learner.py`](file:///Users/gimarchetti/dev/lerobot/test_learner.py))
All 8 automated tests passed:
- `test_has_and_list_skills`: SkillManager directory tracking
- `test_save_and_load_skill`: Markdown/JSON serialization and native ADK validation
- `test_decomposition_schema_and_markdown`: Pydantic validation & Asimov guardrail formatting
- `test_robot_agent_missing_skill_asks_permission`: Permission prompt triggered when absent
- `test_robot_agent_permission_declined`: Aborts gracefully on user decline
- `test_robot_agent_permission_granted`: Learns and executes on confirmation
- `test_robot_agent_learn_video_command`: Direct YouTube command orchestration
- `test_robot_agent_executes_existing_skill`: Sequential step execution on existing skills

### 3. Backwards Compatibility ([`test_system.py`](file:///Users/gimarchetti/dev/lerobot/test_system.py))
All 6 existing system test suites passed with 0 regressions.
