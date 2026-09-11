"""
Skill Manager for LeRobot Agent System.
Manages persistent agent skills adhering to the Google ADK and Agent Skills standard.
"""

import os
import re
import json
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List

logger = logging.getLogger("skill_manager")

DEFAULT_SKILLS_DIR = Path(__file__).resolve().parent / "skills"


def to_kebab_case(name: str) -> str:
    """Converts a skill name to lowercase kebab-case compliant with Google ADK."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", name).strip("-").lower()
    return cleaned or "skill"


class SkillManager:
    """
    Manages loading, checking, saving, and listing skills stored in the skills directory.
    Compatible with Google ADK (google.adk.skills).
    """

    def __init__(self, skills_dir: Optional[Path] = None):
        self.skills_dir = Path(skills_dir) if skills_dir else DEFAULT_SKILLS_DIR
        self.skills_dir.mkdir(parents=True, exist_ok=True)

    def _to_kebab(self, name: str) -> str:
        return to_kebab_case(name)

    def has_skill(self, skill_name: str) -> bool:
        """Returns True if the given skill exists and has a valid SKILL.md file."""
        candidates = [
            self.skills_dir / skill_name / "SKILL.md",
            self.skills_dir / self._to_kebab(skill_name) / "SKILL.md",
            self.skills_dir / skill_name.replace("-", "_") / "SKILL.md",
        ]
        return any(c.exists() and c.is_file() for c in candidates)

    def get_skill_dir(self, skill_name: str) -> Path:
        """Returns the directory path for a given skill (prefers kebab-case directory)."""
        kebab = self._to_kebab(skill_name)
        for candidate in [
            self.skills_dir / kebab,
            self.skills_dir / skill_name,
            self.skills_dir / skill_name.replace("-", "_"),
        ]:
            if (candidate / "SKILL.md").exists():
                return candidate
        return self.skills_dir / kebab

    def list_skills(self) -> List[Dict[str, Any]]:
        """Lists all available skills in the skills directory."""
        skills = []
        if not self.skills_dir.exists():
            return skills

        for item in self.skills_dir.iterdir():
            if item.is_dir() and (item / "SKILL.md").exists():
                skill_info = self.load_skill(item.name)
                if skill_info:
                    skills.append(skill_info)
        return skills

    def load_skill(self, skill_name: str) -> Optional[Dict[str, Any]]:
        """
        Loads skill details including frontmatter, markdown instructions,
        and structured execution steps from skill.json.
        """
        skill_dir = self.get_skill_dir(skill_name)
        skill_md_path = skill_dir / "SKILL.md"
        skill_json_path = skill_dir / "skill.json"

        if not skill_md_path.exists():
            logger.warning(f"Skill '{skill_name}' not found at {skill_md_path}")
            return None

        # Parse markdown and frontmatter
        content = skill_md_path.read_text(encoding="utf-8")
        frontmatter = {}
        instructions = content

        if content.startswith("---"):
            parts = content.split("---", 2)
            if len(parts) >= 3:
                raw_fm = parts[1]
                instructions = parts[2].strip()
                for line in raw_fm.strip().split("\n"):
                    if ":" in line:
                        k, v = line.split(":", 1)
                        frontmatter[k.strip()] = v.strip().strip('"\'')

        # Load structured steps from skill.json if present
        steps = []
        metadata = {}
        extra_data: Dict[str, Any] = {}
        if skill_json_path.exists():
            try:
                data = json.loads(skill_json_path.read_text(encoding="utf-8"))
                steps = data.get("steps", [])
                metadata = data.get("metadata", {})
                # Preserve ALL other top-level keys from skill.json (e.g.
                # 'instruction_grounding', 'description', and any future fields) so
                # downstream consumers (e.g. MolmoAct2 visual grounding) receive the
                # complete, unmodified configuration authored in the file.
                reserved = {"steps", "metadata", "name"}
                extra_data = {k: v for k, v in data.items() if k not in reserved}
            except Exception as e:
                logger.error(f"Failed to parse {skill_json_path}: {e}")

        # Optional: Attempt to load via google.adk.skills if available
        adk_skill = None
        try:
            from google.adk.skills import load_skill_from_dir
            adk_skill = load_skill_from_dir(skill_dir)
        except Exception as e:
            logger.debug(f"ADK load_skill_from_dir note: {e}")

        result = {
            "name": skill_name,
            "frontmatter": frontmatter,
            "instructions": instructions,
            "steps": steps,
            "metadata": metadata,
            "dir_path": str(skill_dir),
            "adk_skill": adk_skill,
        }
        # Merge in remaining skill.json top-level keys without clobbering the
        # canonical keys above.
        for k, v in extra_data.items():
            result.setdefault(k, v)
        return result

    def save_skill(
        self,
        skill_name: str,
        description: str,
        instructions: str,
        steps: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
        execution: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Saves a newly generated skill to the skills directory.
        Creates SKILL.md and skill.json.

        `execution` is an optional top-level block controlling runtime behavior
        (e.g. gripper-as-probe, hold_grip, auto pickup/putback).
        """
        skill_dir = self.get_skill_dir(skill_name)
        skill_dir.mkdir(parents=True, exist_ok=True)
        kebab_name = self._to_kebab(skill_name)

        # Write SKILL.md with YAML frontmatter
        if instructions.strip().startswith("---"):
            skill_md_content = instructions.strip() + "\n"
        else:
            skill_md_content = f"""---
name: {kebab_name}
description: {description}
---

{instructions.strip()}
"""
        skill_md_path = skill_dir / "SKILL.md"
        skill_md_path.write_text(skill_md_content, encoding="utf-8")
        logger.info(f"Saved SKILL.md for '{skill_name}' at {skill_md_path}")

        # Write skill.json
        skill_json_data = {
            "name": skill_name,
            "description": description,
        }
        if execution:
            skill_json_data["execution"] = execution
        skill_json_data["steps"] = steps
        skill_json_data["metadata"] = metadata or {}
        skill_json_path = skill_dir / "skill.json"
        skill_json_path.write_text(json.dumps(skill_json_data, indent=2), encoding="utf-8")
        logger.info(f"Saved skill.json for '{skill_name}' at {skill_json_path}")

        return skill_dir

    def delete_skill(self, skill_name: str) -> bool:
        """Deletes a skill directory (useful for resets and testing)."""
        import shutil
        skill_dir = self.get_skill_dir(skill_name)
        if skill_dir.exists() and skill_dir.is_dir():
            shutil.rmtree(skill_dir)
            logger.info(f"Deleted skill directory '{skill_name}' at {skill_dir}")
            return True
        return False
