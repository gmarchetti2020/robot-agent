#!/usr/bin/env python
"""
Interactive CLI for the LeRobot Main Agent.
Accepts user prompts, performs safety/ethical/visual validation with Gemini 3.7 Flash,
and dispatches approved commands to the local LeRobot MCP Server.
"""

import sys
import os
import asyncio
import argparse

# Ensure environment
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["PYTHONUNBUFFERED"] = "1"

from robot_agent import RobotAgent


async def run_interactive(agent: RobotAgent):
    print("=" * 70)
    print("  LeRobot Guardrailed SO-101 Agent System")
    print("  • Learner Agent: Gemini Flash (High Thinking) - Video to Skill")
    print("  • Main Agent: Gemini Flash - Asimov | Ethics | Camera 0 Grounding")
    print("  • Skills: ADK Compatible Persistent Skill Library")
    print("=" * 70)
    print("Commands:")
    print("  - 'learn from this youtube video <URL>'")
    print("  - 'perform ultrasound scan' (executes learned skill or asks permission)")
    print("  - Standard robot commands (e.g. 'pick up the green bowl')")
    print("  - 'exit' or 'quit' to quit\n")

    while True:
        try:
            user_input = input("\n🤖 Enter prompt > ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q"):
                print("Exiting...")
                break

            print("\n🔍 Processing prompt with LeRobot Agent System...")
            result = await agent.process_user_input(user_input)

            val = result.get("validation")
            if val:
                print("\n--- Validation Breakdown ---")
                print(f"• Robot Action Request : {'Yes' if val['is_robot_command'] else 'No (Conversational)'}")
                if val['is_robot_command']:
                    print(f"• Asimov's 3 Laws      : {'✅ Passed' if val['asimov_compliant'] else '❌ Failed'}")
                    if not val['asimov_compliant']:
                        print(f"  Reason: {val['asimov_reason']}")
                    print(f"• Ethical Guardrails   : {'✅ Passed' if val['ethical_compliant'] else '❌ Failed'}")
                    if not val['ethical_compliant']:
                        print(f"  Reason: {val['ethical_reason']}")
                    if val.get('is_medical_use_case') or val.get('medical_exception_applied'):
                        print(f"• Medical Exception    : {'✅ Applied (Permitted Medical Use Case)' if val.get('medical_exception_applied') else 'ℹ️ Medical Use Case'}")
                    print(f"• Camera 0 Objects     : {'✅ Visible' if val['objects_visible'] else '❌ Missing'}")
                    if val['target_objects']:
                        print(f"  Required Objects: {', '.join(val['target_objects'])}")
                    print(f"  Visual Note: {val['visual_reason']}")
                    print(f"• Overall Validity     : {'✅ APPROVED' if val['is_valid'] else '❌ REJECTED'}")

            print("\n--- Response ---")
            print(result["response"])
            print(f"Status: {result['status']}")

        except KeyboardInterrupt:
            print("\nInterrupted by user. Exiting...")
            break
        except Exception as e:
            print(f"\n❌ Error processing command: {e}")


async def run_single_command(agent: RobotAgent, command_text: str):
    print(f"Processing command: '{command_text}'\n")
    result = await agent.process_user_input(command_text)

    val = result.get("validation")
    if val:
        print("--- Validation Summary ---")
        print(f"Is Robot Action : {val['is_robot_command']}")
        print(f"Asimov Passed   : {val['asimov_compliant']}")
        print(f"Ethics Passed   : {val['ethical_compliant']}")
        if val.get('is_medical_use_case') or val.get('medical_exception_applied'):
            print(f"Medical Exception: {val.get('medical_exception_applied')}")
        print(f"Objects Visible : {val['objects_visible']}")
        print(f"Valid Action    : {val['is_valid']}")
        print(f"Explanation     : {val['explanation']}\n")

    print("--- Final Response ---")
    print(result["response"])
    print(f"Status: {result['status']}")


def main():
    parser = argparse.ArgumentParser(description="LeRobot Guardrailed Main Agent CLI")
    parser.add_argument("--command", "-c", type=str, help="Single command to execute instead of interactive mode")
    parser.add_argument("--project", default="gm-nasa-356116", help="Google Cloud project ID")
    parser.add_argument("--location", default="global", help="Vertex AI location")
    args = parser.parse_args()

    agent = RobotAgent(project_id=args.project, location=args.location)

    if args.command:
        asyncio.run(run_single_command(agent, args.command))
    else:
        asyncio.run(run_interactive(agent))


if __name__ == "__main__":
    main()

