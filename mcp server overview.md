# Walkthrough: LeRobot MCP Server & Agent Connection Architecture

The LeRobot MCP Server and Main Agent have been configured so the Main Agent **strictly looks for and communicates with the existing running MCP server** over SSE, and includes comprehensive lifecycle management tools: `execute_robot_task`, `reset_robot`, `restart_robot`, and `stop_robot`.

---

## 1. Programmatic Rollout & Lifecycle Overview

```mermaid
flowchart TD
    Start["MCP Server Startup (sudo -E ./run_mcp_server.sh sse 8765)"] --> LoadEnv["Load .env (HF_HOME, cache paths)"]
    LoadEnv --> Preload["Preload MolmoAct2 Policy on MPS & Connect SO-101"]
    Preload --> Setup["strategy.setup(ctx)"]
    Setup --> Idle["IDLE State (Serving SSE on http://127.0.0.1:8765/sse)"]
    
    Agent["Main Agent (robot_agent.py / ADK App)"] -->|"Connect via SSE"| Idle
    
    TaskArrival["Task Request: execute_robot_task(command)"] --> Exec["Execute Rollout Loop (<=300s)"]
    Exec -->|"Completed / Timeout / Fail"| AutoReset["Automatic controller.reset()"]
    AutoReset -->|"Return to rest pose smoothly"| Idle
    
    ResetReq["reset_robot() tool"] --> AutoReset
    
    RestartReq["restart_robot() tool / 'restart-robot'"] --> Rest["1. Reset to Rest Pose"]
    Rest --> Disconn["2. Teardown Strategy & Disconnect Hardware"]
    Disconn --> Offload["3. Offload Policy & torch.mps.empty_cache()"]
    Offload --> Reload["4. Reload MolmoAct2 Policy & Reconnect SO-101"]
    Reload --> Idle
    
    StopReq["Explicit stop-robot command / stop_robot()"] --> ResetRest["Return to Rest Position"]
    ResetRest --> Teardown["strategy.teardown(ctx) & Disconnect Hardware"]
    Teardown --> Stopped["Controller Stopped"]
```

---

## 2. Tools Exposed by LeRobot MCP Server

| Tool Name | Arguments | Behavior |
| :--- | :--- | :--- |
| `execute_robot_task` | `command: str` | Validates and executes physical manipulation actions. Smoothly resets to rest position at completion without stopping serving. Special commands `stop-robot`, `reset-robot`, and `restart-robot` are also routed to respective handlers. |
| `reset_robot` | *None* | Smoothly returns robot arm to rest position and clears policy hidden state while remaining connected. |
| `restart_robot` | *None* | **Complete restart**: Resets arm to rest position $\rightarrow$ disconnects robot hardware and camera streams $\rightarrow$ offloads MolmoAct2 policy and purges GPU/MPS cache $\rightarrow$ reloads policy from local cache $\rightarrow$ re-establishes hardware connection. |
| `stop_robot` | *None* | Resets arm to rest position, tears down policy strategy, and cleanly disconnects hardware. |

---

## 3. ADK Web & Main Agent Integration

- **ADK Agent Tools ([`app/tools.py`](file:///Users/gimarchetti/dev/lerobot/app/tools.py), [`app/agent.py`](file:///Users/gimarchetti/dev/lerobot/app/agent.py))**:
  - `execute_robot_action(command: str)`
  - `inspect_workspace(focus_object: str)`
  - `reset_robot_position()`
  - `restart_robot_controller()`
  - `stop_robot_controller()`
- **Dedicated Connection ([`robot_agent.py`](file:///Users/gimarchetti/dev/lerobot/robot_agent.py))**:
  - Strictly connects to `LEROBOT_MCP_SSE_URL` (default: `http://127.0.0.1:8765/sse`).
  - No background subprocesses are spawned, preventing hardware port and camera conflicts.

---

## 4. Verification

- **FastMCP Tool Registration**: Verified that `['execute_robot_task', 'stop_robot', 'reset_robot', 'restart_robot']` are all registered on `lerobot_mcp_server`.
- **Syntax & Compilation**: Verified with `py_compile` across all components.
