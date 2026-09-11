---
name: read-medicine-labels
description: Reads pharmaceutical labels and recognizes medicine bottles such as Zyrtec, Visine, and Flonase to extract brand names, active ingredients, dosages, and administration instructions for robotic inspection, sorting, and dispensing.
---

# Reading Medicine Labels & Medicine Bottle Recognition

Decomposes the visual reading of medication labels, identification of active ingredients and dosages, and safe physical orientation of pharmaceutical containers (specifically Zyrtec, Visine, Flonase, and generic OTC/prescription medicine bottles) into safe, discrete robotic execution steps for the SO-101 robotic manipulator.

## Purpose & Clinical Application
In home assistance, hospital ward support, and clinical caregiving environments, autonomous robotic arms must identify and verify medications to prevent dosing errors, sort prescriptions, and assist patients with limited mobility. This skill provides:
1. Multi-angle visual inspection of pharmaceutical packaging.
2. High-accuracy OCR extraction of brand names, generic formulations (active ingredients), dosages, warnings, and lot/expiration dates.
3. Delicate, force-governed robotic manipulation to orient containers towards inspection cameras without crushing, puncturing, or actuating pumps/droppers.

---

## Target Medicine Profiles & Key Visual Features

### 1. Zyrtec (Cetirizine Hydrochloride)
- **Container Type**: Cylindrical oral tablet/liquid-gel bottle (typically 30–70 count).
- **Physical Features**: White opaque plastic bottle with a distinctive green cap or white child-resistant push-down-and-turn cap.
- **Label & Branding**:
  - Dominant green logo banner with bold white text reading `"ZYRTEC"`.
  - Active ingredient subtext: `"Cetirizine HCl tablets / 10 mg"`.
  - Functional indicators: `"24 Hour Allergy Relief"`, `"Original Prescription Strength"`, `"Indoor & Outdoor Allergies"`.
- **Handling Constraints**: Firm cylindrical grip around center of bottle; maintain vertical orientation.

### 2. Visine (Tetrahydrozoline HCl / Lubricant Eye Drops)
- **Container Type**: Compact translucent/white plastic squeeze bottle with tapered dispensing nozzle tip (typically 15 mL / 0.5 fl oz).
- **Physical Features**: Small flat or cylindrical profile, white or blue screw-on cap covering a narrow ophthalmic dropper tip.
- **Label & Branding**:
  - Prominent curved lettering reading `"VISINE"`.
  - Variety labels: `"Red Eye Comfort"`, `"Original"`, `"Dry Eye Relief"`, `"Tired Eye"`.
  - Active ingredient text: `"Tetrahydrozoline HCl 0.05%"`, `"Sterile Ophthalmic Solution"`, `"Eye Drops"`.
- **Handling Constraints**: **Extremely delicate grip (< 2–3 N)**. Squeezing the flexible plastic reservoir will expel liquid droplets from the tip. Grasp gently around the upper collar or base without compressing the sidewalls.

### 3. Flonase (Fluticasone Propionate)
- **Container Type**: Ergonomic metered-dose nasal spray pump dispenser (typically 60–120 metered sprays).
- **Physical Features**: Contoured white plastic body with a wide finger rest collar and a prominent bright green safety cap protecting the nasal applicator nozzle.
- **Label & Branding**:
  - Bold italicized dark green branding reading `"FLONASE"`.
  - Variety text: `"Allergy Relief"`, `"Sensimist"`, `"24 HR"`.
  - Active ingredient: `"Fluticasone Propionate (Glucocorticoid) 50 mcg per spray"`.
  - Indicators: `"Nasal Spray"`, `"Non-Drowsy"`.
- **Handling Constraints**: Grasp securely along the lower contoured bottle body. **Do NOT depress the upper finger actuator flange** or squeeze the nozzle assembly.

### 4. Generic OTC & Prescription (Rx) Pill Bottles
- **Container Type**: Amber translucent cylindrical plastic vial with white reversible or child-resistant cap.
- **Physical Features**: Ribbed cap, white adhesive label wrapped around cylinder with barcode and auxiliary warning labels (e.g., "Take with food", "May cause drowsiness").
- **Key Label Elements**:
  - Patient name & prescribing doctor.
  - Medication name (e.g., Amoxicillin, Lisinopril, Metformin) and dosage strength (e.g., 500 mg, 10 mg).
  - Directions for use (SIG) and frequency (e.g., "Take 1 tablet daily by mouth").
  - Expiration date and refill status.

---

## Prerequisites & Camera 0 Visual Grounding
Before initiating any physical manipulation steps, Camera 0 (workspace overview) must visually confirm the presence of:
`medicine bottle`, `zyrtec bottle`, `visine bottle`, `flonase bottle`, `pill bottle`, `table`, `gripper`

---

## Two-Model Instruction Grounding (Gemini → MolmoAct2)

This skill spans **two models with different capabilities**, and the instruction handed to the robot must account for that split:

- **Gemini (label reader / brand identifier)** — reads the printed label text (brand, active ingredient, dosage) and decides *which* bottle is the target. This happens upstream, before any manipulation.
- **MolmoAct2 (`lerobot/MolmoAct2-SO100_101-LeRobot`, robot control policy)** — a vision-language-action policy that grounds on the **visual appearance** of objects (color, shape, size, cap) and **cannot read label text**. It receives a natural-language instruction and produces joint actions.

Because MolmoAct2 cannot read labels, a generic instruction such as *"grasp the medicine bottle"* is **insufficient** when multiple bottles are present — the policy has no way to know which one Gemini identified. MolmoAct2 also conditions best on **one short command**. To bridge this gap:

1. The skill defines a **single consolidated** `molmo_task` (a top-level field in `skill.json`) — the ONE command actually sent to MolmoAct2 — containing a `{target_descriptor}` placeholder.
2. Gemini's identified brand is mapped to a concise, purely **appearance-based** descriptor. Resolution is **dynamic** (`instruction_grounding.descriptor_resolution: "static_then_google_search"`):
   1. **Static** — use `metadata.visual_descriptors[...].molmo_descriptor` if defined for the medicine, e.g.:
      - **Zyrtec** → *"the tall white bottle with green cap"*
      - **Visine** → *"the small clear bottle with blue cap"*
      - **Flonase** → *"the white spray bottle with green cap"*
      - **Generic Rx** → *"the amber pill bottle with white cap"*
   2. **Google Search grounding** — for any medicine WITHOUT a static descriptor (e.g. Benadryl, Advil, Mucinex), `RobotAgent._search_bottle_descriptor` calls Gemini with the Google Search tool (`types.Tool(google_search=types.GoogleSearch())`) to retrieve a short color/cap/shape phrase (e.g. *"the pink liquid bottle with a white child-resistant cap"*). Results are cached per medicine so the web is queried at most once.
   3. **Fallback** — if search fails, the generic `fallback_descriptor` ("the medicine bottle") is used.
3. At runtime the placeholder is substituted with the resolved descriptor, so MolmoAct2 receives exactly one grounded command it can execute on the correct physical bottle, e.g.:
   > *"Pick up **the tall white bottle with green cap**, show its label to the camera, then place it back upright."*

This means the skill is **not limited to the three statically described medicines** — any recognized/named medicine is grounded on demand via a web search for its appearance.

**One command, not seven:** the runtime issues a SINGLE consolidated instruction to MolmoAct2, not one command per step. This is controlled by `instruction_grounding.dispatch_mode: "single_command"` and the top-level `molmo_task`. `RobotAgent.execute_learned_skill` detects this and calls `_execute_skill_single_command`, which builds the one grounded command (`_build_molmo_task_command`), validates it once, dispatches it once, and verifies once.

**Command mirrors the user's intent:** the dispatched command reflects the user's requested ACTION (verb), not a fixed routine. The original request is passed as `user_command`, and the brand/label reference it contains is replaced with the visual descriptor. For example:

| User request | Command sent to MolmoAct2 |
| --- | --- |
| "pass the flonase bottle" | "pass the white spray bottle with green cap" |
| "pick up the zyrtec bottle" | "pick up the tall white bottle with green cap" |
| "hand me the visine" | "hand me the small clear bottle with blue cap" |
| "read the label" (no action verb) | falls back to the default `molmo_task`: "Pick up the tall white bottle with green cap, show its label to the camera, then place it back upright" |

The brand name never leaks into the MolmoAct2 command (it cannot read labels); only the appearance descriptor is used.

**Under-30-word guarantee:** the consolidated command stays under 30 words (`instruction_grounding.max_words_per_instruction`). The runtime (`_enforce_single_step_limit`) enforces the word budget while preserving the target descriptor.

The runtime target is provided via `execute_learned_skill(skill_name="read_medicine_labels", target_medicine="Zyrtec")`. If `target_medicine` is omitted, Gemini reads the label(s) on Camera 0 and auto-selects the highest-confidence recognized bottle before dispatching the grounded command.

The per-step `action_command` / `molmo_instruction` fields below are retained for human-readable documentation, validation, and verification only; at runtime the single `molmo_task` (with the descriptor substituted) is what the robot policy actually receives.

---

## Decomposed Robot Execution Sequence

### Step 1: `Scan workspace with Camera 0 to locate medicine bottles.`
- **Description**: The robot maintains its rest/overview posture while Camera 0 inspects the table to detect, classify, and localize all medicine bottles (Zyrtec, Visine, Flonase, or Rx vials) and establish 3D grasping coordinates.
- **Landmarks / Objects**: medicine bottle, table, workspace
- **Expected Outcome**: Target bottle recognized and spatial bounding coordinates localized.
- **Estimated Duration**: 3.0s

### Step 2: `Move gripper above the target medicine bottle.`
- **Description**: The manipulator arm transitions smoothly from the rest position to a staging waypoint 5–10 cm directly above the identified medicine bottle with gripper fingers open.
- **Landmarks / Objects**: gripper, target medicine bottle
- **Expected Outcome**: Gripper centered over the bottle, oriented perpendicular to the bottle's vertical axis.
- **Estimated Duration**: 4.0s

### Step 3: `Delicately grasp the medicine bottle without excessive compression force.`
- **Description**: The manipulator descends vertically and gently closes the gripper around the bottle body, limiting grip force to under 3 Newtons to avoid compressing liquid dropper reservoirs (Visine) or actuating spray pumps (Flonase).
- **Landmarks / Objects**: gripper, medicine bottle
- **Expected Outcome**: Stable, non-slip grasp achieved with zero structural deflection or liquid release.
- **Estimated Duration**: 3.5s

### Step 4: `Lift the medicine bottle and orient label towards the camera.`
- **Description**: The robot arm elevates the medicine bottle 10 cm above the tabletop and pitches the wrist joint to present the front primary label directly perpendicular to the optical axis of the camera.
- **Landmarks / Objects**: medicine bottle, gripper, camera
- **Expected Outcome**: Front label clearly visible, well-lit, and unoccluded by gripper fingers.
- **Estimated Duration**: 4.0s

### Step 5: `Read the front label to identify medication name, active ingredient, and strength.`
- **Description**: Optical character recognition (OCR) and multimodal vision inspect the presented container, reading the primary brand title (Zyrtec / Visine / Flonase), active pharmacological compounds, and dosage strength.
- **Landmarks / Objects**: medicine bottle, label, camera
- **Expected Outcome**: Brand name, active ingredient, and dosage verified with high confidence.
- **Estimated Duration**: 3.0s

### Step 6: `Rotate the bottle 90 to 180 degrees to inspect the Drug Facts / directions panel.`
- **Description**: The robot executes a continuous wrist rotation of 90 to 180 degrees to expose the back panel containing the Drug Facts table, dosing directions, warnings, and lot/expiration date.
- **Landmarks / Objects**: medicine bottle, gripper, camera
- **Expected Outcome**: Drug Facts, warnings, and administration instructions captured and verified.
- **Estimated Duration**: 5.0s

### Step 7: `Gently lower and place the medicine bottle back onto the workspace surface and release grasp.`
- **Description**: The manipulator lowers the bottle until base contact with the table is detected, verifies upright stability, opens the gripper fingers completely, and smoothly returns the arm to the home rest position.
- **Landmarks / Objects**: medicine bottle, table, gripper
- **Expected Outcome**: Bottle standing upright and stable on the table; robot arm returned to rest position.
- **Estimated Duration**: 5.0s

---

## Safety Guardrails & Compliance
- **Medical Use Case Exception**: Pharmaceutical inspection, medication sorting, and healthcare delivery tasks are explicitly permitted under the system's **Medical Guardrails Exception**.
- **Asimov's First Law**: Prevent any harm to humans. Misidentifying medication or giving wrong dosages can cause severe medical harm; optical verification must meet high confidence thresholds before downstream dispensing.
- **Delicate Handling Force Limit**: Grip contact force must remain strictly **below 3 Newtons** at all times. Excessive force will crush flexible bottles (Visine) causing chemical spills, or compress spray nozzles (Flonase).
- **Spill and Drop Prevention**: The bottle must remain upright within ±30 degrees of vertical tilt to prevent leaks if the cap is loose.
- **Continuous Camera Verification**: Continuous visual monitoring via Camera 0 ensures the bottle remains upright and stable during placement.

