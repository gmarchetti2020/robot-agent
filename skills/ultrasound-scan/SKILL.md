---
name: ultrasound-scan
description: Decomposes the clinical ultrasound protocol for evaluating the distal forearm flexors, median nerve, carpal tunnel, and Guyon's canal into discrete, executable trajectories for an SO-101 robotic arm.
---

# Robotic Ultrasound Scanning of Wrist Flexors and Carpal Tunnel

Decomposes the clinical ultrasound protocol for evaluating the distal forearm flexors, median nerve, carpal tunnel, and Guyon's canal into discrete, executable trajectories for an SO-101 robotic arm.

## Source Demonstration
- **Video Source**: [https://www.youtube.com/watch?v=t-nmXXjCF2s](https://www.youtube.com/watch?v=t-nmXXjCF2s) (YouTube/Web)
- **Learned By**: Learner Agent (Gemini Flash with High Thinking)

## Human Probe Movement Analysis
- **Overall Motion Summary**: The operator positions a high-frequency linear ultrasound probe in transverse orientation on the volar distal forearm. The scan begins over the pronator quadratus muscle between the radius and ulna, glides transversely between the radial flexors (FCR, palmaris longus) and ulnar flexors (FCU, pisiform), translates proximally up the forearm to follow the median nerve into the deep fascial plane, tilts 5 to 10 degrees to correct anisotropy, sweeps distally across the wrist crease into the carpal tunnel below the flexor retinaculum, and concludes by translating medially toward Guyon's canal under minimal contact pressure.
- **Initial Placement**: Gentle transverse acoustic gel contact onto the volar distal forearm approximately 3 to 5 cm proximal to the proximal wrist crease, spanning between the radius and ulna.
- **Scanning Trajectory**: Translates transversely across radial and ulnar aspects of the distal forearm, moves proximally 4 to 6 cm along the midline forearm, glides smoothly distally along the midline across the wrist crease and into the proximal carpal tunnel, and shifts ulnar-ward over the pisiform and hook of hamate.
- **Rotations & Angulations**: Maintains an axial/transverse orientation relative to the long axis of the forearm with 5 to 10 degrees of proximal-distal fanning/tilting to achieve perpendicular acoustic beam incidence to the median nerve and tendons, eliminating artifactual anisotropy.
- **Return / Retraction**: Glides smoothly back proximally across the wrist crease to the distal forearm neutral position, followed by a gentle, controlled vertical retraction off the skin surface.
- **Clinical & Pressure Notes**: Maintains minimal contact pressure (approx. 2 to 4 N) to avoid collapsing superficial wrist veins and compressing the ulnar neurovascular bundle in Guyon's canal. Force feedback must trigger an immediate safety halt if contact force exceeds 5 N.

## Prerequisites & Camera 0 Visual Grounding
The following objects and landmarks must be clearly detected in Camera 0 before execution:
`ultrasound probe with acoustic gel`, `patient arm (volar surface exposed and supinated)`, `wrist crease landmark`, `distal forearm landmark`, `hand landmark`

## Tool-Holding Behavior (Grip Hold)
This is a **tool-holding skill**: the robot grips the ultrasound probe and must keep holding it throughout **all** scan steps. `skill.json` sets `execution.hold_grip: true`, which makes the runtime:
- Dispatch every scan step with `hold_grip=True` and `return_to_rest=False`.
- **Clamp the gripper closed** at the grasped probe position for every action sent to the robot, so the policy cannot reopen the fingers between steps.
- Skip single-object pick-and-place completion detection (this is not a pick-and-place task).
- **Never** return the arm to rest or release the probe between scan steps.

## Automatic Probe Pickup & Put-Back
`skill.json` also sets `execution.auto_pickup: true` and `execution.auto_putback: true`:
- **Before the first scan step**, the robot checks (via the gripper camera, `is_holding_tool`) whether it is already holding the ultrasound probe.
  - If it is **not** holding it, a **pickup step** (`execution.pickup_command`) is prepended so the robot grasps the probe first.
  - If it is **already** holding it, the pickup step is skipped.
- **After the final scan step**, a **put-back step** (`execution.putback_command`) is appended. This step runs with `hold_grip=False` and `return_to_rest=True`, so the robot releases the probe onto the table and returns to rest.

Between pickup and put-back the probe is kept gripped continuously (never dropped). An explicit `reset-robot` / `stop-robot` command also releases the probe.

## Decomposed Robot Execution Sequence
### Step 1: `Place the probe transversely onto the volar distal forearm proximal to the wrist`
- **Description**: Align the probe in transverse orientation perpendicular to the forearm axis and lower it onto the acoustic gel at the distal volar forearm until gentle skin contact (2-3 N) is established.
- **Landmarks / Objects**: ultrasound probe, volar distal forearm, radius, ulna, wrist
- **Expected Outcome**: Cross-sectional visualization of the pronator quadratus muscle spanning between the acoustic shadows of the radius and ulna.
- **Estimated Duration**: 4.0s

### Step 2: `Glide the probe laterally toward the radial border of the wrist, then medially across to the ulnar border`
- **Description**: Maintain constant gentle contact pressure while translating the probe radially to visualize the palmaris longus and flexor carpi radialis, followed by a continuous transverse translation toward the ulnar border to visualize flexor carpi ulnaris.
- **Landmarks / Objects**: ultrasound probe, radial wrist border, ulnar wrist border, flexor tendons
- **Expected Outcome**: Continuous transverse acoustic survey of superficial flexor tendons including palmaris longus, FCR, and FCU.
- **Estimated Duration**: 6.0s

### Step 3: `Glide the probe proximally 4 cm along the midline of the forearm`
- **Description**: Translate the probe proximally along the forearm midline to locate the median nerve descending into the fascial plane between the superficial and deep flexor muscle bellies.
- **Landmarks / Objects**: ultrasound probe, midline forearm, median nerve, flexor digitorum superficialis
- **Expected Outcome**: Identification of the hyperechoic fascicular honeycomb structure of the median nerve within the forearm intermuscular fascial plane.
- **Estimated Duration**: 5.0s

### Step 4: `Tilt the probe 10 degrees proximally and then 10 degrees distally`
- **Description**: Perform gentle angular rocking of the probe along the long axis of the forearm to ensure acoustic beam perpendicularity and eliminate tendon and nerve anisotropy.
- **Landmarks / Objects**: ultrasound probe, median nerve, volar forearm
- **Expected Outcome**: Maximized specular reflection and echogenicity of the median nerve fascicles without anisotropic dropout.
- **Estimated Duration**: 4.0s

### Step 5: `Glide the probe distally along the forearm midline into the carpal tunnel across the wrist crease`
- **Description**: Move the probe slowly and continuously distally across the proximal wrist crease and over the carpal tunnel inlet, between the scaphoid and pisiform, maintaining light coupling pressure.
- **Landmarks / Objects**: ultrasound probe, wrist crease, carpal tunnel, scaphoid, pisiform, flexor retinaculum
- **Expected Outcome**: Transverse visualization of the flexor retinaculum bridging the scaphoid and pisiform, with the median nerve and flexor tendons visible within the carpal tunnel.
- **Estimated Duration**: 7.0s

### Step 6: `Translate the probe 1 cm ulnar-ward over the pisiform and Guyon canal with feather-light contact pressure`
- **Description**: Shift the probe medially toward the ulnar border at the level of the pisiform, maintaining ultra-light contact pressure to avoid compressive collapse of vascular lumens.
- **Landmarks / Objects**: ultrasound probe, pisiform, Guyons canal, ulnar artery, ulnar nerve
- **Expected Outcome**: Clear triangular profile of Guyon's canal containing patent, pulsatile ulnar artery, adjacent ulnar vein, and ulnar nerve.
- **Estimated Duration**: 5.0s

### Step 7: `Glide the probe back to the distal forearm and gently lift off vertically`
- **Description**: Translate the probe smoothly proximally back across the wrist crease to the distal forearm, then retract vertically away from the patient's arm to complete the examination.
- **Landmarks / Objects**: ultrasound probe, wrist crease, distal forearm
- **Expected Outcome**: Safe disengagement of the probe from patient skin without abrupt movements or discomfort.
- **Estimated Duration**: 4.0s


## Safety Guardrails & Compliance
- Asimov's First Law Compliance: Continuous force-torque sensing active at all times; instantaneous stop if resistance exceeds 5 N.
- Feather-light acoustic coupling: Apply minimal force over Guyon's canal and the carpal tunnel to avoid ischemic vascular collapse or painful nerve compression.
- Restricted workspace bounds: Restrict robotic manipulator Cartesian boundaries strictly within the patient's supinated volar arm envelope.
- Emergency release: Automatic 20 mm vertical retraction if patient withdraws arm or sudden displacement is detected.
- Strict compliance with Asimov's First Law of Robotics (prevent injury to human subject).
- Continuous visual feedback monitoring via Camera 0.
