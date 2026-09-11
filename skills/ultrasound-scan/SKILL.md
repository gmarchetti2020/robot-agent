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
The following landmarks must be clearly detected in Camera 0 before execution:
`ultrasound probe`, `patient arm (volar surface exposed and supinated)`, `wrist crease landmark`, `distal forearm landmark`, `hand landmark`

## Holds the Probe (Auto Pick-Up & Put-Back)
The robot **holds the ultrasound probe** throughout all scan steps and moves it along the arm. `skill.json` sets:
- `execution.hold_grip: true` — the gripper is clamped closed on the probe the instant a grasp is detected, so the probe is never dropped between steps.
- `execution.auto_pickup: true` — before the first scan step, the robot checks (via the gripper camera) whether it is already holding the probe; if not, a **"Pick up and hold the probe."** step is prepended.
- `execution.auto_putback: true` — after the last scan step, a **"Put the probe back down on the table and let go of it."** step is appended.
- `execution.tool_descriptor: "the probe"` — the object the robot grasps/holds.

Step commands are written in **plain everyday language** (common location words, no clinical/anatomical terms) so MolmoAct2 can understand them, and they refer to moving **"the probe"**. Only the final step returns the arm to rest; the probe is released by the auto put-back step.

## Decomposed Robot Execution Sequence
### Step 1: `Lower the probe onto the inner side of the forearm just above the wrist`
- **Description**: Bring the probe down onto the distal volar forearm, transverse to the forearm axis, until gentle skin contact (2-3 N) is established.
- **Landmarks / Objects**: ultrasound probe, volar distal forearm, radius, ulna, wrist
- **Expected Outcome**: Cross-sectional visualization of the pronator quadratus muscle spanning between the acoustic shadows of the radius and ulna.
- **Estimated Duration**: 4.0s

### Step 2: `Slide the probe across the wrist from the thumb side to the little-finger side`
- **Description**: Maintain constant gentle contact pressure while translating the probe radially to visualize the palmaris longus and flexor carpi radialis, then continuously across toward the ulnar border to visualize flexor carpi ulnaris.
- **Landmarks / Objects**: ultrasound probe, radial wrist border, ulnar wrist border, flexor tendons
- **Expected Outcome**: Continuous transverse acoustic survey of superficial flexor tendons including palmaris longus, FCR, and FCU.
- **Estimated Duration**: 6.0s

### Step 3: `Slide the probe up the middle of the forearm toward the elbow about 4 centimeters`
- **Description**: Translate the probe proximally along the forearm midline to locate the median nerve descending into the fascial plane between the superficial and deep flexor muscle bellies.
- **Landmarks / Objects**: ultrasound probe, midline forearm, median nerve, flexor digitorum superficialis
- **Expected Outcome**: Identification of the hyperechoic fascicular honeycomb structure of the median nerve within the forearm intermuscular fascial plane.
- **Estimated Duration**: 5.0s

### Step 4: `Tilt the probe slightly toward the elbow`
- **Description**: Perform gentle angular rocking of the probe along the long axis of the forearm to ensure acoustic beam perpendicularity and eliminate tendon and nerve anisotropy.
- **Landmarks / Objects**: ultrasound probe, median nerve, volar forearm
- **Expected Outcome**: Maximized specular reflection and echogenicity of the median nerve fascicles without anisotropic dropout.
- **Estimated Duration**: 4.0s

### Step 5: `Slide the probe down onto the front of the wrist`
- **Description**: Move the probe slowly and continuously distally across the proximal wrist crease and over the carpal tunnel inlet, between the scaphoid and pisiform, maintaining light coupling pressure.
- **Landmarks / Objects**: ultrasound probe, wrist crease, carpal tunnel, scaphoid, pisiform, flexor retinaculum
- **Expected Outcome**: Transverse visualization of the flexor retinaculum bridging the scaphoid and pisiform, with the median nerve and flexor tendons visible within the carpal tunnel.
- **Estimated Duration**: 7.0s

### Step 6: `Move the probe a little toward the little-finger side of the wrist with very light pressure`
- **Description**: Shift the probe medially toward the ulnar border at the level of the pisiform, maintaining ultra-light contact pressure to avoid compressive collapse of vascular lumens.
- **Landmarks / Objects**: ultrasound probe, pisiform, Guyons canal, ulnar artery, ulnar nerve
- **Expected Outcome**: Clear triangular profile of Guyon's canal containing patent, pulsatile ulnar artery, adjacent ulnar vein, and ulnar nerve.
- **Estimated Duration**: 5.0s

### Step 7: `Slide the probe back to the forearm near the wrist and lift it straight up off the arm`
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
