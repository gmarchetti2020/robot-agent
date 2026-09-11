 Write a learner agent that uses the latest gemini flash model with high thinking settings to:
 - watch a youtube video of a human performing an ultrasound scan
 - describe the movement of the probe handled by the human
 - decompose the movement in a sequence of steps that can be performed by the robot, eg:
    - move the probe from the wrist to the elbow of the arm
    - rotate it 10 degrees to the right, then back, then 10 to the left
    - move it back to the wrist
 - write a skill for the main agent to use in order issue a sequence of commands to the robot when the ultrasound scan is requested.

Orchestrate the two agents so that the learner agent is used if a "learn from this youtube video" command is entered. 
Make sure that the main agent uses the learned skill if present, if not it asks for permission to invoke the learner.

