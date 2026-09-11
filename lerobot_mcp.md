Keep in mind that the lerobot mcp server should run in sudo mode for access to the realsense camera, and it should use the existing copy of the models in the local cache as per environment variables in .env.
Rewrite the lerobot mcp server to use programmatic control with lerobot-rollout. 
There is an example of it on https://huggingface.co/docs/lerobot/main/en/inference
The controller should load the policy lerobot/MolmoAct2-SO100_101-LeRobot at the beginning, then be idle until a task is passed. 
At the end of the task, it should reset to the rest position but not stop serving.
Status of success, fail or timeout should be returned to main agent
When a stop-robot command is issued, then and only then the robot controller should be stopped
