# This is where we acutally do the simulation of the robotic arm
# using the MuJoCo library to have the basic controller function
# control the robotic arm

import mujoco
import mujoco.viewer
import numpy as np
import time
from controllers import basic_controller
from kin import fk


PATH_FILE = "mujoco_menagerie/franka_emika_panda/scene.xml"

# Load from a file path
model = mujoco.MjModel.from_xml_path(PATH_FILE)

# Create the data structure holding the simulation state
data = mujoco.MjData(model)

# step the forward
mujoco.mj_step(model, data)

q_home = data.qpos
A = fk(q_home)
B = A + np.array([0.0, 0.4, 0.0])
T = 5.0
K = 5.0
q_target = q_home.copy()
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        t = data.time
        q = data.qpos[:7].copy()
        q_dot, x, x_d = basic_controller(q, t, A, B, T, K)
        q_target = q_target + q_dot * model.opt.timestep
        data.ctrl[:7] = q_target
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)


#Open the interactive viewer
