# This is where we acutally do the simulation of the robotic arm
# using the MuJoCo library to have the basic controller function
# control the robotic arm

import json

import mujoco
import mujoco.viewer
import numpy as np
import time
from controllers import basic_controller
from controllers import avoidance_controller
from kin import JOINT_LOWER, JOINT_UPPER, arm_clearence
from kin import fk

CONTROLLER = "avoid" # Choose between "basic" or "avoid"

#---------- Load the Robotic Arm Object File ------------#
PATH_FILE = "mujoco_menagerie/franka_emika_panda/scene.xml"
#-------------------- Call the JSON File -----------------#
EXPORT_FILE = "sim_results.json"


# --------------- Parameters -----------------------
center = np.array([0.32, 0.20, 0.60])
sphere_r = 0.10                         # sphere radius
link_r = 0.09                           # link radius
d_safe = 0.15
gain = 300.0
k_lim = 50.0
margin = 0.3

# -------- Load the Object into the sim ------------#
spec = mujoco.MjSpec.from_file(PATH_FILE)
obstacle = spec.worldbody.add_geom()
obstacle.name = "Obstacle"
obstacle.type = mujoco.mjtGeom.mjGEOM_SPHERE
obstacle.size = [sphere_r, 0, 0]                # Make the Sphere 6 cm (or 0.06 m)
obstacle.pos = center.tolist()                  # Place the sphere away from the origin
obstacle.rgba = [0.8, 0.3, 0.1, 1]              # Make the sphere is orange
obstacle.contype = 0                            # No Physical Collisions
obstacle.conaffinity = 0

# ------ Data recording lists -------------------#
log_t = []
log_err = []
log_clear = []


model = spec.compile()
data = mujoco.MjData(model)
# step the forward
mujoco.mj_resetDataKeyframe(model, data, 0) # keyframe 0 = "home"
mujoco.mj_forward(model, data)

elbow_path = []                     # Create an empty list

q_home = data.qpos[:7].copy()       # Copy the data from qpos into another variable
A = fk(q_home)[7][:3, 3]            # Get the positonal data via the Foward Kinematics
B = A + np.array([0.0, 0.4, 0.0])   # This is the end-point we want to reach
T = 8.0                             # How long we wanna move from point A to point B
K = 5.0                             # Our feedback gain
q_target = q_home.copy()            # This variable holds our motors target

max_err = 0.0                       # Set the maximum error to 0.0 before entering the simulation
min_clear = np.inf                  # Set the minimum clearing distance to infinity (really its just a big number, just appropiated to be infinity, not a true representation)

with mujoco.viewer.launch_passive(model, data) as viewer:
    time.sleep(10) # To give my self time to view the motion and capture it on OBS

    while viewer.is_running():
        t = data.time # Get the time from the simulation
        q = data.qpos[:7].copy() # Take copy of what the current angle position is, and

        if t <= T + 1.0:
            elbow_path.append(fk(q)[3][:3, 3])

        if CONTROLLER == "basic":
            q_dot, x, x_d = basic_controller(q, t, A, B, T, K)
        else:
            q_dot, x, x_d, d = avoidance_controller(q, t, A, B, T, K, center, sphere_r,
                                                       link_r, d_safe, gain, k_lim, margin)
        if t <= T + 1.0:
            err = np.linalg.norm(x_d - x)
            if err > max_err:
                max_err = err
            if CONTROLLER == "basic":
                d, p, link = arm_clearence(fk(q), center, sphere_r, link_r)
            if d < min_clear:
                min_clear = d
            log_t.append(t)
            log_err.append(err)
            log_clear.append(d)

        q_target = q_target + q_dot * model.opt.timestep
        q_target = np.clip(q_target, JOINT_LOWER, JOINT_UPPER)
        data.ctrl[:7] = q_target
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)


# runs once, after you close the window
print("elbow start: ", elbow_path[0])
print("elbow middle:", elbow_path[len(elbow_path) // 2])
print("elbow end:   ", elbow_path[-1])

# Print out the errors
print(CONTROLLER, "| Max Error: ", max_err * 1000, "mm | min clearence:", min_clear * 1000, "mm")
np.savez(f"results_{CONTROLLER}.npz", t=np.array(log_t), err=np.array(log_err), clear=np.array(log_clear), elbow=np.array(elbow_path))
