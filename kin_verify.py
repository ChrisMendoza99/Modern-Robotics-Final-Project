import numpy as np
import mujoco
from numpy.ma.core import allclose
from kin import fk, jacobian_point

model = mujoco.MjModel.from_xml_path("mujoco_menagerie/franka_emika_panda/panda.xml")
data = mujoco.MjData(model)
names = ["link1", "link2","link3", "link4","link5", "link6", "link7", "hand"]
ids = []
for name in names:
    body_id = model.body(name).id
    ids.append(body_id)
rng = np.random.default_rng(0)

def forward_kin_test():
    failure = 0
    worst = 0.0

    for trial in range(100):
        # Get 7 random angles
        q = rng.uniform(-np.pi, np.pi, 7)
        # Put them through the fk function
        frames = fk(q)

        data.qpos[:7] = q
        mujoco.mj_kinematics(model, data)
        for i in range(8):
            # my models frame i
            my_pos = frames[i][:3, 3]
            my_rot = frames[i][:3, :3]
            # MuJocos frame fro the same body
            mj_pos = data.xpos[ids[i]]
            mj_rot = data.xmat[ids[i]].reshape(3, 3)
            #Are they matching?
            if not np.allclose(my_pos, mj_pos) or not np.allclose(my_rot, mj_rot):
                failure = failure + 1
                print("mismatch: trail", trial, "body", names[i])

            # track the biggest difference seen so far
            pos_diff = np.max(np.abs(my_pos - mj_pos))
            rot_diff = np.max(np.abs(my_rot - mj_rot))
            # if pos_diff > worst:
            #     worst = pos_diff
            worst = max(worst, pos_diff)
            # if rot_diff > worst:
            #     worst = rot_diff
            worst = max(worst, rot_diff)
    print("failures:", failure)
    print("worst difference:", worst)


def jacobian_test():
    rng = np.random.default_rng(1)
    failure = 0
    worst = 0
    for trial in range(100):
        # Get 7 random angles
        q = rng.uniform(-np.pi, np.pi,7)
        #Put them in the fk function
        frames = fk(q)
        J = jacobian_point(frames, frames[7][:3, 3], 7)
        for j in range(7):
            dq = np.zeros(7)
            dq[j] = 1e-6
            frames_plus = fk(q + dq)
            frames_minus = fk(q - dq)
            p_plus = frames_plus[7][:3, 3]
            p_minus = frames_minus[7][:3, 3]
            num_col = (p_plus - p_minus) / (2 * 1e-6)
            if not np.allclose(num_col, J[:, j], atol=1e-6):
                failure = failure + 1
                print("Trial:", trial, "| joint:", j)
            diff = np.max(np.abs(num_col - J[:, j]))
            worst = max(worst, diff)
    print("failures:", failure)
    print("worst difference:", worst)




forward_kin_test()
jacobian_test()
