import numpy as np
import mujoco
from numpy.ma.core import allclose
from kin import fk

model = mujoco.MjModel.from_xml_path("mujoco_menagerie/franka_emika_panda/panda.xml")
data = mujoco.MjData(model)
names = ["link1", "link2","link3", "link4","link5", "link6", "link7", "hand"]
ids = []
for name in names:
    body_id = model.body(name).id
    ids.append(body_id)
rng = np.random.default_rng(0)
failure = 0
worst = 0.0

for trial in range(100):
    q = rng.uniform(-np.pi, np.pi, 7)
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
        if pos_diff > worst:
            worst = pos_diff
        if rot_diff > worst:
            worst = rot_diff

print("failures:", failure)
print("worst difference:", worst)
