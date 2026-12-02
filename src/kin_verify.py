import numpy as np
import mujoco
from numpy.ma.core import allclose
from kin import fk, jacobian_point

# This python file tests the Forward Kinematics,
# and the Jacobian


# How many test do we want to run for the
TEST_RUNS = 100
# Epsilon
EPS = 1e-9
# Extract the XML, and the data, and create a list of names.
model = mujoco.MjModel.from_xml_path("mujoco_menagerie/franka_emika_panda/panda.xml")
data = mujoco.MjData(model)
names = ["link1", "link2","link3", "link4","link5", "link6", "link7", "hand"]
ids = []
for name in names:
    body_id = model.body(name).id
    ids.append(body_id)
rng = np.random.default_rng(0)

# ------------------------- Test functions -----------------------------#

# This test is designed to check/test important functions before
# ever simulating, as means of verifying its efficacy.
# by running and iterating through n-runs (TEST_RUNS).

# In this function, we take 7 random function and run them through
# fk(q),
def forward_kin_test():
    failure = 0
    worst = 0.0

    for trial in range(TEST_RUNS):
        # Get 7 random angles
        q = rng.uniform(-np.pi, np.pi, 7)
        # Put them through the fk function
        frames = fk(q)
        # Put the angles back in the
        data.qpos[:7] = q 
        mujoco.mj_kinematics(model, data)
        for i in range(8):
            # Extract the positional and rotational features from the T-Matrix
            my_pos = frames[i][:3, 3]
            my_rot = frames[i][:3, :3]
            # MuJocos frame fro the same body
            mj_pos = data.xpos[ids[i]]
            mj_rot = data.xmat[ids[i]].reshape(3, 3)
            #Are they matching?
            if not np.allclose(my_pos, mj_pos) or not np.allclose(my_rot, mj_rot):
                failure = failure + 1
                print("mismatch: trail", trial, "body", names[i])

            # track THE biggest difference seen so far
            pos_diff = np.max(np.abs(my_pos - mj_pos))
            rot_diff = np.max(np.abs(my_rot - mj_rot))
            # What is THE worst max error we got?
            worst = max(worst, pos_diff)
            worst = max(worst, rot_diff)
    print("failures:", failure)
    print("worst difference:", worst)



def jacobian_test():
    # Setup the random number variable
    rng = np.random.default_rng(1)
    # Local variables for the function
    # In the scenario we have a failure, we
    # can update the counter
    failure = 0
    worst = 0
    # Run through the loop
    for trial in range(TEST_RUNS):
        epsilon = 1e-6
        # Get 7 random angles
        q = rng.uniform(-np.pi, np.pi,7)
        #Put them in the fk function
        frames = fk(q)
        #Get the jacoabian
        J = jacobian_point(frames, frames[7][:3, 3], 7)
        #Iterate 7 times go
        for j in range(7):
            dq = np.zeros(7)
            dq[j] = epsilon
            frames_plus = fk(q + dq)
            frames_minus = fk(q - dq)
            p_plus = frames_plus[7][:3, 3]
            p_minus = frames_minus[7][:3, 3]
            num_col = (p_plus - p_minus) / (2 * epsilon)
            if not np.allclose(num_col, J[:, j], atol=epsilon):
                failure = failure + 1
                print("Trial:", trial, "| joint:", j)
            diff = np.max(np.abs(num_col - J[:, j]))
            worst = max(worst, diff)
    print("failures:", failure)
    print("worst difference:", worst)




def jacobian_links_tests():
    rng = np.random.default_rng(2)
    EPS = 1e-6
    failure = 0
    worst = 0.0
    for trial in range(TEST_RUNS):
        q = rng.uniform(-np.pi, np.pi, 7)
        frames = fk(q)
        for k in range(1,8):
            point = frames[k - 1][:3, 3]
            J = jacobian_point(frames, point, k)
            for j in range(7):
                dp = np.zeros(7)
                dp[j] = EPS
                frame_plus = fk(q + dp)
                frame_minus = fk(q - dp)
                p_plus = frame_plus[k - 1][:3, 3]
                p_minus = frame_minus[k - 1][:3, 3]
                num_col = (p_plus - p_minus) / (2 * EPS)
                if not np.allclose(num_col, J[:, j], atol=EPS):
                    failure = failure + 1
                    print("Trial:", trial, "| joint:", j)
                diff = np.max(np.abs(num_col - J[:, j]))
                worst = max(worst, diff)
    print("failures:", failure)
    print("worst difference:", worst)



print("Number of tests: ", TEST_RUNS)
# Test the Forwared Kinematics
print("Running the forward kinematics test (forward_kin_test)")
forward_kin_test()
# Test the Jacobian
print("Running the jacobian test (jacobian_test)")
jacobian_test()
# Test the Jacobian Links
print("Running the jacobian test links (jacobian_test_links)")
jacobian_links_tests()
