
import numpy as np
# List of Transformation Matrices based on each joint:
#T_07 = T_01 T_12 T_23 T_34 T_45 T_56 T_67

# Useful Trig Calculation Abstractions
# Calculate the Cosine
def cosine(theta):
    rad = np.cos(theta)
    return rad
# Calculate the Sine
def sine(theta):
    rad = np.sin(theta)
    return rad
# Calculate the Tangent (useless code here - but here in case)
def tangent(theta):
    rad = np.tan(theta)
    return rad


# ================ Rotation Matrix Calculators ==========================
# Calculate the Rotational Matrix for the X-Axis
def Rx(theta):
    return np.array([
        [1,  0,  0],
        [0, cosine(theta), -sine(theta)],
        [0, sine(theta), cosine(theta)]
    ])

# Calculate the Rotational Matrix for the Z-Axis
def Rz(theta):
    return np.array([
        [cosine(theta), -sine(theta),0],
        [sine(theta), cosine(theta), 0],
        [0,  0,  1],
    ])

# Calculate the Rotational Matrix for the Y-Axis
def Ry(theta):
    return np.array([
        [cosine(theta), 0, sine(theta)],
        [0,  1,  0],
        [-sine(theta), 0, cosine(theta)],
    ])

# Useful conversions for angle to radians, and vice versa
def ang_to_rad(theta):
    return theta * (np.pi / 180)
def rad_to_ang(theta):
    return theta * (180 / np.pi)


# The way these numbers were obtained, was by looking into the XML file in the following directory
# ../panda_obstacle/mujoco_menagerie/franka_emika_panda/panda.xml
# In order to extract, on Linux using the command
# cat mujoco_menagerie/franka_emika_panda/panda.xml | grep 'body name='
# the necessary information is extracted as such:
#     <body name="link0" childclass="panda">
#  <body name="link1" pos="0 0 0.333">
#   <body name="link2" quat="1 -1 0 0">
#      <body name="link3" pos="0 -0.316 0" quat="1 1 0 0">
#        <body name="link4" pos="0.0825 0 0" quat="1 1 0 0">
#          <body name="link5" pos="-0.0825 0.384 0" quat="1 -1 0 0">
#            <body name="link6" quat="1 1 0 0">
#              <body name="link7" pos="0.088 0 0" quat="1 1 0 0">
#                <body name="hand" pos="0 0 0.107" quat="0.9238795 0 0 -0.3826834">
#                  <body name="left_finger" pos="0 0 0.0584">
#                  <body name="right_finger" pos="0 0 0.0584" quat="0 0 0 1">

# Each offset is measure from the parent link's frame, values read from the XML file
LINK_OFFSETS = [
    np.array([0.0,  0.0,     0.333]),   # link1
    np.array([0.0,  0.0,     0.0  ]),   # link2
    np.array([0.0, -0.316,   0.0  ]),   # link3
    np.array([0.0825, 0.0,    0.0  ]),  # link4
    np.array([-0.0825, 0.384, 0.0]),    # link5
    np.array([0.0, 0.0, 0.0]),          # link6
    np.array([0.088, 0.0, 0.0]),        # link7
]
#   The commmand not only # Main function for testing purposes
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    # -------------------- Constants --------------------
    # A -> B
    A = np.array([0.0, 0.0, 0.0]) # Where we start in space
    B = np.array([1.0,0.0,0.0])   # Whare we want to be at
    # T is the total time for the move
    T = 5.0
    # The position of the qpos
    q_home = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])
    J = rng.standard_normal((3, 7))

    #Test the damped psudeo-inverse
    p = damped_psuedoinverse(J, LAMBDA)
    print(J @ damped_psuedoinverse(J, 0))
    print(np.allclose(J @ p, np.eye(3)))
    print(J @ p)

    #Test the desired function
    for t in [0.0, T/2, T, 2 * T]:
        x_d, x_dot = desired(t, A, B, T)
        print("t =", t, "| x_d =", x_d, "| x_dot =", x_dot)

    #Testing without using the MuJoCo
    q = q_home.copy()
    start = fk(q)[7][:3, 3] # Our starting postion
    end = start + np.array([0.0, 0.4, 0.0]) # Our desired end goal position
    duration = 5.0 # Total duration
    dt = 0.002 # The timestep
    feedback_gain = 5.0 # K is our feedback gain
    max_err = 0.0 # The error that occurs during caculation
    n_steps = int((T + 1.0)/dt) # Convert this into a big number for conversions sake
    for k in range(n_steps):
        t = k * dt #Since we are doing approximately ~3000, we renormalize the steps
        q_dot, endf_pos, desired_pos = basic_controller(q, t, start,end, duration,feedback_gain) # Run the basic controller
        err = np.linalg.norm(desired_pos - endf_pos) # This measures the distance error
        max_err = max(max_err, err) # What is the maximum error we get when running
        q = q + q_dot * dt # calculate the new position of the joint angle by adding the displacement

    print("Our starting position at A: ", start)
    print("Our final position at B: ", end)
    print("Error: ", max_err, "mm")

    # Testing the avoidence control!
    print("Now we test the avoidance controller!")
    print("First the arm clearence")
    center = np.array([0.32, 0.20, 0.60])
    q = q_home.copy()
    max_qdot = 0.0
    min_clear = np.inf
    sphere_r = 0.06
    link_r = 0.07
    d_safe = 0.15
    gain = 300.0
    k_lim = 50
    margin = 0.3
    for k in range(n_steps):
        t = k * dt
        q_dot, x, x_d, d = avoidance_controller(q, t, start, end, duration, feedback_gain, center, sphere_r, link_r, d_safe, gain, k_lim, margin)
        err = np.linalg.norm(x_d - x)
        max_err = max(max_err, err)
        min_clear = min(min_clear, d)
        max_qdot = max(max_qdot, np.max(np.abs(q_dot)))
        q = q + q_dot * dt
    print("avoidance: max error", max_err * 1000, "mm | min clearance", min_clear * 1000,
            "mm | fastest joint", max_qdot, "rad/s")
#   gave us the positions but also the angles to which it is at.
#   For example, quat="1 1 0 0", its layed like this quat: w x y z, w is equal to cos(θ/2).
#   The way calculate it is via atan((insert what angle is rotating), w). For instance given
#   quat="1 1 0 0" => atan(1, 1) = 2 * 45° = 90°. If x = -1 on the quat xml, then its -90°
LINK_FIXED_ROT = [
    np.eye(3),              # link1
    Rx(ang_to_rad(-90)),    # link2
    Rx(ang_to_rad(90)),     # link3
    Rx(ang_to_rad(90)),     # link4
    Rx(ang_to_rad(-90)),    # link5
    Rx(ang_to_rad(90)),     # link6
    Rx(ang_to_rad(90)),     # link7
]
# This is for the Hand (End-Effector)
HAND_OFFSET = np.array([0.0, 0.0, 0.107])
HAND_OFFSET_ROT = Rz(ang_to_rad(-45))

#   cat mujoco_menagerie/franka_emika_panda/panda.xml | grep 'range' is the
#   command used in order to obtain the joint limits.
JOINT_LOWER = np.array([-2.897, -1.763, -2.897, -3.072, -2.897, -0.018, -2.897])
JOINT_UPPER = np.array([ 2.897,  1.763,  2.897, -0.070,  2.897,  3.752,  2.897])

# This function takes both the rotational matrix (3x3) and positional vector (3x1).
# and combines them into the Transformational Matrix (4x4), and returns T
def tran_matrix(R, p):
    T = np.eye(4) # We have a 4x4 Identity Matrix
    #Next we just enter our Rotational and Positional Aspects
    T[:3, :3] = R
    T[:3, 3] = p
    return T


#   In the Fk, we calcuate each joint taking the rotational matrix for each of
#   the 7 joints. Then after calculating R_local, we combine it with the positional aspect (or LINK_OFFSET)
#   after getting the transformation matrix, we then multiply with next transformational matrix.
#   Really, this is the getting T_07, after multiplying all of the transformational matracies, as such
#   It takes in as input, 7 joint angles.
def fk(q):
    T = np.eye(4)
    frames=[] # empty list

    for i in range(7):
        # The fixed roation sets which way this joint's axis points, and then
        # the joint angle rotates about the axis.
        R_local = LINK_FIXED_ROT[i] @ Rz(q[i])
        T_local = tran_matrix(R_local, LINK_OFFSETS[i])
        # the childs offest is in the parents frame, so it goes on the right, and this
        # updates rotation and position together.
        T = T @ T_local
        frames.append(T)
    # Since the hand does not have a joint, and its fixed after link 7
    T_hand = T @ tran_matrix(HAND_OFFSET_ROT, HAND_OFFSET)
    frames.append(T_hand)
    return frames

#   Gives us a (3x7) matrix mapping joint speeds
#   to the velocity of a point to the link k.
def jacobian_point(frames, point, k):
    J = np.zeros((3, 7))
    for j in range(k):
        z = frames[j][:3, 2]
        p = frames[j][:3, 3]
        J[:, j] = np.cross(z, point - p)
    return J


#   To keep the certain values whithin a specified range
def clamp(n, min_val, max_val):
    if n < min_val:
        return min_val
    elif n > max_val:
        return max_val
    return n

#   The point on the segment a -> b nearest to c. Projects c onto
#   the line (s), clamps s to [0,1] so the point stays on the
#   segment, and handles zero-length segments
def closest_point_on_segment(a, b, c):
    length_sq = np.dot(b - a, b - a)
    if length_sq < 1e-9:
        return a
    s = np.dot(c - a, b - a) / length_sq
    s = clamp(s, 0.0, 1.0) #Clamp down on the range to make sure it does not deviate away
    p = a + s *(b - a)
    return p

#   Checks that all 7 link segments and returns the
#   smallest surface-to-surface distance to the sphere,
#   the closest point on the arm, and which link it's
#   on. Links are modeled as tubes of radius "link_r"
#   around the centerlines
def arm_clearence(frames, center, sphere_r, link_r):
    best_clearence = np.inf
    best_p = None
    best_k = 0
    for j in range(7):
        a = frames[j][:3, 3]
        b = frames[j + 1][:3, 3]
        p = closest_point_on_segment(a, b, center)
        clearence = np.linalg.norm(center - p) - sphere_r - link_r
        if clearence < best_clearence:
            best_clearence = clearence
            best_p = p
            best_k = j + 1

    return best_clearence, best_p, best_k
