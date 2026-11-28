#
# Kinematics python code written by Christopher A. Mendoza
#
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

# Calculate the Tangent(may not use, just here in case)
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

# each offset is measure from the parent link's frame
LINK_OFFSETS = [
    np.array([0.0,  0.0,     0.333]),   # link1
    np.array([0.0,  0.0,     0.0  ]),   # link2
    np.array([0.0, -0.316,   0.0  ]),   # link3
    np.array([0.0825, 0.0,    0.0  ]),  # link4
    np.array([-0.0825, 0.384, 0.0]),    # link5
    np.array([0.0, 0.0, 0.0]),          # link6
    np.array([0.088, 0.0, 0.0]),        # link7
]
# The commmand not only gave us the positions but also the angles to which it is at.
# For example, quat="1 1 0 0", its layed like this quat: w x y z, w is equal to cos(θ/2).
# The way calculate it is via atan((insert what angle is rotating), w). For instance given
# quat="1 1 0 0" => atan(1, 1) = 2 * 45° = 90°. If x = -1 on the quat xml, then its -90°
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

# This function takes both the rotational and positional aspects, and combines
# into the transformation matrix
def tran_matrix(R, p):
    T = np.eye(4) # We have a 4x4 Identity Matrix
    #Next we just enter our Rotational and Positional Aspects
    T[:3, :3] = R
    T[:3, 3] = p
    return T


# In the Fk, we calcuate each joint taking the rotational matrix for each of
# the 7 joints. Then after calculating R_local, we combine it with the positional aspect (or LINK_OFFSET)
# after getting the transformation matrix, we then multiply with next transformational matrix.
# Really, this is the getting T_07, after multiplying all of the transformational matracies, as such
# T_07 = T_01 T_12 T_23 T_34 T_45 T_56 T_67
def fk(q):
    T = np.eye(4)
    frames=[]
    for i in range(7):
        # The fixed roation sets which way this joint's axis points, and then
        # the joint angle rotates about the axis.
        R_local = LINK_FIXED_ROT[i] @ Rz(q[i])
        T_local = tran_matrix(R_local, LINK_OFFSETS[i])
        # the childs offest is in the parents frame, so it goes on the right, and this
        # updates rotation and position together.
        T = T @ T_local
        frames.append(T)
    # Since it has not joint, and its fixed after link 7
    T_hand = T @ tran_matrix(HAND_OFFSET_ROT, HAND_OFFSET)
    frames.append(T_hand)
    return frames

# Jacobian function calculates
def jacobian_point(frames, point, k):
    J = np.zeros((3, 7))
    for j in range(0, k - 1 ):
        z = frames[j][:3, 2]
        p = frames[j][:3, 3]
        J[:, j] = np.cross(z, point - p)
    return J




if __name__ == "__main__":
    # This helps remove any weird floating point results that are effectively
    # really close to 0.
    # Before -> -1.2246468e-16
    # After -> -0
    np.set_printoptions(precision=4, suppress=True)

    # Set our 7 joint angles to zero.
    q = np.zeros(7)

    frames = fk(q)
    print(frames[-1][:3, 3])

    for i in range(7):
        print(i + 1, frames[i][:3, 0])
    print(frames[6][:3, 2])

    # Testing the jacaobian
    J = jacobian_point(frames, frames[7][:3, 3], 7)
    print(J[:, 0])
