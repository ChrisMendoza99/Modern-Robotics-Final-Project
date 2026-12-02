import numpy as np
import mujoco as mj
from kin import arm_clearence, fk, jacobian_point
from kin import JOINT_LOWER, JOINT_UPPER
LAMBDA = 0.01

# This gets use the positional and positional velocity
def desired(t, A, B, T):
    t = min(t, T)
    s = 3*(t/T)**2 - 2*(t/T)**3
    s_dot = 6*t/T**2 - 6*t**2/T**3
    x_d = A + s*(B-A)
    x_dot = s_dot*(B-A)
    return x_d, x_dot

# We implement the psuedo-inverse in order to
# avoid singularity issues.
def damped_psuedoinverse(J, lam):
    A = J @ J.T + lam**2 * np.eye(3)
    X = np.linalg.solve(A, J)

    return X.T

# This basic controller does a couple of things, but the tl;dr, it gets the velocity of the joint.
# q -> Angle
# t -> Time
# A -> The starting position we want to be at
# B -> The position we want to be at
# T -> The total time to get there e.g 5 seconds
# K -> Error Correction
def basic_controller(q, t, A, B, T, K):
    frames = fk(q)
    x = frames[7][:3, 3]
    J = jacobian_point(frames, x, 7)
    x_d, x_dot = desired(t, A, B, T)
    v = x_dot + K * (x_d - x)
    q_dot = damped_psuedoinverse(J, LAMBDA) @ v
    return q_dot, x, x_d


# This avoidance controller is used make sure we do not collide with the
# object.
# q -> Angle
# t -> Time
# A -> The starting position we want to be at
# B -> The position we want to be at
# T -> The total time to get there e.g 5 seconds
# K -> Error Correction
# center -> the speheres center
# sphere_r -> radius of the sphere

def avoidance_controller(q, t, A, B, T, K, center, sphere_r, link_r, d_safe, gain, k_lim, margin):
    # tracking of the controller
    frames = fk(q)
    x = frames[7][:3, 3]
    J = jacobian_point(frames, x, 7)
    J_pinv = damped_psuedoinverse(J, LAMBDA)
    x_d, x_dot = desired(t, A, B, T)
    q_dot = J_pinv @ (x_dot + K * (x_d - x))
    # Create the secondary motion q_dot_0, starting from nothing
    q_dot_0 = np.zeros(7)

    # Obstacle push, when the motor approaches the
    # object it will know the distance to which it
    # is approaching, by using the arm_clearence
    d, p, k = arm_clearence(frames, center, sphere_r, link_r)
    if d < d_safe:
        n = (p - center) / np.linalg.norm(p - center)
        J_c = jacobian_point(frames, p, k)
        q_dot_0 = q_dot_0 + gain * (d_safe - d) * (J_c.T @ n)

    # Joint Limit push and checked, in the scenario where our
    # motors break off course
    for i in range(7):
        if q[i] > JOINT_UPPER[i] - margin:
            q_dot_0[i] = q_dot_0[i] - k_lim * (q[i] - (JOINT_UPPER[i] - margin))
        if q[i] < JOINT_LOWER[i] + margin:
            q_dot_0[i] = q_dot_0[i] + k_lim * ((JOINT_LOWER[i] + margin) - q[i])

    # Filter throught the q_dot_0 through the null space, so it can't move the hand, then add it
    N = np.eye(7) - J_pinv @ J
    q_dot = q_dot + N @ q_dot_0

    return q_dot, x, x_d, d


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
    A = fk(q)[7][:3, 3]
    B = A + np.array([0.0, 0.4, 0.0])
    T = 5.0 # Total time
    dt = 0.002 # The timestep
    K = 5.0 # K is our Error Correction
    max_err = 0.0 # The error that occurs during caculation
    n_steps = int((T + 1.0)/dt) # Convert this into a big number for conversions sake
    for k in range(n_steps):
        t = k * dt #Since we are doing approximately ~3000, we renormalize the steps
        q_dot, x, x_d = basic_controller(q, t, A,B,T,K) # Run the basic controller
        err = np.linalg.norm(x_d - x) # This measures the distance error, not any percentage!
        max_err = max(max_err, err) # What is the maximum error we get when running
        q = q + q_dot * dt # caculate the position of the End-Effector

    print("Our starting position at A: ", A)
    print("Our final position at B: ", q)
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
        q_dot, x, x_d, d = avoidance_controller(q, t, A, B, T, K, center, sphere_r, link_r, d_safe, gain, k_lim, margin)
        err = np.linalg.norm(x_d - x)
        # if err > max_err:
        #     max_err = err
        max_err = max(max_err, err)
        # if d < min_clear:
        #     min_clear = d
        min_clear = min(min_clear, d)
        # if np.max(np.abs(q_dot)) > max_qdot:
        #     max_qdot = np.max(np.abs(q_dot))
        max_qdot = max(max_qdot, np.max(np.abs(q_dot)))
        q = q + q_dot * dt
    print("avoidance: max error", max_err * 1000, "mm | min clearance", min_clear * 1000,
            "mm | fastest joint", max_qdot, "rad/s")
