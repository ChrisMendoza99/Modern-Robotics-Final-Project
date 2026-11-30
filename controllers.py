import numpy as np
import mujoco as mj
from kin import fk, jacobian_point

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
    K = 5.0
    max_err = 0.0
    n_steps = int((T + 1.0)/dt)
    for k in range(n_steps):
        t = k * dt
        q_dot, x, x_d = basic_controller(q, t, A,B,T,K)
        err = np.linalg.norm(x_d - x) # This measures the distance error, not any percentage!
        max_err = max(max_err, err)
        q = q + q_dot * dt

    print("Our starting position at A: ", A)
    print("Our final position at B: ", q)
    print("Error: ", max_err, "mm")
