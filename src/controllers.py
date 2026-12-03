import numpy as np
from kin import arm_clearence,  fk, jacobian_point
from kin import JOINT_LOWER, JOINT_UPPER
LAMBDA = 0.01

# This gets the desired positional and positional velocity
def desired(t, start, end, duration):
    t = min(t, duration)
    tau = t / duration                                  # the fraction of time that has passed

    progress = 3 * tau**2 - 2 * tau**3                  # s(t) is the fraction of the path covered
    progress_rate = (6 * tau - 6 * tau**2) / duration   # This is the derivative of s(t) or progress as its called (ds/dt)

    position = start + progress * (end - start)         # x_d(t)
    velocity = progress_rate * (end - start)            # ẋ_d(t) (dx_d / dt)

    return position, velocity

# We use the damping to handle the singularities
def damped_psuedoinverse(J, lam):
    A = J @ J.T + lam**2 * np.eye(3)
    X = np.linalg.solve(A, J)
    return X.T

# This basic controller does a couple of things, but the tl;dr, it gets the velocity of the joint.
# q -> joint angle
# t -> Time
# start -> The starting position we want to be at
# end -> The position we want to be at
# duration -> The total time to get there e.g 5 seconds
# feedback_gain -> Feedback Gain
def basic_controller(q, t, start, end, duration, feedback_gain):
    frames = fk(q)
    endf_pos = frames[7][:3, 3]
    J = jacobian_point(frames, endf_pos, 7)
    desired_pos, desired_vel = desired(t, start, end, duration)
    vel = desired_vel + feedback_gain * (desired_pos - endf_pos)
    q_dot = damped_psuedoinverse(J, LAMBDA) @ vel
    return q_dot, endf_pos, desired_pos


# This avoidance controller is used make sure we do not collide with the object.
# q -> joint angle
# t -> Time
# start -> The starting position we want to be at
# end -> The position we want to be at
# durtaion -> The total time to get there e.g 5 seconds
# feedback_gain -> Feedback Gain
# center -> the speheres center
# sphere_r -> radius of the sphere
# d_safe -> the clearence distance, below which obstacle push is enabled. As the arm gets closer, the push on it grows
# link_r -> The thickness of each link
# gain -> How strongly do we want a joint to be pused away from the sphere once in range of d_safe?
# margin -> How close a joint can get to its limit before the limit push is enabled on
# k_lim -> How strongly a joint is puched back once it is inside the margin
def avoidance_controller(q, t, start, end, duration, feedback_gain, center, sphere_r, link_r, d_safe, gain, k_lim, margin):
    # tracking of the controller
    frames = fk(q)
    endf_effector = frames[7][:3, 3]
    J = jacobian_point(frames, endf_effector, 7)
    J_pinv = damped_psuedoinverse(J, LAMBDA)
    desired_pos, desired_vel = desired(t, start, end, duration)
    q_dot = J_pinv @ (desired_vel + feedback_gain * (desired_pos - endf_effector))
    # Create the secondary motion q_dot_0, starting from nothing
    q_dot_0 = np.zeros(7)

    # Obstacle push, when the arm approaches the
    # object it will know the distance to which it
    # is approaching, by using the arm_clearence
    best_clearence, p, k = arm_clearence(frames, center, sphere_r, link_r)
    if best_clearence < d_safe:
        n = (p - center) / np.linalg.norm(p - center)
        J_c = jacobian_point(frames, p, k)
        q_dot_0 = q_dot_0 + gain * (d_safe - best_clearence) * (J_c.T @ n)

    # Joint Limit push and checked, to make sure
    # that joints do not go pass their mechanical
    # limit
    for i in range(7):
        if q[i] > JOINT_UPPER[i] - margin:
            q_dot_0[i] = q_dot_0[i] - k_lim * (q[i] - (JOINT_UPPER[i] - margin))
        if q[i] < JOINT_LOWER[i] + margin:
            q_dot_0[i] = q_dot_0[i] + k_lim * ((JOINT_LOWER[i] + margin) - q[i])

    # Filter throught the q_dot_0 through the null space, so it can't move the hand, then add it
    N = np.eye(7) - J_pinv @ J
    q_dot = q_dot + N @ q_dot_0

    return q_dot, endf_effector, desired_pos, best_clearence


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
