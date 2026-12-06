import numpy as np
from kin import arm_clearence,  fk, jacobian_point
from kin import JOINT_LOWER, JOINT_UPPER
LAMBDA = 0.01 # This is our damping factor, keeping it safe from singularity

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
