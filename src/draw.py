#
# Drawing helpers for the MuJoCo viewer (presentation only, no control logic).
#
# These add extra shapes to a scene that are only drawn, never simulated:
# the desired straight path from A to B, and the path the hand actually took.
#
import numpy as np
import mujoco

GREEN = [0.1, 0.9, 0.1, 1.0]   # desired path
RED = [0.9, 0.1, 0.1, 1.0]     # actual hand path

# This function we for implementing the line in the simulation, for both the
# avoidance and basic controller
def add_line(scene, p_from, p_to, rgba, width=4.0):
    if scene.ngeom >= scene.maxgeom:
        return  # scene is full; skip instead of crashing
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.zeros(3), np.zeros(3),
                        np.eye(3).flatten(), np.array(rgba, dtype=np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, width,
                         np.asarray(p_from, dtype=np.float64),
                         np.asarray(p_to, dtype=np.float64))
    scene.ngeom += 1


# This function actually draw the path between the starting point and the actual desired
# point we want to be at.
def draw_paths(scene, start, end, hand_points):
    scene.ngeom = 0
    add_line(scene, start, end, GREEN)
    for i in range(len(hand_points) - 1):
        add_line(scene, hand_points[i], hand_points[i + 1], RED)

# This displays the text in the simulation.
def status_text(t, d):
    if d is None:
        return f"t = {t:.2f} s"
    state = "CLEAR" if d > 0 else "COLLISION"
    return f"t = {t:.2f} s | clearance = {d * 1000:.1f} mm | {state}"
