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


def add_line(scene, p_from, p_to, rgba, width=4.0):
    """Add one line segment from p_from to p_to to the scene.

    scene: an mjvScene, e.g. viewer.user_scn (live viewer) or renderer.scene (offscreen)
    """
    if scene.ngeom >= scene.maxgeom:
        return  # scene is full; skip instead of crashing
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.zeros(3), np.zeros(3),
                        np.eye(3).flatten(), np.array(rgba, dtype=np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, width,
                         np.asarray(p_from, dtype=np.float64),
                         np.asarray(p_to, dtype=np.float64))
    scene.ngeom += 1


def draw_paths(scene, A, B, hand_points):
    """Redraw both paths: clears the scene's extra shapes, then adds
    the desired line A -> B (green) and the recorded hand path (red)."""
    scene.ngeom = 0
    add_line(scene, A, B, GREEN)
    for i in range(len(hand_points) - 1):
        add_line(scene, hand_points[i], hand_points[i + 1], RED)


def status_text(t, d):
    """Text for the top-left corner, like: t = 3.20 s | clearance = 45.1 mm | CLEAR"""
    if d is None:
        return f"t = {t:.2f} s"
    state = "CLEAR" if d > 0 else "COLLISION"
    return f"t = {t:.2f} s | clearance = {d * 1000:.1f} mm | {state}"
