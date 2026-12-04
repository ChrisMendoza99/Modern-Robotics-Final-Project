# Obstacle-Avoiding Trajectory Tracking for the Franka Panda 🦾

<!-- TODO (your words): 2–3 sentences on the goal. Suggested points:
     the hand follows a straight line from A to B; a basic controller tracks it but the
     arm runs into a sphere; the designed controller tracks the same line while keeping
     the arm clear, using the arm's spare (null-space) motion. -->
The goal of this is to have a robotic arm move from point A to point B, while attempting avoid a collision with
an object in its way. Two controllers were developed to demonstrate the efficacy of the controller, they are the
Basic controller and the 


All kinematics, Jacobians and controllers are written from scratch with NumPy.
MuJoCo is used **only** as the physics simulator and renderer; no robotics library
functions and no ROS/ROS2 are used in the controllers.

**Homepage:** <!-- TODO: https://<your-username>.github.io/<repo>/ -->

---

## Demo

| Basic controller | Avoidance controller |
|---|---|
| <video src="videos/basic_controller_videos.mp4" controls width="300"></video> | <video src="videos/avoid_controller_videos.mp4" controls width="300"></video> |

Green line: desired path (A → B). Red line: the path the hand actually took.
The text in the corner shows the time and the arm's clearance to the sphere.

---

## Results

Sphere radius 0.10 m, links modeled as 0.09 m-radius tubes, move duration 8 s.

| Controller | Max tracking error | Min clearance |
|---|---|---|
| Basic | 4.7 mm | **−142 mm** (collision) |
| Avoidance | 9.6 mm | **+13 mm** (clear) |

<!-- TODO: add the plots, e.g. ![Clearance](results/clearance.png) -->

<!-- TODO (your words): one short paragraph on what the plots show and the trade-off
     (a few mm more tracking error in exchange for staying clear). -->

---

## Files

| File | Purpose |
|---|---|
| `kin.py` | Forward kinematics, Jacobian, clearance between arm and sphere |
| `controllers.py` | Desired path, damped pseudoinverse, basic and avoidance controllers |
| `verify.py` | Checks FK against MuJoCo and the Jacobian against finite differences |
| `simulate.py` | Runs either controller in MuJoCo, draws the paths, logs results |
| `draw.py` | Helpers for drawing the paths and status text in the viewer |
| `plots.py` | <!-- TODO: your plot script's real name --> Makes the error/clearance plots |
| `results/` | Logged data (`.npz`) and plots |
| `videos/` | Recordings of both controllers |

---

## How to run

Tested on **Ubuntu 24.04** with Python 3.12 and MuJoCo 4.0.1.
(I developed on Arch Linux inside an Ubuntu 24.04 container using distrobox.)
On Windows, use WSL2 with Ubuntu; the viewer window needs Windows 11 (WSLg).

### 1. System packages

```bash
sudo apt update
sudo apt install -y git python3-venv python3-pip libegl1 ffmpeg
```

### 2. Get the code and the robot model

```bash
git clone https://github.com/ChrisMendoza99/panda-obstacle-avoidance.git
cd panda-obstacle-avoidance
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie.git
```

The Panda model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
and must sit inside the project folder (it is not included in this repository).

### 3. Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run

```bash
python verify.py              # checks the kinematics and Jacobian (all tests should report 0 failures)
python controllers.py         # quick math-only test of both controllers (no window)
python simulate.py basic      # basic controller in the MuJoCo viewer
python simulate.py avoid      # avoidance controller in the MuJoCo viewer
python plots.py               # TODO: real file name; makes the plots from results/
```

Close the viewer window after the move finishes; `simulate.py` then prints the max
tracking error and min clearance and saves the data to `results/`.

### Troubleshooting

- **`No module named mujoco`** — the virtual environment isn't active; run `source .venv/bin/activate`.
- **Model file not found** — run the commands from inside the project folder, and check that `mujoco_menagerie/` is there.
- **Viewer window doesn't open (WSL)** — run `wsl --update` in Windows PowerShell, then `wsl --shutdown`, and try again.

---

## How it works

<!-- TODO (your words) for each part. Equations you may want to include:

  Forward kinematics:   T_0i = T_01 · T_12 · … ,  each T = [R_fixed·Rz(q_i)  p; 0 1]
  Jacobian column j:    J_j = z_j × (p − p_j)
  Damped pseudoinverse: J⁺ = Jᵀ (J Jᵀ + λ² I)⁻¹
  Basic controller:     q̇ = J⁺ (ẋ_d + K (x_d − x))
  Avoidance controller: q̇ = J⁺ (ẋ_d + K (x_d − x)) + (I − J⁺J) q̇₀
                        q̇₀ = gain (d_safe − d) J_cᵀ n  (+ joint-limit push)
-->

### Why the basic controller fails
<!-- TODO -->

### How the avoidance controller fixes it
<!-- TODO -->

### Verification
<!-- TODO: FK matches MuJoCo (0 failures / 100 poses), Jacobian matches finite differences
     (hand and every link, 0 failures). -->

---

## Parameters

| Name | Value | Meaning |
|---|---|---|
| `duration` | 8.0 s | Time for the move from A to B |
| `feedback_gain` | 5.0 | <!-- TODO --> |
| `LAMBDA` | 0.01 | <!-- TODO --> |
| `sphere_r` | 0.10 m | <!-- TODO --> |
| `link_r` | 0.09 m | <!-- TODO --> |
| `d_safe` | 0.15 m | <!-- TODO --> |
| `gain` | 300 | <!-- TODO --> |
| `margin` | 0.3 rad | <!-- TODO --> |
| `k_lim` | 50 | <!-- TODO --> |

---

## References

- Caltech ME115 course handout on the damped pseudo-inverse:
  https://robotics.caltech.edu/~jwb/courses/ME115/handouts/damped.pdf
- MuJoCo: https://mujoco.org
- MuJoCo Menagerie (Franka Panda model): https://github.com/google-deepmind/mujoco_menagerie
<!-- TODO: course textbook / lecture notes -->
