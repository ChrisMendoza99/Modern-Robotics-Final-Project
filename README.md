# Modern Robotics - Final Project 🦾

The goal of this is to have a robotic arm move from point A to point B, while attempting avoid a collision with
an object in its way. Two controllers were developed to demonstrate the efficacy of the controller, they are the
Basic controller and the Avoidance controller, both follow the same path from point A to point B. The difference
is that the avoidance controller utilizes the arm's null space to push away from the sphere, and still keep to the same path.

All kinematics, Jacobians and controllers are written from scratch with NumPy.
MuJoCo is used **only** as the physics simulator and renderer; no robotics library
functions and no ROS/ROS2 are used in the controllers.

**Homepage:** [Project homepage](https://chrismendoza99.github.io/Modern-Robotics-Final-Project/)

---

## Demo

| Basic controller | Avoidance controller |
|---|---|
| ![basic](videos/basic_controller.gif) | ![avoid](videos/avoid_controller.gif) |

Green line: desired path (A → B). Red line: the path the hand actually took.
The text in the corner shows the time and the arm's clearance to the sphere.

---

## Results

Sphere radius 0.10 m, links modeled as 0.09 m-radius tubes, move duration 8 s.

| Controller | Max tracking error | Min clearance |
|---|---|---|
| Basic | 4.7 mm | **−142 mm** (collision) |
| Avoidance | 9.6 mm | **+13 mm** (clear) |

![clearance](data_results/Error_and_Clearance_version2.png)


The following plot above shows 2 separate graphs, error and clearance. It illustrates the clear exchange when having a robotics move out of the way of an object, with the basic controls error being more minimal versus the avoidance errors, and this also is shown in the clearance, where the avoidance does avoid the sphere at the cost of tracking error. 

---

## Files

| File | Purpose |
|---|---|
| `kin.py` | Forward kinematics, Jacobian, clearance between arm and sphere |
| `controllers.py` | Desired path, damped pseudoinverse, basic and avoidance controllers |
| `kin_verify.py` | Checks FK against MuJoCo and the Jacobian against finite differences |
| `simulate.py` | Runs either controller in MuJoCo, draws the paths, logs results |
| `draw.py` | Helpers for drawing the paths and status text in the viewer |
| `plots.py` | Makes the error/clearance plots |
| `data_results/` | Logged data (`.npz`) and plots |
| `videos/` | Recordings of both controllers |

---

## How to run

Tested on **Ubuntu 24.04** with Python 3.12 and MuJoCo 4.0.1.

(The following code was developed on Arch Linux, however out necessity, distrobox
was used in order to run **Ubuntu 24.04** on the system, and further alleviate any
issues in terms of compatibility. )


### 1. System packages

```bash
sudo apt update
sudo apt install -y git python3-venv python3-pip python3-tk libegl1 ffmpeg
```

### 2. Get the code and the robot model

```bash
git clone https://github.com/ChrisMendoza99/Modern-Robotics-Final-Project.git
cd Modern-Robotics-Final-Project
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
python src/kin_verify.py              # checks the kinematics and Jacobian (all tests should report 0 failures)
python src/controllers.py         # quick math-only test of both controllers (no window)
python src/simulate.py basic      # basic controller in the MuJoCo viewer
python src/simulate.py avoid      # avoidance controller in the MuJoCo viewer
python src/plots.py               # Plots the Error and clearance
```

Close the viewer window after the move finishes; `simulate.py` then prints the max
tracking error and min clearance and saves the data to `data_results/`.

### Troubleshooting

- **`No module named mujoco`** — the virtual environment isn't active; run `source .venv/bin/activate`.
- **Model file not found** — run the commands from inside the project folder, and check that `mujoco_menagerie/` is there.
- **Viewer window doesn't open (WSL)** — run `wsl --update` in Windows PowerShell, then `wsl --shutdown`, and try again.

---

## How it works
Both controllers use the same equations/functions, but the more relevant:
- **Forward kinematics** - This takes in the 7 joint angles, and then it gives the pose of both the links and the hand. Then with the pose, it is then for the hand's position in order to measure the tracking error, and the joint's position axis in order to build the Jacobian.
- **Jacobian** - In the context of controller, it determines the speed of a point by a joint.
- **Damped Psuedo-Inverse** - The damped psuedo-inverse is used in order to turn the end-effector velocity into joint speeds, while the damping aspect prevents any and all blow ups near the singularities.
- **Basic controller** - With those 3, the basic controller can then follow the path velocity, with a P correction (thats the feedback gain). Although it tracks it correctly, it does not avoid the object. Thus, making the robotic arm collide with the sphere object.
- **Avoidance controller** - Does the same process as the Basic controller, only now it includes the null-space terms in it, which adds the internal joint velocity.


### Why the basic controller fails
The basic controller fails because it only tracks the end-effectors, while picking the minimum joint motion. Thus it never uses the Null Space on the arm.

### How the avoidance controller fixes it
The avoidance controller fixes what the basic controller does, implementing methods that computes and push away from it and passes that push through the null space projector, so the arm reshapes itself around the sphere while the end-effector keeps following its path.

### Verification - (via kin_verify.py)

      Number of tests:  100
      Running the forward kinematics test (forward_kin_test)
      failures: 0
      worst difference: 3.491228059600282e-08
      Running the jacobian test (jacobian_test)
      failures: 0
      worst difference: 1.6988610518353653e-10
      Running the jacobian test links (jacobian_test_links)
      failures: 0
      worst difference: 1.671182914275704e-10
---
This is to verify whether or not the functions in place work was intended by measuring testing the forward kinematics, jacobian. This to verify before hand that the functions work as intended before running the simulation.

## Parameters

| Name | Value | Meaning |
|---|---|---|
| `duration` | 8.0 s | Time for the move from A to B. |
| `feedback_gain` | 5.0 | Its K term in the systems P-Controller.  |
| `LAMBDA` | 0.01 | This serves as our damping factor in the psuedoinverse. |
| `sphere_r` | 0.10 m | This is the radius of the sphere. |
| `link_r` | 0.09 m | The thickness of the link. |
| `d_safe` | 0.15 m | This is the clearance distance, when arm is closed to the object, it pushes it away. |
| `gain` | 300 | This determines how strongly it pushes away once inside d_safe.   |
| `margin` | 0.3 rad | How close a joint can get to its limit push turns on. |
| `k_lim` | 50 | How strongly a joint is pushed once inside that margin. |

---
