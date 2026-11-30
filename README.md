
# Modern Robotics Final Project 🦾

The goal of this project to create a controllers that moves a robotic arm from point A to point B, while avoiding any obstacles in the way. By doing this, this project demonstrates efficacy and understanding of the concepts in Modern Robotics. No code from ROS/ROS2 was used in the project or any related Robotics Library. MuJoCo was used for the simulation and rendering of the robotic arm, while all the kinematics, jacobians and controllers are all written just using numpy.
## Demo
(include videos/gifs)
## The Files

- **kin.py**: This file holds the most important functions that are used for robotics (e.g Trig Functions, Rotation Matracies, Transformation Matrix and the Jacobian Matrix)
- **kin_verify.py**: This file is used to verify the efficacy of the functions in the kin.py file.
- **controllers.py**: This file holds our acutally holds our basic_controller function that is acutally used for controlling the robotic in MuJoCo


## How to run
This code was runned locally on the system, however in order to make sure this project is in line with the pre-requisite, this project uses Distrobox, a docker like wrapper that allows my system to run Ubuntu 24.04, allowing me to run it on top of my system (for context, my system is running Arch Linux).
