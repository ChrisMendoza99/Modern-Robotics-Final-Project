import numpy as np
import matplotlib.pyplot as plt


# Load the npz files into their respective axis's
with np.load("data_results/results_avoid.npz") as data1, np.load("data_results/results_basic.npz") as data2:
    x1, y1 = data1["t"], data1["err"]
    x2, y2 = data2["t"], data2["err"]
    x3, y3 = data1["t"], data1["clear"]
    x4, y4 = data2["t"], data2["clear"]


# Create fig, and 2 separate cols of subplots
fig, (ax1, ax2) = plt.subplots(1,2,figsize=(10,4))


# Display for the Error
ax1.plot(x1, y1 * 1000, color="tab:Red", label="Avoidance")
ax1.plot(x2, y2 * 1000, color="tab:Green", label="Basic", linestyle="--")
ax1.set_title("Robotic Arm Error: Avoidance vs. Basic")
ax1.set_xlabel("Time (s)")
ax1.set_ylabel("Error (mm)")
ax1.grid(True)
ax1.legend()

# Display for the clearence
ax2.plot(x3, y3 * 1000, color="tab:Red", label="Avoidance")
ax2.plot(x4, y4 * 1000, color="tab:Green", label="Basic", linestyle="--")
ax2.set_title("Robotic Arm Clearance: Avoidance vs. Basic")
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Clearance (mm)")
ax2.grid(True)
ax2.legend()

# Plot the graph
plt.tight_layout()
plt.savefig("data_results/Error_and_Clearance_version2.png", dpi=300, bbox_inches="tight")
plt.show()
