
import os
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# Settings
# ==========================================

INPUT_DIR = "ising_temperature_results"
OUTPUT_DIR = "ising_temperature_results"

LATTICE_SIZES = [5, 10, 15, 20]

COLORS = {
    5: "red",
    10: "blue",
    15: "green",
    20: "orange"
}

# Theoretical critical temperature
THEORETICAL_TC = 2.269185

os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams["font.size"] = 12

# ==========================================
# 1. Mean absolute magnetization comparison
# ==========================================

plt.figure(figsize=(9, 6))

for L in LATTICE_SIZES:

    input_path = os.path.join(
        INPUT_DIR,
        f"L_{L}",
        "calculated_results.npz"
    )

    if not os.path.exists(input_path):
        print(f"File not found: {input_path}")
        continue

    data = np.load(input_path)

    temperatures = data["temperatures"]
    mean_magnetizations = data["mean_magnetizations"]

    plt.plot(
        temperatures,
        mean_magnetizations,
        color=COLORS[L],
        marker="o",
        markersize=3,
        linewidth=1.8,
        label=f"L = {L}"
    )

# Theoretical critical temperature
plt.axvline(
    x=THEORETICAL_TC,
    color="black",
    linestyle="--",
    linewidth=2,
    label=f"Theoretical Tc = {THEORETICAL_TC:.3f}"
)

plt.xlabel("Temperature (T)")
plt.ylabel("Mean Absolute Magnetization")
plt.title("Mean Absolute Magnetization vs Temperature")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "magnetization_comparison.png"
    ),
    dpi=300
)

plt.close()

# ==========================================
# 2. Magnetic susceptibility comparison
# ==========================================

plt.figure(figsize=(9, 6))

print("\n===== Critical temperatures from susceptibility peaks =====")

for L in LATTICE_SIZES:

    input_path = os.path.join(
        INPUT_DIR,
        f"L_{L}",
        "calculated_results.npz"
    )

    if not os.path.exists(input_path):
        print(f"File not found: {input_path}")
        continue

    data = np.load(input_path)

    temperatures = data["temperatures"]
    susceptibilities = data["susceptibilities"]

    # Plot susceptibility curve
    plt.plot(
        temperatures,
        susceptibilities,
        color=COLORS[L],
        marker="o",
        markersize=3,
        linewidth=1.8,
        label=f"L = {L}"
    )

    # Find maximum susceptibility
    peak_index = np.argmax(susceptibilities)

    critical_temperature = temperatures[peak_index]
    peak_susceptibility = susceptibilities[peak_index]

    # Plot the peak point
    plt.scatter(
        critical_temperature,
        peak_susceptibility,
        color=COLORS[L],
        edgecolors="black",
        linewidths=0.8,
        s=100,
        zorder=5,
        label=f"Peak L = {L}"
    )

    # Print peak information
    print(
        f"L = {L:2d}: "
        f"Tc = {critical_temperature:.3f}, "
        f"Maximum susceptibility = {peak_susceptibility:.6f}"
    )

# Theoretical critical temperature
plt.axvline(
    x=THEORETICAL_TC,
    color="black",
    linestyle="--",
    linewidth=2,
    label=f"Theoretical Tc = {THEORETICAL_TC:.3f}"
)

plt.xlabel("Temperature (T)")
plt.ylabel("Magnetic Susceptibility")
plt.title("Magnetic Susceptibility vs Temperature")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "susceptibility_comparison.png"
    ),
    dpi=300
)

plt.close()

# ==========================================
# Finish
# ==========================================

print("\nComparison graphs have been saved successfully.")
print("1. magnetization_comparison.png")
print("2. susceptibility_comparison.png")
