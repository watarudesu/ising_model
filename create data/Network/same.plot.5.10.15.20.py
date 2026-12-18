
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

THEORETICAL_TC = 2.269185

os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams["font.size"] = 12

# Store data for all lattice sizes
results = {}

# ==========================================
# Load data and find susceptibility peaks
# ==========================================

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

    with np.load(input_path) as data:

        temperatures = data["temperatures"]
        mean_magnetizations = data["mean_magnetizations"]
        susceptibilities = data["susceptibilities"]

    # Find maximum susceptibility
    peak_index = np.argmax(susceptibilities)

    critical_temperature = temperatures[peak_index]
    peak_susceptibility = susceptibilities[peak_index]

    # Magnetization at the same temperature
    magnetization_at_peak = mean_magnetizations[peak_index]

    results[L] = {
        "temperatures": temperatures,
        "mean_magnetizations": mean_magnetizations,
        "susceptibilities": susceptibilities,
        "critical_temperature": critical_temperature,
        "peak_susceptibility": peak_susceptibility,
        "magnetization_at_peak": magnetization_at_peak
    }

    print(
        f"L = {L:2d}: "
        f"Tc = {critical_temperature:.3f}, "
        f"Magnetization = {magnetization_at_peak:.6f}, "
        f"Peak susceptibility = {peak_susceptibility:.6f}"
    )

# ==========================================
# 1. Mean absolute magnetization comparison
# ==========================================

plt.figure(figsize=(9, 6))

for L in LATTICE_SIZES:

    if L not in results:
        continue

    temperatures = results[L]["temperatures"]
    mean_magnetizations = results[L]["mean_magnetizations"]

    # Plot magnetization curve
    plt.plot(
        temperatures,
        mean_magnetizations,
        color=COLORS[L],
        marker="o",
        markersize=3,
        linewidth=1.8,
        label=f"L = {L}"
    )

    # Plot black point at susceptibility peak temperature
    plt.scatter(
        results[L]["critical_temperature"],
        results[L]["magnetization_at_peak"],
        color="black",
        edgecolors="white",
        linewidths=0.8,
        s=100,
        zorder=5,
        label="Magnetization at susceptibility peak"
        if L == LATTICE_SIZES[0] else None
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

for L in LATTICE_SIZES:

    if L not in results:
        continue

    temperatures = results[L]["temperatures"]
    susceptibilities = results[L]["susceptibilities"]

    # Plot susceptibility curve only
    plt.plot(
        temperatures,
        susceptibilities,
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
