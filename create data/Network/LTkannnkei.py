
import os
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. Settings
# ============================================================

INPUT_DIR = "ising_temperature_results"
OUTPUT_DIR = "ising_temperature_results"

LATTICE_SIZES = [5, 10, 15, 20, 30, 40, 50]

# Same colors as previous graphs
COLOR_MAP = {
    5: "C0",
    10: "C1",
    15: "C2",
    20: "C3",
    30: "C4",
    40: "C5",
    50: "C6"
}

# Theoretical critical temperature
THEORETICAL_TC = 2.269

# Peak search temperature range
PEAK_T_MIN = 2.00
PEAK_T_MAX = 3.00

# Output filename
OUTPUT_FILENAME = "critical_temperature_vs_lattice_size_abs.png"


# ============================================================
# 2. Plot appearance settings
# ============================================================

FIGURE_SIZE = (11, 7)

TITLE_SIZE = 20
LABEL_SIZE = 18
TICK_SIZE = 16
LEGEND_SIZE = 15

LINE_WIDTH = 2.0

# Marker size
PEAK_MARKER_SIZE = 12

DPI = 300


# Apply global font settings
plt.rcParams.update({
    "font.size": TICK_SIZE,
    "axes.titlesize": TITLE_SIZE,
    "axes.titleweight": "bold",
    "axes.labelsize": LABEL_SIZE,
    "axes.labelweight": "bold",
    "xtick.labelsize": TICK_SIZE,
    "ytick.labelsize": TICK_SIZE,
    "legend.fontsize": LEGEND_SIZE,
    "lines.linewidth": LINE_WIDTH,
    "figure.dpi": DPI,
    "savefig.dpi": DPI
})


# ============================================================
# 3. Axis settings
# ============================================================

X_MIN = 0
X_MAX = 60

Y_MIN = 2.0
Y_MAX = 3.0


# ============================================================
# 4. Load critical temperatures
# ============================================================

def load_critical_temperature(L):

    input_path = os.path.join(
        INPUT_DIR,
        f"L_{L}",
        "calculated_results_abs.npz"
    )

    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"Calculated results not found: {input_path}"
        )

    with np.load(input_path) as data:

        temperatures = data["temperatures"]
        susceptibilities = data["susceptibilities"]

        # Check data
        if len(temperatures) != len(susceptibilities):
            raise ValueError(
                f"Data length mismatch for L={L}"
            )

        # Search for susceptibility peak between T=2.00 and 3.00
        peak_mask = (
            (temperatures >= PEAK_T_MIN)
            & (temperatures <= PEAK_T_MAX)
        )

        if not np.any(peak_mask):
            raise ValueError(
                f"No temperature points between "
                f"{PEAK_T_MIN} and {PEAK_T_MAX} for L={L}"
            )

        valid_indices = np.where(peak_mask)[0]

        peak_index = valid_indices[
            np.argmax(susceptibilities[peak_mask])
        ]

        critical_temperature = temperatures[peak_index]
        peak_susceptibility = susceptibilities[peak_index]

    return critical_temperature, peak_susceptibility


# ============================================================
# 5. Main
# ============================================================

def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n==========================================")
    print(" Critical Temperature vs Lattice Size")
    print("==========================================")

    print(f"Peak search range: {PEAK_T_MIN} - {PEAK_T_MAX}")
    print(f"Theoretical Tc: {THEORETICAL_TC}")
    print()

    lattice_sizes = []
    critical_temperatures = []
    peak_susceptibilities = []

    # --------------------------------------------------------
    # Load results for all lattice sizes
    # --------------------------------------------------------

    for L in LATTICE_SIZES:

        Tc, peak_chi = load_critical_temperature(L)

        lattice_sizes.append(L)
        critical_temperatures.append(Tc)
        peak_susceptibilities.append(peak_chi)

        print(
            f"L = {L:2d}  "
            f"Tc = {Tc:.4f}  "
            f"Peak Chi = {peak_chi:.5f}"
        )

    lattice_sizes = np.array(lattice_sizes)
    critical_temperatures = np.array(critical_temperatures)

    # --------------------------------------------------------
    # Plot Critical Temperature vs Lattice Size
    # --------------------------------------------------------

    plt.figure(figsize=FIGURE_SIZE)

    # Plot each lattice size with its corresponding color
    for L, Tc in zip(
        lattice_sizes,
        critical_temperatures
    ):

        plt.scatter(
            L,
            Tc,
            color=COLOR_MAP[L],
            marker="o",
            s=PEAK_MARKER_SIZE * 10,
            zorder=10,
            label=f"L = {L}"
        )

    # Theoretical critical temperature
    plt.axhline(
        y=THEORETICAL_TC,
        color="red",
        linestyle="--",
        linewidth=2.0,
        label=f"Theoretical Tc = {THEORETICAL_TC}"
    )

    # Axis labels
    plt.xlabel(
        "Lattice Size (L)",
        fontsize=LABEL_SIZE,
        fontweight="bold"
    )

    plt.ylabel(
        "Critical Temperature",
        fontsize=LABEL_SIZE,
        fontweight="bold"
    )

    # Title
    plt.title(
        "Critical Temperature vs Lattice Size",
        fontsize=TITLE_SIZE,
        fontweight="bold",
        pad=15
    )

    # Axis ranges
    plt.xlim(X_MIN, X_MAX)
    plt.ylim(Y_MIN, Y_MAX)

    # Tick settings
    plt.xticks(
        np.arange(0, 61, 10),
        fontsize=TICK_SIZE
    )

    plt.yticks(
        fontsize=TICK_SIZE
    )

    # Grid
    plt.grid(
        True,
        alpha=0.3
    )

    # Legend
    plt.legend(
        fontsize=LEGEND_SIZE,
        frameon=True
    )

    plt.tight_layout()

    # Save figure
    output_path = os.path.join(
        OUTPUT_DIR,
        OUTPUT_FILENAME
    )

    plt.savefig(
        output_path,
        dpi=DPI,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # Completion message
    # --------------------------------------------------------

    print("\n==========================================")
    print("Analysis completed.")
    print("==========================================")

    print("Output file:")
    print(output_path)

    print("\nNo simulations were performed.")
    print("No original time-series data were modified.")

    print("==========================================")


# ============================================================
# 6. Execute
# ============================================================

if __name__ == "__main__":
    main()
