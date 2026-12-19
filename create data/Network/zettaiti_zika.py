import os
import glob
import re
import csv
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. Settings
# ============================================================

INPUT_DIR = "ising_temperature_results"
OUTPUT_DIR = "ising_temperature_results"

LATTICE_SIZES = [5, 10, 15, 20, 30, 40, 50]

# Same colors for individual and comparison graphs
COLOR_MAP = {
    5: "C0",
    10: "C1",
    15: "C2",
    20: "C3",
    30: "C4",
    40: "C5",
    50: "C6"
}

THEORETICAL_TC = 2.269

# Peak search temperature range
PEAK_T_MIN = 2.00
PEAK_T_MAX = 3.00

# Output suffix
OUTPUT_SUFFIX = "_abs"


# ============================================================
# 1-1. Plot appearance settings
# ============================================================

FIGURE_SIZE = (11, 7)

TITLE_SIZE = 20
LABEL_SIZE = 18
TICK_SIZE = 16
LEGEND_SIZE = 15

LINE_WIDTH = 2.0

# Smaller marker sizes
INDIVIDUAL_MARKER_SIZE = 1.5
COMPARISON_MARKER_SIZE = 1.5
PEAK_MARKER_SIZE = 12

DPI = 300

# Zoom graph settings
ZOOM_X_MIN = 2.00
ZOOM_X_MAX = 3.00

ZOOM_Y_MIN = 0
ZOOM_Y_MAX = 40


# Apply font settings globally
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

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. Extract temperature from filename
# ============================================================

def extract_temperature(path):

    match = re.search(r"spins_T_([\d.]+)\.npz", path)

    if match is None:
        raise ValueError(f"Temperature not found: {path}")

    return float(match.group(1))


# ============================================================
# 3. Calculate observables
# ============================================================

def calculate_observables(magnetization, temperature, N):

    # Mean absolute magnetization
    mean_abs_m = np.mean(np.abs(magnetization))

    # Absolute-value susceptibility
    chi_abs = (
        N / temperature
        * (
            np.mean(magnetization ** 2)
            - mean_abs_m ** 2
        )
    )

    return mean_abs_m, chi_abs


# ============================================================
# 4. Find susceptibility peak within specified range
# ============================================================

def find_critical_temperature(
    temperatures,
    susceptibilities,
    mean_magnetizations,
    L
):

    peak_mask = (
        (temperatures >= PEAK_T_MIN)
        & (temperatures <= PEAK_T_MAX)
    )

    if not np.any(peak_mask):

        raise ValueError(
            f"No temperature points found between "
            f"{PEAK_T_MIN} and {PEAK_T_MAX} for L={L}"
        )

    valid_indices = np.where(peak_mask)[0]

    peak_index = valid_indices[
        np.argmax(susceptibilities[peak_mask])
    ]

    critical_temperature = temperatures[peak_index]
    peak_susceptibility = susceptibilities[peak_index]
    peak_magnetization = mean_magnetizations[peak_index]

    return (
        peak_index,
        critical_temperature,
        peak_susceptibility,
        peak_magnetization
    )


# ============================================================
# 5. Analyze one lattice size
# ============================================================

def analyze_lattice(L):

    print("\n==========================================")
    print(f" Analyzing {L} x {L} Ising Model")
    print("==========================================")

    input_path = os.path.join(INPUT_DIR, f"L_{L}")
    output_path = os.path.join(OUTPUT_DIR, f"L_{L}")

    os.makedirs(output_path, exist_ok=True)

    npz_files = glob.glob(
        os.path.join(input_path, "spins_T_*.npz")
    )

    npz_files = sorted(
        npz_files,
        key=extract_temperature
    )

    if len(npz_files) == 0:

        raise FileNotFoundError(
            f"No NPZ files found in {input_path}"
        )

    temperatures = []
    mean_magnetizations = []
    susceptibilities = []

    # ========================================================
    # 5-1. Load data and calculate observables
    # ========================================================

    for file_path in npz_files:

        with np.load(file_path) as data:

            T = float(data["temperature"])
            magnetization = data["magnetization"]
            N = int(data["number_of_spins"])

            if "lattice_size" in data:

                actual_L = int(data["lattice_size"])

                if actual_L != L:

                    raise ValueError(
                        f"Lattice size mismatch: {file_path}"
                    )

        mean_m, chi = calculate_observables(
            magnetization,
            T,
            N
        )

        temperatures.append(T)
        mean_magnetizations.append(mean_m)
        susceptibilities.append(chi)

        print(
            f"T={T:.2f}  "
            f"Mean |M|={mean_m:.5f}  "
            f"Chi_abs={chi:.5f}"
        )

    temperatures = np.array(temperatures)
    mean_magnetizations = np.array(mean_magnetizations)
    susceptibilities = np.array(susceptibilities)

    # ========================================================
    # 5-2. Find critical temperature
    # ========================================================

    (
        peak_index,
        critical_temperature,
        peak_susceptibility,
        peak_magnetization
    ) = find_critical_temperature(
        temperatures,
        susceptibilities,
        mean_magnetizations,
        L
    )

    print("\n===== Critical Point =====")
    print(f"Lattice Size: {L} x {L}")
    print(
        f"Peak Search Range: "
        f"{PEAK_T_MIN:.2f} - {PEAK_T_MAX:.2f}"
    )
    print(f"Critical Temperature: {critical_temperature:.4f}")
    print(f"Peak Susceptibility: {peak_susceptibility:.5f}")
    print(f"Mean Magnetization at Tc: {peak_magnetization:.5f}")

    # ========================================================
    # 6. Mean Absolute Magnetization vs Temperature
    #    Individual graph
    # ========================================================

    plt.figure(figsize=FIGURE_SIZE)

    plt.plot(
        temperatures,
        mean_magnetizations,
        color=COLOR_MAP[L],
        marker="o",
        markersize=INDIVIDUAL_MARKER_SIZE,
        linewidth=LINE_WIDTH
    )

    plt.axvline(
        x=THEORETICAL_TC,
        color="red",
        linestyle="--",
        linewidth=2.0,
        label=f"Theoretical Tc = {THEORETICAL_TC}"
    )

    plt.axvline(
        x=critical_temperature,
        color="black",
        linestyle=":",
        linewidth=2.5,
        label=f"Susceptibility Peak Tc = {critical_temperature:.3f}"
    )

    plt.xlabel(
        "Temperature",
        fontsize=LABEL_SIZE,
        fontweight="bold"
    )

    plt.ylabel(
        "Mean Absolute Magnetization",
        fontsize=LABEL_SIZE,
        fontweight="bold"
    )

    plt.title(
        f"Mean Magnetization vs Temperature ({L}x{L})",
        fontsize=TITLE_SIZE,
        fontweight="bold",
        pad=15
    )

    plt.xticks(fontsize=TICK_SIZE)
    plt.yticks(fontsize=TICK_SIZE)

    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=LEGEND_SIZE, frameon=True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_path,
            f"mean_magnetization_vs_temperature{OUTPUT_SUFFIX}.png"
        ),
        dpi=DPI,
        bbox_inches="tight"
    )

    plt.close()

    # ========================================================
    # 7. Absolute-value Susceptibility vs Temperature
    #    Individual graph (Original range)
    # ========================================================

    plt.figure(figsize=FIGURE_SIZE)

    plt.plot(
        temperatures,
        susceptibilities,
        color=COLOR_MAP[L],
        marker="o",
        markersize=INDIVIDUAL_MARKER_SIZE,
        linewidth=LINE_WIDTH
    )

    plt.axvline(
        x=THEORETICAL_TC,
        color="red",
        linestyle="--",
        linewidth=2.0,
        label=f"Theoretical Tc = {THEORETICAL_TC}"
    )

    plt.axvline(
        x=critical_temperature,
        color="black",
        linestyle=":",
        linewidth=2.5,
        label=f"Susceptibility Peak Tc = {critical_temperature:.3f}"
    )

    plt.xlabel(
        "Temperature",
        fontsize=LABEL_SIZE,
        fontweight="bold"
    )

    plt.ylabel(
        "Absolute-value Susceptibility",
        fontsize=LABEL_SIZE,
        fontweight="bold"
    )

    plt.title(
        f"Absolute-value Susceptibility vs Temperature ({L}x{L})",
        fontsize=TITLE_SIZE,
        fontweight="bold",
        pad=15
    )

    plt.xticks(fontsize=TICK_SIZE)
    plt.yticks(fontsize=TICK_SIZE)

    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=LEGEND_SIZE, frameon=True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_path,
            f"susceptibility_vs_temperature{OUTPUT_SUFFIX}.png"
        ),
        dpi=DPI,
        bbox_inches="tight"
    )

    plt.close()

    # ========================================================
    # 7-1. Absolute-value Susceptibility vs Temperature
    #      Individual zoomed graph
    #      T = 2.00 - 3.00, Chi = 0 - 40
    # ========================================================

    zoom_mask = (
        (temperatures >= ZOOM_X_MIN)
        & (temperatures <= ZOOM_X_MAX)
    )

    zoom_temperatures = temperatures[zoom_mask]
    zoom_susceptibilities = susceptibilities[zoom_mask]

    if len(zoom_temperatures) == 0:

        raise ValueError(
            f"No data points found in zoom range "
            f"{ZOOM_X_MIN} - {ZOOM_X_MAX} for L={L}"
        )

    plt.figure(figsize=FIGURE_SIZE)

    plt.plot(
        zoom_temperatures,
        zoom_susceptibilities,
        color=COLOR_MAP[L],
        marker="o",
        markersize=INDIVIDUAL_MARKER_SIZE,
        linewidth=LINE_WIDTH
    )

    plt.axvline(
        x=THEORETICAL_TC,
        color="red",
        linestyle="--",
        linewidth=2.0,
        label=f"Theoretical Tc = {THEORETICAL_TC}"
    )

    plt.axvline(
        x=critical_temperature,
        color="black",
        linestyle=":",
        linewidth=2.5,
        label=f"Susceptibility Peak Tc = {critical_temperature:.3f}"
    )

    plt.xlabel(
        "Temperature",
        fontsize=LABEL_SIZE,
        fontweight="bold"
    )

    plt.ylabel(
        "Absolute-value Susceptibility",
        fontsize=LABEL_SIZE,
        fontweight="bold"
    )

    plt.title(
        f"Absolute-value Susceptibility vs Temperature ({L}x{L})",
        fontsize=TITLE_SIZE,
        fontweight="bold",
        pad=15
    )

    plt.xlim(ZOOM_X_MIN, ZOOM_X_MAX)
    plt.ylim(ZOOM_Y_MIN, ZOOM_Y_MAX)

    plt.xticks(fontsize=TICK_SIZE)
    plt.yticks(fontsize=TICK_SIZE)

    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=LEGEND_SIZE, frameon=True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_path,
            f"susceptibility_vs_temperature{OUTPUT_SUFFIX}_zoom.png"
        ),
        dpi=DPI,
        bbox_inches="tight"
    )

    plt.close()

    # ========================================================
    # 8. Save calculated results (NPZ)
    # ========================================================

    np.savez(
        os.path.join(
            output_path,
            f"calculated_results{OUTPUT_SUFFIX}.npz"
        ),
        temperatures=temperatures,
        mean_magnetizations=mean_magnetizations,
        susceptibilities=susceptibilities,
        critical_temperature=critical_temperature,
        peak_susceptibility=peak_susceptibility,
        peak_magnetization=peak_magnetization,
        peak_search_min=PEAK_T_MIN,
        peak_search_max=PEAK_T_MAX,
        lattice_size=L,
        number_of_spins=L * L
    )

    # ========================================================
    # 9. Save calculated results (CSV)
    # ========================================================

    csv_path = os.path.join(
        output_path,
        f"calculated_results{OUTPUT_SUFFIX}.csv"
    )

    results = np.column_stack((
        temperatures,
        mean_magnetizations,
        susceptibilities
    ))

    np.savetxt(
        csv_path,
        results,
        delimiter=",",
        header=(
            "Temperature,"
            "Mean_Absolute_Magnetization,"
            "Absolute_Susceptibility"
        ),
        comments="",
        fmt="%.8f"
    )

    print("\nAnalysis completed.")
    print("Number of temperature points:", len(temperatures))
    print("Output directory:", output_path)

    return {
        "L": L,
        "temperatures": temperatures,
        "mean_magnetizations": mean_magnetizations,
        "susceptibilities": susceptibilities,
        "critical_temperature": critical_temperature,
        "peak_index": peak_index
    }


# ============================================================
# 10. Analyze all lattice sizes
# ============================================================

def main():

    all_results = {}

    print("\n==========================================")
    print(" Absolute Susceptibility Analysis")
    print("==========================================")
    print("Lattice sizes:", LATTICE_SIZES)

    print(
        f"Peak search range: "
        f"{PEAK_T_MIN:.2f} - {PEAK_T_MAX:.2f}"
    )

    print("Zoom graph X range:", ZOOM_X_MIN, "-", ZOOM_X_MAX)
    print("Zoom graph Y range:", ZOOM_Y_MIN, "-", ZOOM_Y_MAX)

    print("Using existing time-series data")
    print("No new simulations will be performed.")
    print("Previous _abs files will be overwritten.")
    print("==========================================")

    for L in LATTICE_SIZES:

        result = analyze_lattice(L)

        all_results[L] = result

    # ========================================================
    # 11. Compare mean absolute magnetization
    #     Black dots at susceptibility peak temperatures
    # ========================================================

    plt.figure(figsize=FIGURE_SIZE)

    for L, result in all_results.items():

        T = result["temperatures"]
        M = result["mean_magnetizations"]

        plt.plot(
            T,
            M,
            color=COLOR_MAP[L],
            marker="o",
            markersize=COMPARISON_MARKER_SIZE,
            linewidth=LINE_WIDTH,
            label=f"L = {L}"
        )

        peak_index = result["peak_index"]

        peak_temperature = T[peak_index]
        corresponding_magnetization = M[peak_index]

        plt.scatter(
            peak_temperature,
            corresponding_magnetization,
            color="black",
            marker="o",
            s=PEAK_MARKER_SIZE,
            zorder=10
        )

    plt.axvline(
        x=THEORETICAL_TC,
        color="red",
        linestyle="--",
        linewidth=2.0,
        label=f"Theoretical Tc = {THEORETICAL_TC}"
    )

    plt.xlabel(
        "Temperature",
        fontsize=LABEL_SIZE,
        fontweight="bold"
    )

    plt.ylabel(
        "Mean Absolute Magnetization",
        fontsize=LABEL_SIZE,
        fontweight="bold"
    )

    plt.title(
        "Mean Magnetization vs Temperature "
        "for Different Lattice Sizes",
        fontsize=TITLE_SIZE,
        fontweight="bold",
        pad=15
    )

    plt.xticks(fontsize=TICK_SIZE)
    plt.yticks(fontsize=TICK_SIZE)

    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=LEGEND_SIZE, frameon=True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"mean_magnetization_comparison{OUTPUT_SUFFIX}.png"
        ),
        dpi=DPI,
        bbox_inches="tight"
    )

    plt.close()

    # ========================================================
    # 12. Compare absolute-value susceptibility
    #     Original range
    # ========================================================

    plt.figure(figsize=FIGURE_SIZE)

    for L, result in all_results.items():

        plt.plot(
            result["temperatures"],
            result["susceptibilities"],
            color=COLOR_MAP[L],
            marker="o",
            markersize=COMPARISON_MARKER_SIZE,
            linewidth=LINE_WIDTH,
            label=f"L = {L}"
        )

    plt.axvline(
        x=THEORETICAL_TC,
        color="red",
        linestyle="--",
        linewidth=2.0,
        label=f"Theoretical Tc = {THEORETICAL_TC}"
    )

    plt.xlabel(
        "Temperature",
        fontsize=LABEL_SIZE,
        fontweight="bold"
    )

    plt.ylabel(
        "Absolute-value Susceptibility",
        fontsize=LABEL_SIZE,
        fontweight="bold"
    )

    plt.title(
        "Absolute-value Susceptibility vs Temperature "
        "for Different Lattice Sizes",
        fontsize=TITLE_SIZE,
        fontweight="bold",
        pad=15
    )

    plt.xticks(fontsize=TICK_SIZE)
    plt.yticks(fontsize=TICK_SIZE)

    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=LEGEND_SIZE, frameon=True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"susceptibility_comparison{OUTPUT_SUFFIX}.png"
        ),
        dpi=DPI,
        bbox_inches="tight"
    )

    plt.close()

    # ========================================================
    # 12-1. Compare absolute-value susceptibility
    #       Zoomed graph
    #       T = 2.00 - 3.00, Chi = 0 - 40
    # ========================================================

    plt.figure(figsize=FIGURE_SIZE)

    for L, result in all_results.items():

        T = result["temperatures"]
        chi = result["susceptibilities"]

        zoom_mask = (
            (T >= ZOOM_X_MIN)
            & (T <= ZOOM_X_MAX)
        )

        zoom_T = T[zoom_mask]
        zoom_chi = chi[zoom_mask]

        plt.plot(
            zoom_T,
            zoom_chi,
            color=COLOR_MAP[L],
            marker="o",
            markersize=COMPARISON_MARKER_SIZE,
            linewidth=LINE_WIDTH,
            label=f"L = {L}"
        )

    # Theoretical critical temperature
    plt.axvline(
        x=THEORETICAL_TC,
        color="red",
        linestyle="--",
        linewidth=2.0,
        label=f"Theoretical Tc = {THEORETICAL_TC}"
    )

    plt.xlabel(
        "Temperature",
        fontsize=LABEL_SIZE,
        fontweight="bold"
    )

    plt.ylabel(
        "Absolute-value Susceptibility",
        fontsize=LABEL_SIZE,
        fontweight="bold"
    )

    plt.title(
        "Absolute-value Susceptibility vs Temperature "
        "for Different Lattice Sizes (Zoomed)",
        fontsize=TITLE_SIZE,
        fontweight="bold",
        pad=15
    )

    plt.xlim(ZOOM_X_MIN, ZOOM_X_MAX)
    plt.ylim(ZOOM_Y_MIN, ZOOM_Y_MAX)

    plt.xticks(fontsize=TICK_SIZE)
    plt.yticks(fontsize=TICK_SIZE)

    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=LEGEND_SIZE, frameon=True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"susceptibility_comparison{OUTPUT_SUFFIX}_zoom.png"
        ),
        dpi=DPI,
        bbox_inches="tight"
    )

    plt.close()

    # ========================================================
    # 13. Compare estimated critical temperatures
    # ========================================================

    print("\n==========================================")
    print(" Critical Temperature Comparison")
    print("==========================================")

    comparison_rows = []

    for L, result in all_results.items():

        Tc = result["critical_temperature"]

        comparison_rows.append([
            L,
            L * L,
            Tc
        ])

        print(
            f"L = {L:2d}  "
            f"N = {L * L:4d}  "
            f"Tc = {Tc:.4f}"
        )

    comparison_csv = os.path.join(
        OUTPUT_DIR,
        f"critical_temperature_comparison{OUTPUT_SUFFIX}.csv"
    )

    with open(
        comparison_csv,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "Lattice_Size",
            "Number_of_Spins",
            "Estimated_Critical_Temperature"
        ])

        writer.writerows(comparison_rows)

    print("\n==========================================")
    print("All analyses completed.")
    print("Processed lattice sizes:", LATTICE_SIZES)
    print("Peak search range:", PEAK_T_MIN, "-", PEAK_T_MAX)
    print("Output directory:", OUTPUT_DIR)
    print("==========================================")


if __name__ == "__main__":
    main()