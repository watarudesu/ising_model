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

LATTICE_SIZES = [5, 10, 15, 20]
COLOR_MAP = {5: "C0", 10: "C1", 15: "C2", 20: "C3"}

THEORETICAL_TC = 2.269

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. Extract temperature from filename
# ============================================================

def extract_temperature(path):

    match = re.search(r"spins_T_([\d.]+)\.npz", path)

    return float(match.group(1))


# ============================================================
# 3. Analyze one lattice size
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

        print(f"WARNING: No NPZ files found in {input_path}")
        return None

    temperatures = []
    mean_magnetizations = []
    susceptibilities = []

    # ========================================================
    # 4. Load data and calculate observables
    # ========================================================

    for file_path in npz_files:

        with np.load(file_path) as data:

            T = float(data["temperature"])
            magnetization = data["magnetization"]
            N = int(data["number_of_spins"])

            # Mean absolute magnetization
            mean_m = np.mean(np.abs(magnetization))

            # Magnetic susceptibility
            chi = (
                N / T
                * (
                    np.mean(magnetization ** 2)
                    - np.mean(magnetization) ** 2
                )
            )

        temperatures.append(T)
        mean_magnetizations.append(mean_m)
        susceptibilities.append(chi)

        print(
            f"T={T:.2f}  "
            f"Mean |M|={mean_m:.5f}  "
            f"Chi={chi:.5f}"
        )

    temperatures = np.array(temperatures)
    mean_magnetizations = np.array(mean_magnetizations)
    susceptibilities = np.array(susceptibilities)

    # ========================================================
    # 5. Find critical temperature from susceptibility peak
    # ========================================================

    peak_index = np.argmax(susceptibilities)

    critical_temperature = temperatures[peak_index]
    peak_susceptibility = susceptibilities[peak_index]
    peak_magnetization = mean_magnetizations[peak_index]

    print("\n===== Critical Point =====")
    print(f"Lattice Size: {L} x {L}")
    print(f"Critical Temperature: {critical_temperature:.4f}")
    print(f"Peak Susceptibility: {peak_susceptibility:.5f}")
    print(f"Mean Magnetization at Tc: {peak_magnetization:.5f}")

    # ========================================================
    # 6. Mean Magnetization vs Temperature (Individual)
    # ========================================================

    plt.figure(figsize=(8, 5))

    plt.plot(
        temperatures,
        mean_magnetizations,
        color=COLOR_MAP[L],
        marker="o",
        markersize=3,
        linewidth=1.5
    )

    # Theoretical critical temperature
    plt.axvline(
        x=THEORETICAL_TC,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label=f"Theoretical Tc = {THEORETICAL_TC}"
    )

    # Black vertical line at susceptibility peak temperature
    plt.axvline(
        x=critical_temperature,
        color="black",
        linestyle=":",
        linewidth=2,
        label=f"Susceptibility Peak Tc = {critical_temperature:.3f}"
    )

    plt.xlabel("Temperature", fontsize=12)
    plt.ylabel("Mean Absolute Magnetization", fontsize=12)

    plt.title(
        f"Mean Magnetization vs Temperature ({L}x{L})",
        fontsize=14
    )

    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.legend()

    plt.savefig(
        os.path.join(
            output_path,
            "mean_magnetization_vs_temperature.png"
        ),
        dpi=300
    )

    plt.close()

    # ========================================================
    # 7. Susceptibility vs Temperature (Individual)
    # ========================================================

    plt.figure(figsize=(8, 5))

    plt.plot(
        temperatures,
        susceptibilities,
        color=COLOR_MAP[L],
        marker="o",
        markersize=3,
        linewidth=1.5
    )

    # Theoretical critical temperature
    plt.axvline(
        x=THEORETICAL_TC,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label=f"Theoretical Tc = {THEORETICAL_TC}"
    )

    # Black vertical line at susceptibility peak
    plt.axvline(
        x=critical_temperature,
        color="black",
        linestyle=":",
        linewidth=2,
        label=f"Susceptibility Peak Tc = {critical_temperature:.3f}"
    )

    plt.xlabel("Temperature", fontsize=12)
    plt.ylabel("Susceptibility", fontsize=12)

    plt.title(
        f"Susceptibility vs Temperature ({L}x{L})",
        fontsize=14
    )

    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.legend()

    plt.savefig(
        os.path.join(
            output_path,
            "susceptibility_vs_temperature.png"
        ),
        dpi=300
    )

    plt.close()

    # ========================================================
    # 8. Save calculated results
    # ========================================================

    np.savez(
        os.path.join(
            output_path,
            "calculated_results.npz"
        ),
        temperatures=temperatures,
        mean_magnetizations=mean_magnetizations,
        susceptibilities=susceptibilities,
        critical_temperature=critical_temperature,
        peak_susceptibility=peak_susceptibility,
        peak_magnetization=peak_magnetization,
        lattice_size=L,
        number_of_spins=L * L
    )

    # Save CSV
    csv_path = os.path.join(
        output_path,
        "calculated_results.csv"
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
        header="Temperature,Mean_Absolute_Magnetization,Susceptibility",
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
        "critical_temperature": critical_temperature
    }


# ============================================================
# 9. Analyze all lattice sizes
# ============================================================

def main():

    all_results = {}

    for L in LATTICE_SIZES:

        result = analyze_lattice(L)

        if result is not None:
            all_results[L] = result

    if len(all_results) == 0:

        print("No data available.")
        return

    # ========================================================
    # 10. Compare mean magnetization
    #     Black dots at susceptibility peak temperatures
    # ========================================================

    plt.figure(figsize=(9, 6))

    for L, result in all_results.items():

        T = result["temperatures"]
        M = result["mean_magnetizations"]
        chi = result["susceptibilities"]

        # Magnetization curve
        plt.plot(
            T,
            M,
            color=COLOR_MAP[L],
            marker="o",
            markersize=2.5,
            linewidth=1.5,
            label=f"L = {L}"
        )

        # Find susceptibility peak
        peak_index = np.argmax(chi)

        peak_temperature = T[peak_index]
        corresponding_magnetization = M[peak_index]

        # Black dot at corresponding magnetization
        plt.scatter(
            peak_temperature,
            corresponding_magnetization,
            color="black",
            marker="o",
            s=25,
            zorder=10
        )

    # Theoretical critical temperature only
    plt.axvline(
        x=THEORETICAL_TC,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label=f"Theoretical Tc = {THEORETICAL_TC}"
    )

    plt.xlabel("Temperature", fontsize=12)
    plt.ylabel("Mean Absolute Magnetization", fontsize=12)

    plt.title(
        "Mean Magnetization vs Temperature "
        "for Different Lattice Sizes",
        fontsize=14
    )

    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "mean_magnetization_comparison.png"
        ),
        dpi=300
    )

    plt.close()

    # ========================================================
    # 11. Compare susceptibility
    #     No black dots. Red theoretical line only.
    # ========================================================

    plt.figure(figsize=(9, 6))

    for L, result in all_results.items():

        plt.plot(
            result["temperatures"],
            result["susceptibilities"],
            color=COLOR_MAP[L],
            marker="o",
            markersize=2.5,
            linewidth=1.5,
            label=f"L = {L}"
        )

    # Theoretical critical temperature only
    plt.axvline(
        x=THEORETICAL_TC,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label=f"Theoretical Tc = {THEORETICAL_TC}"
    )

    plt.xlabel("Temperature", fontsize=12)
    plt.ylabel("Susceptibility", fontsize=12)

    plt.title(
        "Susceptibility vs Temperature "
        "for Different Lattice Sizes",
        fontsize=14
    )

    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "susceptibility_comparison.png"
        ),
        dpi=300
    )

    plt.close()

    # ========================================================
    # 12. Compare estimated critical temperatures
    # ========================================================

    print("\n==========================================")
    print(" Critical Temperature Comparison")
    print("==========================================")

    comparison_rows = []

    for L, result in all_results.items():

        Tc = result["critical_temperature"]

        comparison_rows.append([L, L * L, Tc])

        print(
            f"L = {L:2d}  "
            f"N = {L * L:3d}  "
            f"Tc = {Tc:.4f}"
        )

    comparison_csv = os.path.join(
        OUTPUT_DIR,
        "critical_temperature_comparison.csv"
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
    print("Output directory:", OUTPUT_DIR)
    print("==========================================")


if __name__ == "__main__":
    main()