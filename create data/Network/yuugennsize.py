import os
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# Settings
# ==========================================

INPUT_DIR = "ising_temperature_results"
OUTPUT_DIR = "ising_temperature_results"

LATTICE_SIZES = [5, 10, 15, 20, 30, 40, 50]

THEORETICAL_TC = 2.269

# これまでのグラフと同じ色の対応
COLORS = {
    5: "C0",
    10: "C1",
    15: "C2",
    20: "C3",
    30: "C4",
    40: "C5",
    50: "C6"
}

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# Load critical temperatures
# ==========================================

inverse_L = []
critical_temperatures = []

print("===== Critical Temperatures (Absolute Magnetization) =====")

for L in LATTICE_SIZES:

    file_path = os.path.join(
        INPUT_DIR,
        f"L_{L}",
        "calculated_results_abs.npz"
    )

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    with np.load(file_path) as data:

        Tc = float(data["critical_temperature"])

    x = 1.0 / L

    inverse_L.append(x)
    critical_temperatures.append(Tc)

    print(
        f"L = {L:2d} | "
        f"1/L = {x:.6f} | "
        f"Tc = {Tc:.6f}"
    )


inverse_L = np.array(inverse_L)
critical_temperatures = np.array(critical_temperatures)


# ==========================================
# Linear regression (Least Squares Method)
# ==========================================

# Tc(L) = a*(1/L) + b

slope, intercept = np.polyfit(
    inverse_L,
    critical_temperatures,
    1
)

# L → ∞ の外挿値
extrapolated_Tc = intercept

# Fitted values
fitted_values = slope * inverse_L + intercept

# R-squared
SS_res = np.sum(
    (critical_temperatures - fitted_values) ** 2
)

SS_tot = np.sum(
    (critical_temperatures -
     np.mean(critical_temperatures)) ** 2
)

if SS_tot == 0:
    R_squared = np.nan
else:
    R_squared = 1 - SS_res / SS_tot


# ==========================================
# Results
# ==========================================

difference = extrapolated_Tc - THEORETICAL_TC

relative_error = (
    abs(difference) / THEORETICAL_TC * 100
)

print("\n===== Linear Regression Results =====")

print(f"Slope                  = {slope:.8f}")
print(f"Y-intercept            = {intercept:.8f}")
print(f"Extrapolated Tc (L→∞)  = {extrapolated_Tc:.8f}")
print(f"Theoretical Tc         = {THEORETICAL_TC:.8f}")
print(f"Difference             = {difference:.8f}")
print(f"Relative error         = {relative_error:.4f} %")
print(f"R-squared              = {R_squared:.8f}")


# ==========================================
# Plot
# ==========================================

fig, ax = plt.subplots(figsize=(9, 7))

# Plot individual critical temperatures
for i, L in enumerate(LATTICE_SIZES):

    ax.scatter(
        inverse_L[i],
        critical_temperatures[i],
        color=COLORS[L],
        marker="o",
        s=90,
        label=f"L = {L}",
        zorder=3
    )


# Regression line
x_line = np.linspace(
    0,
    max(inverse_L) * 1.1,
    200
)

y_line = slope * x_line + intercept

ax.plot(
    x_line,
    y_line,
    color="black",
    linestyle="-",
    linewidth=2,
    label="Linear regression",
    zorder=2
)


# Theoretical critical temperature
ax.axhline(
    y=THEORETICAL_TC,
    color="red",
    linestyle="--",
    linewidth=1.8,
    label=f"Theoretical Tc = {THEORETICAL_TC}"
)


# Extrapolated critical temperature (y-intercept)
ax.scatter(
    0,
    extrapolated_Tc,
    color="black",
    marker="*",
    s=220,
    label=f"Extrapolated Tc = {extrapolated_Tc:.4f}",
    zorder=5
)


# ==========================================
# Graph formatting
# ==========================================

ax.set_xlabel(
    r"$1/L$",
    fontsize=16
)

ax.set_ylabel(
    r"$T_c(L)$",
    fontsize=16
)

ax.set_title(
    "Finite-Size Scaling of Critical Temperature",
    fontsize=17
)

ax.set_xlim(
    left=0,
    right=max(inverse_L) * 1.1
)

ax.grid(
    True,
    alpha=0.3
)

ax.legend(
    fontsize=11
)

ax.tick_params(
    axis="both",
    labelsize=12
)

plt.tight_layout()


# ==========================================
# Save figure
# ==========================================

output_path = os.path.join(
    OUTPUT_DIR,
    "critical_temperature_finite_size_scaling_abs.png"
)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print(f"\nGraph saved: {output_path}")


# ==========================================
# Save regression results
# ==========================================

csv_path = os.path.join(
    OUTPUT_DIR,
    "finite_size_scaling_results_abs.csv"
)

np.savetxt(
    csv_path,
    np.column_stack([
        LATTICE_SIZES,
        inverse_L,
        critical_temperatures
    ]),
    delimiter=",",
    header="L,1/L,Tc(L)",
    comments="",
    fmt=["%d", "%.8f", "%.8f"]
)

print(f"Results saved: {csv_path}")