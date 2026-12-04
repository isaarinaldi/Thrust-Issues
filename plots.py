"""
JET FAN - PRELIMINARY DESIGN
Thrust Issues

Mach number plot, aerodynamic distributions, meridional geometry,
energy balance & efficiency cascade
"""

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon
from main import run_performance_convergence
from scipy.interpolate import PchipInterpolator

PROJECT_DIR = Path(__file__).resolve().parent
FIGURES_DIR = PROJECT_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def plot_mach_number(
    csv_path=None,
    mach_limit=0.3,
    output_path=None
):
    """
    Plot the maximum Mach number against specific speed.

    Data source: preliminary_results.csv
    """

    if csv_path is None:
        csv_path = PROJECT_DIR / "preliminary_results.csv"

    if output_path is None:
        output_path = PROJECT_DIR / "mach_check.png"

    # Read Preliminary Design results
    with open(csv_path, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        results = list(reader)

    if not results:
        raise ValueError("The results CSV file is empty.")

    omega_s = [
        float(row["omega_s"])
        for row in results
    ]

    mach_relative = [
        float(row["mach_relative"])
        for row in results
    ]

    mach_absolute = [
        float(row["mach_absolute"])
        for row in results
    ]

    mach_max = [
        float(row["mach_max"])
        for row in results
    ]

    # Create figure
    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.plot(
        omega_s,
        mach_relative,
        label="Maximum relative Mach",
        linewidth=2
    )

    ax.plot(
        omega_s,
        mach_absolute,
        label="Maximum absolute Mach",
        linewidth=2
    )

    ax.plot(
        omega_s,
        mach_max,
        label="Overall maximum Mach",
        linewidth=2.5
    )

    ax.axhline(
        y=mach_limit,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Mach limit = {mach_limit}"
    )

    ax.set_title(
        "Mach Number Verification",
        fontsize=14
    )

    ax.set_xlabel(
        "Specific speed",
        fontsize=12
    )

    ax.set_ylabel(
        "Mach number [-]",
        fontsize=12
    )

    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Mach number plot saved to: {output_path}")


def plot_meridional_section(risultati, output_path=None):
    """
    Upper-half meridional section (z, r) [mm] passing through the rotation axis (r = 0),
    built directly from the converged rotor geometry, radial stagger distribution
    (measured from the tangential direction, consistent with the rest of the project),
    tip clearance, and maximum outer diameter limit.
    """
    if output_path is None:
        output_path = FIGURES_DIR / "meridional_section.png"

    geometry = risultati["geometry"]
    triangles = risultati["triangles"]
    airfoil = risultati["airfoil_result"]
    rotor_perf = risultati["rotor_performance"]
    selected_design = risultati["selected_design"]
    config = risultati["config"]

    # Main radial dimensions [mm]
    r_hub = (float(geometry["hub_diameter"]) / 2.0) * 1000.0
    r_tip = (float(geometry["tip_diameter"]) / 2.0) * 1000.0
    r_mean = 0.5 * (r_hub + r_tip)
    b_span = r_tip - r_hub
    g_tip_mm = float(rotor_perf["g_tip"]) * 1000.0
    r_casing = r_tip + g_tip_mm
    d_max_m = float(config["max_tip_diameter"])
    r_max = (d_max_m / 2.0) * 1000.0

    chord_mm = float(airfoil["chord"]) * 1000.0
    z_blades = int(airfoil["Z"])
    profile_name = str(airfoil["profile"])
    rpm = float(selected_design.get("rotational_speed", selected_design.get("rpm", 0.0)))
    chi_ratio = r_hub / r_tip

    # Extract radial sections and axial chord projections c_ax(r)
    # Convention: stagger angle ('calettamento_deg') is measured from the tangential direction,
    # hence c_ax(r) = c * sin(gamma_tang).
    if "sezioni_radiali" in airfoil and airfoil["sezioni_radiali"]:
        sez_sorted = sorted(
            airfoil["sezioni_radiali"].values(),
            key=lambda s: float(s["radius"]),
        )
        radii_mm = [float(s["radius"]) * 1000.0 for s in sez_sorted]
        gamma_deg = [float(s["calettamento_deg"]) for s in sez_sorted]
        c_ax_mm = [chord_mm * math.sin(math.radians(g_deg)) for g_deg in gamma_deg]
    else:
        radii_mm = [r_hub, r_mean, r_tip]
        gamma_deg = [
            float(triangles[sec]["beta_inf"])
            for sec in ("Hub", "Mean", "Tip")
        ]
        c_ax_mm = [chord_mm * math.sin(math.radians(g_deg)) for g_deg in gamma_deg]

    z_le = [-0.5 * c for c in c_ax_mm]
    z_te = [+0.5 * c for c in c_ax_mm]

    c_ax_hub = c_ax_mm[0]
    c_ax_tip = c_ax_mm[-1]
    c_ax_mean = float(np.interp(r_mean, radii_mm, c_ax_mm))
    gamma_hub = gamma_deg[0]
    gamma_tip = gamma_deg[-1]

    # Reference scale for guaranteed non-overlapping spacing
    h_ref = max(r_max, r_casing)
    z_hub_half = 0.5 * max(c_ax_hub, c_ax_tip) + 0.25 * h_ref
    z_casing_half = z_hub_half + 0.06 * h_ref

    fig, ax = plt.subplots(figsize=(14.0, 7.6))

    # 1. Rotation Axis (r = 0)
    z_axis_ext = z_casing_half + 0.44 * h_ref
    ax.plot(
        [-z_axis_ext, z_axis_ext + 0.20 * h_ref],
        [0.0, 0.0],
        color="#0f172a",
        linestyle="-.",
        linewidth=1.6,
        zorder=4,
    )
    ax.text(
        -z_axis_ext + 4.0,
        -0.022 * h_ref,
        "Rotation axis (r = 0)",
        fontsize=9.0,
        fontweight="bold",
        color="#334155",
        va="top",
        ha="left",
    )

    # 2. Hub / Shaft (upper half from r = 0 to r_hub, with wavy section-cut sides)
    y_wave = np.linspace(0.0, r_hub, 120)
    wave_amp = 0.012 * h_ref
    x_left_wave = -z_hub_half + wave_amp * np.sin(4.0 * np.pi * y_wave / r_hub)
    x_right_wave = +z_hub_half + wave_amp * np.sin(4.0 * np.pi * y_wave / r_hub)

    hub_poly_x = np.concatenate([x_left_wave, x_right_wave[::-1]])
    hub_poly_y = np.concatenate([y_wave, y_wave[::-1]])
    ax.fill(
        hub_poly_x,
        hub_poly_y,
        facecolor="#e2e8f0",
        edgecolor="#334155",
        linewidth=1.5,
        hatch="//",
        alpha=0.70,
        zorder=2,
    )
    ax.plot(
        [-z_hub_half, z_hub_half],
        [r_hub, r_hub],
        color="#0f172a",
        linewidth=2.2,
        zorder=3,
    )

    # 3. Rotor Blade (trapezoidal meridional projection from Hub to Tip)
    blade_coords = list(zip(z_le, radii_mm)) + list(zip(reversed(z_te), reversed(radii_mm)))
    blade_patch = Polygon(
        blade_coords,
        closed=True,
        facecolor="#bae6fd",
        edgecolor="#0369a1",
        linewidth=2.2,
        zorder=5,
    )
    ax.add_patch(blade_patch)

    # Stacking axis (z = 0) and Mean line (r = r_mean)
    ax.plot(
        [0.0, 0.0],
        [r_hub, r_tip],
        color="#0284c7",
        linestyle=":",
        linewidth=1.2,
        zorder=6,
    )
    ax.plot(
        [-0.5 * c_ax_mean, +0.5 * c_ax_mean],
        [r_mean, r_mean],
        color="#0f172a",
        linestyle="--",
        linewidth=1.5,
        zorder=6,
    )
    ax.text(
        0.5 * c_ax_mean + 0.025 * h_ref,
        r_mean,
        f"Mean line\n($R_{{mean}} = {r_mean:.1f}$ mm)",
        va="center",
        ha="left",
        fontsize=8.8,
        fontweight="bold",
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
        zorder=8,
    )

    # Flow direction arrow at inlet
    ax.annotate(
        "",
        xy=(-0.5 * c_ax_mean - 0.03 * h_ref, r_mean),
        xytext=(-z_casing_half + 0.02 * h_ref, r_mean),
        arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.35", color="#0284c7", lw=2.0),
        zorder=6,
    )
    ax.text(
        0.5 * (-z_casing_half - 0.5 * c_ax_mean),
        r_mean + 0.025 * h_ref,
        "Flow ($c_m$)",
        ha="center",
        va="bottom",
        fontsize=9.0,
        fontweight="bold",
        color="#0369a1",
    )

    # 4. Shroud / Casing inner wall (r_casing) and D_max/2 limit (r_max)
    wall_thick = max(0.025 * h_ref, r_max - r_casing)
    ax.fill_between(
        [-z_casing_half, z_casing_half],
        r_casing,
        r_casing + wall_thick,
        facecolor="#cbd5e1",
        edgecolor="#334155",
        linewidth=1.2,
        hatch="\\\\",
        alpha=0.65,
        zorder=2,
    )
    ax.plot(
        [-z_casing_half, z_casing_half],
        [r_casing, r_casing],
        color="#0f172a",
        linewidth=2.3,
        zorder=4,
    )

    if r_max > r_casing + 1e-6:
        ax.plot(
            [-z_casing_half, z_casing_half + 0.52 * h_ref],
            [r_max, r_max],
            color="#dc2626",
            linestyle="--",
            linewidth=1.6,
            zorder=3,
        )

    # Helper for vertical dimension arrows
    def draw_v_dim(x_pos, y0, y1, text_y, label, color="#0f172a", side="right"):
        ax.annotate(
            "",
            xy=(x_pos, y1),
            xytext=(x_pos, y0),
            arrowprops=dict(arrowstyle="<->", color=color, lw=1.5, shrinkA=0, shrinkB=0),
            zorder=7,
        )
        dx = 0.018 * h_ref if side == "right" else -0.018 * h_ref
        ha = "left" if side == "right" else "right"
        ax.text(
            x_pos + dx,
            text_y,
            label,
            color=color,
            fontsize=8.8,
            fontweight="bold",
            va="center",
            ha=ha,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=color, lw=0.7, alpha=0.95),
            zorder=9,
        )

    # =========================================================================
    # LEFT DIMENSION CORRIDORS (2 separated columns + staggered label heights)
    # =========================================================================
    z_l1 = -z_casing_half - 0.08 * h_ref
    z_l2 = -z_casing_half - 0.30 * h_ref

    # Extension lines on left
    ax.plot([z_l1 - 4.0, -z_hub_half], [r_hub, r_hub], color="#64748b", ls=":", lw=1.0)
    ax.plot([z_l2 - 4.0, z_le[-1]], [r_tip, r_tip], color="#64748b", ls=":", lw=1.0)

    # L1: Blade span b_span (placed at r_mean)
    draw_v_dim(
        z_l1,
        r_hub,
        r_tip,
        r_mean,
        f"$b_{{span}}$\n{b_span:.1f} mm",
        color="#0d9488",
        side="left",
    )

    # L2: Tip radius R_tip (placed lower at 0.45 * r_hub -> zero overlap with b_span)
    draw_v_dim(
        z_l2,
        0.0,
        r_tip,
        0.45 * r_hub,
        f"$R_{{tip}}$\n{r_tip:.1f} mm",
        color="#0369a1",
        side="left",
    )

    # =========================================================================
    # CENTER AXIAL CHORD DIMENSIONS (Tip above casing, Hub inside hub)
    # =========================================================================
    # Tip axial chord c_ax,tip (above casing)
    y_dim_tip = r_casing + wall_thick + 0.035 * h_ref
    ax.plot([z_le[-1], z_le[-1]], [r_tip, y_dim_tip + 3.0], color="#0369a1", ls=":", lw=1.0)
    ax.plot([z_te[-1], z_te[-1]], [r_tip, y_dim_tip + 3.0], color="#0369a1", ls=":", lw=1.0)
    ax.annotate(
        "",
        xy=(z_te[-1], y_dim_tip),
        xytext=(z_le[-1], y_dim_tip),
        arrowprops=dict(arrowstyle="<->", color="#0369a1", lw=1.4, shrinkA=0, shrinkB=0),
        zorder=7,
    )
    ax.text(
        0.0,
        y_dim_tip + 0.015 * h_ref,
        f"$c_{{ax,tip}} = {c_ax_tip:.1f}$ mm  ($\\gamma_{{tip}} = {gamma_tip:.1f}^\\circ$)",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color="#0369a1",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#bae6fd", alpha=0.95),
        zorder=9,
    )

    # Hub axial chord c_ax,hub (inside hub below r_hub)
    y_dim_hub = r_hub - 0.055 * h_ref
    ax.plot([z_le[0], z_le[0]], [r_hub, y_dim_hub - 3.0], color="#0369a1", ls=":", lw=1.0)
    ax.plot([z_te[0], z_te[0]], [r_hub, y_dim_hub - 3.0], color="#0369a1", ls=":", lw=1.0)
    ax.annotate(
        "",
        xy=(z_te[0], y_dim_hub),
        xytext=(z_le[0], y_dim_hub),
        arrowprops=dict(arrowstyle="<->", color="#0369a1", lw=1.4, shrinkA=0, shrinkB=0),
        zorder=7,
    )
    ax.text(
        0.0,
        y_dim_hub - 0.015 * h_ref,
        f"$c_{{ax,hub}} = {c_ax_hub:.1f}$ mm  ($\\gamma_{{hub}} = {gamma_hub:.1f}^\\circ$)",
        ha="center",
        va="top",
        fontsize=8.8,
        fontweight="bold",
        color="#0369a1",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#bae6fd", alpha=0.95),
        zorder=9,
    )

    # =========================================================================
    # RIGHT DIMENSION CORRIDORS (3 separated columns + staggered label heights)
    # =========================================================================
    z_r1 = z_casing_half + 0.07 * h_ref
    z_r2 = z_casing_half + 0.29 * h_ref
    z_r3 = z_casing_half + 0.51 * h_ref

    # Extension lines on right
    ax.plot([z_hub_half, z_r1 + 4.0], [r_hub, r_hub], color="#64748b", ls=":", lw=1.0)
    ax.plot([z_te[-1], z_r1 + 4.0], [r_tip, r_tip], color="#64748b", ls=":", lw=1.0)
    ax.plot([z_casing_half, z_r2 + 4.0], [r_casing, r_casing], color="#64748b", ls=":", lw=1.0)

    # R1 (bottom): Hub radius R_hub (placed at 0.48 * r_hub)
    draw_v_dim(
        z_r1,
        0.0,
        r_hub,
        0.48 * r_hub,
        f"$R_{{hub}}$\n{r_hub:.1f} mm",
        color="#1e293b",
        side="right",
    )

    # R1 (top): Tip clearance g_tip (external opposing arrows + callout above casing)
    arrow_len = 0.045 * h_ref
    ax.annotate(
        "",
        xy=(z_r1, r_tip),
        xytext=(z_r1, r_tip - arrow_len),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.5, shrinkA=0, shrinkB=0),
        zorder=7,
    )
    ax.annotate(
        "",
        xy=(z_r1, r_casing),
        xytext=(z_r1, r_casing + arrow_len),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.5, shrinkA=0, shrinkB=0),
        zorder=7,
    )
    ax.text(
        z_r1 + 0.018 * h_ref,
        r_casing + 0.045 * h_ref,
        f"Tip clearance $g_{{tip}}$\n{g_tip_mm:.2f} mm",
        color="#b45309",
        fontsize=8.8,
        fontweight="bold",
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#fffbeb", edgecolor="#d97706", lw=0.8, alpha=0.96),
        zorder=9,
    )

    # R2: Casing inner radius R_casing (placed at r_mean)
    draw_v_dim(
        z_r2,
        0.0,
        r_casing,
        r_mean,
        f"$R_{{casing}}$\n{r_casing:.1f} mm",
        color="#475569",
        side="right",
    )

    # R3: Max outer limit R_max = D_max / 2 (placed at 0.78 * r_tip)
    draw_v_dim(
        z_r3,
        0.0,
        r_max,
        0.78 * r_tip,
        f"$D_{{max}} / 2$\n{r_max:.1f} mm",
        color="#dc2626",
        side="right",
    )

    # Summary technical box in upper-left empty corner
    info_text = (
        f"Profile: {profile_name}  |  Blades: Z = {z_blades}\n"
        f"Physical Chord: c = {chord_mm:.1f} mm  |  Hub/Tip Ratio: $\\chi = {chi_ratio:.3f}$\n"
        f"Speed: {rpm:.0f} RPM  |  Max Diameter Limit: $D_{{max}} = {d_max_m * 1000:.0f}$ mm"
    )
    ax.text(
        0.015,
        0.975,
        info_text,
        transform=ax.transAxes,
        fontsize=8.8,
        va="top",
        ha="left",
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#94a3b8", lw=0.9, alpha=0.95),
        zorder=10,
    )

    ax.set_title(
        "Meridional View (z, r) — Upper Half Rotor Geometry & Clearances",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Axial Coordinate z [mm]", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Radial Coordinate r [mm]", fontsize=10.5, fontweight="bold")
    ax.set_aspect("equal")
    ax.set_xlim(-z_casing_half - 0.54 * h_ref, z_casing_half + 0.76 * h_ref)
    ax.set_ylim(-0.07 * h_ref, max(r_max, y_dim_tip) + 0.14 * h_ref)
    ax.grid(True, linestyle=":", alpha=0.45)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)


def plot_energy_losses_balance(rotor_perf, output_path=None):
    """
    Waterfall chart of the specific energy balance [J/kg]:
        L_euler -> -R_P* -> -R_{s+g} -> -R_sw -> gH_useful
    """
    if output_path is None:
        output_path = FIGURES_DIR / "energy_losses_balance.png"

    l_euler = float(rotor_perf["L_euler"])
    r_p_star = float(rotor_perf["R_P_star"])
    r_sg = float(rotor_perf["R_sg"])
    r_sw = float(rotor_perf["R_sw"])
    g_h_useful = float(rotor_perf["eta_rot"]) * l_euler

    labels = [
        "Euler Work\n($L$)",
        "Profile Losses\n($R_P^*$)",
        "Secondary + Tip\n($R_{s+g}$)",
        "Residual Swirl\n($R_{sw}$)",
        "Useful Energy\n($gH_{useful}$)",
    ]
    values = [l_euler, r_p_star, r_sg, r_sw, g_h_useful]

    level_1 = l_euler - r_p_star
    level_2 = level_1 - r_sg
    level_3 = level_2 - r_sw
    bottoms = [0.0, level_1, level_2, level_3, 0.0]

    colors = ["#1f77b4", "#d62728", "#ff7f0e", "#9467bd", "#2ca02c"]
    x = np.arange(len(labels))
    bar_width = 0.54

    fig, ax = plt.subplots(figsize=(9.5, 5.8))

    bars = ax.bar(
        x,
        values,
        bottom=bottoms,
        width=bar_width,
        color=colors,
        edgecolor="black",
        linewidth=0.9,
        zorder=3,
    )

    for i, lvl in enumerate([l_euler, level_1, level_2, level_3]):
        ax.plot(
            [x[i] + bar_width / 2.0, x[i + 1] - bar_width / 2.0],
            [lvl, lvl],
            linestyle="--",
            color="#555555",
            linewidth=1.0,
            zorder=2,
        )

    for i, (bar, val, bot) in enumerate(zip(bars, values, bottoms)):
        pct = (val / l_euler) * 100.0
        prefix = "-" if i in (1, 2, 3) else ""
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bot + val + l_euler * 0.02,
            f"{prefix}{val:.1f} J/kg\n({prefix}{pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold" if i in (0, 4) else "normal",
        )

    ax.set_title(
        "Specific Energy Balance: Euler Work, Losses & Useful Energy",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_ylabel("Specific Energy [J/kg]", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0.0, l_euler * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)


def plot_efficiency_cascade(rotor_perf, overall_perf, output_path=None):
    """
    Multiplicative efficiency chain from rotor fluid efficiency to global machine efficiency:
        eta_rot --(* eta_mech)--> eta_shaft --(* eta_motor)--> eta_global
    """
    if output_path is None:
        output_path = FIGURES_DIR / "efficiency_cascade.png"

    eta_rot = float(rotor_perf["eta_rot"])
    eta_mech = float(overall_perf["eta_mech"])
    eta_motor = float(overall_perf["eta_motor"])
    eta_global = float(overall_perf["eta_global"])
    eta_shaft = eta_rot * eta_mech

    stages = [
        "1. Rotor Fluid\n($\\eta_{rot}$)",
        "2. Shaft\n($\\eta_{rot} \\cdot \\eta_{mech}$)",
        "3. Global Machine\n($\\eta_{global}$)",
    ]
    efficiencies_pct = [
        eta_rot * 100.0,
        eta_shaft * 100.0,
        eta_global * 100.0,
    ]
    power_notes = [
        f"$P_{{useful}} / P_{{rot}}$\n({overall_perf['P_useful']:.2f} / {overall_perf['P_rot']:.2f} kW)",
        f"$P_{{useful}} / P_{{shaft}}$\n({overall_perf['P_useful']:.2f} / {overall_perf['P_shaft']:.2f} kW)",
        f"$P_{{useful}} / P_{{elec}}$\n({overall_perf['P_useful']:.2f} / {overall_perf['P_elec']:.2f} kW)",
    ]

    colors = ["#2b8cbe", "#4eb3d3", "#0868ac"]
    x = np.arange(len(stages))
    bar_width = 0.46

    fig, ax = plt.subplots(figsize=(9.0, 5.8))

    bars = ax.bar(
        x,
        efficiencies_pct,
        width=bar_width,
        color=colors,
        edgecolor="black",
        linewidth=0.9,
        zorder=3,
    )

    for bar, eff_pct, p_note in zip(bars, efficiencies_pct, power_notes):
        cx = bar.get_x() + bar.get_width() / 2.0
        ax.text(
            cx,
            eff_pct + 1.8,
            f"{eff_pct:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.text(
            cx,
            eff_pct * 0.45,
            p_note,
            ha="center",
            va="center",
            fontsize=8.8,
            color="white",
            fontweight="bold",
        )

    multipliers = [
        (0, 1, f"$\\times\\,\\eta_{{mech}} = {eta_mech:.2f}$"),
        (1, 2, f"$\\times\\,\\eta_{{motor}} = {eta_motor:.2f}$"),
    ]
    for idx_start, idx_end, label_mult in multipliers:
        y_start = efficiencies_pct[idx_start]
        y_end = efficiencies_pct[idx_end]
        x_start = x[idx_start] + bar_width / 2.0 + 0.03
        x_end = x[idx_end] - bar_width / 2.0 - 0.03

        ax.annotate(
            "",
            xy=(x_end, y_end),
            xytext=(x_start, y_start),
            arrowprops=dict(
                arrowstyle="->,head_width=0.35,head_length=0.35",
                color="#d95f02",
                lw=2.0,
            ),
            zorder=4,
        )
        ax.text(
            0.5 * (x_start + x_end),
            max(y_start, y_end) + 6.5,
            label_mult,
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="#b30000",
            bbox=dict(boxstyle="round,pad=0.25", fc="#fff7bc", ec="#d95f02", lw=0.8),
        )

    ax.set_title(
        "Efficiency Cascade: From Rotor ($\\eta_{rot}$) to Global ($\\eta_{global}$)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_ylabel("Efficiency [%]", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=10)
    ax.set_ylim(0.0, 108.0)
    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)


def plot_spanwise_losses_and_loading(risultati, output_path=None):
    """
    Spanwise distribution (0% Hub -> 50% Mean -> 100% Tip) of:
      - Left panel: Lieblein Diffusion Factor D(r) vs. D_max separation limit
      - Right panel: Specific energy losses [J/kg] along the blade span:
          * Profile loss R_P(r) (Hub, Mean, Tip + Simpson parabola) and Reynolds-corrected mean R_P*
          * Secondary + tip-clearance loss R_{s+g} (evaluated at Mean line, uniform across span)
          * Local swirl kinetic energy e_sw(r) = Gamma^2 / (2 r^2) and its analytical span integral R_sw
    """
    if output_path is None:
        output_path = FIGURES_DIR / "spanwise_losses_and_loading.png"

    rotor_perf = risultati["rotor_performance"]
    triangles = risultati["triangles"]
    geometry = risultati["geometry"]
    config = risultati["config"]

    r_hub = float(geometry.get("hub_radius", triangles["Hub"]["radius"]))
    r_tip = float(geometry.get("tip_radius", triangles["Tip"]["radius"]))
    r_mean = float(triangles["Mean"].get("radius", 0.5 * (r_hub + r_tip)))

    span_3pts = np.array([
        0.0,
        100.0 * (r_mean - r_hub) / (r_tip - r_hub),
        100.0,
    ])
    span_dense = np.linspace(0.0, 100.0, 250)
    r_dense = r_hub + (span_dense / 100.0) * (r_tip - r_hub)

    # 1. Diffusion Factor D(r)
    d_3pts = np.array([
        float(rotor_perf["D_hub"]),
        float(rotor_perf["D_mean"]),
        float(rotor_perf["D_tip"]),
    ])
    d_max = float(config["airfoil"]["D_max"])
    d_poly = np.poly1d(np.polyfit(span_3pts, d_3pts, 2))
    d_dense = d_poly(span_dense)

    # 2. Profile losses R_P(r) [J/kg] + Simpson parabola + R_P*
    r_p_3pts = np.array([
        float(rotor_perf["R_P_hub"]),
        float(rotor_perf["R_P_mean"]),
        float(rotor_perf["R_P_tip"]),
    ])
    r_p_poly = np.poly1d(np.polyfit(span_3pts, r_p_3pts, 2))
    r_p_dense = r_p_poly(span_dense)
    r_p_bar = float(rotor_perf["R_P_bar"])
    r_p_star = float(rotor_perf["R_P_star"])

    # 3. Secondary + tip-clearance loss R_{s+g} [J/kg] (evaluated at Mean line)
    r_sg = float(rotor_perf["R_sg"])

    # 4. Local swirl kinetic energy e_sw(r) = 0.5 * c_theta2(r)^2 [J/kg] and span integral R_sw
    c_theta2_tip = float(triangles["Tip"]["c_theta2"])
    gamma_swirl = r_tip * c_theta2_tip
    e_sw_dense = 0.5 * (gamma_swirl / r_dense) ** 2
    r_sw_mean = float(rotor_perf["R_sw"])

    fig, (ax_d, ax_loss) = plt.subplots(
        1, 2, figsize=(14.5, 6.2), sharey=True
    )

    # LEFT PANEL: Diffusion Factor D(r)
    ax_d.plot(
        d_dense,
        span_dense,
        color="#1f77b4",
        linewidth=2.2,
        label="Local Diffusion Factor $D(r)$",
        zorder=3,
    )
    ax_d.scatter(
        d_3pts,
        span_3pts,
        color="#1f77b4",
        edgecolors="black",
        s=65,
        zorder=4,
        label="Checked stations (Hub, Mean, Tip)",
    )
    ax_d.axvline(
        x=d_max,
        color="#d62728",
        linestyle="--",
        linewidth=2.0,
        label=f"Separation limit $D_{{max}} = {d_max:.2f}$",
        zorder=2,
    )

    for d_val, sp_val, sec_lbl in zip(d_3pts, span_3pts, ["Hub", "Mean", "Tip"]):
        offset_y = 2.5 if sp_val < 90.0 else -5.0
        ax_d.annotate(
            f"{sec_lbl}: {d_val:.3f}",
            xy=(d_val, sp_val),
            xytext=(d_val + 0.012, sp_val + offset_y),
            fontsize=8.8,
            fontweight="bold",
            color="#0b3c6d",
        )

    ax_d.set_title(
        "Radial Aerodynamic Loading $D(r)$",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax_d.set_xlabel("Diffusion Factor $D$ [-]", fontsize=10.5)
    ax_d.set_ylabel("Blade Span [%]  (0% = Hub, 100% = Tip)", fontsize=10.5)
    ax_d.set_xlim(0.0, max(d_max, float(np.max(d_3pts))) * 1.22)
    ax_d.set_ylim(0.0, 100.0)
    ax_d.grid(True, linestyle="--", alpha=0.45)
    ax_d.legend(loc="upper left", fontsize=8.8, framealpha=0.92)

    # RIGHT PANEL: Spanwise Specific Losses & Integrated Values [J/kg]
    ax_loss.plot(
        r_p_dense,
        span_dense,
        color="#d62728",
        linewidth=2.2,
        label="Profile loss $R_P(r)$ (Simpson parabola)",
        zorder=3,
    )
    ax_loss.scatter(
        r_p_3pts,
        span_3pts,
        color="#d62728",
        edgecolors="black",
        s=55,
        zorder=4,
    )
    ax_loss.axvline(
        x=r_p_star,
        color="#d62728",
        linestyle="--",
        linewidth=1.7,
        label=f"Reynolds-corr. mean $R_P^* = {r_p_star:.2f}$ J/kg ($\\bar{{R}}_P={r_p_bar:.2f}$)",
        zorder=2,
    )

    ax_loss.axvline(
        x=r_sg,
        color="#ff7f0e",
        linestyle="-.",
        linewidth=2.0,
        label=f"Secondary + tip $R_{{s+g}} = {r_sg:.2f}$ J/kg (Mean line)",
        zorder=3,
    )
    ax_loss.scatter(
        [r_sg],
        [span_3pts[1]],
        color="#ff7f0e",
        edgecolors="black",
        marker="D",
        s=75,
        zorder=5,
    )

    ax_loss.plot(
        e_sw_dense,
        span_dense,
        color="#9467bd",
        linewidth=2.2,
        label="Local swirl energy $e_{sw}(r) = \\frac{1}{2}c_{\\theta 2}^2(r)$",
        zorder=3,
    )
    ax_loss.axvline(
        x=r_sw_mean,
        color="#9467bd",
        linestyle="--",
        linewidth=1.8,
        label=f"Span-integrated swirl $\\bar{{R}}_{{sw}} = {r_sw_mean:.2f}$ J/kg",
        zorder=2,
    )
    ax_loss.fill_betweenx(
        span_dense,
        r_sw_mean,
        e_sw_dense,
        color="#9467bd",
        alpha=0.12,
        zorder=1,
    )

    max_loss_x = max(
        float(np.max(r_p_dense)),
        float(np.max(e_sw_dense)),
        r_sg,
        r_p_star,
        r_sw_mean,
    )

    ax_loss.set_title(
        "Spanwise Specific Losses & Integrated Means [J/kg]",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax_loss.set_xlabel("Specific Energy Loss [J/kg]", fontsize=10.5)
    ax_loss.set_xlim(0.0, max_loss_x * 1.18)
    ax_loss.grid(True, linestyle="--", alpha=0.45)
    ax_loss.legend(loc="upper right", fontsize=8.4, framealpha=0.92)

    fig.suptitle(
        "Radial Distribution of Aerodynamic Loading and Energy Losses",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(output_path, dpi=300)


def plot_airfoil_mean(risultati):

    airfoil = risultati["airfoil_result"]
    mean = airfoil["sezioni_radiali"]["Mean"]

    # Parametri geometrici convergenti
    c = float(airfoil["chord"]) * 1000
    theta = np.radians(mean["curvatura_deg"])
    t_c = risultati["config"]["airfoil"]["tmax_c"]

    # Design lift coefficient:
    # equivalenza geometrica con arco circolare
    Cl0 = np.tan(theta / 4) / 0.1103

    # Distribuzione di semispessore NACA 65-010
    # Fonte: NACA Report 1368, Table I
    x_data = np.array([
        0, 0.5, 0.75, 1.25, 2.5, 5, 7.5,
        10, 15, 20, 25, 30, 35, 40, 45,
        50, 55, 60, 65, 70, 75, 80, 85,
        90, 95, 100
    ]) / 100

    t_data = np.array([
        0, 0.772, 0.932, 1.169, 1.574,
        2.177, 2.647, 3.040, 3.666,
        4.143, 4.503, 4.760, 4.924,
        4.996, 4.963, 4.812, 4.530,
        4.146, 3.682, 3.156, 2.584,
        1.987, 1.385, 0.810, 0.306, 0
    ]) / 100

    # Discretizzazione della corda
    x = (1 - np.cos(np.linspace(0, np.pi, 500))) / 2

    # Interpolazione dello spessore
    interp = PchipInterpolator(np.sqrt(x_data), t_data)
    yt = interp(np.sqrt(x))
    yt = yt * t_c / (2 * np.max(yt))

    # Linea media NACA a = 1
    yc = np.zeros_like(x)
    slope = np.zeros_like(x)

    xi = x[1:-1]

    yc[1:-1] = -Cl0 / (4 * np.pi) * (
        xi * np.log(xi)
        + (1 - xi) * np.log(1 - xi)
    )

    slope[1:-1] = Cl0 / (4 * np.pi) * (
        np.log(1 - xi) - np.log(xi)
    )

    phi = np.arctan(slope)

    # Coordinate delle superfici
    xu = c * (x - yt * np.sin(phi))
    yu = c * (yc + yt * np.cos(phi))

    xl = c * (x + yt * np.sin(phi))
    yl = c * (yc - yt * np.cos(phi))

    # Rappresentazione grafica
    fig, ax = plt.subplots(figsize=(11, 4))

    ax.plot(xu, yu, linewidth=2, label="Upper surface")
    ax.plot(xl, yl, linewidth=2, label="Lower surface")

    ax.plot(
        x * c, yc * c,
        "--", linewidth=1.5,
        label="Camber line"
    )

    ax.plot(
        [0, c], [0, 0],
        "k:", label="Chord line"
    )

    ax.set_title(
        "NACA 65 Airfoil - Mean Section\n"
        f"Chord = {c:.2f} mm | "
        f"Camber = {np.degrees(theta):.3f} deg"
    )

    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "airfoil_mean_section.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES_DIR / "airfoil_mean_section.svg",
        bbox_inches="tight"
    )


if __name__ == "__main__":

    # Generate all plots using the final converged results.
    risultati = run_performance_convergence(
        config_path=PROJECT_DIR / "config.yaml"
    )

    triangles = risultati["triangles"]

    print(
        "\nGenerating plots from the final converged iteration: "
        f"{risultati['convergence']['iterations']}"
    )

    sezioni = sorted(
        triangles.values(),
        key=lambda s: s["radius"]
    )

    r = [s["radius"] for s in sezioni]
    U = [s["U"] for s in sezioni]

    span = [
        100 * (ri - r[0]) / (r[-1] - r[0])
        for ri in r
    ]

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(U, span, marker="o", color="deepskyblue", label="U")
    ax.set_xlabel("Peripheral velocity [m/s]")
    ax.set_ylabel("Blade span [%]")
    ax.set_ylim(0, 100)
    ax.set_title("Peripheral Velocity Distribution")
    ax.grid(True)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "peripheral_velocity.png", dpi=300)

    # VELOCITY TRIANGLES

    fig, axes = plt.subplots(3, 3, figsize=(15, 12))

    for ax, (name, s) in zip(axes.flat, triangles.items()):

        U = s["U"]
        Cm = s["c_m"]
        Cu2 = s["c_theta2"]

        # Absolute velocities
        ax.quiver(0, 0, 0, Cm, color="blueviolet",
                  angles="xy", scale_units="xy", scale=1,
                  label="C1")

        ax.quiver(0, 0, Cu2, Cm, color="magenta",
                  angles="xy", scale_units="xy", scale=1,
                  label="C2")

        # Peripheral velocity
        ax.quiver(0, 0, U, 0, color="deepskyblue",
                  angles="xy", scale_units="xy", scale=1,
                  label="U")

        # Relative velocities
        ax.quiver(U, 0, -U, Cm, color="limegreen",
                  angles="xy", scale_units="xy", scale=1,
                  label="W1")

        ax.quiver(U, 0, Cu2-U, Cm, color="darkgreen",
                  angles="xy", scale_units="xy", scale=1,
                  label="W2")

        ax.set_title(name)
        ax.set_aspect("equal")
        ax.set_xlim(-5, max(t["U"] for t in triangles.values()) + 10)
        ax.set_ylim(-5, Cm + 10)
        ax.set_xlabel("Tangential velocity [m/s]")
        ax.set_ylabel("Axial velocity [m/s]")
        ax.grid(True)
        ax.legend(loc="upper right", fontsize=8)

    fig.suptitle("Velocity Triangles - Radial Sections")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "velocity_triangles.png", dpi=300)

    # ABSOLUTE VELOCITY DISTRIBUTION

    c1 = [s["c1"] for s in sezioni]
    c2 = [s["c2"] for s in sezioni]
    c3 = [s["c3"] for s in sezioni]

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(c1, span, marker="o", color="blueviolet", label="C1")
    ax.plot(c2, span, marker="o", color="magenta", label="C2")
    ax.plot(
        c3, span,
        marker="s",
        markerfacecolor="none",
        linestyle="--",
        color="orange",
        label="C3"
    )

    ax.set_xlabel("Absolute velocity [m/s]")
    ax.set_ylabel("Blade span [%]")
    ax.set_ylim(0, 100)
    ax.set_title("Absolute Velocity Distribution")
    ax.grid(True)
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "absolute_velocity_distribution.png", dpi=300)

    # RELATIVE VELOCITY DISTRIBUTION

    w1 = [s["w1"] for s in sezioni]
    w2 = [s["w2"] for s in sezioni]

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(w1, span, marker="o", color="limegreen", label="W1")
    ax.plot(w2, span, marker="o", color="darkgreen", label="W2")

    ax.set_xlabel("Relative velocity [m/s]")
    ax.set_ylabel("Blade span [%]")
    ax.set_ylim(0, 100)
    ax.set_title("Relative Velocity Distribution")
    ax.grid(True)
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "relative_velocity_distribution.png", dpi=300)

    # SPECIFIC EULER WORK DISTRIBUTION

    L_euler = [s["U"] * s["c_theta2"] for s in sezioni]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(L_euler, span, marker="o", label="Euler work")

    ax.set_xlabel("Specific Euler work [J/kg]")
    ax.set_ylabel("Blade span [%]")
    ax.set_xlim(0, 1.2 * max(L_euler))
    ax.set_ylim(0, 100)
    ax.grid(True)
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "euler_work_distribution.png", dpi=300)

    c_theta2 = [s["c_theta2"] for s in sezioni]
    r_times_ctheta2 = [s["radius"] * s["c_theta2"] for s in sezioni]

    # FREE VORTEX CHECK

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(span, r_times_ctheta2, marker="o", label="r * C_theta2")

    ax.plot(r_times_ctheta2, span, marker="o", label="r * C_theta2")

    ax.set_xlabel("r × C_theta2 [m²/s]")
    ax.set_ylabel("Blade span [%]")
    ax.set_ylim(0, 100)
    ax.grid(True)
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "free_vortex_check.png", dpi=300)

    # SOLIDITY DISTRIBUTION

    airfoil = risultati["airfoil_result"]

    sezioni_airfoil = sorted(
        airfoil["sezioni_radiali"].values(),
        key=lambda s: s["radius"]
    )

    sigma = [s["sigma"] for s in sezioni_airfoil]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(sigma, span, marker="o", label="Solidity")

    ax.set_xlabel("Solidity [-]")
    ax.set_ylabel("Blade span [%]")
    ax.set_ylim(0, 100)
    ax.grid(True)
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "solidity_distribution.png", dpi=300)

    # STAGGER ANGLE DISTRIBUTION

    gamma = [s["calettamento_deg"] for s in sezioni_airfoil]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(gamma, span, marker="o", label="Stagger angle")

    ax.set_xlabel("Stagger angle from tangential direction [deg]")
    ax.set_ylabel("Blade span [%]")
    ax.set_ylim(0, 100)
    ax.grid(True)
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "stagger_angle_distribution.png", dpi=300)

    # DIFFUSION FACTOR DISTRIBUTION

    D = [s["D"] for s in sezioni_airfoil]
    D_max = risultati["airfoil_inputs"]["D_max"]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(D, span, marker="o", label="Diffusion Factor")

    ax.axvline(
        x=D_max,
        color="red",
        linestyle="--",
        label=f"Design limit = {D_max}"
    )

    ax.set_xlabel("Diffusion Factor [-]")
    ax.set_ylabel("Blade span [%]")
    ax.set_title("Diffusion Factor Distribution")
    ax.set_xlim(0, 1.2 * max(D_max, max(D)))
    ax.set_ylim(0, 100)
    ax.grid(True)
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "diffusion_factor_distribution.png", dpi=300)

    # INCIDENCE AND DEVIATION DISTRIBUTION

    incidence = [s["incidenza_deg"] for s in sezioni_airfoil]
    deviation = [s["deviazione_deg"] for s in sezioni_airfoil]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(incidence, span, marker="o", label="Incidence")
    ax.plot(deviation, span, marker="s", label="Deviation")

    ax.set_xlabel("Angle [deg]")
    ax.set_ylabel("Blade span [%]")
    ax.set_ylim(0, 100)
    ax.grid(True)
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "incidence_deviation_distribution.png", dpi=300)

    # MERIDIONAL GEOMETRY, ENERGY BALANCE, EFFICIENCY CASCADE & SPANWISE LOSSES

    plot_meridional_section(
        risultati=risultati,
        output_path=FIGURES_DIR / "meridional_section.png",
    )

    plot_energy_losses_balance(
        rotor_perf=risultati["rotor_performance"],
        output_path=FIGURES_DIR / "energy_losses_balance.png",
    )

    plot_efficiency_cascade(
        rotor_perf=risultati["rotor_performance"],
        overall_perf=risultati["overall_performance"],
        output_path=FIGURES_DIR / "efficiency_cascade.png",
    )

    plot_spanwise_losses_and_loading(
        risultati=risultati,
        output_path=FIGURES_DIR / "spanwise_losses_and_loading.png",
    )

    plot_airfoil_mean(risultati)

    plt.show()

    """Figura 4. Eseguire direttamente oppure importare traccia_eckert nel main."""
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import FuncFormatter


    def traccia_eckert(results):
        """Usa i risultati della ricerca di Eckert, con diametri espressi in metri."""
        dati = sorted(results, key=lambda row: row["specific_speed"])
        omega = np.array([row["specific_speed"] for row in dati])
        diametri = 1000 * np.array([row["tip_diameter"] for row in dati])
        limite = 1000 * dati[0]["tip_diameter_limit"]
        ammissibili = np.flatnonzero(diametri <= limite)
        if not ammissibili.size:
            raise ValueError("Nessuna configurazione rispetta il limite di diametro.")
        i = ammissibili[0]
        blu, verde, rosso = "#21558B", "#00745D", "#B8422D"
        fig, assi = plt.subplots(1, 2, figsize=(11, 4.7), width_ratios=[1.25, 1])
        fig.subplots_adjust(left=.088, right=.98, bottom=.20, top=.86, wspace=.24)
        for ax in assi:
            ax.plot(omega, diametri, color=blu, lw=2, marker="o",
                    ms=3 if ax is assi[0] else 6, zorder=3)
            ax.axhline(limite, color=rosso, lw=1.7, ls="--")
            ax.scatter(omega[i], diametri[i], s=110, color=verde,
                       edgecolor="white", linewidth=1.5, zorder=5)
            ax.set_xlabel(r"Velocità specifica $\Omega_s$ [–]", fontsize=12, labelpad=8)
            ax.grid(axis="y", color="#DFE5EB")
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_color("#94A3B1")
            ax.tick_params(labelsize=11, length=0, pad=6)
            ax.ticklabel_format(useOffset=False, style="plain", axis="y")
        curva, dettaglio = assi
        curva.set_ylabel(r"Diametro di punta $D_{\mathrm{tip}}$ [mm]", fontsize=12)
        curva.set_title("Intervallo esaminato", loc="left", fontsize=14, pad=12)
        curva.set_xticks(np.linspace(omega[0], omega[-1], 5))
        curva.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
        curva.margins(y=.10, x=.035)
        curva.text(.04, limite + .035 * np.ptp(diametri),
                   f"Limite: {limite:.1f} mm".replace(".", ","), color=rosso,
                   transform=curva.get_yaxis_transform(), fontsize=11, weight="bold")
        dettaglio.set_title("Dettaglio del vincolo geometrico", loc="left", fontsize=14, pad=12)
        estremi = slice(max(0, i - 2), i + 3)
        x = omega[estremi]
        y = np.append(diametri[estremi], limite)
        dettaglio.set_xticks(x)
        dettaglio.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.2f}".replace(".", ",")))
        dettaglio.set_xlim(x.min() - .08 * np.ptp(x), x.max() + .08 * np.ptp(x))
        dettaglio.set_ylim(y.min() - .1 * np.ptp(y), y.max() + .1 * np.ptp(y))
        dettaglio.annotate(f"Ωₛ = {omega[i]:.2f}\n{diametri[i]:.1f} mm".replace(".", ","),
                           (omega[i], diametri[i]), xytext=(20, 35), textcoords="offset points",
                           color=verde, weight="bold", fontsize=11,
                           arrowprops=dict(arrowstyle="-", color=verde, shrinkB=6))
        percorso = Path(__file__).with_name("Figura_4_Eckert.png")
        fig.savefig(percorso, dpi=320, facecolor="white", bbox_inches="tight", pad_inches=.16)
        print(percorso)
        plt.show()


    if __name__ == "__main__":
        # Diametri in millimetri trascritti dalla tabella di progetto.
        diametri_mm = [
            1590.7, 1574.9, 1559.9, 1545.5, 1531.8, 1518.7, 1506.2, 1494.4, 1483.1, 1472.3,
            1462.2, 1450.7, 1439.6, 1429.1, 1419.0, 1409.4, 1400.3, 1391.5, 1383.2, 1375.2,
            1367.7, 1360.6, 1353.8, 1347.5, 1341.5, 1335.9, 1330.6, 1325.7, 1321.2, 1317.0,
            1313.2, 1307.5, 1302.1, 1297.0, 1292.2, 1287.7, 1283.5, 1279.6, 1275.9, 1272.6,
            1269.5, 1265.7, 1262.2, 1259.0, 1256.0, 1253.2, 1250.7, 1248.5, 1246.5, 1244.8,
            1243.4, 1238.8, 1234.5, 1230.3, 1226.3, 1222.5, 1218.9, 1215.5, 1212.2, 1209.1,
            1206.2, 1204.1, 1202.2, 1200.4, 1198.9, 1197.5, 1196.4, 1195.4, 1194.7, 1194.1,
            1193.7, 1190.8, 1188.0, 1185.3, 1182.8, 1180.4, 1178.2, 1176.1, 1174.2, 1172.3,
            1170.7,
        ]
        risultati = [
            {"specific_speed": 3 + j * 0.05, "tip_diameter": d / 1000,
             "tip_diameter_limit": 1.1765}
            for j, d in enumerate(diametri_mm)
        ]
        traccia_eckert(risultati)