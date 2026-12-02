"""
Modulo per l'analisi delle perdite aerodinamiche e del rendimento fluido del rotore
del Jet Fan assiale.

INDICE DELLE SEZIONI E DELLE FUNZIONI:
  - SEZIONE 0: Strutture Dati (TypedDict)
      * YLossCoefficients
      * RotorEnergyAndEfficiencyResult
      * RotorLossesAndEfficiencyResult
  - SEZIONE 1: Funzioni di Supporto Termodinamico (per thermo.py / machine.py)
      * calculate_specific_work
      * calculate_outlet_swirl
  - SEZIONE 2: Aerodinamica di Schiera — Diffusion Factor D(r) e Perdite di Profilo Y_P
      * 2.1 compute_lieblein_diffusion_factor
      * 2.2 check_diffusion_factor_limits
      * 2.3 compute_Y_P_section_sandrolini
  - SEZIONE 3: Perdite Secondarie/Gioco Y_{s+g} (Vavra) e Aggregazione Coefficienti Y
      * 3.1 compute_Y_s_plus_g
      * 3.2 compute_all_Y_loss_coefficients
  - SEZIONE 4: Bilancio Energetico (R_P*, R_{s+g}, R_sw) e Rendimento Rotore (eta_rot)
      * 4.1 compute_profile_energy_losses
      * 4.2 apply_reynolds_correction
      * 4.3 compute_residual_swirl_loss
      * 4.4 calculate_rotor_efficiency
  - SEZIONE 5: Orchestratore Principale del Modulo
      * compute_rotor_losses_and_efficiency
"""

import math
from collections.abc import Mapping
from typing import Any, TypedDict

from data.loss_charts import evaluate_phi_loss


# =============================================================================
# SEZIONE 0: Strutture Dati (TypedDict)
# =============================================================================
class YLossCoefficients(TypedDict):
    """Coefficienti adimensionali di perdita, Diffusion Factor D(r), solidità e gioco."""

    Y_P_hub: float
    Y_P_mean: float
    Y_P_tip: float
    Y_sg: float
    D_hub: float
    D_mean: float
    D_tip: float
    sigma_hub: float
    sigma_mean: float
    sigma_tip: float
    g_tip: float  # [m]


class RotorEnergyAndEfficiencyResult(TypedDict):
    """Perdite energetiche specifiche [J/kg] (incluso swirl) e rendimento del rotore."""

    R_P_hub: float
    R_P_mean: float
    R_P_tip: float
    R_P_bar: float
    Re_mid: float
    chi_Re: float
    R_P_star: float
    R_sg: float
    R_sw: float
    R_total: float
    L_euler: float
    eta_rot: float  # Comprensivo di R_P*, R_{s+g} e R_sw


class RotorLossesAndEfficiencyResult(
    YLossCoefficients,
    RotorEnergyAndEfficiencyResult,
):
    """Dizionario unificato con coefficienti Y, controlli D(r), energie R e eta_rot."""


# =============================================================================
# SEZIONE 1: Funzioni di Supporto Termodinamico (per thermo.py / machine.py)
# =============================================================================
def calculate_specific_work(specific_head: float, rotor_efficiency: float) -> float:
    """Lavoro specifico richiesto al rotore L = gH / eta_rotor [J/kg]."""
    if not 0.0 < rotor_efficiency <= 1.0:
        raise ValueError("Rotor efficiency must be greater than 0 and at most 1.")
    return specific_head / rotor_efficiency


def calculate_outlet_swirl(
    specific_work: float,
    peripheral_speed: float,
    work_done_factor: float,
) -> float:
    """Velocità tangenziale in uscita c_theta2 = L / (zeta * U) [m/s]."""
    if peripheral_speed <= 0.0:
        raise ValueError("Peripheral speed must be positive.")
    if work_done_factor <= 0.0:
        raise ValueError("Work-done factor must be positive.")
    return specific_work / (work_done_factor * peripheral_speed)


# =============================================================================
# SEZIONE 2: Aerodinamica di Schiera — Diffusion Factor D(r) e Perdite Y_P
# =============================================================================

# --- Sottosezione 2.1: Diffusion Factor locale di Lieblein ---
def compute_lieblein_diffusion_factor(
    w1: float,
    w2: float,
    delta_w_theta: float,
    sigma_local: float,
) -> float:
    """
    Calcola il Diffusion Factor di Lieblein locale:
        D = 1 - (w2 / w1) + |Delta_w_theta| / (2 * sigma * w1)
    """
    if w1 <= 0.0 or sigma_local <= 0.0:
        raise ValueError(
            f"Parametri non fisici per il calcolo di D: w1={w1}, sigma={sigma_local}"
        )

    d_factor = 1.0 - (w2 / w1) + abs(delta_w_theta) / (2.0 * sigma_local * w1)
    return float(d_factor)


# --- Sottosezione 2.2: Controllo limite di separazione radiale ---
def check_diffusion_factor_limits(
    d_values: Mapping[str, float],
    d_max: float,
) -> None:
    """
    Verifica che il Diffusion Factor D non superi il limite di separazione
    di Lieblein (D <= d_max letto da config.yaml) su Hub, Mean e Tip.
    """
    violazioni = [
        f"{sec}: D = {val:.4f} > {d_max:.2f}"
        for sec, val in d_values.items()
        if val > d_max
    ]
    if violazioni:
        dettaglio_completo = ", ".join(
            f"{sec}={val:.4f}" for sec, val in d_values.items()
        )
        raise ValueError(
            "Separazione del flusso rilevata (criterio di Lieblein D <= "
            f"{d_max:.2f} violato in {', '.join(violazioni)}). "
            f"Valori radiali calcolati -> [{dettaglio_completo}]."
        )


# --- Sottosezione 2.3: Coefficiente di perdita di profilo Y_P (Sandrolini) ---
def compute_Y_P_section_sandrolini(
    section: str,
    sigma_local: float,
    beta2: float,
    d_factor: float,
) -> float:
    """
    Calcola il coefficiente di perdita di profilo Y_P(r) dalle carte sperimentali
    del rotore di Sandrolini (1996):
        Y_P = Phi(D) * (2 * sigma / sin(beta2'))
    (beta2 espresso in gradi rispetto alla direzione tangenziale).
    """
    sin_b2 = math.sin(math.radians(beta2))
    if sin_b2 <= 0.0:
        raise ValueError(f"Angolo beta2 non valido ({beta2}°): sin(beta2) <= 0.")

    phi_loss = evaluate_phi_loss(section, d_factor)
    y_p = phi_loss * (2.0 * sigma_local) / sin_b2
    return float(y_p)


# =============================================================================
# SEZIONE 3: Perdite Secondarie/Gioco Y_{s+g} (Vavra) e Coefficienti Y
# =============================================================================

# --- Sottosezione 3.1: Correlazione di Vavra al raggio medio ---
def compute_Y_s_plus_g(
    r_mean: float,
    h_blade: float,
    g_tip: float,
    z_blades: int,
    beta1: float,
    beta2: float,
    beta_inf: float,
) -> float:
    """
    Calcola il coefficiente adimensionale di perdita secondaria e di gioco al tip Y_{s+g}
    al raggio medio secondo la formulazione di Vavra (Eq. 5.34 Sandrolini & Naldi).
    Tutti i parametri geometrici in [m], gli angoli in [deg].
    """
    s_pitch = (2.0 * math.pi * r_mean) / z_blades

    b1 = math.radians(beta1)
    b2 = math.radians(beta2)
    b_inf = math.radians(beta_inf)

    cot_b1 = 1.0 / math.tan(b1)
    cot_b2 = 1.0 / math.tan(b2)

    term_geo = 0.16 * (s_pitch / h_blade) + (g_tip / h_blade) * (1.0 / math.sin(b2))
    term_aero = (((cot_b1 - cot_b2) ** 2) / math.sin(b_inf)) * (math.sin(b1) ** 2)

    return float(term_geo * term_aero)


# --- Sottosezione 3.2: Aggregazione completa dei coefficienti Y ---
def compute_all_Y_loss_coefficients(
    triangles: dict[str, dict[str, float]],
    aero_design: Mapping[str, object],
    design: Mapping[str, object],
    config: Mapping[str, Any],
) -> YLossCoefficients:
    """
    Calcola i coefficienti Y_P (Hub, Mean, Tip) tramite Sandrolini (1996) e Y_{s+g} (Vavra),
    imponendo la verifica aerodinamica D(r) <= config['airfoil']['D_max'] su tutte e tre le sezioni.
    """
    d_max = float(config["airfoil"]["D_max"])
    tip_clearance_ratio = float(config["tip_clearance_ratio"])

    d_tip = float(design.get("tip_diameter", design.get("D_tip_m", 0.0)))
    d_hub = float(design.get("hub_diameter", design.get("D_hub_m", 0.0)))
    r_tip = float(design.get("tip_radius", d_tip / 2.0))
    r_hub = float(design.get("hub_radius", d_hub / 2.0))
    if d_tip <= 0.0:
        d_tip = 2.0 * r_tip
    r_mean_geom = float(design.get("mean_radius", 0.5 * (r_hub + r_tip)))
    h_blade = float(design.get("blade_height", r_tip - r_hub))

    # Gioco radiale g_tip [m] calcolato esclusivamente dal rapporto in config.yaml
    g_tip = tip_clearance_ratio * d_tip

    z_blades = int(aero_design["Z"])
    if "chord" in aero_design:
        chord = float(aero_design["chord"])
    elif "c" in aero_design:
        chord = float(aero_design["c"])
    else:
        s_mean_fallback = (2.0 * math.pi * r_mean_geom) / z_blades
        chord = float(aero_design["sigma_eff"]) * s_mean_fallback

    radii = {
        "Hub": float(triangles["Hub"].get("radius", r_hub)),
        "Mean": float(triangles["Mean"].get("radius", r_mean_geom)),
        "Tip": float(triangles["Tip"].get("radius", r_tip)),
    }
    sigmas = {
        sec: (chord * z_blades) / (2.0 * math.pi * rad)
        for sec, rad in radii.items()
    }

    d_mean_from_colleague = None
    for key in ("D_mean", "D_factor", "D_eff"):
        if key in aero_design and aero_design[key] is not None:
            d_mean_from_colleague = float(aero_design[key])
            break

    d_overrides = {
        "Hub": float(aero_design["D_hub"]) if aero_design.get("D_hub") is not None else None,
        "Mean": d_mean_from_colleague,
        "Tip": float(aero_design["D_tip"]) if aero_design.get("D_tip") is not None else None,
    }

    d_vals: dict[str, float] = {}
    for sec in ("Hub", "Mean", "Tip"):
        if d_overrides[sec] is not None:
            d_vals[sec] = float(d_overrides[sec])
        else:
            sec_tri = triangles[sec]
            w1_sec = float(sec_tri["w1"])
            w2_sec = float(sec_tri["w2"])
            if "c_theta2" in sec_tri:
                delta_w_theta = abs(float(sec_tri["c_theta2"]))
            else:
                b1_sec = math.radians(float(sec_tri["beta1"]))
                b2_sec = math.radians(float(sec_tri["beta2"]))
                delta_w_theta = abs(w1_sec * math.cos(b1_sec) - w2_sec * math.cos(b2_sec))
            d_vals[sec] = compute_lieblein_diffusion_factor(
                w1=w1_sec,
                w2=w2_sec,
                delta_w_theta=delta_w_theta,
                sigma_local=sigmas[sec],
            )

    # Controllo di separazione D(r) <= D_max su Hub, Mean e Tip
    check_diffusion_factor_limits(d_vals, d_max=d_max)

    y_p_vals = {
        sec: compute_Y_P_section_sandrolini(
            section=sec,
            sigma_local=sigmas[sec],
            beta2=float(triangles[sec]["beta2"]),
            d_factor=d_vals[sec],
        )
        for sec in ("Hub", "Mean", "Tip")
    }

    sec_m = triangles["Mean"]
    beta1_m = float(sec_m["beta1"])
    beta2_m = float(sec_m["beta2"])
    if "beta_inf" in sec_m:
        beta_inf_m = float(sec_m["beta_inf"])
    else:
        cot_b1 = 1.0 / math.tan(math.radians(beta1_m))
        cot_b2 = 1.0 / math.tan(math.radians(beta2_m))
        beta_inf_m = math.degrees(math.atan2(1.0, 0.5 * (cot_b1 + cot_b2)))

    y_sg = compute_Y_s_plus_g(
        r_mean=radii["Mean"],
        h_blade=h_blade,
        g_tip=g_tip,
        z_blades=z_blades,
        beta1=beta1_m,
        beta2=beta2_m,
        beta_inf=beta_inf_m,
    )

    return {
        "Y_P_hub": y_p_vals["Hub"],
        "Y_P_mean": y_p_vals["Mean"],
        "Y_P_tip": y_p_vals["Tip"],
        "Y_sg": y_sg,
        "D_hub": d_vals["Hub"],
        "D_mean": d_vals["Mean"],
        "D_tip": d_vals["Tip"],
        "sigma_hub": sigmas["Hub"],
        "sigma_mean": sigmas["Mean"],
        "sigma_tip": sigmas["Tip"],
        "g_tip": float(g_tip),
    }


# =============================================================================
# SEZIONE 4: Bilancio Energetico (R_P*, R_{s+g}, R_sw) e Rendimento (eta_rot)
# =============================================================================

# --- Sottosezione 4.1: Perdite energetiche di profilo e regola di Simpson 1/3 ---
def compute_profile_energy_losses(
    y_p_hub: float,
    y_p_mean: float,
    y_p_tip: float,
    w1_hub: float,
    w1_mean: float,
    w1_tip: float,
) -> tuple[dict[str, float], float]:
    """Converte Y_P in energie perse R_P [J/kg] e applica la media di Simpson 1/3."""
    r_p_hub = y_p_hub * (w1_hub**2) / 2.0
    r_p_mean = y_p_mean * (w1_mean**2) / 2.0
    r_p_tip = y_p_tip * (w1_tip**2) / 2.0

    r_p_bar = (r_p_hub + r_p_tip + 4.0 * r_p_mean) / 6.0
    return {"Hub": r_p_hub, "Mean": r_p_mean, "Tip": r_p_tip}, float(r_p_bar)


# --- Sottosezione 4.2: Correzione viscosa di Reynolds ---
def apply_reynolds_correction(
    r_p_bar: float,
    w1_mean: float,
    chord: float,
    density: float,
    viscosity: float,
) -> tuple[float, float, float]:
    """Applica la correzione di Reynolds alla perdita di profilo media [J/kg]."""
    re_mid = (density * w1_mean * chord) / viscosity
    chi_re = (2.0e5 / re_mid) ** 0.2
    r_p_star = r_p_bar * chi_re
    return float(re_mid), float(chi_re), float(r_p_star)


# --- Sottosezione 4.3: Perdita energetica specifica per swirl residuo ---
def compute_residual_swirl_loss(
    triangles: dict[str, dict[str, float]],
    r_tip: float,
    r_hub: float,
) -> float:
    """
    Calcola la perdita specifica per swirl residuo allo scarico R_sw [J/kg]
    integrando l'energia cinetica tangenziale lungo l'anulus a vortice libero:
        R_sw = (Gamma^2 * ln(r_tip / r_hub)) / (r_tip^2 - r_hub^2)
    """
    c_theta2_tip = float(triangles["Tip"]["c_theta2"])
    gamma_swirl = r_tip * c_theta2_tip
    r_sw = (gamma_swirl**2 * math.log(r_tip / r_hub)) / (r_tip**2 - r_hub**2)
    return float(r_sw)


# --- Sottosezione 4.4: Calcolo del rendimento completo del rotore eta_rot ---
def calculate_rotor_efficiency(
    y_results: Mapping[str, float],
    triangles: dict[str, dict[str, float]],
    chord: float,
    r_tip: float,
    r_hub: float,
    config: Mapping[str, Any],
) -> RotorEnergyAndEfficiencyResult:
    """
    Calcola le perdite specifiche R_P*, R_{s+g}, R_sw, il lavoro di Eulero L
    e il rendimento fluido complessivo del rotore eta_rot (comprensivo di tutte
    le perdite, incluse quelle per swirl residuo, su cui effettuare l'iterazione).
    """
    rho = float(config["air_density"])
    mu = float(config["dynamic_viscosity"])

    w1_h = float(triangles["Hub"]["w1"])
    w1_m = float(triangles["Mean"]["w1"])
    w1_t = float(triangles["Tip"]["w1"])

    u_mean = float(triangles["Mean"]["U"])
    c_theta2_mean = float(triangles["Mean"]["c_theta2"])

    # 1. Energie R_P locali e media di Simpson 1/3
    r_p_dict, r_p_bar = compute_profile_energy_losses(
        float(y_results["Y_P_hub"]),
        float(y_results["Y_P_mean"]),
        float(y_results["Y_P_tip"]),
        w1_h,
        w1_m,
        w1_t,
    )

    # 2. Correzione di Reynolds
    re_mid, chi_re, r_p_star = apply_reynolds_correction(
        r_p_bar, w1_m, chord, rho, mu
    )

    # 3. Perdite secondarie e di gioco R_{s+g}
    r_sg = float(float(y_results["Y_sg"]) * (w1_m**2) / 2.0)

    # 4. Perdita per swirl residuo allo scarico R_sw
    r_sw = compute_residual_swirl_loss(triangles, r_tip, r_hub)

    # 5. Lavoro di Eulero L = U_mean * c_theta2_mean [J/kg]
    l_euler = u_mean * c_theta2_mean
    if l_euler <= 0.0:
        raise ValueError(f"Lavoro di Eulero non valido: {l_euler:.2f} J/kg")

    # 6. Somma di tutte le perdite e rendimento del rotore eta_rot
    r_total = r_p_star + r_sg + r_sw
    eta_rot = 1.0 - (r_total / l_euler)

    return {
        "R_P_hub": r_p_dict["Hub"],
        "R_P_mean": r_p_dict["Mean"],
        "R_P_tip": r_p_dict["Tip"],
        "R_P_bar": r_p_bar,
        "Re_mid": re_mid,
        "chi_Re": chi_re,
        "R_P_star": r_p_star,
        "R_sg": r_sg,
        "R_sw": r_sw,
        "R_total": r_total,
        "L_euler": l_euler,
        "eta_rot": float(eta_rot),
    }


# =============================================================================
# SEZIONE 5: Orchestratore Principale del Modulo
# =============================================================================
def compute_rotor_losses_and_efficiency(
    triangles: dict[str, dict[str, float]],
    aero_design: Mapping[str, object],
    design: Mapping[str, object],
    config: Mapping[str, Any],
    geometry: Mapping[str, float] | None = None,
) -> RotorLossesAndEfficiencyResult:
    """
    Punto di ingresso unico del modulo losses.py. Esegue in sequenza:
      1. Calcolo D(r) e verifica D <= config['airfoil']['D_max'] su Hub, Mean e Tip
      2. Calcolo coefficienti adimensionali di perdita Y_P(r) e Y_{s+g}
      3. Calcolo perdite energetiche R_P*, R_{s+g}, R_sw e rendimento eta_rot
    """
    geom = geometry if geometry is not None else design
    d_tip = float(geom.get("tip_diameter", geom.get("D_tip_m", 0.0)))
    d_hub = float(geom.get("hub_diameter", geom.get("D_hub_m", 0.0)))
    r_tip = float(geom.get("tip_radius", d_tip / 2.0))
    r_hub = float(geom.get("hub_radius", d_hub / 2.0))
    r_mean = float(geom.get("mean_radius", 0.5 * (r_hub + r_tip)))

    # 1-2. Coefficienti adimensionali di perdita e controllo di separazione
    y_results = compute_all_Y_loss_coefficients(
        triangles=triangles,
        aero_design=aero_design,
        design=geom,
        config=config,
    )

    if "chord" in aero_design:
        chord = float(aero_design["chord"])
    elif "c" in aero_design:
        chord = float(aero_design["c"])
    else:
        s_mean = (2.0 * math.pi * r_mean) / int(aero_design["Z"])
        chord = float(aero_design["sigma_eff"]) * s_mean

    # 3. Perdite energetiche (R_P*, R_{s+g}, R_sw) e rendimento eta_rot
    eff_results = calculate_rotor_efficiency(
        y_results=y_results,
        triangles=triangles,
        chord=chord,
        r_tip=r_tip,
        r_hub=r_hub,
        config=config,
    )

    return {**y_results, **eff_results}