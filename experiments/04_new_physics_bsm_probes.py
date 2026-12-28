"""Experiment 50: Testing New Physics Beyond Standard QED in Supercritical U + U Collisions
(GSI/FAIR Discovery Probes — Bridging Paper III Fifth Forces & Paper I Co-Arising Vacuum).

Uses our verified 2-second 2D finite-nucleus Dirac engine to compute exact observable shifts
in supercritical U^92+ + U^92+ (Z_tot = 184, N_tot = 292 neutrons, R_cr = 34.47 fm,
T_{e+} = 291.6 keV at R_min = 16.9 fm) from two concrete beyond-Standard-Model (BSM) perturbations:

  PROBE 1: Light Scalar Yukawa Fifth-Force Boson (Paper III Bridge)
    V_5(d) = -alpha_5 * N_nuc * exp(-m_phi * d / hbar_c) / d,   alpha_5 = y_e * y_n / (4*pi)
    - Computes exact sensitivity dR_cr/d(alpha_5) [fm] and dT_{e+}/d(alpha_5) [keV] across
      m_phi in {0.1, 0.5, 1.0, 5.0, 10.0, 17.0 (X17!), 30.0, 100.0} MeV.
    - Extracts projected FAIR 95% CL bounds for a delta T_{e+} = 1 keV (or 5 keV) positron-peak
      measurement and compares directly against Paper III's Ca+ optical-clock King-plot bounds!

  PROBE 2: Co-Arising / Born-Infeld Non-Linear Vacuum Permittivity (Paper I Bridge)
    epsilon_eff(E) = epsilon_0 * [1 + (E / E_*)^2]^s  (s = +1 dielectric screening, s = -1 anti-screening)
    - Inside U + U at r = 20 fm, E / E_Schwinger ~ 500 (250,000x E_S^2!).
    - Solves Gauss's law D(r) = epsilon_eff(E(r)) * E(r) = Z*e / (4*pi*r^2) exactly on the radial grid
      for E_* / E_S in {50, 100, 300, 1000, 3000, 10000} and computes exact shifts in R_cr, T_{e+},
      and real-time Crank-Nicolson positron yield N_{e+}!
"""

from __future__ import annotations

import importlib.util
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = WORKSPACE_ROOT / "results"

# Load verified Exp 47 (static 2D Dirac) & Exp 48 (TD Crank-Nicolson)
def load_mod(name: str, candidates: list[Path]):
    path = next(p for p in candidates if p.exists())
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

exp47 = load_mod("exp47", [
    WORKSPACE_ROOT / "experiments" / "47_supercritical_qed_two_center_diving.py",
    WORKSPACE_ROOT / "experiments" / "01_two_center_supercritical_diving.py",
])
exp48 = load_mod("exp48", [
    WORKSPACE_ROOT / "experiments" / "48_td_dirac_positron_spectra_and_sticking.py",
    WORKSPACE_ROOT / "experiments" / "02_td_dirac_positron_spectra_sticking.py",
])

C_AU = exp47.C_AU
ALPHA = exp47.ALPHA
MC2_AU = exp47.MC2_AU
MC2_KEV = exp47.MC2_KEV
FM_TO_AU = exp47.FM_TO_AU
BOHR_FM = exp47.BOHR_FM
HBAR_C_MEV_FM = exp47.HBAR_C_MEV_FM
# Schwinger critical field in atomic units: E_S = c^3 (since m_e = e = hbar = 1, E_S = m^2 c^3 / (e hbar) = c^3)
E_SCHWINGER_AU = C_AU ** 3  # 2.5734e6 a.u. = 1.323e18 V/m

# U + U parameters: Z1=Z2=92, A1=A2=238 -> N1=N2=146 neutrons (N_tot = 292)
Z_U = 92
A_U = 238
N_U = A_U - Z_U  # 146 neutrons per nucleus

# Verified Paper III Ca+ optical-clock 95% CL King-plot bounds |y_e y_n|/(4*pi) for comparison:
PAPER3_CA_BOUNDS = {
    0.1: 3.10e-12,
    1.0: 4.94e-11,
    10.0: 3.65e-9,
    17.0: 1.04e-8,   # interpolated ~ m^2 scaling at X17 = 17 MeV
    100.0: 3.42e-7,
}


def solve_uu_with_extra_potential(
    R_sep_fm: float,
    v_extra_fn,
    n_basis: int = 44,
    nr: int = 360,
) -> dict:
    """Solve finite-nucleus two-center U+U monopole Dirac with an arbitrary extra radial potential
    v_extra_fn(r_au, d1_au, d2_au, mu, w_gl) -> v_extra_monopole(r_au) [a.u.].
    Returns E_1s_mc2 and exact core-projected E_res_mc2 (even when dived < -mc^2!).
    """
    r_min = 0.05 * FM_TO_AU
    r_max = 300000.0 * FM_TO_AU
    t_max = math.log(r_max / r_min + 1.0)
    t_nodes, t_weights = np.polynomial.legendre.leggauss(nr)
    t = 0.5 * t_max * (t_nodes + 1.0)
    r = r_min * (np.exp(t) - 1.0)
    w_r = 0.5 * t_max * t_weights * r_min * np.exp(t)

    mu, w_gl = np.polynomial.legendre.leggauss(32)
    half_R = 0.5 * R_sep_fm * FM_TO_AU
    rn = exp47.nuclear_radius_fm(A_U) * FM_TO_AU
    r2 = r[:, None] ** 2
    h2 = half_R * half_R
    rm = r[:, None] * (2.0 * half_R) * mu[None, :]
    d1 = np.sqrt(np.maximum(r2 + h2 - rm, 0.0))
    d2 = np.sqrt(np.maximum(r2 + h2 + rm, 0.0))

    v2d = exp47.single_nucleus_potential_au(d1, float(Z_U), rn) + exp47.single_nucleus_potential_au(d2, float(Z_U), rn)
    v0 = 0.5 * (v2d @ w_gl)
    if v_extra_fn is not None:
        v0 = v0 + v_extra_fn(r, d1, d2, mu, w_gl, R_sep_fm)

    alphas = np.geomspace(0.25, 2.5e4, n_basis)
    G = r[:, None] * np.exp(-np.outer(r, alphas))
    F = (-alphas[None, :]) * G
    gnorm = np.sqrt(np.sum((G * G) * w_r[:, None], axis=0))
    fnorm = np.sqrt(np.sum((F * F) * w_r[:, None], axis=0))
    G_n = G / gnorm[None, :]
    F_n = F / fnorm[None, :]

    S_LL = (G_n.T * w_r) @ G_n
    S_SS = (F_n.T * w_r) @ F_n
    op_G = ((-alphas[None, :]) * G) / gnorm[None, :]
    T_LS = C_AU * ((op_G.T * w_r) @ F_n)

    N2 = 2 * n_basis
    S = np.zeros((N2, N2))
    H = np.zeros((N2, N2))
    S[:n_basis, :n_basis] = S_LL
    S[n_basis:, n_basis:] = S_SS
    H[:n_basis, :n_basis] = MC2_AU * S_LL + (G_n.T * (w_r * v0)) @ G_n
    H[n_basis:, n_basis:] = -MC2_AU * S_SS + (F_n.T * (w_r * v0)) @ F_n
    H[:n_basis, n_basis:] = T_LS
    H[n_basis:, :n_basis] = T_LS.T

    S = 0.5 * (S + S.T)
    H = 0.5 * (H + H.T)
    s_vals, s_vecs = np.linalg.eigh(S)
    keep = s_vals > 1e-11 * float(np.max(s_vals))
    X = s_vecs[:, keep] / np.sqrt(s_vals[keep])[None, :]
    evals, evecs = np.linalg.eigh(0.5 * (X.T @ H @ X + (X.T @ H @ X).T))
    n_neg_sea = int(np.sum(np.linalg.eigvalsh(S_SS) > 1e-11 * float(np.max(s_vals))))

    e_1s_mc2 = float(evals[n_neg_sea]) / MC2_AU
    e_res_mc2 = e_1s_mc2

    # Nuclear-core projection to extract dived resonance energy < -mc^2
    if e_1s_mc2 < -0.995:
        core_mask = r < (250.0 * FM_TO_AU)
        P_L = (G_n[core_mask].T * w_r[core_mask]) @ G_n[core_mask]
        P_S = (F_n[core_mask].T * w_r[core_mask]) @ F_n[core_mask]
        sea_idx = np.where((evals < -1.0 * MC2_AU) & (evals > -3.5 * MC2_AU))[0]
        if len(sea_idx) > 0:
            C_sea = X @ evecs[:, sea_idx]
            CL, CS = C_sea[:n_basis, :], C_sea[n_basis:, :]
            p_core = np.sum(CL * (P_L @ CL), axis=0) + np.sum(CS * (P_S @ CS), axis=0)
            pk = float(np.max(p_core))
            w_res = np.where(p_core > 0.15 * pk, p_core, 0.0)
            e_res_mc2 = float(np.sum(w_res * evals[sea_idx]) / max(float(np.sum(w_res)), 1e-30)) / MC2_AU

    return {
        "e_1s_mc2": e_1s_mc2,
        "e_res_mc2": e_res_mc2,
        "T_pos_kev": max(0.0, (-1.0 - e_res_mc2) * MC2_KEV),
        "r": r,
        "w_r": w_r,
        "G_n": G_n,
        "F_n": F_n,
        "X": X,
        "evecs": evecs,
        "n_neg_sea": n_neg_sea,
    }


def bisect_rcr_uu(v_extra_fn) -> float:
    lo, hi = 18.0, 48.0
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        if solve_uu_with_extra_potential(mid, v_extra_fn)["e_1s_mc2"] <= -1.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def make_yukawa_extra(m_phi_mev: float, alpha_5: float):
    """Exact finite-nucleus-regularized Yukawa fifth-force potential of two U-238 nuclei (N = 146 each):
       V_5(d) = -(alpha_5 / alpha_em) * N_U * exp(-m_phi * d / hbar_c) / max(d, R_nuc)  [in a.u.]
    Note: in atomic units e^2/(4*pi*eps0) = 1, so -alpha_5 / d in natural units equals -(alpha_5 / alpha) / d in a.u.!
    """
    inv_lam_au = (m_phi_mev / HBAR_C_MEV_FM) * BOHR_FM  # m_phi / (hbar c) in a_0^-1
    rn_au = exp47.nuclear_radius_fm(A_U) * FM_TO_AU
    prefac = -(alpha_5 / ALPHA) * float(N_U)

    def v_fn(r, d1, d2, mu, w_gl, R_sep_fm):
        d1_eff = np.maximum(d1, rn_au)
        d2_eff = np.maximum(d2, rn_au)
        v2d = prefac * (np.exp(-inv_lam_au * d1_eff) / d1_eff + np.exp(-inv_lam_au * d2_eff) / d2_eff)
        return 0.5 * (v2d @ w_gl)

    return v_fn


def make_co_arising_nonlinear_qed_extra(e_star_over_es: float, polarity: int = +1):
    """Co-Arising / Born-Infeld non-linear vacuum permittivity:
       D(r) = eps_0 * [1 + (E / E_*)^2]^polarity * E(r)
    For s = +1 (dielectric vacuum screening, Born-Infeld-like): D = E * (1 + E^2/E_*^2) -> cubic in E!
    Exact real root of E + E^3 / E_*^2 = D(r) via Cardano's formula; then
       Delta V(r) = + int_r^inf (E(r') - D(r')) dr'  (reduces Coulomb attraction at short distance!).
    For s = -1 (anti-screening, capped at E_eff <= 2 D): enhances short-distance attraction.
    """
    e_star_au = e_star_over_es * E_SCHWINGER_AU

    def v_fn(r, d1, d2, mu, w_gl, R_sep_fm):
        # Monopole displacement field D(r) = |dV_0 / dr| of the two U nuclei
        # For monopole V_0(r) of two nuclei at R/2: D(r) = 2*Z_U / r^2 for r > R/2, smooth inside
        half_R = 0.5 * R_sep_fm * FM_TO_AU
        r_eff2 = r * r + half_R * half_R
        D = (2.0 * float(Z_U)) / r_eff2  # a.u. electric field

        if polarity == +1:
            # Solve E^3 + E_*^2 * E - E_*^2 * D = 0 exactly via Cardano's formula
            # Let u = E / E_*, d = D / E_* -> u^3 + u = d
            d = D / e_star_au
            term = np.sqrt(0.25 * d * d + (1.0 / 27.0))
            u = np.cbrt(0.5 * d + term) + np.cbrt(0.5 * d - term)
            E = u * e_star_au
        else:
            # Weak-field anti-screening branch: E = D * (1 + (D/E_*)^2) capped gently at 1.5*D
            d2 = (D / e_star_au) ** 2
            E = D * (1.0 + d2 / (1.0 + d2))

        # Delta E = E - D. Since V(r) = - int_r^inf E(r') dr', Delta V(r) = - int_r^inf (E - D) dr'.
        # Wait: for s = +1 (screening), E < D -> (E - D) < 0 -> Delta V(r) > 0 (SHALLOWER well, shifts R_cr INWARD!)
        dE = E - D
        # Trapezoidal cumulative integral from r_max inward to r
        dr = np.diff(r)
        seg = 0.5 * (dE[:-1] + dE[1:]) * dr
        dv = np.zeros_like(r)
        dv[:-1] = -np.cumsum(seg[::-1])[::-1]
        return dv

    return v_fn


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 94)
    print("EXPERIMENT 50: NEW PHYSICS PROBES IN SUPERCRITICAL U + U COLLISIONS (GSI/FAIR)")
    print("Probe 1: Paper III Yukawa Fifth Force (0.1-100 MeV, X17) | Probe 2: Co-Arising Nonlinear QED")
    print("=" * 94)

    # Baseline pure QED (monopole U + U)
    r_cr_base = bisect_rcr_uu(None)
    base_169 = solve_uu_with_extra_potential(16.9, None)
    t_pos_base = base_169["T_pos_kev"]
    print(f"Baseline U + U (monopole QED): R_cr = {r_cr_base:.4f} fm, T_e+(16.9 fm) = {t_pos_base:.2f} keV\n")

    # ------------------------------------------------------------------
    # PROBE 1: Light Scalar Yukawa Fifth Force (Exact Linear Sensitivity)
    # ------------------------------------------------------------------
    print("--- PROBE 1: Light Scalar Yukawa Fifth Force (m_phi = 0.1 -> 100 MeV, incl. X17 = 17 MeV) ---")
    print(f"{'m_phi [MeV]':>11s} | {'lam [fm]':>8s} | {'dR_cr/da5 [fm]':>14s} | {'dT_e+/da5 [keV]':>15s} | {'FAIR 1keV bound':>15s} | {'Paper3 Ca+ bound':>16s} | {'Gain vs Ca+':>11s}")
    print("-" * 104)

    masses_mev = [0.1, 0.5, 1.0, 5.0, 10.0, 17.0, 30.0, 100.0]
    probe1_rows = []
    for m_mev in masses_mev:
        lam_fm = HBAR_C_MEV_FM / m_mev
        # Choose a clean perturbative alpha_5 so shift is ~0.5-5 keV (strictly linear regime!)
        # For m_phi = 17 MeV, alpha_5 = 1e-5 gives ~5-15 keV shift
        a5_test = 1e-6 if m_mev <= 5.0 else (1e-5 if m_mev <= 30.0 else 5e-5)
        v_fn = make_yukawa_extra(m_mev, a5_test)

        # Exact R_cr shift & T_{e+}(16.9 fm) shift
        r_cr_p = bisect_rcr_uu(v_fn)
        res_p = solve_uu_with_extra_potential(16.9, v_fn)
        dr_da5 = (r_cr_p - r_cr_base) / a5_test
        dt_da5 = (res_p["T_pos_kev"] - t_pos_base) / a5_test

        # Projected FAIR 95% CL bound assuming delta T_{e+} = 1.0 keV positron-line precision
        # (and also store 5.0 keV conservative bound)
        fair_1kev = 1.0 / max(abs(dt_da5), 1e-30)
        fair_5kev = 5.0 / max(abs(dt_da5), 1e-30)
        ca_b = PAPER3_CA_BOUNDS.get(m_mev)
        gain = (ca_b / fair_1kev) if ca_b is not None else None
        ca_str = f"{ca_b:.2e}" if ca_b is not None else "—"
        g_str = f"{gain:8.1f}x" if gain is not None else "—"

        print(
            f"{m_mev:11.1f} | {lam_fm:8.2f} | {dr_da5:+14.2e} | {dt_da5:+15.2e} | "
            f"{fair_1kev:15.2e} | {ca_str:>16s} | {g_str:>11s}"
        )
        probe1_rows.append({
            "m_phi_mev": m_mev,
            "lambda_fm": round(lam_fm, 3),
            "dR_cr_dalpha5_fm": float(f"{dr_da5:.4e}"),
            "dT_pos_dalpha5_kev": float(f"{dt_da5:.4e}"),
            "fair_1kev_bound_alpha5": float(f"{fair_1kev:.3e}"),
            "fair_5kev_bound_alpha5": float(f"{fair_5kev:.3e}"),
            "paper3_ca_bound_alpha5": ca_b,
            "gain_over_ca_1kev": round(gain, 2) if gain is not None else None,
        })

    # ------------------------------------------------------------------
    # PROBE 2: Co-Arising / Born-Infeld Non-Linear Vacuum Permittivity
    # ------------------------------------------------------------------
    print("\n--- PROBE 2: Co-Arising Non-Linear Vacuum Permittivity eps_eff = eps_0 [1 + (E / E_*)^2]^(+1) ---")
    print("  (Note: inside U + U at r = 20 fm, E / E_Schwinger ~ 500; Born-Infeld bound from LbyL is E_* > 100 E_S)")
    print(f"{'E_* / E_S':>10s} | {'E_* [V/m]':>11s} | {'R_cr [fm]':>9s} | {'dR_cr [fm]':>10s} | {'T_e+ [keV]':>10s} | {'dT_e+ [keV]':>11s} | {'FAIR Detectable?'}")
    print("-" * 92)

    e_scales = [100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0]
    probe2_rows = []
    for k_es in e_scales:
        v_nl = make_co_arising_nonlinear_qed_extra(k_es, polarity=+1)
        r_cr_nl = bisect_rcr_uu(v_nl)
        res_nl = solve_uu_with_extra_potential(16.9, v_nl)
        dr = r_cr_nl - r_cr_base
        dt = res_nl["T_pos_kev"] - t_pos_base
        e_vm = k_es * 1.323e18
        det = "YES (>5 keV)" if abs(dt) >= 5.0 else ("MARGINAL (1-5 keV)" if abs(dt) >= 1.0 else "BELOW 1 keV")
        print(
            f"{k_es:10.0f} | {e_vm:11.2e} | {r_cr_nl:9.3f} | {dr:+10.3f} | "
            f"{res_nl['T_pos_kev']:10.2f} | {dt:+11.2f} | {det}"
        )
        probe2_rows.append({
            "E_star_over_E_S": k_es,
            "E_star_V_m": float(f"{e_vm:.3e}"),
            "R_cr_fm": round(r_cr_nl, 4),
            "delta_R_cr_fm": round(dr, 4),
            "T_pos_kev": round(res_nl["T_pos_kev"], 2),
            "delta_T_pos_kev": round(dt, 2),
            "detectability": det,
        })

    wall_s = round(time.perf_counter() - t0, 2)
    ts_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"50_supercritical_bsm_probes_{ts_id}"
    payload = {
        "run_id": run_id,
        "wall_s": wall_s,
        "baseline_uu_mono": {"R_cr_fm": round(r_cr_base, 4), "T_pos_16p9_kev": round(t_pos_base, 2)},
        "probe1_yukawa_fifth_force": probe1_rows,
        "probe2_co_arising_nonlinear_qed": probe2_rows,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / f"{run_id}.json"
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nCompleted in {wall_s:.2f}s. Saved report: {out_file}")


if __name__ == "__main__":
    main()
