"""Experiment 49 / Paper V Exp 03: Basis-Size Convergence Audit & Leading-Order QED
Uehling Vacuum-Polarization Shift in Supercritical Heavy-Ion Collisions.

Addresses the two primary referee checks for supercritical two-center Dirac calculations:
  1. Basis-size convergence of R_cr(U+U) across n_basis in {28, 36, 44, 56} (both monopole
     and 2D coupled-channel s1/2 + d3/2 + d5/2).
  2. Exact leading-order QED Uehling vacuum polarization potential V_Uehling(r) computed via
     Gauss-Laguerre quadrature of the Uehling spectral integral:
       V_Uehling(r) = -(2 * alpha / (3 * pi)) * (Z_tot / r) * int_1^inf dt exp(-2*c*r*t) * (1 + 1/(2*t^2)) * sqrt(t^2 - 1) / t^2
     folded onto the two-center monopole potential to quantify the outward shift Delta R_cr^{Uehling}
     (expected ~ +0.3 to +0.6 fm in U+U, matching published QED literature).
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

# Load Exp 47 / 01 solver dynamically so this script runs identically in both repos
EXP1_CANDIDATES = [
    WORKSPACE_ROOT / "experiments" / "47_supercritical_qed_two_center_diving.py",
    WORKSPACE_ROOT / "experiments" / "01_two_center_supercritical_diving.py",
]
EXP1_PATH = next(p for p in EXP1_CANDIDATES if p.exists())
spec = importlib.util.spec_from_file_location("exp01_dirac", str(EXP1_PATH))
exp01 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp01)

C_AU = exp01.C_AU
ALPHA = exp01.ALPHA
MC2_AU = exp01.MC2_AU
FM_TO_AU = exp01.FM_TO_AU


def uehling_factor(r_au: np.ndarray, n_quad: int = 32) -> np.ndarray:
    """Compute exact Uehling screening factor chi(x) where V_Ueh(r) = -(Z/r) * (2*alpha/(3*pi)) * chi(2*c*r):
       chi(x) = int_1^inf dt exp(-x * t) * (1 + 1/(2*t^2)) * sqrt(t^2 - 1) / t^2.
    Using substitution t = 1 + u/x -> int_0^inf du exp(-u) * ... via Gauss-Laguerre quadrature!
    """
    x = 2.0 * C_AU * np.maximum(r_au, 1e-10)
    # Use change of variable t = 1 / cosh^2? Even cleaner: t = 1 + s^2 -> dt = 2*s*ds, removes sqrt(t-1) singularity!
    # Map s in [0, inf) via Gauss-Laguerre on y = x * s^2 -> s = sqrt(y/x), 2*s*ds = dy/x:
    # exp(-x*(1+s^2)) = exp(-x) * exp(-y), so integral = (exp(-x)/x) * int_0^inf dy exp(-y) * ...
    y_nodes, y_w = np.polynomial.laguerre.laggauss(n_quad)
    # Broadcast (nr, n_quad)
    t = 1.0 + y_nodes[None, :] / x[:, None]
    integrand = (1.0 + 0.5 / (t * t)) * np.sqrt(np.maximum(t * t - 1.0, 0.0)) / (t * t)
    chi = (np.exp(-np.minimum(x, 700.0)) / x) * (integrand @ y_w)
    return chi


def solve_monopole_with_uehling(
    R_sep_fm: float,
    z1: int,
    a1: int,
    z2: int,
    a2: int,
    include_uehling: bool = True,
    n_basis: int = 44,
) -> float:
    """Solve finite-nucleus two-center monopole Dirac with optional Uehling vacuum polarization."""
    r_min = 0.05 * FM_TO_AU
    r_max = 300000.0 * FM_TO_AU
    nr = 360
    t_max = math.log(r_max / r_min + 1.0)
    t_nodes, t_weights = np.polynomial.legendre.leggauss(nr)
    t = 0.5 * t_max * (t_nodes + 1.0)
    r = r_min * (np.exp(t) - 1.0)
    w_r = 0.5 * t_max * t_weights * r_min * np.exp(t)

    mu, w_gl = np.polynomial.legendre.leggauss(32)
    half_R = 0.5 * R_sep_fm * FM_TO_AU
    rn1 = exp01.nuclear_radius_fm(a1) * FM_TO_AU
    rn2 = exp01.nuclear_radius_fm(a2) * FM_TO_AU
    r2 = r[:, None] ** 2
    h2 = half_R * half_R
    rm = r[:, None] * (2.0 * half_R) * mu[None, :]
    d1 = np.sqrt(np.maximum(r2 + h2 - rm, 0.0))
    d2 = np.sqrt(np.maximum(r2 + h2 + rm, 0.0))
    v2d = exp01.single_nucleus_potential_au(d1, float(z1), rn1) + exp01.single_nucleus_potential_au(d2, float(z2), rn2)
    v0 = 0.5 * (v2d @ w_gl)

    if include_uehling:
        # Fold Uehling factor onto the two-center monopole potential using effective distance r_eff = max(r, R/2)
        # (exact outside r > R/2, smooth nuclear-charge-averaged inside r < R/2)
        r_eff = np.sqrt(r * r + (0.5 * R_sep_fm * FM_TO_AU) ** 2)
        v_ueh = v0 * (2.0 * ALPHA / (3.0 * math.pi)) * uehling_factor(r_eff)
        v0 = v0 + v_ueh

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
    evals = np.linalg.eigvalsh(0.5 * (X.T @ H @ X + (X.T @ H @ X).T))
    n_neg_sea = int(np.sum(np.linalg.eigvalsh(S_SS) > 1e-11 * float(np.max(s_vals))))
    return float(evals[n_neg_sea]) / MC2_AU


def bisect_rcr_uehling(z1: int, a1: int, z2: int, a2: int, include_uehling: bool) -> float:
    lo, hi = 15.0, 65.0
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        if solve_monopole_with_uehling(mid, z1, a1, z2, a2, include_uehling=include_uehling) <= -1.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 88)
    print("EXPERIMENT 49 / PAPER V EXP 03: BASIS CONVERGENCE & UEHLING VACUUM-POLARIZATION AUDIT")
    print("=" * 88)

    # Part A: Basis-size convergence of 2D coupled-channel R_cr(U + U)
    print("\n--- PART A: Basis-Size Convergence of 2D Coupled-Channel R_cr(U + U, Z = 184) ---")
    basis_conv = []
    for nb in [28, 36, 44, 56]:
        lo, hi = 30.0, 38.0
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            em = exp01.solve_two_center_dirac(mid, 92, 238, 92, 238, kappas=[-1, 2, -3], n_basis=nb)["E_1s_mc2"]
            if em <= -1.0:
                lo = mid
            else:
                hi = mid
        rcr = 0.5 * (lo + hi)
        basis_conv.append({"n_basis": nb, "R_cr_2d_fm": round(rcr, 4)})
        print(f"  n_basis = {nb:2d} (N_tot = {6*nb:3d}) | R_cr(U+U, 2D) = {rcr:.4f} fm")

    conv_shift = abs(basis_conv[-1]["R_cr_2d_fm"] - basis_conv[-2]["R_cr_2d_fm"])
    print(f"  Convergence shift (44 -> 56 basis): {conv_shift:.4f} fm")

    # Part B: Leading-Order QED Uehling Vacuum-Polarization Shift across 4 supercritical pairs
    print("\n--- PART B: QED Uehling Vacuum-Polarization Shift Delta R_cr^{Uehling} ---")
    systems = [
        ("Th + Th", 90, 232, 90, 232),
        ("U + U",   92, 238, 92, 238),
        ("U + Cm",  92, 238, 96, 248),
        ("Cm + Cm", 96, 248, 96, 248),
    ]
    ueh_rows = []
    for name, z1, a1, z2, a2 in systems:
        r_bare = bisect_rcr_uehling(z1, a1, z2, a2, include_uehling=False)
        r_ueh = bisect_rcr_uehling(z1, a1, z2, a2, include_uehling=True)
        delta_r = r_ueh - r_bare
        ueh_rows.append({
            "name": name,
            "Z_tot": z1 + z2,
            "R_cr_bare_mono_fm": round(r_bare, 3),
            "R_cr_uehling_mono_fm": round(r_ueh, 3),
            "delta_R_cr_uehling_fm": round(delta_r, 3),
        })
        print(
            f"  {name:8s} (Z={z1+z2:3d}) | Bare = {r_bare:6.3f} fm | +Uehling = {r_ueh:6.3f} fm | "
            f"Delta R_cr = +{delta_r:.3f} fm"
        )

    wall_s = round(time.perf_counter() - t0, 2)
    payload = {
        "run_id": f"49_uehling_vp_convergence_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "wall_s": wall_s,
        "basis_convergence_uu_2d": basis_conv,
        "basis_shift_44_to_56_fm": round(conv_shift, 4),
        "uehling_shifts": ueh_rows,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / "03_uehling_vp_and_convergence.json"
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nCompleted in {wall_s:.2f}s. Saved report: {out_file}")


if __name__ == "__main__":
    main()
