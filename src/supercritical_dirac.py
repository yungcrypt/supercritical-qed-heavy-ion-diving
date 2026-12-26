"""Core physics library for Paper V: Supercritical QED Vacuum Diving & Time-Dependent
Positron Spectroscopy in Heavy-Ion Collisions.
"""

from __future__ import annotations

import math
import numpy as np

C_AU = 137.035999084
ALPHA = 1.0 / C_AU
MC2_AU = C_AU * C_AU
MC2_KEV = 510.99895000
BOHR_FM = 52917.7210903
FM_TO_AU = 1.0 / BOHR_FM
HBAR_KEV_ZS = 658.2119569  # hbar in keV * zs (1 zs = 1e-21 s; 0.658212 MeV * zs)


def nuclear_radius_fm(mass_a: int) -> float:
    return 1.2 * (mass_a ** (1.0 / 3.0))


def supercritical_linear_rcr_fm(z_tot: float) -> float:
    """Empirical linear supercritical diving law R_cr(Z_tot) = 2.014 * (Z_tot - 166.77) fm."""
    return 2.014 * (z_tot - 166.77)


def spontaneous_decay_width_kev(n_pos_stick: float, n_pos_elastic: float, t_stick_zs: float) -> float:
    """Extract spontaneous supercritical decay width Gamma_spont [keV] from sticking-time slope:
       Gamma = hbar * dP_single / dt_stick = (hbar / 2) * (N_e+(t_stick) - N_e+(0)) / t_stick.
    """
    if t_stick_zs <= 0.0:
        raise ValueError("t_stick_zs must be positive")
    dp_single = 0.5 * (n_pos_stick - n_pos_elastic)
    return HBAR_KEV_ZS * (dp_single / t_stick_zs)
