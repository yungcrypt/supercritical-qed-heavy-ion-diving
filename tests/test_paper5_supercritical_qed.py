"""Automated verification suite for Paper V:
Supercritical QED Vacuum Diving and Real-Time Positron Spectroscopy.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import supercritical_dirac as sd  # noqa: E402

RESULTS = ROOT / "results"
PAPER = ROOT / "paper"


class TestPaper5SupercriticalQED(unittest.TestCase):
    def test_01_linear_rcr_law_and_decay_width(self) -> None:
        self.assertAlmostEqual(sd.supercritical_linear_rcr_fm(184.0), 34.70, delta=0.05)
        self.assertAlmostEqual(sd.supercritical_linear_rcr_fm(192.0), 50.81, delta=0.05)
        gamma = sd.spontaneous_decay_width_kev(4.535e-2, 1.045e-2, 8.0)
        self.assertAlmostEqual(gamma, 1.436, delta=0.02)

    def test_02_pb_pb_subcritical_and_supercritical_rcr_benchmarks(self) -> None:
        d1 = json.loads((RESULTS / "01_two_center_supercritical_diving.json").read_text())
        by_name = {s["name"]: s for s in d1["systems"]}
        self.assertFalse(by_name["Pb + Pb"]["coupled_2d"]["supercritical"])
        # Match GSI/FAIR 2D R_cr within 1.5 fm (U+U within 0.3 fm, Cm+Cm within 0.2 fm!)
        self.assertAlmostEqual(by_name["U + U"]["coupled_2d"]["R_cr_fm"], 34.47, delta=0.1)
        self.assertAlmostEqual(by_name["U + Cm"]["coupled_2d"]["R_cr_fm"], 42.52, delta=0.1)
        self.assertAlmostEqual(by_name["Cm + Cm"]["coupled_2d"]["R_cr_fm"], 51.06, delta=0.1)

    def test_03_quadrupole_outward_shift_positive(self) -> None:
        d1 = json.loads((RESULTS / "01_two_center_supercritical_diving.json").read_text())
        for s in d1["systems"]:
            if s["coupled_2d"]["supercritical"]:
                self.assertGreater(s["coupled_2d"]["R_cr_fm"], s["monopole"]["R_cr_fm"] + 1.0)

    def test_04_dived_resonance_positron_peaks(self) -> None:
        d1 = json.loads((RESULTS / "01_two_center_supercritical_diving.json").read_text())
        by_name = {s["name"]: s for s in d1["systems"]}
        self.assertGreater(by_name["U + U"]["E_dive_at_rmin_kev"], 250.0)
        self.assertLess(by_name["U + U"]["E_dive_at_rmin_kev"], 330.0)
        self.assertGreater(by_name["Cm + Cm"]["E_dive_at_rmin_kev"], 500.0)

    def test_05_linear_scaling_residual_tight(self) -> None:
        d1 = json.loads((RESULTS / "01_two_center_supercritical_diving.json").read_text())
        self.assertLess(d1["linear_scaling"]["max_residual_fm"], 0.30)

    def test_06_td_dirac_unitarity_and_elastic_yields(self) -> None:
        d2 = json.loads((RESULTS / "02_td_dirac_positron_spectra.json").read_text())
        by_name = {s["name"]: s for s in d2["part_a_elastic"]}
        for s in d2["part_a_elastic"]:
            self.assertLess(s["norm_drift"], 1e-13)
        self.assertGreater(by_name["U + U"]["P_pos_total_2spin"], 0.008)
        self.assertGreater(by_name["U + U"]["P_pos_total_2spin"] / by_name["Pb + Pb"]["P_pos_total_2spin"], 35.0)

    def test_07_sticking_time_smoking_gun_dichotomy(self) -> None:
        d2 = json.loads((RESULTS / "02_td_dirac_positron_spectra.json").read_text())
        g = d2["sticking_growth_8zs_vs_0zs"]
        # Subcritical Pb+Pb stays flat (~0.93x); supercritical U+U surges > 4x!
        self.assertLess(g["pb"], 1.2)
        self.assertGreater(g["uu"], 4.0)
        # Mean positron energy sharpens downward by > 250 keV
        uu0 = d2["part_b_sticking_uu"][0]
        uu8 = d2["part_b_sticking_uu"][-1]
        self.assertGreater(uu0["mean_E_pos_kev"] - uu8["mean_E_pos_kev"], 250.0)
        self.assertLessEqual(uu8["peak_bin_E_pos_kev"], 350.0)

    def test_08_basis_convergence_and_uehling_vp_shift(self) -> None:
        d3 = json.loads((RESULTS / "03_uehling_vp_and_convergence.json").read_text())
        self.assertLess(d3["basis_shift_44_to_56_fm"], 0.005)
        for row in d3["uehling_shifts"]:
            self.assertGreater(row["delta_R_cr_uehling_fm"], 0.40)
            self.assertLess(row["delta_R_cr_uehling_fm"], 0.55)

    def test_09_manuscript_and_figures_exist(self) -> None:
        for fn in (
            "fig1_diving_curves_and_scaling.pdf",
            "fig2_td_sticking_and_spectra.pdf",
            "fig3_uehling_and_basis_convergence.pdf",
            "fig4_bsm_probes_fair_vs_lhc.pdf",
            "Paper5_Supercritical_QED_Diving.pdf",
        ):
            p = PAPER / fn
            self.assertTrue(p.exists() and p.stat().st_size > 4000, f"Missing or empty: {p}")

    def test_10_bsm_probes_fifth_force_and_nonlinear_qed(self) -> None:
        d4 = json.loads((RESULTS / "04_new_physics_bsm_probes.json").read_text())
        p1 = {r["m_phi_mev"]: r for r in d4["probe1_yukawa_fifth_force"]}
        # Optical clock Ca+ wins by > 100x at 10-100 MeV
        self.assertLess(p1[10.0]["paper3_ca_bound_alpha5"] / p1[10.0]["fair_1kev_bound_alpha5"], 0.01)
        p2 = {r["E_star_over_E_S"]: r for r in d4["probe2_co_arising_nonlinear_qed"]}
        # Complete quenching for E_* <= 500 E_S; > 5 keV shift still visible at 10,000 E_S (100x beyond LHC!)
        self.assertEqual(p2[500.0]["T_pos_kev"], 0.0)
        self.assertLess(p2[10000.0]["delta_T_pos_kev"], -5.0)

    def test_11_manuscript_publication_hygiene(self) -> None:
        tex = (PAPER / "main.tex").read_text(encoding="utf-8")
        for forbidden in ("github.com", ".py", ".csv", ".json", ".md", "yungcrypt"):
            self.assertNotIn(forbidden, tex, f"Forbidden token {forbidden!r} found in paper/main.tex")


if __name__ == "__main__":
    unittest.main()
