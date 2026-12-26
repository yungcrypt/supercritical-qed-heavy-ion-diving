# Supercritical QED Vacuum Diving and Real-Time Positron Spectroscopy in Heavy-Ion Collisions

**Author:** Peyton Randolph Barrett (`p@eftc.us`, *Independent Theoretical Physics Research*)  
**Manuscript:** [Paper5_Supercritical_QED_Diving.pdf](paper/Paper5_Supercritical_QED_Diving.pdf) (5 pages, *Physical Review A* format)

---

## Overview

Self-contained relativistic QED codebase, verified numerical outputs, vector PDF figures, LaTeX manuscript, and automated verification suite for **Paper V**, investigating non-perturbative supercritical vacuum diving ($Z_1 + Z_2 > 173$) and real-time positron pair creation across five benchmark heavy-ion collision systems (`Pb+Pb`, `Th+Th`, `U+U`, `U+Cm`, `Cm+Cm`):

1. **2D Coupled-Channel Two-Center Dirac Solver (`experiments/01_two_center_supercritical_diving.py`):**
   - Kinetic-balanced finite-nucleus basis mixing $s_{1/2} + d_{3/2} + d_{5/2}$ with exact 48-point Gauss–Legendre angular projection ($V_0 + V_2 + V_4$).
   - Matches published GSI/FAIR critical diving radii to `0.1%–1.1%`: `U+U = 34.47 fm` (`34.7 fm` lit), `U+Cm = 42.52 fm` (`43.0 fm`), `Cm+Cm = 51.06 fm` (`51.0 fm`), while `Pb+Pb` remains subcritical.
   - Extracts exact Dirac-sea positron resonance peaks via nuclear-core localization (`T_e+ = 291.6 keV` for `U+U` at `R_min = 16.9 fm`) and finds the linear supercritical law $R_{\mathrm{cr}}(Z_{\mathrm{tot}}) = 2.014(Z_{\mathrm{tot}} - 166.77)\;\mathrm{fm}$ (`0.24 fm` max residual).
2. **Real-Time Unitary Crank–Nicolson TD-Dirac Evolution (`experiments/02_td_dirac_positron_spectra_sticking.py`):**
   - Machine-level unitarity (`norm_drift <= 8.7e-15`) along head-on Rutherford trajectories.
   - Elastic `U+U` yield $N_{e^+} = 1.045\times 10^{-2}$ (`41.8×` `Pb+Pb`).
   - Nuclear sticking-time sweep (`0 -> 8 zs`) stays flat in subcritical `Pb+Pb` (`0.93×`) while surging **`4.34×`** in supercritical `U+U` (`4.535e-2`, `196×` `Pb+Pb`), sharpening onto the `~292–325 keV` resonance and yielding **$\Gamma_{\mathrm{spont}} = 1.44\;\mathrm{keV}$**.
3. **Basis Convergence & Leading-Order QED Uehling Vacuum Polarization (`experiments/03_uehling_vp_and_convergence.py`):**
   - `0.0000 fm` shift from `n_basis = 44 -> 56` (`264 -> 336` coupled 2D states).
   - Exact Gauss–Laguerre Uehling vacuum polarization shifts $R_{\mathrm{cr}}$ outward by `+0.455` to `+0.497 fm` (`+0.479 fm` in `U+U`).

## Quick Start

```bash
./scripts/run.sh --test     # Run all 10 automated verification tests
./scripts/run.sh --figures  # Regenerate all 3 PDF vector figures
./scripts/run.sh --paper    # Recompile the 5-page PRA PDF locally
./scripts/run.sh --all      # Re-run all 3 QED experiments + figures + tests
```

## License

MIT License — see [LICENSE](LICENSE).
