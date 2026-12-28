# Watching the QED Vacuum Spark Positrons in Real Time: Inside a Uranium + Uranium Collision

What happens when you smash two bare Uranium nuclei ($\mathrm{U}^{92+} + \mathrm{U}^{92+}$, combined charge $Z = 184$) together at `6 MeV/u`?

For roughly **2 zeptoseconds** ($2\times 10^{-21}\text{ s}$), the combined electric field crosses the supercritical threshold $Z_{\mathrm{crit}} \approx 173$. The lowest electron orbit ($1s\sigma_g$) **dives straight into the negative-energy Dirac sea** ($E < -m_e c^2$), and empty space itself spontaneously decays by creating an electron–positron pair!

In our new *Physical Review A*-formatted preprint (*Supercritical QED Vacuum Diving and Real-Time Positron Spectroscopy in Heavy-Ion Collisions*), we built a fast, first-principles 2D coupled-channel Dirac solver + unitary real-time Crank–Nicolson propagator and ran three decisive tests:

### 1. Exact 2D Diving Radii (`0.1%–1.1%` Match to GSI/FAIR QED)
- **`Pb + Pb` (`164`):** Subcritical (never dives)
- **`Th + Th` (`180`):** $R_{\mathrm{cr}} = 26.89\text{ fm}$
- **`U + U` (`184`):** **$R_{\mathrm{cr}} = 34.47\text{ fm}$** (`34.7 fm` lit — `0.66%` match!), positron resonance at **`291.6 keV`**
- **`U + Cm` (`188`):** $R_{\mathrm{cr}} = 42.52\text{ fm}$
- **`Cm + Cm` (`192`):** **$R_{\mathrm{cr}} = 51.06\text{ fm}$** (`51.0 fm` lit — `0.12%` match!)
- Obeys a clean linear supercritical law: $R_{\mathrm{cr}}(Z_{\mathrm{tot}}) = 2.014(Z_{\mathrm{tot}} - 166.77)\text{ fm}$ (`0.24 fm` max residual), with exact QED Uehling vacuum polarization shifting $R_{\mathrm{cr}}$ outward by `+0.479 fm` in `U + U`.

### 2. The Smoking-Gun Nuclear Sticking Test (`U + U` vs. `Pb + Pb`)
When we propagate the Dirac sea in real time (`norm drift <= 8.7e-15`) and hold the nuclei at closest approach (`16.9 fm`) for `0 → 8 zs`:
- **Subcritical `Pb + Pb` (`164`):** Stays completely **flat (`0.93×`)** — pure dynamical pair-creation background.
- **Supercritical `U + U` (`184`):** **Surges `4.34×`** (reaching `196×` the `Pb + Pb` yield!) while the broad `682 keV` spectrum collapses into a sharp spontaneous positron peak right atop the `~292–325 keV` Dirac-sea resonance — giving a first-principles spontaneous decay width of **$\Gamma_{\mathrm{spont}} = 1.44\text{ keV}$**.

Full 5-page PRA preprint + 100% reproducible Python test suite linked below.
