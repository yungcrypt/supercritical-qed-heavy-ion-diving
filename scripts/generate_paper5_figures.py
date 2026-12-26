"""Pure-Python PDF 1.4 vector figure generator for Paper V:
Supercritical QED Vacuum Diving & Time-Dependent Positron Spectroscopy.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PAPER = ROOT / "paper"


def esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class PDFCanvas:
    def __init__(self, width: float, height: float) -> None:
        self.w = width
        self.h = height
        self.ops: list[str] = []

    def color_stroke(self, r: float, g: float, b: float) -> None:
        self.ops.append(f"{r:.3f} {g:.3f} {b:.3f} RG")

    def color_fill(self, r: float, g: float, b: float) -> None:
        self.ops.append(f"{r:.3f} {g:.3f} {b:.3f} rg")

    def linewidth(self, lw: float) -> None:
        self.ops.append(f"{lw:.2f} w")

    def dash(self, pattern: str = "") -> None:
        self.ops.append(f"[{pattern}] 0 d")

    def line(self, x1: float, y1: float, x2: float, y2: float) -> None:
        self.ops.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")

    def polyline(self, pts: list[tuple[float, float]]) -> None:
        if len(pts) < 2:
            return
        cmd = [f"{pts[0][0]:.2f} {pts[0][1]:.2f} m"]
        for x, y in pts[1:]:
            cmd.append(f"{x:.2f} {y:.2f} l")
        cmd.append("S")
        self.ops.append(" ".join(cmd))

    def rect(self, x: float, y: float, w: float, h: float, fill: bool = False, stroke: bool = True) -> None:
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.ops.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re {op}")

    def circle(self, cx: float, cy: float, r: float, fill: bool = True, stroke: bool = True) -> None:
        k = 0.55228475 * r
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.ops.append(
            f"{cx + r:.2f} {cy:.2f} m "
            f"{cx + r:.2f} {cy + k:.2f} {cx + k:.2f} {cy + r:.2f} {cx:.2f} {cy + r:.2f} c "
            f"{cx - k:.2f} {cy + r:.2f} {cx - r:.2f} {cy + k:.2f} {cx - r:.2f} {cy:.2f} c "
            f"{cx - r:.2f} {cy - k:.2f} {cx - k:.2f} {cy - r:.2f} {cx:.2f} {cy - r:.2f} c "
            f"{cx + k:.2f} {cy - r:.2f} {cx + r:.2f} {cy - k:.2f} {cx + r:.2f} {cy:.2f} c {op}"
        )

    def diamond(self, cx: float, cy: float, r: float, fill: bool = True, stroke: bool = True) -> None:
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.ops.append(
            f"{cx:.2f} {cy + r:.2f} m {cx + r:.2f} {cy:.2f} l {cx:.2f} {cy - r:.2f} l {cx - r:.2f} {cy:.2f} l h {op}"
        )

    def text(self, x: float, y: float, s: str, size: float = 8.0, bold: bool = False, align: str = "left", angle_deg: float = 0.0) -> None:
        font = "/F2" if bold else "/F1"
        est_w = len(s) * size * (0.54 if bold else 0.50)
        if align == "center" and angle_deg == 0.0:
            x -= 0.5 * est_w
        elif align == "right" and angle_deg == 0.0:
            x -= est_w
        if angle_deg == 0.0:
            self.ops.append(f"BT {font} {size:.1f} Tf {x:.2f} {y:.2f} Td ({esc(s)}) Tj ET")
        else:
            rad = math.radians(angle_deg)
            cs, sn = math.cos(rad), math.sin(rad)
            if align == "center":
                x -= 0.5 * est_w * cs
                y -= 0.5 * est_w * sn
            self.ops.append(f"BT {font} {size:.1f} Tf {cs:.4f} {sn:.4f} {-sn:.4f} {cs:.4f} {x:.2f} {y:.2f} Tm ({esc(s)}) Tj ET")

    def save(self, path: Path) -> None:
        stream = "\n".join(self.ops).encode("latin-1")
        objs = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w:.2f} {self.h:.2f}] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>".encode("latin-1"),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
            f"<< /Length {len(stream)} >>\nstream\n".encode("latin-1") + stream + b"\nendstream",
        ]
        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = [0]
        for idx, obj in enumerate(objs, 1):
            offsets.append(len(out))
            out.extend(f"{idx} 0 obj\n".encode("latin-1") + obj + b"\nendobj\n")
        xref = len(out)
        out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
        out.extend(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("latin-1"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(out)


def build_fig1() -> None:
    d1 = json.loads((RESULTS / "01_two_center_supercritical_diving.json").read_text())
    c = PDFCanvas(520, 215)
    c.color_fill(1, 1, 1); c.rect(0, 0, 520, 215, fill=True, stroke=False)

    # Panel (a): E_res(R) / mc^2 diving curves across 5 heavy-ion systems
    px, py, pw, ph = 46, 36, 200, 152
    c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.8); c.rect(px, py, pw, ph, False, True)
    c.color_fill(0.1, 0.1, 0.1)
    c.text(px + pw / 2, py + ph + 8, "(a) 2D Two-Center 1s_sigma_g Diving", size=8.4, bold=True, align="center")
    c.text(px + pw / 2, 10, "Internuclear separation R [fm]", size=8.0, align="center")
    c.text(13, py + ph / 2, "Resonance Energy E / m_e c^2", size=8.0, align="center", angle_deg=90)

    def map_a(r_fm: float, e_mc2: float) -> tuple[float, float]:
        ux = (r_fm - 10.0) / (105.0 - 10.0)
        uy = (e_mc2 - (-2.4)) / (0.2 - (-2.4))
        return px + ux * pw, py + uy * ph

    # Shaded Dirac sea E < -1 mc^2
    _, ym1 = map_a(15, -1.0)
    c.color_fill(0.96, 0.93, 0.94); c.rect(px + 0.5, py + 0.5, pw - 1.0, ym1 - py - 0.5, True, False)
    c.color_stroke(0.78, 0.12, 0.15); c.linewidth(1.0); c.dash("4 2"); c.line(px, ym1, px + pw, ym1); c.dash("")
    c.color_fill(0.72, 0.12, 0.15); c.text(px + pw - 4, ym1 - 10, "Dirac sea (E < -m_e c^2)", size=6.4, bold=True, align="right")

    for xv in [20, 40, 60, 80, 100]:
        tx, _ = map_a(xv, 0)
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(tx, py, tx, py + ph)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(tx, py, tx, py - 3)
        c.color_fill(0.15, 0.15, 0.15); c.text(tx, py - 11, str(xv), size=7.0, align="center")
    for yv in [-2.0, -1.5, -1.0, -0.5, 0.0]:
        _, ty = map_a(20, yv)
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(px, ty, px + pw, ty)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(px, ty, px - 3, ty)
        c.color_fill(0.15, 0.15, 0.15); c.text(px - 5, ty - 2.5, f"{yv:.1f}", size=6.8, align="right")

    colors = [
        (0.35, 0.45, 0.55),  # Pb+Pb
        (0.10, 0.52, 0.32),  # Th+Th
        (0.09, 0.30, 0.65),  # U+U
        (0.85, 0.42, 0.08),  # U+Cm
        (0.78, 0.12, 0.18),  # Cm+Cm
    ]
    for idx, sys_r in enumerate(d1["systems"]):
        col = colors[idx]
        pts = [map_a(pt["R_fm"], pt["E_res_mc2"]) for pt in sys_r["coupled_2d"]["curve"]]
        c.color_stroke(*col); c.linewidth(1.4); c.polyline(pts)
        # Legend bottom-right (open Dirac-sea space)
        ly = py + 52 - idx * 9.5
        c.line(px + pw - 62, ly, px + pw - 50, ly)
        c.color_fill(0.1, 0.1, 0.1); c.text(px + pw - 46, ly - 2.5, f"{sys_r['name']} ({sys_r['Z_tot']})", size=6.2)

    # Panel (b): R_cr(Z_tot) Monopole vs 2D Coupled-Channel vs GSI/FAIR Literature + Linear Law
    qx, qy, qw, qh = 298, 36, 206, 152
    c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.8); c.rect(qx, qy, qw, qh, False, True)
    c.color_fill(0.1, 0.1, 0.1)
    c.text(qx + qw / 2, qy + qh + 8, "(b) Supercritical Diving Law R_cr(Z)", size=8.4, bold=True, align="center")
    c.text(qx + qw / 2, 10, "Combined nuclear charge Z_tot = Z1 + Z2", size=8.0, align="center")
    c.text(266, qy + qh / 2, "Critical Diving Radius R_cr [fm]", size=8.0, align="center", angle_deg=90)

    def map_b(z: float, r_fm: float) -> tuple[float, float]:
        ux = (z - 178.0) / (194.0 - 178.0)
        uy = (r_fm - 20.0) / (56.0 - 20.0)
        return qx + ux * qw, qy + uy * qh

    for xv in [180, 184, 188, 192]:
        tx, _ = map_b(xv, 20)
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(tx, qy, tx, qy + qh)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(tx, qy, tx, qy - 3)
        c.color_fill(0.15, 0.15, 0.15); c.text(tx, qy - 11, str(xv), size=7.0, align="center")
    for yv in [25, 35, 45, 55]:
        _, ty = map_b(180, yv)
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(qx, ty, qx + qw, ty)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(qx, ty, qx - 3, ty)
        c.color_fill(0.15, 0.15, 0.15); c.text(qx - 5, ty - 2.5, str(yv), size=6.8, align="right")

    sc = [s for s in d1["systems"] if s["coupled_2d"]["supercritical"]]
    pts_mono = [map_b(s["Z_tot"], s["monopole"]["R_cr_fm"]) for s in sc]
    pts_2d = [map_b(s["Z_tot"], s["coupled_2d"]["R_cr_fm"]) for s in sc]
    pts_lit = [map_b(s["Z_tot"], s["lit_Rcr"]) for s in sc]

    c.color_stroke(0.45, 0.45, 0.45); c.linewidth(1.1); c.dash("3 2"); c.polyline(pts_mono); c.dash("")
    for x, y in pts_mono:
        c.color_fill(0.45, 0.45, 0.45); c.circle(x, y, 2.3, True, False)

    c.color_stroke(0.09, 0.30, 0.65); c.linewidth(1.6); c.polyline(pts_2d)
    for x, y in pts_2d:
        c.color_fill(0.09, 0.30, 0.65); c.circle(x, y, 3.0, True, False)

    for x, y in pts_lit:
        c.color_stroke(0.82, 0.15, 0.15); c.linewidth(1.1); c.diamond(x, y, 3.8, False, True)

    c.color_fill(0.09, 0.30, 0.65); c.circle(qx + 10, qy + qh - 11, 2.6, True, False)
    c.color_fill(0.1, 0.1, 0.1); c.text(qx + 16, qy + qh - 13.5, "2D Coupled (s1/2+d3/2+d5/2)", size=6.4)
    c.color_stroke(0.82, 0.15, 0.15); c.linewidth(1.0); c.diamond(qx + 10, qy + qh - 21, 3.0, False, True)
    c.color_fill(0.1, 0.1, 0.1); c.text(qx + 16, qy + qh - 23.5, "GSI/FAIR literature", size=6.4)
    c.color_fill(0.45, 0.45, 0.45); c.circle(qx + 10, qy + qh - 31, 2.3, True, False)
    c.color_fill(0.1, 0.1, 0.1); c.text(qx + 16, qy + qh - 33.5, "Monopole only (V0)", size=6.4)
    c.color_fill(0.09, 0.30, 0.65); c.text(qx + qw - 4, qy + 12, "R_cr = 2.014(Z - 166.77) fm", size=6.5, bold=True, align="right")
    c.text(qx + qw - 4, qy + 4, "(max err = 0.24 fm)", size=6.2, align="right")

    c.save(PAPER / "fig1_diving_curves_and_scaling.pdf")


def build_fig2() -> None:
    d2 = json.loads((RESULTS / "02_td_dirac_positron_spectra.json").read_text())
    c = PDFCanvas(520, 215)
    c.color_fill(1, 1, 1); c.rect(0, 0, 520, 215, fill=True, stroke=False)

    # Panel (a): Nuclear Sticking-Time Surge (U+U 4.34x vs Pb+Pb 0.93x)
    px, py, pw, ph = 48, 36, 198, 152
    c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.8); c.rect(px, py, pw, ph, False, True)
    c.color_fill(0.1, 0.1, 0.1)
    c.text(px + pw / 2, py + ph + 8, "(a) Sticking-Time Positron Surge", size=8.4, bold=True, align="center")
    c.text(px + pw / 2, 10, "Nuclear sticking time t_stick [zs]", size=8.0, align="center")
    c.text(13, py + ph / 2, "Total Positron Yield N_e+ (log10)", size=8.0, align="center", angle_deg=90)

    def map_a(ts: float, n_pos: float) -> tuple[float, float]:
        ux = (ts + 0.4) / 8.8
        uy = (math.log10(max(n_pos, 1e-5)) - (-4.2)) / (-1.0 - (-4.2))
        return px + ux * pw, py + uy * ph

    for xv in [0, 2, 4, 6, 8]:
        tx, _ = map_a(xv, 1e-3)
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(tx, py, tx, py + ph)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(tx, py, tx, py - 3)
        c.color_fill(0.15, 0.15, 0.15); c.text(tx, py - 11, str(xv), size=7.0, align="center")
    for p10 in [-4, -3, -2, -1]:
        _, ty = map_a(0, 10 ** p10)
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(px, ty, px + pw, ty)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(px, ty, px - 3, ty)
        c.color_fill(0.15, 0.15, 0.15); c.text(px - 5, ty - 2.5, f"1e{p10}", size=6.8, align="right")

    pts_uu = [map_a(r["t_stick_zs"], r["P_pos_total_2spin"]) for r in d2["part_b_sticking_uu"]]
    pts_pb = [map_a(r["t_stick_zs"], r["P_pos_total_2spin"]) for r in d2["part_b_sticking_pb"]]

    c.color_stroke(0.80, 0.14, 0.14); c.color_fill(0.80, 0.14, 0.14); c.linewidth(1.7); c.polyline(pts_uu)
    for x, y in pts_uu:
        c.circle(x, y, 3.0, True, False)

    c.color_stroke(0.20, 0.42, 0.68); c.color_fill(0.20, 0.42, 0.68); c.linewidth(1.5); c.dash("3 2"); c.polyline(pts_pb); c.dash("")
    for x, y in pts_pb:
        c.diamond(x, y, 3.0, True, False)

    c.color_fill(0.80, 0.14, 0.14); c.text(pts_uu[-1][0] - 4, pts_uu[-1][1] - 13, "U+U (184): 4.34x surge", size=6.6, bold=True, align="right")
    c.text(pts_uu[-1][0] - 4, pts_uu[-1][1] - 22, "Gamma_spont = 1.44 keV", size=6.4, align="right")
    c.color_fill(0.20, 0.42, 0.68); c.text(pts_pb[-1][0] - 4, pts_pb[-1][1] + 8, "Pb+Pb (164): 0.93x (flat)", size=6.6, bold=True, align="right")

    # Panel (b): Positron Kinetic Energy Spectrum Sharpening (U+U 0 zs vs 8 zs)
    qx, qy, qw, qh = 298, 36, 206, 152
    c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.8); c.rect(qx, qy, qw, qh, False, True)
    c.color_fill(0.1, 0.1, 0.1)
    c.text(qx + qw / 2, qy + qh + 8, "(b) U+U Positron Spectrum Sharpening", size=8.4, bold=True, align="center")
    c.text(qx + qw / 2, 10, "Positron kinetic energy T_e+ [keV]", size=8.0, align="center")
    c.text(266, qy + qh / 2, "Yield per 50 keV bin (x1e-3)", size=8.0, align="center", angle_deg=90)

    spec_0 = d2["part_b_sticking_uu"][0]["spectrum_50kev_bins"]  # 16 bins (0..800 keV)
    spec_8 = d2["part_b_sticking_uu"][-1]["spectrum_50kev_bins"]
    ymax_s = max(max(spec_8), max(spec_0)) * 1.18 * 1e3

    def map_b(e_kev: float, y_m3: float) -> tuple[float, float]:
        ux = e_kev / 800.0
        uy = y_m3 / ymax_s
        return qx + ux * qw, qy + uy * qh

    for xv in [0, 200, 400, 600, 800]:
        tx, _ = map_b(xv, 0)
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(tx, qy, tx, qy + qh)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(tx, qy, tx, qy - 3)
        c.color_fill(0.15, 0.15, 0.15); c.text(tx, qy - 11, str(xv), size=7.0, align="center")
    for yv in [0, 5, 10, 15, 20, 25]:
        if yv <= ymax_s:
            _, ty = map_b(0, yv)
            c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(qx, ty, qx + qw, ty)
            c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(qx, ty, qx - 3, ty)
            c.color_fill(0.15, 0.15, 0.15); c.text(qx - 5, ty - 2.5, str(yv), size=6.8, align="right")

    # Vertical dashed line at static resonance peak 291.6 keV
    xr, _ = map_b(291.6, 0)
    c.color_stroke(0.12, 0.52, 0.25); c.linewidth(0.9); c.dash("3 2"); c.line(xr, qy, xr, qy + qh); c.dash("")
    c.color_fill(0.12, 0.52, 0.25); c.text(xr + 3, qy + qh - 11, "292 keV res.", size=6.4, bold=True)

    # Step histograms
    def draw_hist(vals: list[float], col: tuple[float, float, float], lw: float, dashed: bool = False) -> None:
        pts = []
        for i, v in enumerate(vals):
            x0, yv = map_b(i * 50.0, v * 1e3)
            x1, _ = map_b((i + 1) * 50.0, v * 1e3)
            pts.extend([(x0, yv), (x1, yv)])
        c.color_stroke(*col); c.linewidth(lw)
        if dashed:
            c.dash("3 2")
        c.polyline(pts)
        c.dash("")

    draw_hist(spec_8, (0.80, 0.14, 0.14), 1.6, False)
    draw_hist(spec_0, (0.15, 0.35, 0.65), 1.3, True)

    c.color_stroke(0.80, 0.14, 0.14); c.linewidth(1.6); c.line(qx + qw - 86, qy + qh - 24, qx + qw - 74, qy + qh - 24)
    c.color_fill(0.1, 0.1, 0.1); c.text(qx + qw - 70, qy + qh - 26.5, "t_stick = 8 zs (spont.)", size=6.2)
    c.color_stroke(0.15, 0.35, 0.65); c.linewidth(1.3); c.dash("3 2"); c.line(qx + qw - 86, qy + qh - 34, qx + qw - 74, qy + qh - 34); c.dash("")
    c.color_fill(0.1, 0.1, 0.1); c.text(qx + qw - 70, qy + qh - 36.5, "t_stick = 0 zs (elastic)", size=6.2)

    c.save(PAPER / "fig2_td_sticking_and_spectra.pdf")


def build_fig3() -> None:
    d3 = json.loads((RESULTS / "03_uehling_vp_and_convergence.json").read_text())
    c = PDFCanvas(520, 210)
    c.color_fill(1, 1, 1); c.rect(0, 0, 520, 210, fill=True, stroke=False)

    # Panel (a): Basis Convergence of 2D R_cr(U+U)
    px, py, pw, ph = 52, 36, 194, 146
    c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.8); c.rect(px, py, pw, ph, False, True)
    c.color_fill(0.1, 0.1, 0.1)
    c.text(px + pw / 2, py + ph + 8, "(a) 2D Basis Convergence (U + U)", size=8.4, bold=True, align="center")
    c.text(px + pw / 2, 10, "Radial basis per channel n_basis", size=8.0, align="center")
    c.text(13, py + ph / 2, "R_cr(U + U, 2D) [fm]", size=8.0, align="center", angle_deg=90)

    def map_a(nb: float, r_fm: float) -> tuple[float, float]:
        ux = (nb - 24.0) / (60.0 - 24.0)
        uy = (r_fm - 34.445) / (34.480 - 34.445)
        return px + ux * pw, py + uy * ph

    for xv in [28, 36, 44, 56]:
        tx, _ = map_a(xv, 34.45)
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(tx, py, tx, py + ph)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(tx, py, tx, py - 3)
        c.color_fill(0.15, 0.15, 0.15); c.text(tx, py - 11, str(xv), size=7.0, align="center")
    for yv in [34.45, 34.46, 34.47, 34.48]:
        _, ty = map_a(28, yv)
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(px, ty, px + pw, ty)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(px, ty, px - 3, ty)
        c.color_fill(0.15, 0.15, 0.15); c.text(px - 5, ty - 2.5, f"{yv:.2f}", size=6.6, align="right")

    pts_b = [map_a(r["n_basis"], r["R_cr_2d_fm"]) for r in d3["basis_convergence_uu_2d"]]
    c.color_stroke(0.09, 0.30, 0.65); c.color_fill(0.09, 0.30, 0.65); c.linewidth(1.6); c.polyline(pts_b)
    for x, y in pts_b:
        c.circle(x, y, 3.2, True, False)
    c.color_fill(0.12, 0.50, 0.22); c.text(px + pw - 5, py + 12, "44 -> 56 shift = 0.0000 fm", size=6.6, bold=True, align="right")

    # Panel (b): QED Uehling Vacuum-Polarization Outward Shift
    qx, qy, qw, qh = 298, 36, 206, 146
    c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.8); c.rect(qx, qy, qw, qh, False, True)
    c.color_fill(0.1, 0.1, 0.1)
    c.text(qx + qw / 2, qy + qh + 8, "(b) QED Uehling VP Shift Delta R_cr", size=8.4, bold=True, align="center")
    c.text(qx + qw / 2, 10, "Supercritical Heavy-Ion System", size=8.0, align="center")
    c.text(266, qy + qh / 2, "Outward Shift Delta R_cr [fm]", size=8.0, align="center", angle_deg=90)

    for yv in [0.0, 0.2, 0.4, 0.6]:
        ty = qy + (yv / 0.62) * qh
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(qx, ty, qx + qw, ty)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(qx, ty, qx - 3, ty)
        c.color_fill(0.15, 0.15, 0.15); c.text(qx - 5, ty - 2.5, f"+{yv:.1f}" if yv > 0 else "0.0", size=6.8, align="right")

    rows = d3["uehling_shifts"]
    bw = 26.0
    for idx, r in enumerate(rows):
        cx = qx + (idx + 0.5) * (qw / len(rows))
        bh = (r["delta_R_cr_uehling_fm"] / 0.62) * qh
        c.color_fill(0.16, 0.45, 0.72); c.color_stroke(0.08, 0.22, 0.40); c.linewidth(0.8)
        c.rect(cx - 0.5 * bw, qy, bw, bh, True, True)
        c.color_fill(0.1, 0.1, 0.1)
        c.text(cx, qy - 11, r["name"], size=6.8, align="center")
        c.text(cx, qy + bh + 4, f"+{r['delta_R_cr_uehling_fm']:.3f}", size=6.5, bold=True, align="center")

    c.save(PAPER / "fig3_uehling_and_basis_convergence.pdf")


def build_fig4() -> None:
    d4 = json.loads((RESULTS / "04_new_physics_bsm_probes.json").read_text())
    c = PDFCanvas(520, 215)
    c.color_fill(1, 1, 1); c.rect(0, 0, 520, 215, fill=True, stroke=False)

    # Panel (a): Yukawa Fifth Force (FAIR U+U 1 keV vs Paper III Ca+ King Plot)
    px, py, pw, ph = 48, 36, 198, 152
    c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.8); c.rect(px, py, pw, ph, False, True)
    c.color_fill(0.1, 0.1, 0.1)
    c.text(px + pw / 2, py + ph + 8, "(a) Scalar Fifth Force: FAIR vs. Ca+", size=8.3, bold=True, align="center")
    c.text(px + pw / 2, 10, "Boson mass m_phi [MeV] (log10)", size=8.0, align="center")
    c.text(13, py + ph / 2, "95% CL |y_e y_n|/(4pi) (log10)", size=8.0, align="center", angle_deg=90)

    def map_a(m_mev: float, a5: float) -> tuple[float, float]:
        ux = (math.log10(m_mev) - (-1.2)) / (2.2 - (-1.2))
        uy = (math.log10(max(a5, 1e-13)) - (-12.5)) / (-3.0 - (-12.5))
        return px + ux * pw, py + uy * ph

    for xv in [0.1, 1.0, 10.0, 100.0]:
        tx, _ = map_a(xv, 1e-8)
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(tx, py, tx, py + ph)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(tx, py, tx, py - 3)
        c.color_fill(0.15, 0.15, 0.15); c.text(tx, py - 11, str(xv), size=6.8, align="center")
    for p10 in [-12, -10, -8, -6, -4]:
        _, ty = map_a(1.0, 10 ** p10)
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(px, ty, px + pw, ty)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(px, ty, px - 3, ty)
        c.color_fill(0.15, 0.15, 0.15); c.text(px - 5, ty - 2.5, f"1e{p10}", size=6.6, align="right")

    # Vertical dashed marker for X17 = 17 MeV
    xx17, _ = map_a(17.0, 1e-8)
    c.color_stroke(0.55, 0.55, 0.55); c.linewidth(0.8); c.dash("3 2"); c.line(xx17, py, xx17, py + ph); c.dash("")
    c.color_fill(0.45, 0.45, 0.45); c.text(xx17 - 3, py + ph - 10, "X17", size=6.4, bold=True, align="right")

    p1 = d4["probe1_yukawa_fifth_force"]
    pts_fair = [map_a(r["m_phi_mev"], r["fair_1kev_bound_alpha5"]) for r in p1]
    pts_ca = [map_a(r["m_phi_mev"], r["paper3_ca_bound_alpha5"]) for r in p1 if r["paper3_ca_bound_alpha5"] is not None]

    c.color_stroke(0.80, 0.20, 0.15); c.color_fill(0.80, 0.20, 0.15); c.linewidth(1.5); c.polyline(pts_fair)
    for x, y in pts_fair:
        c.circle(x, y, 2.5, True, False)

    c.color_stroke(0.09, 0.35, 0.68); c.color_fill(0.09, 0.35, 0.68); c.linewidth(1.6); c.dash("3 2"); c.polyline(pts_ca); c.dash("")
    for x, y in pts_ca:
        c.diamond(x, y, 2.9, True, False)

    c.color_fill(0.80, 0.20, 0.15); c.text(px + 6, py + ph - 13, "FAIR U+U (1 keV)", size=6.5, bold=True)
    c.color_fill(0.09, 0.35, 0.68); c.text(px + pw - 5, py + 12, "Paper III Ca+ Clock (wins 500-1000x)", size=6.2, bold=True, align="right")

    # Panel (b): Co-Arising / Born-Infeld Nonlinear Vacuum Permittivity Shift |dT_e+| vs E_*/E_S
    qx, qy, qw, qh = 298, 36, 206, 152
    c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.8); c.rect(qx, qy, qw, qh, False, True)
    c.color_fill(0.1, 0.1, 0.1)
    c.text(qx + qw / 2, qy + qh + 8, "(b) Nonlinear Vacuum eps_eff(E)", size=8.3, bold=True, align="center")
    c.text(qx + qw / 2, 10, "Nonlinear scale E_* / E_Schwinger (log10)", size=8.0, align="center")
    c.text(266, qy + qh / 2, "Positron Shift |dT_e+| [keV]", size=8.0, align="center", angle_deg=90)

    def map_b(kes: float, dt_abs: float) -> tuple[float, float]:
        ux = (math.log10(kes) - 1.9) / (4.15 - 1.9)
        uy = dt_abs / 310.0
        return qx + ux * qw, qy + uy * qh

    # Shaded LHC light-by-light exclusion region (E_* <= 150 E_S)
    xlhc, _ = map_b(150.0, 0)
    c.color_fill(0.93, 0.94, 0.97); c.rect(qx + 0.5, qy + 0.5, xlhc - qx - 0.5, qh - 1.0, True, False)
    c.color_stroke(0.45, 0.50, 0.65); c.linewidth(0.8); c.dash("3 2"); c.line(xlhc, qy, xlhc, qy + qh); c.dash("")
    c.color_fill(0.35, 0.40, 0.55); c.text(xlhc + 3, qy + 12, "LHC LbyL (~150 E_S)", size=6.2, bold=True)

    for xv in [100, 300, 1000, 3000, 10000]:
        tx, _ = map_b(xv, 0)
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(tx, qy, tx, qy + qh)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(tx, qy, tx, qy - 3)
        c.color_fill(0.15, 0.15, 0.15); c.text(tx, qy - 11, str(xv), size=6.6, align="center")
    for yv in [0, 50, 100, 150, 200, 250, 300]:
        _, ty = map_b(100, yv)
        c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.4); c.line(qx, ty, qx + qw, ty)
        c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.7); c.line(qx, ty, qx - 3, ty)
        c.color_fill(0.15, 0.15, 0.15); c.text(qx - 5, ty - 2.5, str(yv), size=6.6, align="right")

    p2 = d4["probe2_co_arising_nonlinear_qed"]
    pts_nl = [map_b(r["E_star_over_E_S"], abs(r["delta_T_pos_kev"])) for r in p2]
    c.color_stroke(0.82, 0.14, 0.14); c.color_fill(0.82, 0.14, 0.14); c.linewidth(1.7); c.polyline(pts_nl)
    for x, y in pts_nl:
        c.circle(x, y, 2.8, True, False)

    # Annotate complete quenching and 10,000 E_S (-8.1 keV)
    c.color_fill(0.82, 0.14, 0.14)
    c.text(qx + qw - 4, qy + qh - 14, "E_* <= 500 E_S: QUENCHED!", size=6.5, bold=True, align="right")
    c.text(qx + qw - 4, qy + 66, "10,000 E_S: -8.1 keV", size=6.4, bold=True, align="right")
    c.text(qx + qw - 4, qy + 57, "(100x beyond LHC!)", size=6.3, align="right")

    c.save(PAPER / "fig4_bsm_probes_fair_vs_lhc.pdf")


def main() -> None:
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    print("Generated all 4 Paper V vector PDF figures in:", PAPER)


if __name__ == "__main__":
    main()
