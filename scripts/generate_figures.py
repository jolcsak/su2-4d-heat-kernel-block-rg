#!/usr/bin/env python3
"""Generate all seven 300-dpi publication figures from data/figure_datasets.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "data" / "figure_datasets.json"
FIG_DIR = ROOT / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def load_dataset() -> dict:
    """Load the self-contained numerical dataset."""
    with DATASET_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def make_fig1(d1: dict) -> None:
    """Figure 1: Covariant 8-staple stability radius and 222.3x 4-clique FP polymer collapse."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), constrained_layout=True)

    ladder = d1["chromomagnetic_4d_ladder"]
    lad_l8 = [row for row in ladder if row["L"] == 8]
    lad_l6 = [row for row in ladder if row["L"] == 6]
    lad_l4 = [row for row in ladder if row["L"] == 4]

    ax1.axhline(0.0, color="#444444", ls="--", lw=1.0)
    ax1.plot([r["norm_I_minus_Up"] for r in lad_l8], [r["Ql_pure_ker_min"] for r in lad_l8],
             "o-", color="#c0392b", lw=2.0, ms=5.5, label=r"Standard axial $\mathcal{Q}_l$ ($L=8$)")
    ax1.plot([r["norm_I_minus_Up"] for r in lad_l8], [r["Qs_pure_ker_min"] for r in lad_l8],
             "s-", color="#1b4f72", lw=2.2, ms=5.5, label=r"Covariant 8-staple $\mathcal{Q}_s$ ($L=8$)")
    ax1.plot([r["norm_I_minus_Up"] for r in lad_l6], [r["Ql_pure_ker_min"] for r in lad_l6],
             "^", color="#e74c3c", ms=6.0, mfc="white", mew=1.4, label=r"$\mathcal{Q}_l$ ($L=6$; $L=4$ diamond)")
    ax1.plot([r["norm_I_minus_Up"] for r in lad_l4], [r["Ql_pure_ker_min"] for r in lad_l4],
             "D", color="#e74c3c", ms=5.5, mfc="white", mew=1.4)
    ax1.plot([r["norm_I_minus_Up"] for r in lad_l6], [r["Qs_pure_ker_min"] for r in lad_l6],
             "^", color="#2980b9", ms=6.0, mfc="white", mew=1.4, label=r"$\mathcal{Q}_s$ ($L=4,6$, commensurate)")
    ax1.plot([r["norm_I_minus_Up"] for r in lad_l4], [r["Qs_pure_ker_min"] for r in lad_l4],
             "D", color="#2980b9", ms=5.5, mfc="white", mew=1.4)

    r_ql = d1["ql_proven_pos_lower_bound"]
    r_qs = d1["qs_proven_pos_lower_bound"]
    ax1.axvline(r_ql, color="#c0392b", ls=":", lw=1.2)
    ax1.axvline(r_qs, color="#1b4f72", ls=":", lw=1.2)
    ax1.annotate(
        f"$\\mathcal{{Q}}_l$ bound\n{r_ql:.3f} (8.80×)",
        xy=(r_ql, 0.062), xytext=(0.115, 0.66),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.0),
        fontsize=8.0, color="#922b21",
    )
    ax1.annotate(
        f"$\\mathcal{{Q}}_s$ bound\n{r_qs:.3f} (14.58× Lüscher)",
        xy=(r_qs, 0.098), xytext=(r_qs - 0.115, 1.08),
        arrowprops=dict(arrowstyle="->", color="#1b4f72", lw=1.0),
        fontsize=8.0, color="#154360",
    )
    ax1.set_ylim(-0.78, 1.58)
    ax1.set_xlabel(r"Plaquette norm defect $\|I - U_p\|$")
    ax1.set_ylabel(r"Pure-kernel $\min\lambda(H_{FF}^{\mathrm{ker}})$")
    ax1.set_title(r"(a) 4D Chromomagnetic Gap & Stability Radius (+65.6%)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

    perc = d1["percolation_L6"]
    betas = [row["beta"] for row in perc]
    c_ql = [row["ql_Cmax_over_N"] for row in perc]
    c_qs = [row["qs_Cmax_over_N"] for row in perc]
    b1_qs = [row["qs_blocked_1step_frac"] for row in perc]

    ax2.semilogy(betas, c_ql, "o-", color="#c0392b", lw=2.0, ms=5.5, label=r"$L=6$ raw $C_{\max}/N$ ($\mathcal{Q}_l$)")
    ax2.semilogy(betas, c_qs, "s-", color="#1b4f72", lw=2.2, ms=5.5, label=r"$L=6$ raw $C_{\max}/N$ ($\mathcal{Q}_s$)")
    ax2.semilogy(betas, b1_qs, "^--", color="#117864", lw=1.8, ms=5.5, label=r"$L=6$ 1-step blocked frac ($\mathcal{Q}_s$)")
    b_fp = d1["beta_fp_4cl_marg"]
    b_lus = d1["beta_kp_luscher_Delta20"]
    ax2.text(
        0.04, 0.08,
        f"Uniform-background tail conversion:\n"
        f"1/30 Bethe-KP ($\\Delta=20$): $\\beta \\geq {b_lus:.0f}$\n"
        f"$\\mathcal{{Q}}_s$ 4-clique FP: $\\beta \\geq {b_fp:.2f}$ (222.3$\\times$)",
        transform=ax2.transAxes, fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8f9f9", ec="#bdc3c7", alpha=0.95),
    )
    ax2.set_xlabel(r"Inverse HK coupling $\beta$")
    ax2.set_ylabel(r"Giant component $C_{\max}/N$ / defect fraction")
    ax2.set_title(r"(b) $L=6$ Percolation Collapse & 222.3$\times$ FP Reduction")
    ax2.set_ylim(4e-4, 6.0)
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_covariant_blocking_kp_collapse.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig2(d2: dict) -> None:
    """Figure 2: Three-zone crossover localization and orbit-space Ricci vs cut-locus Hessian."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), constrained_layout=True)

    xi_wall = d2["correlation_length_wall"]
    betas = [row["beta"] for row in xi_wall]
    xi_sc = [row["xi_strong_coupling_tube"] for row in xi_wall]
    xi_2l = [row["xi_2loop_asymptotic"] for row in xi_wall]

    ax1.axvspan(0.18, 0.397495, color="#abebc6", alpha=0.45, label=r"IR Temporal BE ($\beta \leq 0.3975$)")
    ax1.axvspan(0.397495, 2.3, color="#f9e79f", alpha=0.45, label=r"Zone I: DS $(0.3975, 2.3]$ (7 steps)")
    ax1.axvspan(2.3, 8.0, color="#f5b7b1", alpha=0.45, label=r"Zone III: Open Core $(2.3, 8.0)$ (22 steps)")
    ax1.axvspan(8.0, 23.361, color="#aed6f1", alpha=0.45, label=r"Zone II: Conditional $[8.0, 23.36]$ (59 steps)")
    ax1.axvspan(23.361, 40.0, color="#82e0aa", alpha=0.38)
    ax1.loglog(betas, xi_2l, "o-", color="#7b241c", lw=2.1, ms=5.0, label=r"2-loop $\xi(\beta)$")
    ax1.loglog(betas, xi_sc, "s--", color="#2471a3", lw=1.6, ms=4.2, label=r"SC tube $\xi_{\mathrm{SC}}(\beta)$")
    ax1.set_xlim(0.22, 36.0)
    ax1.set_ylim(1e-2, 1e26)
    ax1.text(24.5, 1e10, "Uniform-bg\n4-clique FP", fontsize=7.8, color="#145a32", fontweight="bold")
    ax1.set_xlabel(r"Inverse HK coupling $\beta$")
    ax1.set_ylabel(r"Correlation length $\xi(\beta)$ (lattice units)")
    ax1.set_title(r"(a) Crossover Localization & 2-Loop $\xi(\beta)$ Growth")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.92)

    hess = d2["cut_locus_hessian"]
    b_h = [row["beta"] for row in hess]
    s_pp = [row["S_HK_d2_pi_poisson_FD"] for row in hess]
    ric_ceil = [2.25 for _ in b_h]

    ax2.plot(b_h, ric_ceil, "--", color="#117864", lw=2.0, label=r"Quotient Ricci floor $+2.25$")
    ax2.plot(b_h, s_pp, "o-", color="#922b21", lw=2.2, ms=5.5, label=r"Single-plaquette $S_{\mathrm{HK}}''(\pi)$")

    ax2.set_xlabel(r"Inverse HK coupling $\beta$")
    ax2.set_ylabel(r"Curvature / Hessian density per plaquette")
    ax2.set_title(r"(b) Quotient Ricci ($\geq 2.25$) vs. Cut-Locus Obstruction")
    ax2.set_ylim(-215, 48)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    b_zoom = np.array([row["beta"] for row in hess if row["beta"] <= 2.3], dtype=float)
    s_zoom = np.array([abs(row["S_HK_d2_pi_poisson_FD"]) for row in hess if row["beta"] <= 2.3], dtype=float)
    ins = ax2.inset_axes([0.10, 0.13, 0.44, 0.40])
    ins.axhline(2.25, color="#117864", ls="--", lw=1.2, label=r"$+2.25$")
    ins.semilogy(b_zoom, 24.0 * s_zoom, "d-", color="#922b21", lw=1.5, ms=3.5, label=r"$24|S''(\pi)|$ ($\beta \geq 0.391$)")
    ins.semilogy(b_zoom, 6.0 * s_zoom, "s--", color="#d35400", lw=1.5, ms=3.5, label=r"$6|S''(\pi)|$ ($\beta \geq 0.572$)")
    ins.semilogy(b_zoom, s_zoom, "o:", color="#1b4f72", lw=1.5, ms=3.5, label=r"$|S''(\pi)|$ ($\beta \geq 1.072$)")
    ins.set_title(r"Exact cut-locus crossings vs. $+2.25$", fontsize=7.2)
    ins.set_xlabel(r"Coupling $\beta$", fontsize=7.4)
    ins.set_ylabel(r"Magnitude", fontsize=7.4)
    ins.set_ylim(0.5, 600.0)
    ins.tick_params(labelsize=7.0)
    ins.grid(True, which="both", alpha=0.25)
    ins.legend(loc="lower right", fontsize=5.8, frameon=True, framealpha=0.90)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_orbit_quotient_cutlocus_3zone.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig3(d3: dict) -> None:
    """Figure 3: Coarse-blocking SDPI variance erasure (SU(2) vs U(1)) and exact S^3 radial gaps."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), constrained_layout=True)

    su2 = d3["su2_coarse_scan_L6_to_L3"]
    u1_l6 = d3["u1_24ch_photon_scan_L6_to_L3"]
    u1_free = d3["u1_free_massless_lattice_photon_ratio"]

    b_su2 = [r["beta"] for r in su2]
    erasure = [r["variance_erasure_1_minus_r2"] for r in su2]
    eta_su2 = [r["eta_coarse_4dir_abs_max"] for r in su2]
    b_u1 = [r["beta"] for r in u1_l6]
    eta_u1 = [r["eta_blk_photon_24ch"] for r in u1_l6]
    err_u1 = [r["jackknife_stderr"] for r in u1_l6]

    ax1.plot(b_su2, erasure, "s-", color="#1b4f72", lw=2.2, ms=5.5, label=r"$\mathrm{SU}(2)$ fine-cell erasure $1 - R^2$")
    ax1.plot(b_su2, eta_su2, "o-", color="#117864", lw=2.0, ms=5.0, label=r"$\mathrm{SU}(2)$ max $|\eta_{\mathrm{4dir}}|\leq 0.054$")
    ax1.errorbar(b_u1, eta_u1, yerr=err_u1, fmt="^-", color="#c0392b", lw=2.0, ms=5.5, capsize=3, label=r"$\mathrm{U}(1)$ 24-ch photon $\eta_{\mathrm{blk}}$")
    ax1.axhline(u1_free, color="#c0392b", ls=":", lw=1.2, label=r"$\mathrm{U}(1)$ free massless ($0.25$)")
    ax1.axvspan(2.3, 8.0, color="#f5b7b1", alpha=0.22, label=r"HK Crossover core $\beta\in(2.3, 8.0)$")
    ax1.set_xlabel(r"Inverse coupling $\beta$")
    ax1.set_ylabel(r"Variance erasure / SDPI coefficient $\eta$")
    ax1.set_title(r"(a) 4D $L=6\to L_c=3$ Coarse-Blocking SDPI ($\mathrm{SU}(2)$ vs. $\mathrm{U}(1)$)")
    ax1.set_ylim(-0.08, 1.08)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="center right", frameon=True, framealpha=0.92)

    s3 = d3["s3_exact_spectral_gap"]
    b_s3 = [r["beta"] for r in s3]
    g1 = [r["mult1_exact_gap"] for r in s3]
    g6 = [r["mult6_exact_gap"] for r in s3]
    be1 = [r["mult1_pointwise_BE_pi"] for r in s3]

    ax2.plot(b_s3, g6, "s-", color="#117864", lw=2.1, ms=5.5, label=r"Full $S^3$ gap $\lambda_{0,\ell=1}$ ($m=6$)")
    ax2.plot(b_s3, g1, "o-", color="#1b4f72", lw=2.1, ms=5.5, label=r"Full $S^3$ gap $\lambda_{0,\ell=1}$ ($m=1$)")
    ax2.plot(b_s3, be1, "^--", color="#c0392b", lw=1.8, ms=5.2, label=r"Pointwise BE floor at $\theta=\pi$ ($m=1$)")
    ax2.axhline(3.0, color="#555555", ls=":", lw=1.1, label=r"$\mathrm{SU}(2)$ Haar gap ($3.0$)")
    ax2.set_yscale("symlog", linthresh=8.0)
    ax2.set_yticks([-1000, -100, -10, 0, 10, 50])
    ax2.set_ylim(-1500, 80)
    ax2.set_xlabel(r"Inverse HK coupling $\beta$")
    ax2.set_ylabel("Spectral / Bakry–Émery gap (symlog)")
    ax2.set_title(r"(b) Exact Full $S^3$ Gap $\min(\lambda_{1,\ell=0},\lambda_{0,\ell=1})$ vs. BE Collapse")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_coarse_sdpi_u1_su2_radial_s3.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig4(d4: dict) -> None:
    """Figure 4: Optimal Schur weight w_*, L-uniform UV-shell gap, and octahedral double-well No-Go."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), constrained_layout=True)

    Ls = [r["L"] for r in d4["uv_shell_gap_w_star"]]
    uncon = [r["unconstrained_laplacian_gap"] for r in d4["uv_shell_gap_w_star"]]
    gap_w0 = [r["gap_shell_transverse"] for r in d4["uv_shell_gap_w0"]]
    gap_ws = [r["gap_shell_transverse"] for r in d4["uv_shell_gap_w_star"]]
    cs_ws = [r["C_schur_transverse"] for r in d4["C_schur_transverse_w_star"]]

    ax1.semilogx(Ls, cs_ws, "d-", color="#7d3c98", lw=2.1, ms=5.5, label=r"$C_\perp^{\mathrm{Schur}}(k\to 0; w_*)\leq 4.0$ ($\sup_K=4.0$)")
    ax1.semilogx(Ls, gap_ws, "s-", color="#1b4f72", lw=2.2, ms=5.5, label=r"$\lambda_{\mathrm{shell}}^\perp(w_*)\geq 1.592$ ($w_*\approx 0.1569$)")
    ax1.semilogx(Ls, gap_w0, "^--", color="#d68910", lw=1.8, ms=5.0, label=r"$\lambda_{\mathrm{shell}}^\perp(w=0)\geq 0.711$")
    ax1.semilogx(Ls, uncon, "o:", color="#c0392b", lw=1.9, ms=5.0, label=r"Unconstrained Laplacian ($\sim L^{-2}\to 0$)")
    ax1.axhline(4.0, color="#7d3c98", ls=":", lw=1.0, alpha=0.7)
    ax1.set_xticks(Ls)
    ax1.set_xticklabels([str(int(L)) for L in Ls])
    ax1.text(
        0.41, 0.43,
        r"$w=0.25$ Nyquist spike: $\sup_K C_\perp^{\mathrm{Schur}} = 12.5$" "\n"
        r"$w_* = (8\sqrt{2}-11)/2$: $\sup_K C_\perp^{\mathrm{Schur}} = 4.0$" "\n"
        r"(22-step telescope: $7.70\times 10^{10}$ tighter)",
        transform=ax1.transAxes, fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.30", fc="#f8f9f9", ec="#bdc3c7", alpha=0.95),
    )
    ax1.set_xlabel(r"4D torus linear size $L$")
    ax1.set_ylabel(r"Linearized Schur factor / spectral gap")
    ax1.set_title(r"(a) Optimal $w_*$ Schur Pushforward & $L$-Uniform UV Gap")
    ax1.set_ylim(-0.15, 4.35)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="center left", bbox_to_anchor=(0.40, 0.72), fontsize=7.4, frameon=True, framealpha=0.92)

    oct_rows = d4["octahedral_gap_scan"]
    b_o = np.array([r["beta"] for r in oct_rows], dtype=float)
    lam_o = np.array([r["rayleigh_upper_bound_hk_gap"] for r in oct_rows], dtype=float)
    wil_o = np.array([r["wilson_same_staples_gap"] for r in oct_rows], dtype=float)
    slope = d4["octahedral_barrier_slope"]
    b_fit = np.linspace(2.0, 12.0, 100)
    fit_curve = 14.0 * np.exp(-slope * b_fit)

    ax2.semilogy(b_o, wil_o, "^--", color="#117864", lw=2.0, ms=5.5, label=r"Wilson action, same $S_{\mathrm{oct}}$ ($\lambda_1 \equiv 3.0$)")
    ax2.semilogy(b_o, lam_o, "o-", color="#922b21", lw=2.2, ms=5.5, label=r"HK Rayleigh upper bound $\lambda_1^{\mathrm{oct}}(\beta)$")
    ax2.semilogy(b_fit, fit_curve, ":", color="#7b241c", lw=1.4, label=rf"Asymptotic slope $\propto e^{{-{slope:.3f}\beta}}$")
    ax2.axvspan(2.3, 8.0, color="#f5b7b1", alpha=0.22, label=r"Crossover core $\beta \in (2.3, 8.0)$")
    ax2.set_xlabel(r"Inverse HK coupling $\beta$")
    ax2.set_ylabel(r"Single-link conditional gap $\lambda_1$")
    ax2.set_title(r"(b) 3D Octahedral Frustrated Double-Well No-Go ($\|S_{\mathrm{oct}}\|=0$)")
    ax2.set_ylim(1e-4, 6.0)
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_optimal_schur_uv_gap_octahedral_nogo.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig5(d5: dict) -> None:
    """Figure 5: 4D D4 cell-complex precision, center locking, 2-loop RG reduction, and Hodge-OS equivalence."""
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.8), constrained_layout=True)

    ax = axes[0, 0]
    cas_tbl = d5["casimir_d4_vs_z4"]
    L_cas = np.array([r["L"] for r in cas_tbl], dtype=float)
    z4_cas_err = np.array([r["Z4_rel_err_vs_cont"] for r in cas_tbl], dtype=float)
    d4_cas_err = np.array([r["D4_full_12x12_rel_err_vs_cont"] for r in cas_tbl], dtype=float)

    q2_tbl = d5["su2_q_half_scaling"]
    L_q2 = np.array([r["L"] for r in q2_tbl], dtype=float)
    z4_q2_err = np.array([r["rel_err_Z4"] for r in q2_tbl], dtype=float)
    d4_q2_err = np.array([r["rel_err_D4_equal_L"] for r in q2_tbl], dtype=float)
    d4_q2_eqN = np.array([r["rel_err_D4_equal_N_sites"] for r in q2_tbl], dtype=float)

    q3_tbl = d5["su3_q_third_scaling"]
    d4_q3_err = np.array([r["rel_err_D4_equal_L"] for r in q3_tbl], dtype=float)

    ax.loglog(L_cas, z4_cas_err, marker="o", ls="--", color="#DC2626", lw=1.6, label=r"$\mathbb{Z}^4$ 1L twisted Casimir ($C_{\mathrm{cont}}=4.6938$)")
    ax.loglog(L_cas, d4_cas_err, marker="s", ls="-", color="#991B1B", lw=1.9, label=r"$D_4$ $12{\times}12$ Casimir ($143.4{\times}$ sharper @ $L=8$)")
    ax.loglog(L_q2, z4_q2_err, marker="^", ls="--", color="#2563EB", lw=1.5, label=r"$\mathbb{Z}^4$ $Q=1/2$ instanton err ($\pi^2/(12L^4)$)")
    ax.loglog(L_q2, d4_q2_err, marker="D", ls="-", color="#1D4ED8", lw=1.8, label=r"$D_4$ $Q=1/2$ equal-$L$ ($4.000{\times}$ sharper)")
    ax.loglog(L_q2, d4_q2_eqN, marker="v", ls="-.", color="#059669", lw=1.6, label=r"$D_4$ $Q=1/2$ equal-$N_{\mathrm{sites}}$ ($8.000{\times}$ sharper)")
    ax.loglog(L_q2, d4_q3_err, marker="*", ms=7.0, ls=":", color="#7C3AED", lw=1.6, label=r"$D_4$ $SU(3)$ $Q=1/3$ equal-$L$ ($4.000{\times}$)")

    ax.annotate(r"$143.4\times$ sharper", xy=(8, d4_cas_err[-1]), xytext=(8.6, 5e-4),
                arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.9), fontsize=7.0, fontweight="bold", color="#991B1B")
    ax.annotate(r"$4\times / 8\times$ sharper", xy=(12, d4_q2_eqN[3]), xytext=(8.8, 1.3e-6),
                arrowprops=dict(arrowstyle="->", color="#059669", lw=0.9), fontsize=7.0, fontweight="bold", color="#059669")
    ax.set_ylim(4.0e-7, 2.8e-1)
    ax.set_xlabel(r"Torus side length $L$")
    ax.set_ylabel(r"Relative discretization error $|\delta S|/S$")
    ax.set_title(r"(a) 4D $D_4$ Complex Precision vs. $\mathbb{Z}^4$")
    ax.set_xticks([4, 6, 8, 12, 16])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.6)

    ax = axes[0, 1]
    su2_scan = d5["L4_su2_polyakov_scan"]
    p_su2 = np.array([r["polyakov_p"] for r in su2_scan], dtype=float)
    s_su2 = np.array([r["S_D4_over_beta"] for r in su2_scan], dtype=float)

    su3_scan = d5["L4_su3_polyakov_scan"]
    p_su3 = np.array([r["polyakov_abs_tr3"] for r in su3_scan], dtype=float)
    s_su3 = np.array([r["S_D4_SU3_over_beta"] for r in su3_scan], dtype=float)

    p_fine = np.linspace(0.0, 1.0, 200)
    ax.plot(p_fine, 128.0 * p_fine ** 2, color="#1D4ED8", lw=1.8, alpha=0.45, label=r"$SU(2)$ exact $128\,p^2$")
    ax.scatter(p_su2, s_su2, color="#1D4ED8", s=38, zorder=4, label=r"$L=4$ $D_4$ $SU(2)$ ($\mathbb{Z}_2$-twist, err $<1.2{\times}10^{-13}$)")
    ax.plot(p_su3, s_su3, marker="s", color="#059669", lw=1.9, ms=5.5, label=r"$L=4$ $D_4$ $SU(3)$ ($\mathbb{Z}_3$-twist, $0 \to 96$)")

    ax.annotate("Center-symmetric minimum\n$p=0$ locked ($S=0$)", xy=(0.0, 0.0), xytext=(0.14, 24.0),
                arrowprops=dict(arrowstyle="->", color="#047857", lw=1.0), fontsize=7.0, fontweight="bold", color="#047857")
    ax.annotate("Deconfined $p=1$ penalized\n($S_{SU(2)}=128$, $S_{SU(3)}=96$)", xy=(1.0, 128.0), xytext=(0.24, 78.0),
                arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.0), fontsize=6.8, fontweight="bold", color="#1D4ED8")
    ax.set_xlabel(r"Polyakov loop trace parameter $p = \frac{1}{N_c}|\mathrm{Re}\,\mathrm{Tr}\,P|$ ($0=$ confined, $1=$ deconfined)")
    ax.set_ylabel(r"Twisted $L=4$ $D_4$ action $S_{D_4}/\beta_{D_4}$")
    ax.set_title(r"(b) Dual $\mathbb{Z}_2/\mathbb{Z}_3$ Center Locking on $L=4$ $D_4$")
    ax.set_xlim(-0.04, 1.05)
    ax.set_ylim(-5.0, 140.0)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2)

    ax = axes[1, 0]
    all_d = d5["rg_2loop_bridge_decomposition"]
    labels = [f"SU({r['Nc']})\n(match α={r['alpha_s_perturbative_match']:.2f})" for r in all_d]
    uv_steps = np.array([r["steps_UV_perturbative_Balaban"] for r in all_d], dtype=float)
    cross_steps = np.array([r["steps_crossover_alpha_to_3_Lambda_inv"] for r in all_d], dtype=float)
    xpos = np.arange(len(all_d))

    ax.bar(xpos, uv_steps, width=0.52, color="#0284C7", alpha=0.90, label=r"UV perturbative $b=2$ steps ($\alpha_s \leq \alpha_{\mathrm{match}}$)")
    ax.bar(xpos, cross_steps, bottom=uv_steps, width=0.52, color="#DC2626", alpha=0.88, label=r"Open crossover ($\alpha_{\mathrm{match}} \to 3\Lambda^{-1}$, incl. $+\log_2 3=1.585$)")

    for i, (r, u, c) in enumerate(zip(all_d, uv_steps, cross_steps)):
        pct_b = 100.0 * r["perturbative_fraction_of_bridge"]
        ax.text(i, u * 0.5, f"{u:.2f} steps\n({pct_b:.1f}% of bridge)", ha="center", va="center", color="white", fontweight="bold", fontsize=6.8)
        ax.text(i, u + c + 1.2, f"OPEN:\n{c:.2f} steps", ha="center", va="bottom", color="#991B1B", fontweight="bold", fontsize=7.0)

    ax.axhline(d5["uv_to_ir_total_b2_doubling_steps"],
               color="#334155", ls="--", lw=1.1, label=r"UV $\to$ IR hierarchy $L_{\mathrm{IR}}/a = 2^{64.64}$ ($64.64+\log_2 3 = 66.23$)")
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 82.0)
    ax.set_ylabel(r"Blocking doubling steps $\log_2(L/a)$ ($b=2$)")
    ax.set_title(r"(c) 2-Loop $b=2$ RG Scale Hierarchy ($64.64$ steps, $\Lambda^{-1}\to 3\Lambda^{-1}$)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.8)

    ax = axes[1, 1]
    disc = d5["discrete_two_channel_leakage"]
    cont = d5["continuum_massless_kallen_lehmann_leakage"]

    d0 = next(r for r in disc if r["eps"] == 0.0)
    t_d = [p["t"] for p in d0["correlator_profile"]]
    m_d0 = [p["m_eff"] for p in d0["correlator_profile"]]
    ax.plot(t_d, m_d0, ls="-", lw=2.2, color="#059669", label=r"$\varepsilon=0$ ($\ker(\mathcal{R})$: 127 gauge modes, $m_{\mathrm{eff}}\equiv 1.70$)")

    colors_d = {1e-4: "#2563EB", 0.05: "#7C3AED", 0.12: "#DB2777"}
    for eps_val, col in colors_d.items():
        dr = next(r for r in disc if abs(r["eps"] - eps_val) < 1e-12)
        ts = [p["t"] for p in dr["correlator_profile"]]
        ms = [p["m_eff"] for p in dr["correlator_profile"]]
        ax.plot(ts, ms, marker="o", ms=4.2, lw=1.5, color=col,
                label=rf"Discrete $\varepsilon={eps_val:g}$ ($E_-={dr['E_minus']:.4f}$, $t_{{\mathrm{{leak}}}}={dr['t_leak_crossover']:.1f}$)")

    for eps_c, col_c, ls_c in ((1e-6, "#EA580C", "--"), (1e-3, "#B91C1C", "-.")):
        cr = next(r for r in cont if abs(r["eps"] - eps_c) < 1e-12)
        ts = [p["t"] for p in cr["correlator_profile"]]
        ms = [p["m_eff"] for p in cr["correlator_profile"]]
        ax.plot(ts, ms, marker="^", ms=4.2, ls=ls_c, lw=1.6, color=col_c,
                label=rf"Gapless Källén–Lehmann $\varepsilon={eps_c:g}$ ($m_{{\mathrm{{eff}}}} \to 4/(t+1)$)")

    ax.set_xlabel(r"Euclidean separation $t$")
    ax.set_ylabel(r"Effective mass $m_{\mathrm{eff}}(t)$")
    ax.set_title(r"(d) $(127,4,1405)$ Hodge Decoupling vs. OS Spectral Leakage")
    ax.set_xlim(0.0, 52.0)
    ax.set_ylim(-0.08, 1.90)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.4)

    fig.suptitle(
        r"4D $D_4$ Cell-Complex Extension: Discretization Precision, Center Locking, "
        r"2-Loop RG Bridge & Hodge–OS Equivalence"
        "\n"
        "(Finite-volume / finite-step estimates; $L \\to \\infty$ Clay Yang–Mills mass gap remains OPEN)",
        fontsize=9.6,
        fontweight="bold",
    )

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig5_d4_extension_and_hodge_os_equiv.{ext}", dpi=300)
    plt.close(fig)


def make_fig6(d6: dict) -> None:
    """Figure 6: Infinite-4D L^4-peeling/DS ceilings, 16-cell equatorial valve melting, S^3 SL collapse, and 4D D_4 scaling."""
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), constrained_layout=True)

    ax = axes[0, 0]
    cats = [
        "1-Cell KP Disk",
        "Lex-Peel KP\n($5.00\\times$ gain)",
        "1-Link DS TV",
        "Block DS TV",
        "Geodesic W1",
    ]
    d4_vals = np.array([
        d6["kp_1cell_d4"], d6["kp_lexpeel_d4"], d6["tv_1link_d4"], d6["tv_block_d4"],
        max(d6["w1_block_d4"], d6["w1_single_link_d4"]),
    ], dtype=float)
    z4_vals = np.array([
        d6["kp_1cell_z4"], d6["kp_lexpeel_z4"], d6["tv_1link_z4"], d6["tv_block_z4"], d6["w1_block_z4"],
    ], dtype=float)
    xp = np.arange(len(cats))
    w_bar = 0.36
    ax.bar(xp - w_bar / 2.0, d4_vals, width=w_bar, color="#1D4ED8", alpha=0.92, label=r"4D $D_4$ ($\beta_{D_4}$ ceiling; $\beta_{\mathbb{Z}^4}^{\mathrm{eq}}=2\beta_{D_4}$)")
    ax.bar(xp + w_bar / 2.0, z4_vals, width=w_bar, color="#DC2626", alpha=0.86, label=r"4D $\mathbb{Z}^4$ ($\beta_{\mathbb{Z}^4}$ ceiling)")
    for i, (vd, vz) in enumerate(zip(d4_vals, z4_vals)):
        ax.text(i - w_bar / 2.0, vd + 0.005, f"{vd:.4f}", ha="center", va="bottom", fontsize=6.2, color="#1E3A8A", fontweight="bold")
        ax.text(i + w_bar / 2.0, vz + 0.005, f"{vz:.4f}", ha="center", va="bottom", fontsize=6.2, color="#991B1B")

    ax.annotate(r"$5.00\times$ gain" "\n($L^4$ peeling)", xy=(1 - w_bar / 2.0, d6["kp_lexpeel_d4"]), xytext=(0.45, 0.105),
                arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.95), fontsize=7.0, fontweight="bold", color="#1D4ED8")
    ax.set_xticks(xp)
    ax.set_xticklabels(cats)
    ax.set_ylim(0.0, 0.255)
    ax.set_ylabel(r"Infinite-4D $\beta$ Bound ($\mathrm{float64}$)")
    ax.set_title(r"(a) Infinite-4D $L^4$-Peeling KP Disk & Block Dobrushin Ceilings")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2)

    ax = axes[0, 1]
    bins_x = np.array([0, 1, 2, 3, 4, 6, 8], dtype=float)
    xp_b = np.arange(len(bins_x))
    p_eq_z2 = d6["z2_P_eq_n0_n4_n6_n8"]
    z2_exact = np.array([p_eq_z2[0], 0.0, 0.0, 0.0, p_eq_z2[1], p_eq_z2[2], p_eq_z2[3]], dtype=float)

    su2_closed = np.array(d6["su2_16cell_closed_hist"], dtype=float)
    su2_mid = np.array(d6["su2_16cell_mid_hist"], dtype=float)
    su2_pure = np.array(d6["su2_16cell_pure_hist"], dtype=float)

    ax.plot(xp_b, z2_exact, "ks--", lw=1.6, ms=5.2, label=r"$\mathbb{Z}_2$ exact ($\Delta F = 0.2295$; $n=1..3$ forbidden)")
    ax.plot(xp_b, su2_closed, "o-", color="#DC2626", lw=1.8, ms=5.0, label=r"$SU(2)$ $\beta_A=8$ adjoint closed ($\Delta F=0.2029$, $R_{\mathrm{eq}}=0$)")
    ax.plot(xp_b, su2_mid, "^-.", color="#D97706", lw=1.7, ms=4.8, label=r"$SU(2)$ $\beta_A=1.5$ ($P_{\mathrm{bypass}}=0.1370$, $\Delta F=0$)")
    ax.plot(xp_b, su2_pure, "D-", color="#059669", lw=2.0, ms=5.0, label=r"Pure $SU(2)$ $\beta_A=0, \beta=1.6$ (unimodal, $P_{\mathrm{bypass}}=0.3736$)")

    ax.axvspan(0.65, 3.35, color="#D1FAE5", alpha=0.55)
    ax.text(2.0, 0.008, "Equatorial Bianchi Bypass\n($n_{\\mathrm{exc}}=1,2,3$)", ha="center", va="bottom",
            fontsize=7.0, fontweight="bold", color="#047857")
    ax.set_xticks(xp_b)
    ax.set_xticklabels([f"{int(v)}" for v in bins_x])
    ax.set_xlabel(r"Negative-Trace Triangle Count $n_{\mathrm{exc}}$ on 16-Cell ($N=32$)")
    ax.set_ylabel(r"State Sector Probability $P(n_{\mathrm{exc}})$")
    ax.set_title(r"(b) 16-Cell Equatorial Bypass Melting ($\mathbb{Z}_2$ Double Well $\to$ $SU(2)$ Unimodal)")
    ax.set_ylim(-0.008, 0.225)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.8)

    ax = axes[1, 0]
    sl = d6["sturm_liouville_equatorial_collapse"]
    a_vals = np.array([r["a_adjoint_staple"] for r in sl], dtype=float)
    lam0 = np.array([r["lambda_l0_radial"] for r in sl], dtype=float)
    lam1 = np.array([r["lambda_l1_transverse"] for r in sl], dtype=float)
    kap = np.array([r["kappa_F_W1_ratio"] for r in sl], dtype=float)
    req_mu = np.array([r["eq_band_mu_a"] for r in sl], dtype=float)

    ax.semilogy(a_vals, lam0, "o-", color="#DC2626", lw=2.1, ms=5.5, label=r"Radial $l=0$ gap $\lambda_0(\mu_{0,a})$ ($3.0 \to 0.0057$, $525.7{\times}$ drop)")
    ax.semilogy(a_vals, lam1, "s--", color="#2563EB", lw=1.8, ms=5.0, label=r"Transverse $l=1$ gap $\lambda_1(\mu_{0,a})$ ($3.0 \to 16.90$)")
    ax.semilogy(a_vals, kap, "^-.", color="#7C3AED", lw=1.9, ms=5.2, label=r"Dobrushin $W_1$ ratio $\kappa_F=\sqrt{v_{\max}/\lambda_{\min}}$ ($0.289 \to 12.20$, $42.3{\times}$)")
    ax.semilogy(a_vals, req_mu, "d:", color="#059669", lw=1.6, ms=4.8, label=r"Equatorial band weight $R_{\mathrm{eq}}(\mu_{0,a})$ ($0.609 \to 0.0027$)")

    ax.annotate(r"$525.7\times$ SL collapse" "\n" r"at $a=8\beta_A=8$", xy=(8.0, lam0[-1]), xytext=(5.1, 0.14),
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.0), fontsize=7.0, fontweight="bold", color="#991B1B")
    ax.set_xlabel(r"Adjoint Staple Parameter $a = 8\beta_A$ ($0 =$ pure Wilson $SU(2)$)")
    ax.set_ylabel(r"Sturm-Liouville Gap / $\kappa_F$ Ratio (log scale)")
    ax.set_title(r"(c) Infinite-4D $S^3$ Equatorial Tunneling Collapse Under Adjoint Locking")
    ax.set_ylim(1.5e-3, 35.0)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.6)

    ax = axes[1, 1]
    p2_l4 = d6["d4_volume_scaling_L4"]
    p2_l6 = d6["d4_volume_scaling_L6"]
    b_l4 = np.array([r["beta_F"] for r in p2_l4], dtype=float)
    cv_l4 = np.array([r["Cv"] for r in p2_l4], dtype=float)
    se_l4 = np.array([r["Cv_se"] for r in p2_l4], dtype=float)
    b_l6 = np.array([r["beta_F"] for r in p2_l6], dtype=float)
    cv_l6 = np.array([r["Cv"] for r in p2_l6], dtype=float)
    se_l6 = np.array([r["Cv_se"] for r in p2_l6], dtype=float)

    cv_uv_thermo = d6["cv_uv_d4_equipartition"]
    g35_l4 = d6["gap_0pp_beta135_L4"]
    g35_l6 = d6["gap_0pp_beta135_L6"]

    ax.errorbar(b_l4, cv_l4, yerr=se_l4, fmt="o-", color="#2563EB", lw=1.9, ms=5.0, capsize=2.8,
                label=r"$L=4$ ($L_{\mathrm{cell}}=2$, $N_F=4{,}096$; $384$ 16-cells; $C_v^{\mathrm{pk}}=1.544\pm 0.100$)")
    ax.errorbar(b_l6, cv_l6, yerr=se_l6, fmt="s-", color="#DC2626", lw=2.1, ms=5.2, capsize=2.8,
                label=r"$L=6$ ($L_{\mathrm{cell}}=3$, $N_F=20{,}736$, $5.06\times$ vol; $C_v^{\mathrm{pk}}=1.423\pm 0.116$)")
    ax.axhline(cv_uv_thermo, color="#059669", ls="--", lw=1.3, label=r"Exact $D_4$ torus UV equipartition $33/64 = 0.5156$")

    ax.text(
        0.54, 0.43,
        f"$5.0625\\times$ volume $\\to 0.921\\times$ peak\n(rules out 1st-order $L^4$ jump)\n\n"
        f"Crossover $0^{{++}}$ gap ($\\beta=1.35$):\n"
        f"  $L=4$: $m_{{01}} = {g35_l4['m_0pp_0_to_1']:.2f} \\pm {g35_l4['m_0pp_0_to_1_se']:.2f}$\n"
        f"  $L=6$: $m_{{01}} = {g35_l6['m_0pp_0_to_1']:.2f} \\pm {g35_l6['m_0pp_0_to_1_se']:.2f}$",
        transform=ax.transAxes, fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#94A3B8", alpha=0.95),
    )
    ax.set_xlabel(r"Inverse Fundamental Coupling $\beta_{D_4}$ ($\beta_{\mathbb{Z}^4}^{\mathrm{eq}} = 2\beta_{D_4}$)")
    ax.set_ylabel(r"Specific Heat per Triangle $C_v$")
    ax.set_title(r"(d) Periodic 4D $D_4$ $L=4\to 6$ Volume Scaling & $0^{++}$ Mass Gap")
    ax.set_xlim(0.4, 3.1)
    ax.set_ylim(0.0, 1.85)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.4)

    fig.suptitle(
        r"Infinite-4D Contraction Windows, 16-Cell Equatorial Valve Melting, "
        r"$S^3$ Spectral Collapse & 4D $D_4$ Scaling"
        "\n"
        "(Finite-volume Monte Carlo & single-link Dobrushin estimates; $L \\to \\infty$ uniform $D_4$ intermediate-window mass gap remains OPEN)",
        fontsize=9.4,
        fontweight="bold",
    )

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig6_d4_inf4d_equatorial_valve_and_scaling.{ext}", dpi=300)
    plt.close(fig)


def make_fig7(d7: dict) -> None:
    """Figure 7: Zero-MC infinite-4D D4 contraction climb past beta=0.40, exact b=2 convexity brackets, 1-loop alpha-flow, and Peierls decay."""
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), constrained_layout=True)

    ax = axes[0, 0]
    w1_prog = d7["w1_progression"]
    xp = np.arange(len(w1_prog))
    vals = np.array([v for _, v in w1_prog], dtype=float)
    cols = ["#64748B"] * 7 + ["#0284C7", "#1D4ED8", "#047857"]
    ax.bar(xp, vals, width=0.64, color=cols, alpha=0.92, label=r"Zero-MC $\infty$-4D $D_4$ $W_1$ ceiling $\beta_{D_4}$")
    ax.axhline(0.40, color="#DC2626", ls="--", lw=1.4, label=r"Crossover entry $\beta_{D_4}=0.40$ ($\beta_{\mathbb{Z}^4}^{\mathrm{eq}}=0.80$)")
    for i, v in enumerate(vals):
        if 0.36 <= v < 0.40:
            ax.text(i, v - 0.014, f"{v:.3f}", ha="center", va="top", fontsize=5.8, rotation=45,
                    color="#FFFFFF", fontweight="bold")
        else:
            ax.text(i, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=5.8, rotation=45,
                    color="#065F46" if i == len(vals) - 1 else "#1E293B", fontweight="bold" if i >= 7 else "normal")
    ax.set_xticks(xp)
    ax.set_xticklabels([k for k, _ in w1_prog], fontsize=6.4, rotation=15)
    ax.set_ylim(0.0, 0.69)
    ax.set_ylabel(r"Infinite-4D $\beta_{D_4}$ Bound ($\mathrm{float64}$)")
    ax.set_title(r"(a) Infinite-4D $D_4$ $W_1$ Contraction Progression (0.151 $\to$ 0.413685)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.4)

    gap_tab = d7["os_axial_mass_gap_table"]
    bg = np.array([r["beta_D4"] for r in gap_tab], dtype=float)
    mg = np.array([r["m_ax_x0_best"] for r in gap_tab], dtype=float)
    ins = ax.inset_axes([0.07, 0.63, 0.43, 0.29])
    ins.semilogy(bg, mg, "o-", color="#047857", lw=1.6, ms=3.5)
    ins.axvline(0.40, color="#DC2626", ls="--", lw=0.9)
    ins.set_title(r"OS axial gap $m_{\mathrm{ax},x_0}(\beta)>0$", fontsize=6.2)
    ins.set_xlabel(r"$\beta_{D_4}$", fontsize=5.8)
    ins.set_ylabel(r"$m_{\mathrm{ax}}$", fontsize=5.8)
    ins.tick_params(labelsize=5.5)
    ins.set_ylim(1.5e-6, 1.8)
    ins.grid(True, which="both", alpha=0.22)

    ax = axes[0, 1]
    u_tab = d7["convex_u_bounds_9point"]
    bu = np.array([r["beta_D4"] for r in u_tab], dtype=float)
    u_lb = np.array([r["u_lb_exact_convex"] for r in u_tab], dtype=float)
    u_ub = np.array([r["u_ub_exact_convex"] for r in u_tab], dtype=float)
    u_mc = np.array([r["u_mc_bare_mean"] for r in u_tab], dtype=float)
    f_tab = d7["b2_holder_free_energy_9point"]
    f_lo = np.array([r["f_lb_exact"] for r in f_tab], dtype=float)
    f_hi = np.array([r["f_ub_mk_b2"] for r in f_tab], dtype=float)

    ax.fill_between(bu, u_lb, u_ub, color="#BFDBFE", alpha=0.55, label=r"Exact zero-MC convexity bracket $[u_{\mathrm{lb}}, u_{\mathrm{ub}}]$")
    ax.plot(bu, u_ub, "s--", color="#1D4ED8", lw=1.6, ms=4.5, label=r"Convexity upper bound $u_{\mathrm{ub}}^{\mathrm{exact}}$")
    ax.plot(bu, u_lb, "^--", color="#047857", lw=1.6, ms=4.5, label=r"Convexity lower bound $u_{\mathrm{lb}}^{\mathrm{exact}}$")
    ax.plot(bu, u_mc, "o-", color="#DC2626", lw=2.0, ms=5.2, label=r"$L=6$ Monte Carlo $u_{\mathrm{MC}}$ (9/9 strictly bracketed)")
    ax.set_xscale("log")
    ax.set_xticks(bu)
    ax.set_xticklabels([f"{b:.1f}" for b in bu], rotation=35)
    ax.set_ylim(-0.04, 1.07)
    ax.set_xlabel(r"Inverse Coupling $\beta_{D_4}$ (log scale)")
    ax.set_ylabel(r"Infinite-4D Plaquette Expectation $u_\infty^{D_4}(\beta)$")
    ax.set_title(r"(b) Exact Zero-MC Convexity Plaquette Brackets & $b=2$ Free Energy")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.4)

    ins_b = ax.inset_axes([0.62, 0.08, 0.35, 0.25])
    ins_b.fill_between(bu, f_lo, f_hi, color="#FDE68A", alpha=0.75)
    ins_b.plot(bu, f_lo, "k-", lw=1.2)
    ins_b.plot(bu, f_hi, "b--", lw=1.2)
    ins_b.set_xscale("log")
    ins_b.set_title(r"$f_{\mathrm{lo}}\leq f_\infty^{D_4}\leq f_{\mathrm{MK}}^{(b=2)}$ ($\pm 8.26\%$ @ 8)", fontsize=6.0)
    ins_b.tick_params(labelsize=5.4)
    ins_b.grid(True, alpha=0.22)

    ax = axes[1, 0]
    af = d7["bloch_alpha_flow_L8"]
    al_vals = np.array([r["alpha"] for r in af], dtype=float)
    d_tw = np.array([r["delta_F_1loop"] for r in af], dtype=float)

    ax.plot(al_vals, d_tw * 1000.0, "o-", color="#7C3AED", lw=2.1, ms=5.5,
            label=r"4D 1-loop YM $\Delta F_{1\text{-loop}}^{\mathrm{YM}}(\alpha)\times 10^3$ ($L=8$, $\Delta F<0$ UV No-Go)")
    ax.axhline(0.0, color="#334155", ls=":", lw=1.1)
    ax.set_xlabel(r"RG Interpolation Parameter $\alpha$ ($0 =$ isotropic $D_4$, $1 = b=2$ MK)")
    ax.set_ylabel(r"1-Loop Twist-Eater Shift $\Delta F_{1\text{-loop}}^{\mathrm{YM}} \times 10^3$")
    ax.set_title(r"(c) 1-Loop Bloch UV No-Go & 4D $SU(2)$ Cut-Sheet vs. Conjugation Obstruction")
    ax.set_xlim(-0.04, 0.96)
    ax.set_ylim(-4.2, 0.9)
    ax.grid(True, alpha=0.25)

    nogo = d7["abelian_conjugation_nogo"]
    u1_drop = nogo["u1_commuting_drop"]
    u1_ub = nogo["u1_commuting_ub"]
    haar_drop = nogo["su2_haar_drop"]
    haar_ratio = nogo["su2_haar_over_abelian_ratio"]
    cut_04_triv = u_tab[0]["trivial_su2_vortex_tension_ub_8beta"]
    cut_04_tight = u_tab[0]["tightened_su2_vortex_tension_ub_8beta_u_ub"]

    bulk_9 = f"{af[-1]['delta_bulk_logdet_x1p5']:,.1f}".replace(",", "{,}")
    twist_9 = f"{af[-1]['delta_F_1loop']:.5f}"
    supp_exp = int(np.floor(np.log10(af[-1]["cancellation_suppression_ratio"])))
    supp_man = af[-1]["cancellation_suppression_ratio"] / (10.0 ** supp_exp)

    ax.text(
        0.04, 0.14,
        f"4D $L=8$ Bloch cancellation ($20{{,}}480$ net YM modes):\n"
        f"  Bulk ${bulk_9}$ vs. twist ${twist_9}$ (supp ${supp_man:.2f}\\times 10^{{{supp_exp}}}$)\n\n"
        f"Non-Abelian 4D $SU(2)$ Cut-Sheet & Conjugation No-Go:\n"
        f"  OS-RP + Jensen tension: $8\\beta u_{{\\mathrm{{ub}}}} = {cut_04_tight:.3f} < {cut_04_triv:.2f}$ ($\\beta=0.40$)\n"
        f"  Abelian link shift on $(8,8,4,4)$: $U(1)$ ${u1_drop:.2f} \\leq {u1_ub:.2f}$;\n"
        f"  Haar $SU(2)$ $|\\Delta S| = {haar_drop:.2f}$ ($\\mathbf{{{haar_ratio:.2f}\\times}}$ violation)",
        transform=ax.transAxes, fontsize=6.4,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#94A3B8", alpha=0.95),
    )
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.4)

    ax = axes[1, 1]
    p2_tab = d7["local_peierls_rate_table"]
    betas_p = np.array(sorted(set(r["beta_D4"] for r in p2_tab)), dtype=float)
    r_os_10 = np.array([next(r["R_OS_pure"] for r in p2_tab if r["beta_D4"] == b and r["eps_defect"] == 1.0) for b in betas_p])
    r_b2_10 = np.array([next(r["R_Peierls_B2Iter"] for r in p2_tab if r["beta_D4"] == b and r["eps_defect"] == 1.0) for b in betas_p])
    r_b2_15 = np.array([next(r["R_Peierls_B2Iter"] for r in p2_tab if r["beta_D4"] == b and r["eps_defect"] == 1.5) for b in betas_p])
    r_b2_185 = np.array([next(r["R_Peierls_B2Iter"] for r in p2_tab if r["beta_D4"] == b and r["eps_defect"] == 1.85) for b in betas_p])
    ln_anim = d7["klarner_ruelle_animal_entropy_ln_21e"]

    ax.axhline(0.0, color="#334155", ls="--", lw=1.1, label=r"Peierls onset ($R=0$)")
    ax.axhline(-ln_anim, color="#991B1B", ls=":", lw=1.4, label=rf"$D_4$ animal entropy $-\ln(21e)={-ln_anim:.2f}$")
    ax.plot(betas_p, r_os_10, "o--", color="#94A3B8", lw=1.7, ms=4.5, label=r"Pure OS ($\varepsilon=1.0$; $\cos\theta<0$)")
    ax.plot(betas_p, r_b2_10, "s-", color="#2563EB", lw=2.0, ms=5.0, label=r"Iterated $b=2$ ($\varepsilon=1.0$; single-class $32R<-4.04$ @ 64)")
    ax.plot(betas_p, r_b2_15, "^-", color="#059669", lw=1.9, ms=5.0, label=r"Iterated $b=2$ ($\varepsilon=1.5$, $<0$ @ 32)")
    ax.plot(betas_p, r_b2_185, "D-", color="#7C3AED", lw=2.0, ms=5.0, label=r"Iterated $b=2$ ($\varepsilon=1.85$; general $R=-4.16$ beats $21e$)")
    ax.set_xscale("log")
    ax.set_xticks(betas_p)
    ax.set_xticklabels([f"{b:.0f}" for b in betas_p])
    ax.set_ylim(-4.8, 6.4)
    ax.set_xlabel(r"Inverse Coupling $\beta_{D_4}$ (log scale)")
    ax.set_ylabel(r"Local Polymer Peierls Exponent $R$")
    ax.set_title(r"(d) 32-Class + $b=2$ Peierls Rates vs. Global Chernoff & $Q_8$ Twist-Eater")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=5.8)

    ld_tab = d7["global_largefield_ld_table"]
    b_ld = np.array([r["beta_D4"] for r in ld_tab], dtype=float)
    i_10 = np.array([r["I_LD_eps_1p0"] for r in ld_tab], dtype=float)
    i_05 = np.array([r["I_LD_eps_0p5"] for r in ld_tab], dtype=float)
    ins_d = ax.inset_axes([0.55, 0.63, 0.42, 0.31])
    ins_d.plot(b_ld, i_10, "ro-", lw=1.3, ms=3.2, label=r"$\bar\varepsilon=1.0$")
    ins_d.plot(b_ld, i_05, "bs--", lw=1.3, ms=3.2, label=r"$\bar\varepsilon=0.5$")
    ins_d.set_xscale("log")
    ins_d.set_title(r"Global $I_{\mathrm{LD}}>0$ + $Q_8$ $0/87{,}040$", fontsize=6.0)
    ins_d.tick_params(labelsize=5.4)
    ins_d.legend(loc="upper left", fontsize=5.4, frameon=True)
    ins_d.grid(True, alpha=0.22)

    fig.suptitle(
        r"4D $D_4$ $SU(2)$ Contraction Beyond $\beta=0.40$, Exact $b=2$ Free-Energy & "
        r"$u_\infty^{D_4}$ Brackets, 1-Loop Bloch No-Go & Peierls/Twist-Eater Bounds"
        "\n"
        r"($\beta_{D_4}=0.413685$ $\mathrm{float64}$-verified; $L\to\infty$ uniform $D_4$ intermediate-window mass gap remains OPEN)",
        fontsize=9.2,
        fontweight="bold",
    )

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig7_d4_inf4d_b9pure_b2holder_peierls.{ext}", dpi=300)
    plt.close(fig)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = load_dataset()
    make_fig1(data["fig1"])
    make_fig2(data["fig2"])
    make_fig3(data["fig3"])
    make_fig4(data["fig4"])
    make_fig5(data["fig5"])
    make_fig6(data["fig6"])
    make_fig7(data["fig7"])

    for name in (
        "fig1_covariant_blocking_kp_collapse",
        "fig2_orbit_quotient_cutlocus_3zone",
        "fig3_coarse_sdpi_u1_su2_radial_s3",
        "fig4_optimal_schur_uv_gap_octahedral_nogo",
        "fig5_d4_extension_and_hodge_os_equiv",
        "fig6_d4_inf4d_equatorial_valve_and_scaling",
        "fig7_d4_inf4d_b9pure_b2holder_peierls",
    ):
        assert (FIG_DIR / f"{name}.pdf").is_file()
        assert (FIG_DIR / f"{name}.png").is_file()
    print("Generated all 7 figures (PDF + PNG) cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
