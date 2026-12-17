#!/usr/bin/env python3
"""
Standalone Verification Script 3:
1. Exact Radial (l=0) & Angular (l=1) S^3 Sturm-Liouville Spectral Gaps for Heat-Kernel Potentials;
2. Exact 2-Loop SU(2) Asymptotic & Integrated Correlation-Length Scaling (21.4 steps on beta in (2.3, 8.0));
3. Exact 2D Single-Plane 4-Plaquette Heat-Kernel Semigroup Identity (and why 4D tree-level b^{d-2}=4 cancels it).

Zero precomputed JSON inputs.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from scipy import linalg as la
from scipy.integrate import quad
from scipy.optimize import brentq

B0_SU2 = 11.0 / (24.0 * (math.pi ** 2))
B1_SU2 = 17.0 / (96.0 * (math.pi ** 4))


def _hk_log_kernel_hybrid(theta: float, beta: float) -> float:
    t = float(theta)
    if beta < 0.4:
        def _pw(th: float) -> float:
            n = np.arange(1, 82, dtype=np.float64)
            w = np.exp(-(n * n - 1.0) / (2.0 * beta))
            if th < 1.0e-5:
                rat = n * (1.0 - (n * n - 1.0) * (th * th) / 6.0)
            elif math.pi - th < 1.0e-5:
                s = math.pi - th
                rat = np.where((n.astype(int) % 2) == 1, 1.0, -1.0) * n * (1.0 - (n * n - 1.0) * (s * s) / 6.0)
            else:
                rat = np.sin(n * th) / math.sin(th)
            return math.log(max(float(np.sum(n * w * rat)), 1.0e-300))
        return _pw(t) - _pw(0.0)

    def _ps(th: float) -> float:
        c, n_img = 0.5, 10
        if th < 1.0e-6:
            val = (1.0 + (th * th) / 6.0) * math.exp(-c * beta * th * th)
            for n in range(1, n_img + 1):
                x = 2.0 * math.pi * float(n)
                ex = -c * beta * x * x
                if ex > -700.0:
                    val += 2.0 * (1.0 - 2.0 * c * beta * x * x) * math.exp(ex)
            return math.log(val)
        if math.pi - th < 1.0e-6:
            s = math.pi - th
            terms = []
            for n in range(0, n_img + 1):
                an = (2 * n + 1) * math.pi
                ex_base = -c * beta * (an * an + s * s)
                y = 2.0 * c * beta * an * s
                if y > 600.0:
                    terms.append((ex_base + y, (an - s) / math.sin(s)))
                else:
                    cf = 2.0 * (2.0 * c * beta * an * an - 1.0) if s < 1.0e-9 else (2.0 * an * math.sinh(y) - 2.0 * s * math.cosh(y)) / math.sin(s)
                    terms.append((ex_base, cf))
            m_exp = max(e for e, _ in terms)
            return m_exp + math.log(sum(cf * math.exp(e - m_exp) for e, cf in terms))
        ns = np.arange(-n_img, n_img + 1, dtype=np.float64)
        xs = th + 2.0 * math.pi * ns
        exps = -c * beta * (xs ** 2)
        m_exp = float(np.max(exps))
        return m_exp + math.log(float(np.sum(xs * np.exp(exps - m_exp))) / math.sin(th))

    return _ps(t) - _ps(0.0)


def _solve_s3_dirichlet_form(
    logKc: Optional[np.ndarray], logKf: Optional[np.ndarray], xc: np.ndarray, xf: np.ndarray, dx: float
) -> Tuple[float, float, float, float]:
    """
    Solve the self-adjoint Dirichlet form on S^3 for radial potential V(theta) = -log K(theta)
    in both l=0 (radial) and l=1 (centrifugal barrier l(l+1)/sin^2(theta) = 2/sin^2(theta)) sectors.
    Full S^3 spectral gap is min(lambda_{1,l=0}, lambda_{0,l=1}).
    """
    N = xc.size
    if logKc is None or logKf is None:
        w = np.sin(xc) ** 2
        wf = np.sin(xf) ** 2
    else:
        shift = float(np.max(logKc))
        w = (np.sin(xc) ** 2) * np.exp(np.maximum(logKc - shift, -700.0))
        wf = (np.sin(xf) ** 2) * np.exp(np.maximum(logKf - shift, -700.0))
    inv_sw = 1.0 / np.sqrt(np.maximum(w, 1.0e-300))
    diag0 = np.zeros(N, dtype=np.float64)
    inv_dx2 = 1.0 / (dx * dx)
    diag0[:-1] += wf * inv_dx2
    diag0[1:] += wf * inv_dx2
    off = -wf * inv_dx2
    d0 = diag0 * (inv_sw ** 2)
    e0 = off * inv_sw[:-1] * inv_sw[1:]
    ev0 = la.eigh_tridiagonal(d0, e0, eigvals_only=True, select="i", select_range=(0, 3))
    d1 = d0 + 2.0 / (np.sin(xc) ** 2)
    ev1 = la.eigh_tridiagonal(d1, e0, eigvals_only=True, select="i", select_range=(0, 2))
    lam1_l0 = float(ev0[1])
    lam2_l0 = float(ev0[2])
    lam0_l1 = float(ev1[0])
    return lam1_l0, lam2_l0, lam0_l1, min(lam1_l0, lam0_l1)


def _exact_s3_hk_gap(beta: float, mult: float, N: int = 600) -> Tuple[float, float, float, float]:
    dx = math.pi / float(N)
    xc = (np.arange(N, dtype=np.float64) + 0.5) * dx
    xf = np.arange(1, N, dtype=np.float64) * dx
    if abs(mult) < 1.0e-15:
        return _solve_s3_dirichlet_form(None, None, xc, xf, dx)
    logKc = np.fromiter((mult * _hk_log_kernel_hybrid(float(t), beta) for t in xc), dtype=np.float64, count=N)
    logKf = np.fromiter((mult * _hk_log_kernel_hybrid(float(t), beta) for t in xf), dtype=np.float64, count=N - 1)
    return _solve_s3_dirichlet_form(logKc, logKf, xc, xf, dx)


def _exact_s3_antipodal_gap(beta: float, k_ant: int, N: int = 600) -> Tuple[float, float, float, float]:
    dx = math.pi / float(N)
    xc = (np.arange(N, dtype=np.float64) + 0.5) * dx
    xf = np.arange(1, N, dtype=np.float64) * dx
    f_ant = lambda t: float(k_ant) * (_hk_log_kernel_hybrid(t, beta) + _hk_log_kernel_hybrid(math.pi - t, beta))
    logKc = np.fromiter((f_ant(float(t)) for t in xc), dtype=np.float64, count=N)
    logKf = np.fromiter((f_ant(float(t)) for t in xf), dtype=np.float64, count=N - 1)
    return _solve_s3_dirichlet_form(logKc, logKf, xc, xf, dx)


def _xi_2loop_asymp(beta: float) -> float:
    g2 = 4.0 / beta
    return math.exp(1.0 / (2.0 * B0_SU2 * g2)) * ((B0_SU2 * g2) ** (B1_SU2 / (2.0 * (B0_SU2 ** 2))))


def _xi_2loop_integrated_ratio(beta_hi: float, beta_lo: float) -> float:
    g2_hi, g2_lo = 4.0 / beta_hi, 4.0 / beta_lo
    val, _ = quad(lambda g2: 1.0 / (2.0 * B0_SU2 * (g2 ** 2) + 2.0 * B1_SU2 * (g2 ** 3)), g2_hi, g2_lo)
    return math.exp(val)


def main() -> None:
    print("=== [Script 3] S^3 Spectral Gaps, 2-Loop Scaling, & 2D Semigroup vs 4D RG ===")
    # 1. Gate 1: Exact Haar benchmark on unit S^3 -> eigenvalues l(l+2) = 0, 3, 8, 15
    l1_0, l2_0, l0_1, gap_h = _exact_s3_hk_gap(1.0, 0.0, N=600)
    assert abs(l1_0 - 3.0) < 1.0e-4 and abs(l0_1 - 3.0) < 1.0e-4 and abs(l2_0 - 8.0) < 1.0e-3
    print(f"[Gate 1] S^3 Haar benchmark: lam1(l=0)={l1_0:.6f}, lam0(l=1)={l0_1:.6f}, lam2(l=0)={l2_0:.6f}, gap={gap_h:.6f}")

    # 2. Radial (l=0) vs Angular (l=1) spectral gaps on S^3 for V = -m * log K_HK
    print("[S^3 Spectral Gaps: full gap = min(lambda_{1,l=0}, lambda_{0,l=1})]")
    for mult in (1, 6):
        for beta in (2.3, 4.0, 8.0):
            r1, r2, a0, gap = _exact_s3_hk_gap(beta, float(mult), N=600)
            assert gap == a0 < r1
            print(f"  m={mult}, beta={beta:3.1f}: lam1(l=0)={r1:7.4f}, lam0(l=1)={a0:7.4f}, full_gap={gap:7.4f}")

    # Antipodal equator k(+I) + k(-I)
    min_ant_gap = float("inf")
    for k_ant in (1, 3):
        for beta in (2.3, 4.0, 8.0):
            r1, _, a0, gap = _exact_s3_antipodal_gap(beta, k_ant, N=600)
            min_ant_gap = min(min_ant_gap, gap)
            assert gap > 2.04
            if beta in (2.3, 8.0):
                print(f"  antipodal k={k_ant}, beta={beta:3.1f}: lam1(l=0)={r1:7.4f}, lam0(l=1)={a0:7.4f}, gap={gap:7.4f}")
    assert min_ant_gap > 2.045

    # 3. 2-Loop SU(2) correlation-length ratio & single b=2 step evolution
    r_asymp = _xi_2loop_asymp(8.0) / _xi_2loop_asymp(2.3)
    r_integ = _xi_2loop_integrated_ratio(8.0, 2.3)
    steps_asymp = math.log(r_asymp, 2.0)
    steps_integ = math.log(r_integ, 2.0)
    assert 21.3 < steps_asymp < 21.5 and 21.3 < steps_integ < 21.5
    print(f"[2-Loop RG] xi_asymp(8)/xi_asymp(2.3) = {r_asymp:.4e} ({steps_asymp:.2f} steps), integrated = {r_integ:.4e} ({steps_integ:.2f} steps)")

    for b_start in (8.0, 5.0, 2.3):
        b_next = float(brentq(lambda b_lo: _xi_2loop_integrated_ratio(b_start, b_lo) - 2.0, 0.5, b_start - 1.0e-4))
        print(f"  Single b=2 step from beta={b_start:3.1f} -> beta'={b_next:.4f} (contrasted with naive 2D beta/4={b_start/4.0:.4f})")

    # 4. Exact 2D single-plane 4-plaquette semigroup identity K_HK(beta)^{*4} = K_HK(beta/4)
    # Note: holds strictly for a 2D planar 2x2 chain; in 4D, tree-level b^{d-2} = 4 cancels 1/4.
    n = np.arange(1, 200, dtype=np.float64)
    th = np.linspace(0.05, math.pi - 0.05, 50)
    beta_test = 8.0
    # Convolution on SU(2): (K1 * K2)_hat(j) = c1(j) * c2(j) / (2j+1) where K = sum (2j+1) e^{-2j(j+1)/beta} chi_j
    w_single = np.exp(-(n * n - 1.0) / (2.0 * beta_test))
    w_conv4 = w_single ** 4
    w_quarter = np.exp(-(n * n - 1.0) / (2.0 * (beta_test / 4.0)))
    max_coeff_err = float(np.max(np.abs(w_conv4 - w_quarter)))
    K_conv4 = np.sum((n[:, None] * w_conv4[:, None]) * (np.sin(n[:, None] * th[None, :]) / np.sin(th[None, :])), axis=0)
    K_quarter = np.sum((n[:, None] * w_quarter[:, None]) * (np.sin(n[:, None] * th[None, :]) / np.sin(th[None, :])), axis=0)
    max_pt_err = float(np.max(np.abs(K_conv4 - K_quarter) / np.abs(K_quarter)))
    assert max_coeff_err < 1.0e-15 and max_pt_err < 1.0e-13
    print(f"[2D Planar Semigroup Identity] K_HK(8)^(*4) == K_HK(2): max rel pointwise err = {max_pt_err:.2e} (2D planar only; NOT 4D RG flow)")


if __name__ == "__main__":
    main()
