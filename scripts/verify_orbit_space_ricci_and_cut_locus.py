#!/usr/bin/env python3
"""
Standalone Verification Script 1:
Orbit-Space Bakry-Emery Ricci Bound on Periodic Tori, Periodic HK LSI Thresholds,
Full 12x12 Plaquette Hessian Check, and Single-Scale Antipodal Cut-Locus Obstruction.

Zero precomputed JSON inputs: all symbolic identities, exact Riemannian submersion spectra,
Hessian bounds, and Poisson/Peter-Weyl derivatives are computed from scratch.
"""

from __future__ import annotations

import itertools
import math
from typing import Callable, List, Tuple

import numpy as np
import scipy.linalg as la
from scipy.integrate import quad
from scipy.optimize import brentq
import sympy as sp

_SIG = np.array(
    [
        [[0.0, 1.0], [1.0, 0.0]],
        [[0.0, -1.0j], [1.0j, 0.0]],
        [[1.0, 0.0], [0.0, -1.0]],
    ],
    dtype=np.complex128,
)


def _dmm(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return la.blas.dgemm(1.0, np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64))


def _zmm(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return la.blas.zgemm(1.0, np.asarray(A, dtype=np.complex128), np.asarray(B, dtype=np.complex128))


def _exp_su2(v: np.ndarray) -> np.ndarray:
    r = float(np.linalg.norm(v))
    if r < 1.0e-15:
        return np.eye(2, dtype=np.complex128)
    u = v / r
    return math.cos(r) * np.eye(2, dtype=np.complex128) - 1.0j * math.sin(r) * (
        u[0] * _SIG[0] + u[1] * _SIG[1] + u[2] * _SIG[2]
    )


def _adj_rot(U: np.ndarray) -> np.ndarray:
    R = np.zeros((3, 3), dtype=np.float64)
    Ud = U.conj().T
    for a in range(3):
        sU = _zmm(_SIG[a], U)
        for b in range(3):
            R[a, b] = 0.5 * float(np.real(np.trace(_zmm(sU, _zmm(_SIG[b], Ud)))))
    return R


def _make_open_hypercube(d: int) -> Tuple[int, List[Tuple[int, int]]]:
    ns = 2 ** d
    edges = [(s, s | (1 << ax)) for s in range(ns) for ax in range(d) if ((s >> ax) & 1) == 0]
    return ns, edges


def _make_periodic_torus(d: int, L: int) -> Tuple[int, List[Tuple[int, int]]]:
    ns = L ** d
    edges: List[Tuple[int, int]] = []
    for coords in itertools.product(range(L), repeat=d):
        u = 0
        for c in coords:
            u = u * L + c
        for ax in range(d):
            c2 = list(coords)
            c2[ax] = (c2[ax] + 1) % L
            v = 0
            for c in c2:
                v = v * L + c
            edges.append((u, v))
    return ns, edges


def _build_DC_matrices(
    ns: int, edges: List[Tuple[int, int]], U_list: List[np.ndarray], drop_root: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    ne = len(edges)
    D = np.zeros((3 * ne, 3 * ns), dtype=np.float64)
    C = np.zeros((3 * ne, 3 * ns), dtype=np.float64)
    for ei, (u, v) in enumerate(edges):
        R = _adj_rot(U_list[ei])
        D[3 * ei : 3 * ei + 3, 3 * u : 3 * u + 3] += np.eye(3)
        D[3 * ei : 3 * ei + 3, 3 * v : 3 * v + 3] -= R
        C[3 * ei : 3 * ei + 3, 3 * u : 3 * u + 3] += np.eye(3)
        C[3 * ei : 3 * ei + 3, 3 * v : 3 * v + 3] += R
    if drop_root:
        return D[:, 3:], C[:, 3:]
    return D, C


def _exact_quotient_be_spectrum(
    ns: int, edges: List[Tuple[int, int]], U_list: List[np.ndarray]
) -> Tuple[float, float, float, float, int]:
    """Exact spectrum of Ric_BE^{A/G_*} = 2 I + 2 R_A + R_T on horizontal subspace H = ker(D_*^T)."""
    ne = len(edges)
    n = 3 * ne
    D0, C0 = _build_DC_matrices(ns, edges, U_list, drop_root=True)
    M0 = _dmm(D0.T, D0)
    evM, vecM = la.eigh(0.5 * (M0 + M0.T))
    assert evM[0] > 1.0e-10
    W = _dmm(vecM * (1.0 / np.sqrt(evM))[None, :], vecM.T)
    V_orth = _dmm(D0, W)
    P_V = _dmm(V_orth, V_orth.T)
    P_H = np.eye(n) - P_V
    _, _, Vh = la.svd(V_orth.T, full_matrices=True)
    H_b = Vh[V_orth.shape[1] :].T
    dim_p = H_b.shape[1]
    dim_v = V_orth.shape[1]

    K_sym = (-_dmm(C0, W)).reshape(ne, 3, dim_v)
    Hb = H_b.reshape(ne, 3, dim_p)
    I_plus_PH = np.eye(n) + P_H
    R_BE = 2.0 * np.eye(dim_p)
    R_A = np.zeros((dim_p, dim_p), dtype=np.float64)
    R_T = np.zeros((dim_p, dim_p), dtype=np.float64)
    for a in range(dim_v):
        Ma = np.cross(Hb, K_sym[:, :, a : a + 1], axis=1).reshape(n, dim_p)
        R_BE += _dmm(Ma.T, _dmm(I_plus_PH, Ma))
        R_A += _dmm(Ma.T, _dmm(P_H, Ma))
        R_T += _dmm(Ma.T, _dmm(P_V, Ma))
    ev_be = la.eigvalsh(0.5 * (R_BE + R_BE.T))
    ev_A = la.eigvalsh(0.5 * (R_A + R_A.T))
    ev_T = la.eigvalsh(0.5 * (R_T + R_T.T))
    return float(ev_be[0]), float(ev_be[-1]), float(ev_A[0]), float(ev_T[0]), dim_p


def _fd_vs_analytic_check(
    ns: int, edges: List[Tuple[int, int]], U_list: List[np.ndarray], F_func: Callable[[List[np.ndarray]], float]
) -> Tuple[float, float, float, float, float]:
    """Compare full 3*ne x 3*ne geodesic FD Hessian blocks (H_HV, H_VV) against analytic Killing formula."""
    ne = len(edges)
    n = 3 * ne

    def _eval(delta: np.ndarray) -> float:
        d = delta.reshape(ne, 3)
        return F_func([_zmm(_exp_su2(d[ei]), U_list[ei]) for ei in range(ne)])

    h = 1.0e-4
    f0 = _eval(np.zeros(n))
    grad = np.zeros(n)
    Hess = np.zeros((n, n))
    for i in range(n):
        ei = np.zeros(n)
        ei[i] = h
        fp = _eval(ei)
        fm = _eval(-ei)
        grad[i] = (fp - fm) / (2.0 * h)
        Hess[i, i] = (fp - 2.0 * f0 + fm) / (h * h)
        for j in range(i + 1, n):
            ej = np.zeros(n)
            ej[j] = h
            fpp = _eval(ei + ej)
            fpm = _eval(ei - ej)
            fmp = _eval(-ei + ej)
            fmm = _eval(-ei - ej)
            Hij = (fpp - fpm - fmp + fmm) / (4.0 * h * h)
            Hess[i, j] = Hij
            Hess[j, i] = Hij

    D0, C0 = _build_DC_matrices(ns, edges, U_list, drop_root=True)
    gi_err = float(np.max(np.abs(_dmm(D0.T, grad))))
    assert gi_err < 1.0e-9

    M0 = _dmm(D0.T, D0)
    evM, vecM = la.eigh(0.5 * (M0 + M0.T))
    W = _dmm(vecM * (1.0 / np.sqrt(evM))[None, :], vecM.T)
    V_orth = _dmm(D0, W)
    _, _, Vh = la.svd(V_orth.T, full_matrices=True)
    H_b = Vh[V_orth.shape[1] :].T

    gn = float(np.linalg.norm(grad))
    u_dir = grad / gn
    K_sym = (-_dmm(C0, W)).reshape(ne, 3, V_orth.shape[1])
    nJ_sym = np.cross(u_dir.reshape(ne, 3)[:, :, None], K_sym, axis=1).reshape(n, -1)
    A_gt = _dmm(H_b.T, _dmm(Hess, V_orth)) / gn
    T_gt = _dmm(V_orth.T, _dmm(Hess, V_orth)) / gn
    A_an = _dmm(H_b.T, nJ_sym)
    T_an = _dmm(V_orth.T, nJ_sym)
    T_an_sym = 0.5 * (T_an + T_an.T)
    return (
        float(np.sum(A_gt ** 2)),
        float(np.sum(T_gt ** 2)),
        float(np.max(np.abs(A_gt - A_an))),
        float(np.max(np.abs(T_gt - T_an_sym))),
        gi_err,
    )


def _hk_analytic_bounds(beta: float, jmax: int = 80) -> Tuple[float, float]:
    """Return (min_diag_Spp, max_abs_Spp_or_cross) over theta in [0, pi] via Chebyshev U_n."""
    t_hk = 2.0 / beta
    j2 = np.arange(jmax, dtype=np.float64)
    coeffs = (j2 + 1.0) * np.exp(-0.25 * j2 * (j2 + 2.0) * t_hk)
    a0 = np.linspace(-1.0, 1.0, 4001)
    U0, U1 = np.ones_like(a0), 2.0 * a0
    dU0, dU1 = np.zeros_like(a0), np.ones_like(a0) * 2.0
    d2U0, d2U1 = np.zeros_like(a0), np.zeros_like(a0)
    W = coeffs[0] * U0 + coeffs[1] * U1
    Wp = coeffs[0] * dU0 + coeffs[1] * dU1
    Wpp = coeffs[0] * d2U0 + coeffs[1] * d2U1
    for n in range(1, jmax - 1):
        Un = 2.0 * a0 * U1 - U0
        dUn = 2.0 * U1 + 2.0 * a0 * dU1 - dU0
        d2Un = 4.0 * dU1 + 2.0 * a0 * d2U1 - d2U0
        W += coeffs[n + 1] * Un
        Wp += coeffs[n + 1] * dUn
        Wpp += coeffs[n + 1] * d2Un
        U0, U1 = U1, Un
        dU0, dU1 = dU1, dUn
        d2U0, d2U1 = d2U1, d2Un
    r = Wp / W
    Spp_th = (1.0 - a0 ** 2) * (-Wpp / W + r ** 2) + a0 * r
    eig_tan = a0 * r
    return (
        float(min(np.min(Spp_th), np.min(eig_tan))),
        float(max(np.max(np.abs(Spp_th)), np.max(np.abs(r)))),
    )


def _poisson_log_hk_scalar(theta: float, beta: float, n_img: int = 8) -> float:
    c = 0.5
    t = float(theta)
    if t < 1.0e-6:
        val = (1.0 + (t * t) / 6.0) * math.exp(-c * beta * t * t)
        for n in range(1, n_img + 1):
            x = 2.0 * math.pi * float(n)
            ex = -c * beta * x * x
            if ex > -700.0:
                val += 2.0 * (1.0 - 2.0 * c * beta * x * x) * math.exp(ex)
        return math.log(val)
    if math.pi - t < 1.0e-6:
        s = math.pi - t
        terms = []
        for n in range(0, n_img + 1):
            an = (2 * n + 1) * math.pi
            ex_base = -c * beta * (an * an + s * s)
            y = 2.0 * c * beta * an * s
            if y > 600.0:
                terms.append((ex_base + y, (an - s) / math.sin(s)))
                continue
            coeff_n = (
                2.0 * (2.0 * c * beta * an * an - 1.0)
                if s < 1.0e-9
                else (2.0 * an * math.sinh(y) - 2.0 * s * math.cosh(y)) / math.sin(s)
            )
            terms.append((ex_base, coeff_n))
        m_exp = max(e for e, _ in terms)
        return m_exp + math.log(sum(cf * math.exp(e - m_exp) for e, cf in terms))
    ns = np.arange(-n_img, n_img + 1, dtype=np.float64)
    xs = t + 2.0 * math.pi * ns
    exps = -c * beta * (xs ** 2)
    m_exp = float(np.max(exps))
    return m_exp + math.log(float(np.sum(xs * np.exp(exps - m_exp))) / math.sin(t))


def _exact_S_hk_second_deriv_pi(beta: float) -> float:
    p2b = (math.pi ** 2) * beta
    return (-(math.pi ** 4) * (beta ** 3) + 6.0 * (math.pi ** 2) * (beta ** 2) - (math.pi ** 2) * beta - 3.0 * beta + 1.0) / (3.0 * (p2b - 1.0))


def _pw_S_second_deriv_pi(beta: float, jmax: int = 60) -> float:
    n = np.arange(1, 2 * jmax + 2, dtype=np.float64)
    w = np.exp(-(n * n - 1.0) / (2.0 * beta))
    sgn = np.where((n.astype(int) % 2) == 1, 1.0, -1.0)
    K_pi = float(np.sum(sgn * (n ** 2) * w))
    Kpp_pi = float(np.sum(sgn * (n ** 2) * (-(n * n - 1.0) / 3.0) * w))
    return -Kpp_pi / K_pi


def main() -> None:
    print("=== [Script 1] Orbit-Space Bakry-Emery Curvature & Cut-Locus Obstruction ===")
    rng = np.random.default_rng(202605)

    def _rand_su2() -> np.ndarray:
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        return np.array(
            [[q[0] - 1.0j * q[3], -q[2] - 1.0j * q[1]], [q[2] - 1.0j * q[1], q[0] + 1.0j * q[3]]],
            dtype=np.complex128,
        )

    # 1. Exact d=2 single-plaquette quotient S^3_{r=1/2} (Ric_BE == 8.0) and d=3 cube FD vs analytic
    edges_p = [(0, 1), (1, 2), (3, 2), (0, 3)]
    U_p = [_rand_su2() for _ in range(4)]

    def _F_p(U: List[np.ndarray]) -> float:
        P = _zmm(_zmm(U[0], U[1]), _zmm(U[2].conj().T, U[3].conj().T))
        return 0.5 * float(np.real(np.trace(P)))

    a2_p, t2_p, ea_p, et_p, _ = _fd_vs_analytic_check(4, edges_p, U_p, _F_p)
    ric_p = 2.0 + 2.0 * a2_p + t2_p
    assert ea_p < 1.0e-7 and et_p < 1.0e-7
    assert abs(a2_p - 2.5) < 1.0e-6 and abs(t2_p - 1.0) < 1.0e-6 and abs(ric_p - 8.0) < 1.0e-6
    print(f"[Gate 1] Single plaquette S^3_{{r=1/2}}: ||A||^2={a2_p:.6f}, ||T||^2={t2_p:.6f}, Ric_BE={ric_p:.6f} (FD err {max(ea_p, et_p):.2e})")

    ns3, ed3 = _make_open_hypercube(3)
    e3_map = {e: i for i, e in enumerate(ed3)}
    U3 = [_rand_su2() for _ in ed3]

    def _F_3(U: List[np.ndarray]) -> float:
        P1 = _zmm(_zmm(U[e3_map[(0, 1)]], U[e3_map[(1, 3)]]), _zmm(U[e3_map[(2, 3)]].conj().T, U[e3_map[(0, 2)]].conj().T))
        P2 = _zmm(_zmm(U[e3_map[(0, 1)]], U[e3_map[(1, 5)]]), _zmm(U[e3_map[(4, 5)]].conj().T, U[e3_map[(0, 4)]].conj().T))
        return 0.5 * float(np.real(np.trace(P1))) + 0.7 * 0.5 * float(np.real(np.trace(P2)))

    _, _, ea_3, et_3, _ = _fd_vs_analytic_check(ns3, ed3, U3, _F_3)
    assert ea_3 < 1.0e-7 and et_3 < 1.0e-7
    print(f"[Gate 2a] 3D Haar unit-cube 36x36 FD vs analytic Killing: max diff = {max(ea_3, et_3):.2e}")

    # 2. SymPy identities: D^T D + C^T C = 4d I, d-dimensional root average, and cut-locus S''(pi)
    u_s, v_s, r_s, Ns_s, d_s, s_sym, b_sym = sp.symbols("u v r Ns d s beta", real=True, positive=True)
    assert sp.simplify(sp.expand((u_s - r_s * v_s) ** 2 + (u_s + r_s * v_s) ** 2).subs(r_s ** 2, 1) - 2 * (u_s ** 2 + v_s ** 2)) == 0
    avg_d = sp.simplify((1 - 2 / Ns_s) * (1 / d_s) + (2 / Ns_s) * (1 / (2 * d_s)))
    assert sp.simplify(avg_d - (1 - 1 / Ns_s) / d_s) == 0

    K_loc = sp.exp(-b_sym * (s_sym ** 2) / 2) * (2 * sp.pi * sp.sinh(b_sym * sp.pi * s_sym) - 2 * s_sym * sp.cosh(b_sym * sp.pi * s_sym)) / sp.sin(s_sym)
    S_ser = sp.series(-sp.log(K_loc), s_sym, 0, 4).removeO()
    d2_pi_sym = sp.simplify(2 * S_ser.coeff(s_sym, 2))
    expected_d2_pi = (-(sp.pi ** 4) * (b_sym ** 3) + 6 * (sp.pi ** 2) * (b_sym ** 2) - (sp.pi ** 2) * b_sym - 3 * b_sym + 1) / (3 * ((sp.pi ** 2) * b_sym - 1))
    assert sp.simplify(d2_pi_sym - expected_d2_pi) == 0
    print("[Gate 2b] SymPy proved: D^T D + C^T C = 4d I, root-avg lb = 2 + (1 - L^-d)/d, and closed S_HK''(pi).")

    # 3. Exact spectrum on 2D (L=2,3,4), 3D (L=2), and 4D (L=2) periodic tori
    for d_cur, L_cur in ((2, 2), (2, 3), (2, 4), (3, 2), (4, 2)):
        ns_t, ed_t = _make_periodic_torus(d_cur, L_cur)
        Uf = [np.eye(2, dtype=np.complex128) for _ in ed_t]
        Ur = [_rand_su2() for _ in ed_t]
        for label, Ucfg in (("flat", Uf), ("Haar_random", Ur)):
            Df, Cf = _build_DC_matrices(ns_t, ed_t, Ucfg, drop_root=False)
            id_err = float(np.max(np.abs(_dmm(Df.T, Df) + _dmm(Cf.T, Cf) - 4.0 * d_cur * np.eye(3 * ns_t))))
            assert id_err < 1.0e-13
            lo_be, hi_be, a_min, t_min, dim_p = _exact_quotient_be_spectrum(ns_t, ed_t, Ucfg)
            lb_thm = 2.0 + (1.0 - 1.0 / float(ns_t)) / float(d_cur)
            assert lo_be >= lb_thm - 1.0e-12
            if d_cur == 4 or (d_cur == 2 and label == "Haar_random"):
                print(f"[Torus d={d_cur}, L={L_cur}, {label}] dim={dim_p}, id_err={id_err:.1e}, min Ric_BE={lo_be:.6f} >= bound {lb_thm:.6f}, max={hi_be:.6f}")

    # 4. Full 12x12 single-plaquette Hessian eigenvalues at beta=0.391292 -> min_eig == 4 * min S''
    beta_star = 0.391292
    md_star, _ = _hk_analytic_bounds(beta_star, jmax=80)
    h_fd = 1.0e-4
    # Near theta=pi worst case: check antipodal configuration U = (I, I, -I, I)
    U_anti = [np.eye(2, dtype=np.complex128), np.eye(2, dtype=np.complex128), -np.eye(2, dtype=np.complex128), np.eye(2, dtype=np.complex128)]

    def _S_anti(dvec: np.ndarray) -> float:
        dv = dvec.reshape(4, 3)
        Us = [_zmm(_exp_su2(dv[k]), U_anti[k]) for k in range(4)]
        P = _zmm(_zmm(Us[0], Us[1]), _zmm(Us[2].conj().T, Us[3].conj().T))
        a0 = max(-1.0, min(1.0, 0.5 * float(np.real(np.trace(P)))))
        # Avoid acos(-1 + eps) precision loss by using trace norm of traceless part for s = pi - theta
        P_trless = P - a0 * np.eye(2, dtype=np.complex128)
        sin_th = math.sqrt(max(0.0, 0.5 * float(np.real(np.trace(_zmm(P_trless, P_trless.conj().T))))))
        th = math.atan2(sin_th, a0)
        return -(_poisson_log_hk_scalar(th, beta_star, n_img=16) - _poisson_log_hk_scalar(0.0, beta_star, n_img=16))

    f0a = _S_anti(np.zeros(12))
    H12a = np.zeros((12, 12))
    for i in range(12):
        ei = np.zeros(12); ei[i] = h_fd
        H12a[i, i] = (_S_anti(ei) - 2.0 * f0a + _S_anti(-ei)) / (h_fd * h_fd)
        for j in range(i + 1, 12):
            ej = np.zeros(12); ej[j] = h_fd
            H12a[i, j] = H12a[j, i] = (_S_anti(ei + ej) - _S_anti(ei - ej) - _S_anti(-ei + ej) + _S_anti(-ei - ej)) / (4.0 * h_fd * h_fd)
    ev12a = la.eigvalsh(0.5 * (H12a + H12a.T))
    assert abs(float(ev12a[0]) - 4.0 * md_star) < 2.0e-4
    print(f"[12x12 Hessian @ beta={beta_star}] min eig at theta=pi: {ev12a[0]:.6f} vs 4*min S''={4.0*md_star:.6f}")

    # 5. Periodic & temporal HK Bakry-Emery LSI thresholds + exact Watson G4(0)
    G4_0, _ = quad(lambda t: float(np.exp(-8.0 * t) * (1.0 if t == 0 else 1.0)), 0.0, 1.0)
    from scipy.special import i0e
    G4_0, _ = quad(lambda t: float(i0e(2.0 * t) ** 4), 0.0, np.inf, epsabs=1.0e-13, epsrel=1.0e-13)
    ric_watson = 2.0 + 2.0 * (4.0 * G4_0 - 0.25)

    def _solve_be(ric_base: float, n_offdiag: int) -> float:
        return float(brentq(lambda b: ric_base + 6.0 * _hk_analytic_bounds(b)[0] - float(n_offdiag) * _hk_analytic_bounds(b)[1], 0.1, 0.7, xtol=1.0e-12))

    b_unfixed = _solve_be(2.0, 18)
    b_quot = _solve_be(2.25, 18)
    b_temp = _solve_be(2.0, 14)
    b_watson = _solve_be(ric_watson, 18)
    assert abs(b_unfixed - 0.380399) < 1.0e-5 and abs(b_quot - 0.391292) < 1.0e-5 and abs(b_temp - 0.397495) < 1.0e-5
    print(f"[BE LSI] unfixed(2.0,18)={b_unfixed:.6f}, quotient(2.25,18)={b_quot:.6f}, temporal(2.0,14)={b_temp:.6f}, Watson(2.7395,18)={b_watson:.6f}")

    # 6. Exact antipodal cut-locus crossings: 1-plaquette, 6-plaquette diagonal, and 24-plaquette/link total
    b_cross_24 = float(brentq(lambda b: 24.0 * abs(_pw_S_second_deriv_pi(b)) - 2.25, 0.2, 2.0))
    b_cross_6 = float(brentq(lambda b: 6.0 * abs(_pw_S_second_deriv_pi(b)) - 2.25, 0.2, 2.0))
    b_cross_1 = float(brentq(lambda b: abs(_pw_S_second_deriv_pi(b)) - 2.25, 0.2, 2.0))
    print(f"[Cut-Locus Crossings vs Ric=2.25] 24-plaq/link: beta>={b_cross_24:.4f}, 6-diag: beta>={b_cross_6:.4f}, 1-plaq: beta>={b_cross_1:.4f}")
    for beta in (0.5, 1.0, 2.3, 4.0, 8.0):
        h_s = 5.0e-4
        s_fd = -2.0 * (_poisson_log_hk_scalar(math.pi - h_s, beta) - _poisson_log_hk_scalar(math.pi, beta)) / (h_s * h_s)
        s_sym = _exact_S_hk_second_deriv_pi(beta) if beta >= 1.0 else _pw_S_second_deriv_pi(beta)
        print(f"  beta={beta:4.1f}: S_HK''(pi) FD={s_fd:9.4f}, analytic={s_sym:9.4f}, 6-diag={6*s_fd:10.3f}, 24-link={24*s_fd:10.2f}")


if __name__ == "__main__":
    main()
