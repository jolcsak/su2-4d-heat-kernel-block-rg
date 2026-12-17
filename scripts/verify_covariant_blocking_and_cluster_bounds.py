#!/usr/bin/env python3
"""
Standalone Verification Script 4:
Uniform-Background 4D Covariant 8-Staple Blocking Stability, L=4 Schur Mixing Ratio eta_OR,
Exact 4D Plaquette Graph (Delta = 20), and Connected-Animal Cluster Threshold Comparison.

Scope Note:
- Stability radii (Q_l vs Q_s) are proved here ONLY on uniform Abelianized chromomagnetic
  backgrounds. Extending positivity to general inhomogeneous fields requires the standard
  small-field / large-field decomposition, which remains open in the intermediate window.
- Cluster-expansion thresholds are computed transparently for BOTH single-plaquette monomer
  bounds (KP, Dobrushin, Shearer) and connected plaquette animals of arbitrary size |gamma| >= 1.
"""

from __future__ import annotations

import itertools
import math
from typing import Dict, List, Set, Tuple

import numpy as np
import scipy.linalg as la
from scipy.optimize import brentq, minimize_scalar
import sympy as sp

RADIUS_LUSCHER = 1.0 / 30.0
_SIGMAS = np.array(
    [
        [[0.0, 1.0], [1.0, 0.0]],
        [[0.0, -1.0j], [1.0j, 0.0]],
        [[1.0, 0.0], [0.0, -1.0]],
    ],
    dtype=np.complex128,
)


def _zmm(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return la.blas.zgemm(1.0, np.asarray(A, dtype=np.complex128), np.asarray(B, dtype=np.complex128))


def _exp_s3(ang: float) -> np.ndarray:
    return math.cos(ang) * np.eye(2, dtype=np.complex128) - 1.0j * math.sin(ang) * _SIGMAS[2]


def _exact_plaq_H4_charged(a1: float, a2: float, a3: float, a4: float) -> np.ndarray:
    E0 = [_exp_s3(a1), _exp_s3(a2), _exp_s3(-a3), _exp_s3(-a4)]
    P0 = _zmm(_zmm(E0[0], E0[1]), _zmm(E0[2], E0[3]))
    cos_phi = 0.5 * float(np.real(np.trace(P0)))
    ins = [
        (-1.0j * _SIGMAS[0], -1.0j * _SIGMAS[1]),
        (-1.0j * _SIGMAS[0], -1.0j * _SIGMAS[1]),
        (+1.0j * _SIGMAS[0], +1.0j * _SIGMAS[1]),
        (+1.0j * _SIGMAS[0], +1.0j * _SIGMAS[1]),
    ]

    def _prod2(k: int, opk: np.ndarray, l: int, opl: np.ndarray) -> np.ndarray:
        ops = [None, None, None, None]
        ops[k], ops[l] = opk, opl
        M = E0[0]
        if ops[0] is not None:
            M = _zmm(M, ops[0])
        M = _zmm(M, E0[1])
        if ops[1] is not None:
            M = _zmm(M, ops[1])
        if ops[2] is not None:
            M = _zmm(M, ops[2])
        M = _zmm(M, E0[2])
        if ops[3] is not None:
            M = _zmm(M, ops[3])
        return _zmm(M, E0[3])

    H4 = np.zeros((4, 4), dtype=np.complex128)
    for k in range(4):
        H4[k, k] = cos_phi
    for k in range(4):
        for l in range(k + 1, 4):
            R_kl = -0.5 * float(np.real(np.trace(_prod2(k, ins[k][0], l, ins[l][0]))))
            I_kl = -0.5 * float(np.real(np.trace(_prod2(k, ins[k][1], l, ins[l][0]))))
            H4[k, l] = R_kl + 1.0j * I_kl
            H4[l, k] = R_kl - 1.0j * I_kl
    return H4


def _build_4d_transverse_bloch_hessian(
    L: int, q_flux: int, k2_c: float = 0.0, k3_c: float = 0.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    B_flux = 2.0 * math.pi * float(q_flux) / float(L * L)
    norm_def = 2.0 * math.sin(0.5 * B_flux)
    alpha = np.zeros((2, L, L), dtype=np.float64)
    for x0 in range(L):
        for x1 in range(L):
            alpha[1, x0, x1] = B_flux * float(x0)
            if x0 == L - 1:
                alpha[0, x0, x1] = -float(L) * B_flux * float(x1)

    n2d = 4 * L * L
    dim = 4 * n2d
    H_tot = np.zeros((dim, dim), dtype=np.complex128)
    D_tot = np.zeros((dim, 4 * L * L), dtype=np.complex128)

    def _idx2d(x0: int, x1: int, mu: int) -> int:
        return ((x0 % L) * L + (x1 % L)) * 4 + mu

    def _sidx2d(x0: int, x1: int) -> int:
        return (x0 % L) * L + (x1 % L)

    aliases = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for ai, (a2, a3) in enumerate(aliases):
        k2, k3 = k2_c + math.pi * float(a2), k3_c + math.pi * float(a3)
        off, soff = ai * n2d, ai * (L * L)
        H_blk = np.zeros((n2d, n2d), dtype=np.complex128)
        D_blk = np.zeros((n2d, L * L), dtype=np.complex128)
        for x0 in range(L):
            for x1 in range(L):
                H4 = _exact_plaq_H4_charged(alpha[0, x0, x1], alpha[1, (x0 + 1) % L, x1], alpha[0, x0, (x1 + 1) % L], alpha[1, x0, x1])
                ids = [_idx2d(x0, x1, 0), _idx2d(x0 + 1, x1, 1), _idx2d(x0, x1 + 1, 0), _idx2d(x0, x1, 1)]
                for r in range(4):
                    for c in range(4):
                        H_blk[ids[r], ids[c]] += H4[r, c]
                for mu_p in (0, 1):
                    am = alpha[mu_p, x0, x1]
                    H4t = _exact_plaq_H4_charged(am, 0.0, am, 0.0)
                    for nu_p, knu in ((2, k2), (3, k3)):
                        ph = [1.0, 1.0, np.exp(1.0j * knu), 1.0]
                        ids_t = [_idx2d(x0, x1, mu_p), _idx2d(x0 + (1 if mu_p == 0 else 0), x1 + (1 if mu_p == 1 else 0), nu_p), _idx2d(x0, x1, mu_p), _idx2d(x0, x1, nu_p)]
                        for r in range(4):
                            for c in range(4):
                                H_blk[ids_t[r], ids_t[c]] += np.conj(ph[r]) * H4t[r, c] * ph[c]
                H4_23 = _exact_plaq_H4_charged(0.0, 0.0, 0.0, 0.0)
                ph23 = [1.0, np.exp(1.0j * k2), np.exp(1.0j * k3), 1.0]
                ids23 = [_idx2d(x0, x1, 2), _idx2d(x0, x1, 3), _idx2d(x0, x1, 2), _idx2d(x0, x1, 3)]
                for r in range(4):
                    for c in range(4):
                        H_blk[ids23[r], ids23[c]] += np.conj(ph23[r]) * H4_23[r, c] * ph23[c]
                s0 = _sidx2d(x0, x1)
                for mu in range(4):
                    row = _idx2d(x0, x1, mu)
                    if mu == 0:
                        D_blk[row, s0] += np.exp(-2.0j * alpha[0, x0, x1])
                        D_blk[row, _sidx2d(x0 + 1, x1)] -= 1.0
                    elif mu == 1:
                        D_blk[row, s0] += np.exp(-2.0j * alpha[1, x0, x1])
                        D_blk[row, _sidx2d(x0, x1 + 1)] -= 1.0
                    elif mu == 2:
                        D_blk[row, s0] += 1.0 - np.exp(1.0j * k2)
                    else:
                        D_blk[row, s0] += 1.0 - np.exp(1.0j * k3)
        H_tot[off : off + n2d, off : off + n2d] = 0.5 * (H_blk + H_blk.conj().T)
        D_tot[off : off + n2d, soff : soff + L * L] = D_blk

    Lc = L // 2
    n_coarse = 4 * Lc * Lc
    Ql_cov = np.zeros((n_coarse, dim), dtype=np.complex128)
    Qs_cov = np.zeros((n_coarse, dim), dtype=np.complex128)

    def _add_path(Qmat: np.ndarray, crow: int, x0_s: int, x1_s: int, steps: List[Tuple[int, int]], weight: float) -> None:
        cur = [x0_s, x1_s, 0, 0]
        rec: List[Tuple[int, int, List[int]]] = []
        for sgn, ax in steps:
            if sgn == +1:
                rec.append((+1, ax, cur.copy()))
                cur[ax] = (cur[ax] + 1) % L if ax < 2 else (cur[ax] + 1)
            else:
                cur[ax] = (cur[ax] - 1) % L if ax < 2 else (cur[ax] - 1)
                rec.append((-1, ax, cur.copy()))
        rem_phase = 0.0
        for sgn, ax, st in reversed(rec):
            ang = float(alpha[ax, st[0], st[1]]) if ax < 2 else 0.0
            if sgn == +1:
                ph_rem = np.exp(-2.0j * rem_phase)
                for ai, (a2, a3) in enumerate(aliases):
                    k2, k3 = k2_c + math.pi * float(a2), k3_c + math.pi * float(a3)
                    Qmat[crow, ai * n2d + _idx2d(st[0], st[1], ax)] += weight * ph_rem * np.exp(1.0j * (k2 * st[2] + k3 * st[3])) * 0.5
                rem_phase += ang
            else:
                rem_phase -= ang
                ph_rem = np.exp(-2.0j * rem_phase)
                for ai, (a2, a3) in enumerate(aliases):
                    k2, k3 = k2_c + math.pi * float(a2), k3_c + math.pi * float(a3)
                    Qmat[crow, ai * n2d + _idx2d(st[0], st[1], ax)] -= weight * ph_rem * np.exp(1.0j * (k2 * st[2] + k3 * st[3])) * 0.5

    crow = 0
    for mu in range(4):
        tr_axes = [d for d in range(4) if d != mu]
        for y0 in range(Lc):
            for y1 in range(Lc):
                _add_path(Ql_cov, crow, 2 * y0, 2 * y1, [(+1, mu), (+1, mu)], 0.5)
                for tz in range(8):
                    z_bits = [(tz >> 2) & 1, (tz >> 1) & 1, tz & 1]
                    st_out = [(+1, ax) for ax, bv in zip(tr_axes, z_bits) if bv == 1]
                    st_back = [(-1, ax) for ax, bv in reversed(list(zip(tr_axes, z_bits))) if bv == 1]
                    _add_path(Qs_cov, crow, 2 * y0, 2 * y1, st_out + [(+1, mu), (+1, mu)] + st_back, 1.0 / 16.0)
                crow += 1
    return H_tot, D_tot, Ql_cov, Qs_cov, norm_def


def _build_4d_plaq_link_adj_and_cliques(L: int) -> Tuple[List[List[int]], List[List[int]]]:
    pairs = [(mu, nu) for mu in range(4) for nu in range(mu + 1, 4)]
    link_to_p: Dict[Tuple[Tuple[int, int, int, int], int], List[int]] = {}
    p_links: List[List[Tuple[Tuple[int, int, int, int], int]]] = []
    for x0, x1, x2, x3 in itertools.product(range(L), repeat=4):
        p0 = (x0, x1, x2, x3)
        for mu, nu in pairs:
            pid = len(p_links)
            p1 = list(p0); p1[mu] = (p1[mu] + 1) % L
            p2 = list(p0); p2[nu] = (p2[nu] + 1) % L
            ls = [(p0, mu), (tuple(p1), nu), (tuple(p2), mu), (p0, nu)]
            p_links.append(ls)
            for lk in ls:
                link_to_p.setdefault(lk, []).append(pid)
    adj = [sorted({q for lk in ls for q in link_to_p[lk] if q != pid}) for pid, ls in enumerate(p_links)]
    p0_cliques = [[q for q in link_to_p[lk] if q != 0] for lk in p_links[0]]
    return adj, p0_cliques


def _poisson_log_hk_scalar(theta: float, beta: float, n_img: int = 6) -> float:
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
            else:
                cf = 2.0 * (2.0 * c * beta * an * an - 1.0) if s < 1.0e-9 else (2.0 * an * math.sinh(y) - 2.0 * s * math.cosh(y)) / math.sin(s)
                terms.append((ex_base, cf))
        m_exp = max(e for e, _ in terms)
        return m_exp + math.log(sum(cf * math.exp(e - m_exp) for e, cf in terms))
    ns = np.arange(-n_img, n_img + 1, dtype=np.float64)
    xs = t + 2.0 * math.pi * ns
    exps = -c * beta * (xs ** 2)
    m_exp = float(np.max(exps))
    return m_exp + math.log(float(np.sum(xs * np.exp(exps - m_exp))) / math.sin(t))


def _hk_tail_prob(eps: float, beta_eff: float, quad_pts: int = 240) -> float:
    th_eps = 2.0 * math.asin(0.5 * eps)
    nodes, weights = np.polynomial.legendre.leggauss(quad_pts)

    def _log_int(a: float, b: float) -> float:
        th_q = 0.5 * (b - a) * nodes + 0.5 * (b + a)
        jac = 0.5 * (b - a)
        log_k = np.fromiter((_poisson_log_hk_scalar(float(t), beta_eff) for t in th_q), dtype=np.float64, count=th_q.size)
        log_tot = log_k + np.log(weights * jac * (2.0 / math.pi) * (np.sin(th_q) ** 2))
        m = float(np.max(log_tot))
        return m + math.log(float(np.sum(np.exp(log_tot - m))))

    d = _log_int(th_eps, math.pi) - _log_int(0.0, th_eps)
    if d < -700.0:
        return math.exp(d)
    p_tail = math.exp(d)
    return p_tail / (1.0 + p_tail)


def main() -> None:
    print("=== [Script 4] Uniform-Background Stability, L=4 Schur Mixing, & Cluster Thresholds ===")
    # 1. Exact 4D L=4 plaquette graph (1536 plaquettes, deg=20, four disjoint K5 neighborhoods)
    adj4, p0_cliques = _build_4d_plaq_link_adj_and_cliques(4)
    assert len(adj4) == 1536 and {len(n) for n in adj4} == {20}
    assert len(p0_cliques) == 4 and all(len(c) == 5 for c in p0_cliques)
    for c in p0_cliques:
        for i, u in enumerate(c):
            for v in c[i + 1 :]:
                assert v in adj4[u]
    # Rooted plaquette animals up to size 4 on L=4 torus vs SymPy link-clique tree & Bethe tree
    s1: Set[frozenset] = {frozenset([0])}
    s2 = {frozenset([0, u]) for u in adj4[0]}
    s3 = {a | {v} for a in s2 for v in ({nb for u in a for nb in adj4[u]} - a)}
    s4 = {a | {v} for a in s3 for v in ({nb for u in a for nb in adj4[u]} - a)}
    assert [len(s1), len(s2), len(s3), len(s4)] == [1, 20, 458, 11126]

    T_s, x_s = sp.symbols("T x", positive=True)
    xi_4cl = sp.expand(T_s + (1 + 5 * T_s) ** 4)
    assert sp.expand(xi_4cl - (1 + 21 * T_s + 150 * T_s ** 2 + 500 * T_s ** 3 + 625 * T_s ** 4)) == 0
    print(f"[Gate 1] 4D plaquette graph: N_p={len(adj4)}, deg=20, N[p] -> 4 disjoint K_5 -> Xi_4cl(T) = {xi_4cl}")

    # 2. Transparent Delta=20 polymer activity thresholds (monomers vs connected animals)
    q_mono_kp = 1.0 / (math.e * 21.0)
    q_mono_dob = (20.0 ** 20) / (21.0 ** 21)
    q_mono_shearer = (19.0 ** 19) / (20.0 ** 20)
    q_mono_fp = float(-minimize_scalar(lambda z: -z / (z + (1.0 + 5.0 * z) ** 4), bounds=(1e-9, 1.0), method="bounded").fun)
    q_anim_bethe_kp = float(-minimize_scalar(lambda B: -(B / ((1.0 + B) ** 19)) * math.exp(-21.0 * B * (1.0 + B)), bounds=(1e-12, 1.0 / 18.0 - 1e-12), method="bounded", options={"xatol": 1e-14}).fun)
    q_anim_cl_fp = float(-minimize_scalar(lambda B: -(B / ((1.0 + B) ** 15)) / (B * ((1.0 + B) ** 5) + (1.0 + 5.0 * B * ((1.0 + B) ** 5)) ** 4), bounds=(1e-12, 1.0 / 14.0 - 1e-12), method="bounded", options={"xatol": 1e-14}).fun)
    assert abs(q_anim_bethe_kp - 0.00913119) < 1e-7 and abs(q_anim_cl_fp - 0.01002673) < 1e-7
    print("[Cluster Bounds on Delta=20]")
    print(f"  Size-1 monomer baselines: KP={q_mono_kp:.6f}, Dobrushin={q_mono_dob:.6f}, Shearer={q_mono_shearer:.6f}, 4cl-FP={q_mono_fp:.6f}")
    print(f"  All-size connected animals (|w(gamma)| <= q^|gamma|): Bethe-KP={q_anim_bethe_kp:.8f}, Link-Clique 4cl-FP={q_anim_cl_fp:.8f} (+{(q_anim_cl_fp/q_anim_bethe_kp - 1)*100:.2f}%)")

    # 3. Uniform Abelianized chromomagnetic pure-kernel stability radii (L in {4, 6, 8})
    def _min_ker(H_t: np.ndarray, Q: np.ndarray, D_t: np.ndarray, L: int) -> float:
        Lc = L // 2
        assert int(np.sum(la.svdvals(_zmm(Q, D_t)) > 1.0e-10)) == Lc * Lc
        _, sv, Vh = la.svd(Q, full_matrices=True)
        Z = Vh[int(np.sum(sv > 1.0e-10)) :].conj().T
        Hp = _zmm(_zmm(Z.conj().T, H_t), Z)
        ev = la.eigvalsh(0.5 * (Hp + Hp.conj().T))
        nz = ev[np.abs(ev) >= 1.0e-9]
        return float(nz[0])

    print("[Uniform Abelianized Chromomagnetic Pure-Kernel Ladder]")
    eps_ql, eps_qs = 0.0, 0.0
    for L_c, q_c in ((8, 3), (6, 2), (4, 1), (8, 4), (8, 5), (6, 3)):
        Ht, Dt, Ql, Qs, nd = _build_4d_transverse_bloch_hessian(L_c, q_c)
        assert float(np.max(np.abs(_zmm(Ht, Dt)))) < 1.0e-12
        el, es = _min_ker(Ht, Ql, Dt, L_c), _min_ker(Ht, Qs, Dt, L_c)
        if el > 0.0:
            eps_ql = max(eps_ql, nd)
        if es > 0.0:
            eps_qs = max(eps_qs, nd)
        print(f"  L={L_c}, q={q_c}, ||I-Up||={nd:.6f} ({nd/RADIUS_LUSCHER:5.2f}x 1/30): min(Q_l)={el:+.5f}, min(Q_s)={es:+.5f}")
    assert abs(eps_ql - 0.29346095) < 1e-6 and abs(eps_qs - 0.48596036) < 1e-6

    # Verify (k2_c, k3_c) = (0, 0) is the global transverse-momentum minimum across (2*pi/L) Z_{Lc}^2
    for L_k, q_k in ((4, 1), (6, 2), (6, 3)):
        Lc_k = L_k // 2
        k_grid = [2.0 * math.pi * m / float(L_k) for m in range(Lc_k)]
        base_el, base_es = None, None
        other_el, other_es = float("inf"), float("inf")
        for k2c in k_grid:
            for k3c in k_grid:
                Ht, Dt, Ql, Qs, _ = _build_4d_transverse_bloch_hessian(L_k, q_k, k2c, k3c)
                el, es = _min_ker(Ht, Ql, Dt, L_k), _min_ker(Ht, Qs, Dt, L_k)
                if k2c == 0.0 and k3c == 0.0:
                    base_el, base_es = el, es
                else:
                    other_el, other_es = min(other_el, el), min(other_es, es)
        assert base_el is not None and base_es is not None and base_el < other_el and base_es < other_es
    print("[Transverse Momentum Scan] (k2_c, k3_c)=(0,0) verified as strict global min across (L,q) in {(4,1),(6,2),(6,3)}.")

    # 4. Flat L=4 exact orthogonal decomposition & Schur eta_OR (Q_l vs Q_s)
    L4 = 4
    Ns = L4 ** 4
    Nl = 4 * Ns
    def _sid(x0: int, x1: int, x2: int, x3: int) -> int:
        return (((x0 % L4) * L4 + (x1 % L4)) * L4 + (x2 % L4)) * L4 + (x3 % L4)
    def _lid(mu: int, x0: int, x1: int, x2: int, x3: int) -> int:
        return mu * Ns + _sid(x0, x1, x2, x3)

    intra = [_sid(a, b, c, d) for a, b, c, d in itertools.product(range(L4), repeat=4) if not (a % 2 == 0 and b % 2 == 0 and c % 2 == 0 and d % 2 == 0)]
    H_flat = np.zeros((Nl, Nl), dtype=np.complex128)
    H4_0 = _exact_plaq_H4_charged(0.0, 0.0, 0.0, 0.0)
    for mu in range(4):
        for nu in range(mu + 1, 4):
            for x0, x1, x2, x3 in itertools.product(range(L4), repeat=4):
                x = [x0, x1, x2, x3]
                xm = x.copy(); xm[mu] = (xm[mu] + 1) % L4
                xn = x.copy(); xn[nu] = (xn[nu] + 1) % L4
                ids = [_lid(mu, *x), _lid(nu, *xm), _lid(mu, *xn), _lid(nu, *x)]
                for r in range(4):
                    for c in range(4):
                        H_flat[ids[r], ids[c]] += H4_0[r, c]
    D_bg = np.zeros((Nl, Ns), dtype=np.complex128)
    for mu in range(4):
        for x0, x1, x2, x3 in itertools.product(range(L4), repeat=4):
            x = [x0, x1, x2, x3]
            xm = x.copy(); xm[mu] = (xm[mu] + 1) % L4
            D_bg[_lid(mu, *x), _sid(*x)] += 1.0
            D_bg[_lid(mu, *x), _sid(*xm)] -= 1.0
    D_intra = D_bg[:, intra]

    Ql_f = np.zeros((64, Nl), dtype=np.complex128)
    Qs_f = np.zeros((64, Nl), dtype=np.complex128)
    crow = 0
    for mu in range(4):
        tr = [d for d in range(4) if d != mu]
        for y0, y1, y2, y3 in itertools.product(range(2), repeat=4):
            x = [2 * y0, 2 * y1, 2 * y2, 2 * y3]
            xm = x.copy(); xm[mu] = (xm[mu] + 1) % L4
            Ql_f[crow, _lid(mu, *x)] += 0.5
            Ql_f[crow, _lid(mu, *xm)] += 0.5
            for tz in range(8):
                zb = [(tz >> 2) & 1, (tz >> 1) & 1, tz & 1]
                cur = x.copy()
                for ax, bv in zip(tr, zb):
                    if bv:
                        Qs_f[crow, _lid(ax, *cur)] += 1.0 / 16.0
                        cur[ax] = (cur[ax] + 1) % L4
                cur2 = cur.copy(); cur2[mu] = (cur2[mu] + 1) % L4
                Qs_f[crow, _lid(mu, *cur)] += 1.0 / 16.0
                Qs_f[crow, _lid(mu, *cur2)] += 1.0 / 16.0
                cur = cur2.copy(); cur[mu] = (cur[mu] + 1) % L4
                for ax, bv in reversed(list(zip(tr, zb))):
                    if bv:
                        cur[ax] = (cur[ax] - 1) % L4
                        Qs_f[crow, _lid(ax, *cur)] -= 1.0 / 16.0
            crow += 1

    for name, Qmat in (("Q_l", Ql_f), ("Q_s", Qs_f)):
        assert float(np.max(np.abs(_zmm(Qmat, D_intra)))) < 1.0e-13
        _, sv_q, Vh_q = la.svd(Qmat, full_matrices=False)
        assert int(np.sum(sv_q > 1.0e-10)) == 64
        Vc = Vh_q.conj().T
        C_in = np.vstack([Qmat, D_intra.conj().T])
        _, sv_in, Vh_in = la.svd(C_in, full_matrices=True)
        rk_in = int(np.sum(sv_in > 1.0e-10))
        assert rk_in == 64 + 240
        Zf = Vh_in[rk_in:].conj().T
        Hcc = _zmm(_zmm(Vc.conj().T, H_flat), Vc)
        Hff = _zmm(_zmm(Zf.conj().T, H_flat), Zf)
        Hcf = _zmm(_zmm(Vc.conj().T, H_flat), Zf)
        lam_ff = float(la.eigvalsh(0.5 * (Hff + Hff.conj().T))[0])
        hcf_op = float(la.svdvals(Hcf)[0])
        eta_or = hcf_op / lam_ff
        print(f"[L=4 Schur Mixing {name}] lam_min(H_FF)={lam_ff:.5f}, ||H_CF||_op={hcf_op:.5f}, eta_OR={eta_or:.6f}")

    # 5. Resulting HK polymer beta thresholds (uniform-background radius converted via HK tail probability)
    b_lus_bt = 0.5 * float(brentq(lambda be: _hk_tail_prob(RADIUS_LUSCHER, be) - q_anim_bethe_kp, 1.0, 15000.0))
    b_qs_cl_fp = 0.5 * float(brentq(lambda be: _hk_tail_prob(eps_qs, be) - q_anim_cl_fp, 1.0, 500.0))
    b_qs_bt_kp = 0.5 * float(brentq(lambda be: _hk_tail_prob(eps_qs, be) - q_anim_bethe_kp, 1.0, 500.0))
    print(f"[Uniform-Background HK Tail Conversion (beta_eff = 2*beta)]")
    print(f"  eps=1/30 + Bethe-KP animal: beta={b_lus_bt:.2f}")
    print(f"  eps=0.485960 + Bethe-KP animal: beta={b_qs_bt_kp:.4f} (radius gain = {b_lus_bt/b_qs_bt_kp:.2f}x)")
    print(f"  eps=0.485960 + 4cl-FP animal: beta={b_qs_cl_fp:.4f} (combined vs 1/30 = {b_lus_bt/b_qs_cl_fp:.2f}x)")


if __name__ == "__main__":
    main()
