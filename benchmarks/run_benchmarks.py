#!/usr/bin/env python3
"""Parity and scale benchmark runner for spxt-rs.

Compares the compiled release `spxt` binary against independent Python/SciPy reference
implementations (`scipy.sparse`, `scipy.sparse.linalg.splu`, `scipy.optimize`):
  1. Sparse-LU vs Chebyshev log-determinant (`<= 1e-10`)
  2. Lee & Yu (2010) Individual FE SAR / SDM / SAC & Two-Way FE SAR QML (`<= 1e-9`)
  3. Kelejian & Prucha (2010) GS2SLS SAC with multiple W1/W2 & endogenous regressor (`<= 1e-9`)
  4. Dynamic space-time SDM Short-Run & Long-Run LeSage-Pace impact exactness (`<= 1e-9`)
  5. Scale benchmark: Sparse N=3,000, T=10 (30,000 obs) SDM + LeSage-Pace impact (500 MC draws)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from generate_data import (
    generate_parity_suite,
    generate_scale_fixture,
    queen_grid_csr,
    rook_grid_csr,
)
from scipy import sparse
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.sparse.linalg import splu

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = REPO_ROOT / "target" / "release" / "spxt"
RESULTS_PATH = REPO_ROOT / "benchmarks" / "results.json"


# ---------------------------------------------------------------------------
# Independent Python / SciPy Reference Implementations
# ---------------------------------------------------------------------------


def scipy_logdet(w: sparse.csr_matrix, rho: float) -> float:
    n = w.shape[0]
    if rho == 0.0:
        return 0.0
    a = (sparse.eye(n, format="csc", dtype=np.float64) - rho * w.tocsc())
    lu = splu(a)
    return float(np.sum(np.log(np.abs(lu.U.diagonal()))))


def helmert_transform(arr: np.ndarray, t: int, n: int) -> np.ndarray:
    """Orthonormal F_{T, T-1} Helmert transformation along axis 0 (periods)."""
    # arr shape: (t, n, ...)
    out = np.zeros((t - 1,) + arr.shape[1:], dtype=np.float64)
    cum = arr[0].copy()
    for s in range(t - 1):
        sf = float(s + 1)
        denom = math.sqrt(sf * (sf + 1.0))
        out[s] = (cum - sf * arr[s + 1]) / denom
        cum = cum + arr[s + 1]
    return out


def py_ref_qml_fe(
    p: dict,
    model: str,
    two_way: bool = False,
) -> dict:
    n = int(p["n_units"])
    t = int(p["n_periods"])
    k = int(p["k_vars"])
    w1 = rook_grid_csr(12, 12, True) if n == 144 else rook_grid_csr(10, 10, True)
    w2 = queen_grid_csr(10, 10, True) if (model == "sac" and n == 100) else w1

    y = np.asarray(p["y_period_major"], dtype=np.float64).reshape(t, n)
    x = np.asarray(p["x_period_major"], dtype=np.float64).reshape(t, n, k)

    y_h = helmert_transform(y, t, n)  # (t-1, n)
    x_h = helmert_transform(x, t, n)  # (t-1, n, k)
    t_s = t - 1

    if model in ("sdm",):
        wx_h = np.stack([w1 @ x_h[s] for s in range(t_s)], axis=0)
        z_h = np.concatenate([x_h, wx_h], axis=2)
    else:
        z_h = x_h

    if two_way:
        y_h = y_h - y_h.mean(axis=1, keepdims=True)
        z_h = z_h - z_h.mean(axis=1, keepdims=True)
        n_star = n - 1
    else:
        n_star = n

    wy_h = np.stack([w1 @ y_h[s] for s in range(t_s)], axis=0)
    if two_way:
        wy_h = wy_h - wy_h.mean(axis=1, keepdims=True)

    y_vec = y_h.reshape(-1)
    wy_vec = wy_h.reshape(-1)
    z_mat = z_h.reshape(-1, z_h.shape[2])
    n_obs_eff = n_star * t_s

    if model in ("sar", "sdm"):
        def neg_ll(rho: float) -> float:
            ld = scipy_logdet(w1, rho)
            if two_way:
                ld -= math.log(1.0 - rho)
            yt = y_vec - rho * wy_vec
            beta, *_ = np.linalg.lstsq(z_mat, yt, rcond=None)
            res = yt - z_mat @ beta
            s2 = float(np.dot(res, res) / n_obs_eff)
            return 0.5 * n_obs_eff * math.log(s2) - t_s * ld

        opt = minimize_scalar(neg_ll, bounds=(-0.95, 0.99), method="bounded", options={"xatol": 1e-11})
        r_init = float(opt.x)
        # Polish to exact concentrated score root d(ll)/d(rho) = 0
        def score_rho(rho: float) -> float:
            h = 5e-4
            d_ld = (8.0 * (scipy_logdet(w1, rho + h) - scipy_logdet(w1, rho - h)) - (scipy_logdet(w1, rho + 2 * h) - scipy_logdet(w1, rho - 2 * h))) / (12.0 * h)
            if two_way:
                d_ld += 1.0 / (1.0 - rho)
            yt = y_vec - rho * wy_vec
            beta, *_ = np.linalg.lstsq(z_mat, yt, rcond=None)
            res = yt - z_mat @ beta
            sse = float(np.dot(res, res))
            return t_s * d_ld + n_obs_eff * float(np.dot(res, wy_vec)) / sse

        rho_hat = float(brentq(score_rho, max(-0.95, r_init - 1e-3), min(0.98, r_init + 1e-3), xtol=1e-13))
        yt = y_vec - rho_hat * wy_vec
        delta, *_ = np.linalg.lstsq(z_mat, yt, rcond=None)
        res = yt - z_mat @ delta
        s2 = float(np.dot(res, res) / n_obs_eff)
        ld_final = scipy_logdet(w1, rho_hat) - (math.log(1.0 - rho_hat) if two_way else 0.0)
        ll_final = -0.5 * n_obs_eff * (math.log(2.0 * math.pi) + 1.0 + math.log(s2)) + t_s * ld_final

        out = {
            "rho": rho_hat,
            "beta": delta[:k].tolist(),
            "theta_wx": delta[k:].tolist() if model == "sdm" else [],
            "sigma2": s2,
            "log_likelihood": ll_final,
        }
        if not two_way:
            s_inv = np.linalg.inv(np.eye(n) - rho_hat * w1.toarray())
            a0 = float(np.trace(s_inv) / n)
            a1 = float(np.trace(w1.toarray() @ s_inv) / n)
            b0 = float(np.sum(s_inv) / n)
            b1 = float(np.sum(w1.toarray() @ s_inv) / n)
            impacts = []
            for j in range(k):
                bj = float(delta[j])
                thj = float(delta[k + j]) if model == "sdm" else 0.0
                di = bj * a0 + thj * a1
                ti = bj * b0 + thj * b1
                impacts.append({"direct": di, "indirect": ti - di, "total": ti})
            out["impacts"] = impacts
        return out

    # SAC model
    w2y_h = np.stack([w2 @ y_h[s] for s in range(t_s)], axis=0)
    w2w1y_h = np.stack([w2 @ wy_h[s] for s in range(t_s)], axis=0)
    w2z_h = np.stack([w2 @ z_h[s] for s in range(t_s)], axis=0)
    w2y_vec = w2y_h.reshape(-1)
    w2w1y_vec = w2w1y_h.reshape(-1)
    w2z_mat = w2z_h.reshape(-1, z_h.shape[2])

    def neg_ll_sac(params: np.ndarray) -> float:
        rho, lam = float(params[0]), float(params[1])
        if abs(rho) >= 0.98 or abs(lam) >= 0.98:
            return 1e30
        ld1 = scipy_logdet(w1, rho)
        ld2 = scipy_logdet(w2, lam)
        yt = (y_vec - rho * wy_vec) - lam * (w2y_vec - rho * w2w1y_vec)
        zt = z_mat - lam * w2z_mat
        delta, *_ = np.linalg.lstsq(zt, yt, rcond=None)
        res = yt - zt @ delta
        s2 = float(np.dot(res, res) / n_obs_eff)
        return -(-0.5 * n_obs_eff * (math.log(2.0 * math.pi) + 1.0 + math.log(s2)) + t_s * (ld1 + ld2))

    opt = minimize(
        neg_ll_sac,
        x0=np.array([0.0, 0.0]),
        method="Nelder-Mead",
        options={"xatol": 1e-11, "fatol": 1e-11, "maxiter": 600},
    )
    rho_hat, lam_hat = float(opt.x[0]), float(opt.x[1])
    for _ in range(4):
        def s_rho(r: float, lam_f: float = lam_hat) -> float:
            h = 5e-4
            d_ld = (8.0 * (scipy_logdet(w1, r + h) - scipy_logdet(w1, r - h)) - (scipy_logdet(w1, r + 2 * h) - scipy_logdet(w1, r - 2 * h))) / (12.0 * h)
            yt = (y_vec - r * wy_vec) - lam_f * (w2y_vec - r * w2w1y_vec)
            zt = z_mat - lam_f * w2z_mat
            d_l, *_ = np.linalg.lstsq(zt, yt, rcond=None)
            res = yt - zt @ d_l
            sse = float(np.dot(res, res))
            d_yr = wy_vec - lam_f * w2w1y_vec
            return t_s * d_ld + n_obs_eff * float(np.dot(res, d_yr)) / sse

        rho_hat = float(brentq(s_rho, rho_hat - 1e-3, rho_hat + 1e-3, xtol=1e-13))

        def s_lam(l: float, rho_f: float = rho_hat) -> float:
            h = 5e-4
            d_ld = (8.0 * (scipy_logdet(w2, l + h) - scipy_logdet(w2, l - h)) - (scipy_logdet(w2, l + 2 * h) - scipy_logdet(w2, l - 2 * h))) / (12.0 * h)
            yt = (y_vec - rho_f * wy_vec) - l * (w2y_vec - rho_f * w2w1y_vec)
            zt = z_mat - l * w2z_mat
            d_l, *_ = np.linalg.lstsq(zt, yt, rcond=None)
            res = yt - zt @ d_l
            sse = float(np.dot(res, res))
            du = (w2y_vec - rho_f * w2w1y_vec) - w2z_mat @ d_l
            return t_s * d_ld + n_obs_eff * float(np.dot(res, du)) / sse

        lam_hat = float(brentq(s_lam, lam_hat - 1e-3, lam_hat + 1e-3, xtol=1e-13))

    yt = (y_vec - rho_hat * wy_vec) - lam_hat * (w2y_vec - rho_hat * w2w1y_vec)
    zt = z_mat - lam_hat * w2z_mat
    delta, *_ = np.linalg.lstsq(zt, yt, rcond=None)
    res = yt - zt @ delta
    s2 = float(np.dot(res, res) / n_obs_eff)
    ll_sac = -0.5 * n_obs_eff * (math.log(2.0 * math.pi) + 1.0 + math.log(s2)) + t_s * (scipy_logdet(w1, rho_hat) + scipy_logdet(w2, lam_hat))
    return {
        "rho": rho_hat,
        "lambda": lam_hat,
        "beta": delta[:k].tolist(),
        "sigma2": s2,
        "log_likelihood": ll_sac,
    }


def py_ref_gs2sls_sac(p: dict) -> dict:
    """Independent NumPy/SciPy reference for Kelejian-Prucha (2010) GS2SLS SAC."""
    n = int(p["n_units"])
    t = int(p["n_periods"])
    k = int(p["k_vars"])
    w1 = rook_grid_csr(12, 12, True)
    w2 = queen_grid_csr(12, 12, True)

    y = np.asarray(p["y_period_major"], dtype=np.float64).reshape(t, n)
    x = np.asarray(p["x_period_major"], dtype=np.float64).reshape(t, n, k)
    endog = np.asarray(p["endog_period_major"], dtype=np.float64).reshape(t, n, 1)
    ext = np.asarray(p["ext_iv_period_major"], dtype=np.float64).reshape(t, n, 2)

    wy = np.stack([w1 @ y[s] for s in range(t)], axis=0)
    wx1 = np.stack([w1 @ x[s] for s in range(t)], axis=0)
    wx2 = np.stack([w1 @ wx1[s] for s in range(t)], axis=0)
    w2x = np.stack([w2 @ x[s] for s in range(t)], axis=0)
    wz1 = np.stack([w1 @ ext[s] for s in range(t)], axis=0)
    wz2 = np.stack([w1 @ wz1[s] for s in range(t)], axis=0)

    n_obs = t * n
    ones = np.ones((n_obs, 1), dtype=np.float64)
    z = np.hstack([
        x.reshape(n_obs, k),
        endog.reshape(n_obs, 1),
        ones,
        wy.reshape(n_obs, 1),
    ])
    h = np.hstack([
        x.reshape(n_obs, k),
        wx1.reshape(n_obs, k),
        wx2.reshape(n_obs, k),
        w2x.reshape(n_obs, k),
        ext.reshape(n_obs, 2),
        wz1.reshape(n_obs, 2),
        wz2.reshape(n_obs, 2),
        ones,
    ])
    y_vec = y.reshape(-1)
    hth_inv = np.linalg.inv(h.T @ h)
    gamma = hth_inv @ (h.T @ z)
    delta1 = np.linalg.solve(z.T @ h @ gamma, (h @ gamma).T @ y_vec)
    u_hat = (y_vec - z @ delta1).reshape(t, n)

    # KP-2010 GMM for lambda
    wu = np.stack([w2 @ u_hat[s] for s in range(t)], axis=0)
    wwu = np.stack([w2 @ wu[s] for s in range(t)], axis=0)
    d1 = np.asarray(w2.power(2).sum(axis=0)).ravel()
    d2 = w2.diagonal()

    g_vec = np.zeros(2)
    g_mat = np.zeros((2, 2))
    for s in range(t):
        us, wus, wwus = u_hat[s], wu[s], wwu[s]
        g_vec[0] += np.sum(wus * wus - d1 * us * us)
        g_mat[0, 0] += 2.0 * np.sum(wus * wwus - d1 * us * wus)
        g_mat[0, 1] -= np.sum(wwus * wwus - d1 * wus * wus)
        g_vec[1] += np.sum(us * wus - d2 * us * us)
        g_mat[1, 0] += np.sum(us * wwus + wus * wus - 2.0 * d2 * us * wus)
        g_mat[1, 1] -= np.sum(wus * wwus - d2 * wus * wus)
    g_vec /= n_obs
    g_mat /= n_obs

    def obj1(lam: float) -> float:
        m = g_vec - g_mat @ np.array([lam, lam * lam])
        return float(m @ m)

    lam1 = float(minimize_scalar(obj1, bounds=(-0.95, 0.95), method="bounded", options={"xatol": 1e-11}).x)
    eps_hat = (u_hat - lam1 * wu).reshape(t, n)

    a1_mat = (w2.T @ w2).toarray()
    np.fill_diagonal(a1_mat, 0.0)
    a2_mat = 0.5 * (w2 + w2.T).toarray()
    np.fill_diagonal(a2_mat, 0.0)

    w2z = np.stack([w2 @ z.reshape(t, n, -1)[s] for s in range(t)], axis=0).reshape(n_obs, -1)
    z_s1 = z - lam1 * w2z
    p_h_z = h @ gamma
    z_ph_z_inv = np.linalg.inv(z.T @ p_h_z)
    a1_eps = np.stack([a1_mat @ eps_hat[s] for s in range(t)], axis=0).reshape(-1)
    a2_eps = np.stack([a2_mat @ eps_hat[s] for s in range(t)], axis=0).reshape(-1)
    lin1 = p_h_z @ (z_ph_z_inv @ (z_s1.T @ a1_eps))
    lin2 = p_h_z @ (z_ph_z_inv @ (z_s1.T @ a2_eps))

    psi = np.zeros((2, 2))
    for s in range(t):
        es = eps_hat[s]
        e2 = es * es
        psi[0, 0] += 2.0 * np.sum((a1_mat * a1_mat) * np.outer(e2, e2))
        c = 2.0 * np.sum((a1_mat * a2_mat) * np.outer(e2, e2))
        psi[0, 1] += c
        psi[1, 0] += c
        psi[1, 1] += 2.0 * np.sum((a2_mat * a2_mat) * np.outer(e2, e2))
        l1s = 2.0 * lin1[s * n : (s + 1) * n]
        l2s = 2.0 * lin2[s * n : (s + 1) * n]
        psi[0, 0] += np.sum(l1s * l1s * e2)
        lc = np.sum(l1s * l2s * e2)
        psi[0, 1] += lc
        psi[1, 0] += lc
        psi[1, 1] += np.sum(l2s * l2s * e2)
    psi /= n_obs * n_obs
    psi_inv = np.linalg.inv(psi)

    def obj2(lam: float) -> float:
        m = g_vec - g_mat @ np.array([lam, lam * lam])
        return float(m @ psi_inv @ m)

    lam2 = float(minimize_scalar(obj2, bounds=(-0.95, 0.95), method="bounded", options={"xatol": 1e-11}).x)
    w2y = np.stack([w2 @ y[s] for s in range(t)], axis=0).reshape(-1)
    y_star = y_vec - lam2 * w2y
    z_star = z - lam2 * w2z
    gamma_gs = hth_inv @ (h.T @ z_star)
    delta_gs = np.linalg.solve(z_star.T @ h @ gamma_gs, (h @ gamma_gs).T @ y_star)
    return {
        "beta": delta_gs[:k].tolist(),
        "endog_betas": [float(delta_gs[k])],
        "rho": float(delta_gs[k + 2]),
        "lambda": lam2,
    }


def python_reference_suite(payload: dict) -> dict:
    w_12 = rook_grid_csr(12, 12, True)
    return {
        "logdet": scipy_logdet(w_12, float(payload["logdet_check"]["rho"])),
        "fe_sar": py_ref_qml_fe(payload["fe_sar"], "sar", two_way=False),
        "fe_sdm": py_ref_qml_fe(payload["fe_sdm"], "sdm", two_way=False),
        "twfe_sar": py_ref_qml_fe(payload["twfe_sar"], "sar", two_way=True),
        "fe_sac": py_ref_qml_fe(payload["fe_sac"], "sac", two_way=False),
        "gs2sls_sac": py_ref_gs2sls_sac(payload["gs2sls_sac"]),
    }


def py_scale_sdm_and_impact(scale_payload: dict) -> dict:
    """Independent Python/SciPy reference for N=3,000, T=10 SDM QML + LeSage-Pace impacts."""
    n = int(scale_payload["n_units"])
    t = int(scale_payload["n_periods"])
    k = int(scale_payload["k_vars"])
    gr = int(scale_payload["w1"]["grid_rows"])
    gc = int(scale_payload["w1"]["grid_cols"])
    w1 = rook_grid_csr(gr, gc, True)
    y = np.asarray(scale_payload["y_period_major"], dtype=np.float64).reshape(t, n)
    x = np.asarray(scale_payload["x_period_major"], dtype=np.float64).reshape(t, n, k)
    y_h = helmert_transform(y, t, n)
    x_h = helmert_transform(x, t, n)
    t_s = t - 1
    wx_h = np.stack([w1 @ x_h[s] for s in range(t_s)], axis=0)
    z_mat = np.concatenate([x_h, wx_h], axis=2).reshape(-1, 2 * k)
    wy_vec = np.stack([w1 @ y_h[s] for s in range(t_s)], axis=0).reshape(-1)
    y_vec = y_h.reshape(-1)
    n_obs = n * t_s

    def neg_ll(rho: float) -> float:
        ld = scipy_logdet(w1, rho)
        yt = y_vec - rho * wy_vec
        delta, *_ = np.linalg.lstsq(z_mat, yt, rcond=None)
        res = yt - z_mat @ delta
        s2 = float(np.dot(res, res) / n_obs)
        return -(-0.5 * n_obs * (math.log(2.0 * math.pi) + 1.0 + math.log(s2)) + t_s * ld)

    opt = minimize_scalar(neg_ll, bounds=(-0.95, 0.99), method="bounded", options={"xatol": 1e-8})
    rho_hat = float(opt.x)
    yt = y_vec - rho_hat * wy_vec
    delta, *_ = np.linalg.lstsq(z_mat, yt, rcond=None)
    res = yt - z_mat @ delta
    s2 = float(np.dot(res, res) / n_obs)

    # OIM covariance matrix for (delta, rho, sigma2)
    h_fd = 1e-4
    tr_g1 = -(scipy_logdet(w1, rho_hat + 1e-5) - scipy_logdet(w1, rho_hat - 1e-5)) / 2e-5
    tr_g1_sq = -(scipy_logdet(w1, rho_hat + h_fd) - 2.0 * scipy_logdet(w1, rho_hat) + scipy_logdet(w1, rho_hat - h_fd)) / (h_fd * h_fd)
    p_lin = z_mat.shape[1]
    info = np.zeros((p_lin + 2, p_lin + 2), dtype=np.float64)
    inv_s2 = 1.0 / s2
    info[:p_lin, :p_lin] = (z_mat.T @ z_mat) * inv_s2
    z_wy = (z_mat.T @ wy_vec) * inv_s2
    info[:p_lin, p_lin] = z_wy
    info[p_lin, :p_lin] = z_wy
    info[p_lin, p_lin] = t_s * tr_g1_sq + float(np.dot(wy_vec, wy_vec)) * inv_s2
    info[p_lin, p_lin + 1] = t_s * tr_g1 * inv_s2
    info[p_lin + 1, p_lin] = t_s * tr_g1 * inv_s2
    info[p_lin + 1, p_lin + 1] = 0.5 * n_obs * inv_s2 * inv_s2
    vcov = np.linalg.inv(info)[: p_lin + 1, : p_lin + 1]

    # Impact trace via 40-term Neumann MC (64 Rademacher probes) + 500 Krinsky-Robb draws
    rng = np.random.default_rng(42)
    z_probes = rng.choice([-1.0, 1.0], size=(n, 64))
    tr_norm = [1.0, 0.0]
    w2_tr = float(w1.multiply(w1.T).sum()) / n
    tr_norm.append(w2_tr)
    cur = w1 @ (w1 @ z_probes)
    for _ in range(3, 42):
        cur = w1 @ cur
        tr_norm.append(float(np.mean(np.sum(z_probes * cur, axis=0))) / n)
    tr_arr = np.asarray(tr_norm, dtype=np.float64)
    a0 = float(sum((rho_hat**m) * tr_arr[m] for m in range(41)))
    a1 = float(sum((rho_hat**m) * tr_arr[m + 1] for m in range(41)))
    b0 = 1.0 / (1.0 - rho_hat)
    b1 = 1.0 / (1.0 - rho_hat)
    di0 = delta[0] * a0 + delta[k] * a1
    ti0 = delta[0] * b0 + delta[k] * b1

    mean_p = np.concatenate([delta, [rho_hat]])
    draws = rng.multivariate_normal(mean_p, vcov, size=500)
    r_d = draws[:, p_lin]
    valid = (r_d > -0.99) & (r_d < 0.99)
    r_d = r_d[valid]
    powers = np.vander(r_d, N=41, increasing=True)
    a0_d = powers @ tr_arr[:41]
    a1_d = powers @ tr_arr[1:42]
    di_sd = float(np.std(draws[valid, 0] * a0_d + draws[valid, k] * a1_d, ddof=1))
    return {"rho": rho_hat, "beta0": float(delta[0]), "direct0": float(di0), "total0": float(ti0), "di_se": di_sd}


def _measure_cmd(cmd: list[str], runs: int = 3) -> tuple[float, float, bytes]:
    use_time_l = sys.platform == "darwin" and Path("/usr/bin/time").exists()
    subprocess.run(cmd, capture_output=True, check=True)
    times_ms: list[float] = []
    rss_mibs: list[float] = []
    last_stdout = b""
    for _ in range(runs):
        full_cmd = ["/usr/bin/time", "-l", *cmd] if use_time_l else cmd
        t0 = time.perf_counter()
        proc = subprocess.run(full_cmd, capture_output=True, check=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)
        last_stdout = proc.stdout
        if use_time_l:
            m = re.search(rb"(\d+)\s+maximum resident set size", proc.stderr)
            if m:
                rss_mibs.append(int(m.group(1)) / (1024.0 * 1024.0))
    return statistics.median(times_ms), (statistics.median(rss_mibs) if rss_mibs else 0.0), last_stdout


def _measure_python_scale(scale_payload: dict, runs: int = 3) -> tuple[float, float, dict]:
    _ = py_scale_sdm_and_impact(scale_payload)
    times_ms: list[float] = []
    out: dict = {}
    for _ in range(runs):
        t0 = time.perf_counter()
        out = py_scale_sdm_and_impact(scale_payload)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mib = rss_raw / (1024.0 * 1024.0) if sys.platform == "darwin" else rss_raw / 1024.0
    return statistics.median(times_ms), rss_mib, out


def compute_parity(rust_out: dict, py_out: dict) -> tuple[float, float, dict]:
    pairs: list[tuple[str, float, float]] = []

    # 1. Log-determinant: Sparse LU vs SciPy splu, AND Sparse LU vs Chebyshev
    lu_val = float(rust_out["logdet_check"]["sparse_lu"])
    cheb_val = float(rust_out["logdet_check"]["chebyshev"])
    py_lu_val = float(py_out["logdet"])
    pairs.append(("logdet.sparse_lu_vs_scipy", lu_val, py_lu_val))
    pairs.append(("logdet.chebyshev_vs_lu", cheb_val, lu_val))
    logdet_cheb_diff = abs(cheb_val - lu_val)

    # 2. FE SAR / FE SDM / Two-Way FE SAR / FE SAC against SciPy
    for key in ("fe_sar", "fe_sdm", "twfe_sar", "fe_sac"):
        r_m = rust_out[key]
        p_m = py_out[key]
        pairs.append((f"{key}.rho", float(r_m["rho"]["estimate"]), float(p_m["rho"])))
        if "lambda" in p_m:
            pairs.append((f"{key}.lambda", float(r_m["lambda"]["estimate"]), float(p_m["lambda"])))
        for idx, b in enumerate(p_m["beta"]):
            pairs.append((f"{key}.beta[{idx}]", float(r_m["beta"][idx]), float(b)))
        if p_m.get("theta_wx"):
            for idx, th in enumerate(p_m["theta_wx"]):
                pairs.append((f"{key}.theta[{idx}]", float(r_m["theta_wx"][idx]), float(th)))
        pairs.append((f"{key}.sigma2", float(r_m["sigma2"]), float(p_m["sigma2"])))
        pairs.append((f"{key}.loglik", float(r_m["log_likelihood"]), float(p_m["log_likelihood"])))
        if "impacts" in p_m:
            for idx, imp in enumerate(p_m["impacts"]):
                r_imp = r_m["impact"]["short_run"][idx]
                pairs.append((f"{key}.impact[{idx}].direct", float(r_imp["direct"]["estimate"]), float(imp["direct"])))
                pairs.append((f"{key}.impact[{idx}].indirect", float(r_imp["indirect"]["estimate"]), float(imp["indirect"])))
                pairs.append((f"{key}.impact[{idx}].total", float(r_imp["total"]["estimate"]), float(imp["total"])))

    # 3. Kelejian-Prucha GS2SLS SAC against SciPy/NumPy
    r_gs = rust_out["gs2sls_sac"]
    p_gs = py_out["gs2sls_sac"]
    pairs.append(("gs2sls.rho", float(r_gs["rho"]["estimate"]), float(p_gs["rho"])))
    pairs.append(("gs2sls.lambda", float(r_gs["lambda"]["estimate"]), float(p_gs["lambda"])))
    for idx, b in enumerate(p_gs["beta"]):
        pairs.append((f"gs2sls.beta[{idx}]", float(r_gs["beta"][idx]), float(b)))
    pairs.append(("gs2sls.endog[0]", float(r_gs["endog_betas"][0]), float(p_gs["endog_betas"][0])))

    # 4. Dynamic space-time SDM Short-Run & Long-Run LeSage-Pace exact analytical total impact check
    r_dyn = rust_out["dyn_sdm"]
    rho_d = float(r_dyn["rho"]["estimate"])
    tau_d = float(r_dyn["tau"])
    eta_d = float(r_dyn["eta"])
    for idx in range(len(r_dyn["beta"])):
        b_d = float(r_dyn["beta"][idx])
        th_d = float(r_dyn["theta_wx"][idx])
        sr_exact = (b_d + th_d) / (1.0 - rho_d)
        lr_exact = (b_d + th_d) / (1.0 - tau_d - rho_d - eta_d)
        sr_obs = float(r_dyn["impact"]["short_run"][idx]["total"]["estimate"])
        lr_obs = float(r_dyn["impact"]["long_run"][idx]["total"]["estimate"])
        pairs.append((f"dyn_sdm.sr_total[{idx}]", sr_obs, sr_exact))
        pairs.append((f"dyn_sdm.lr_total[{idx}]", lr_obs, lr_exact))

    max_abs = 0.0
    max_rel = 0.0
    worst = ""
    for name, a, b in pairs:
        ad = abs(a - b)
        rd = ad / max(abs(b), 1e-12)
        if ad > max_abs:
            max_abs = ad
            worst = name
        max_rel = max(max_rel, rd)

    details = {
        "worst_metric": worst,
        "logdet_chebyshev_abs_diff": logdet_cheb_diff,
        "checks_count": len(pairs),
    }
    return max_abs, max_rel, details


def main() -> None:
    parser = argparse.ArgumentParser(description="Parity and scale benchmark runner for spxt-rs")
    parser.add_argument("--out", type=Path, default=RESULTS_PATH, help="Output receipt JSON path")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run parity & scale verification without overwriting tracked results.json",
    )
    args = parser.parse_args()

    if not RUST_BIN.exists():
        raise FileNotFoundError(f"Release binary not found at {RUST_BIN}; run `cargo build --release` first.")

    parity_payload = generate_parity_suite()
    scale_payload = generate_scale_fixture(grid_rows=50, grid_cols=60, n_periods=10)

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        p_path = tmp_dir / "parity.json"
        s_path = tmp_dir / "scale.json"
        p_path.write_text(json.dumps(parity_payload), encoding="utf-8")
        s_path.write_text(json.dumps(scale_payload), encoding="utf-8")

        # 1. Parity suite
        rust_suite_proc = subprocess.run(
            [str(RUST_BIN), "suite", "--input", str(p_path)],
            capture_output=True,
            check=True,
        )
        rust_suite_out = json.loads(rust_suite_proc.stdout.decode("utf-8"))
        py_suite_out = python_reference_suite(parity_payload)

        # 2. Scale benchmark (N=3,000, T=10, K=3 SDM + LeSage-Pace impact)
        rust_ms, rust_rss, rust_scale_stdout = _measure_cmd(
            [str(RUST_BIN), "scale", "--input", str(s_path)],
            runs=3,
        )
        rust_scale_out = json.loads(rust_scale_stdout.decode("utf-8"))
        py_ms, py_rss, py_scale_out = _measure_python_scale(scale_payload, runs=3)

    max_abs, max_rel, details = compute_parity(rust_suite_out, py_suite_out)
    scale_rho_diff = abs(float(rust_scale_out["rho"]["estimate"]) - float(py_scale_out["rho"]))

    if not (math.isfinite(max_abs) and max_abs <= 1e-9):
        raise AssertionError(f"Parity tolerance failed: max_abs_diff={max_abs:.3e} ({details})")
    if details["logdet_chebyshev_abs_diff"] > 1e-10:
        raise AssertionError(
            f"Logdet Chebyshev vs Sparse-LU exceeded 1e-10: {details['logdet_chebyshev_abs_diff']:.3e}"
        )

    cpu_threads = os.cpu_count() or 1
    receipt = {
        "repo": "spxt-rs",
        "crate": "spxt",
        "domain": "econometrics",
        "measured_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "primary_host": "m5",
        "workload": "Scale N=3,000 x T=10 (30,000 obs) FE SDM QML + LeSage-Pace Impact (500 Krinsky-Robb draws) + 7-model parity suite",
        "threads": {
            "rust_default": cpu_threads,
            "python_scipy": 1,
        },
        "engines": {
            "rust_m5": {
                "median_ms": round(rust_ms, 3),
                "scale_ms_median": round(rust_ms, 3),
                "peak_rss_mib": round(rust_rss, 3),
            },
            "python_m5": {
                "median_ms": round(py_ms, 3),
                "scale_ms_median": round(py_ms, 3),
                "peak_rss_mib": round(py_rss, 3),
            },
        },
        "speedups": {
            "rust_vs_python": round(py_ms / rust_ms, 2),
        },
        "parity": {
            "max_abs_diff": max_abs,
            "max_rel_diff": max_rel,
            "logdet_chebyshev_abs_diff": details["logdet_chebyshev_abs_diff"],
            "scale_rho_abs_diff": scale_rho_diff,
            "worst_metric": details["worst_metric"],
            "checks_count": details["checks_count"],
        },
    }

    if args.check:
        print(
            f"CHECK PASS: scale_rust={rust_ms:.2f}ms (threads={cpu_threads}), "
            f"scale_py={py_ms:.2f}ms (threads=1), max_abs={max_abs:.3e}, "
            f"logdet_cheb={details['logdet_chebyshev_abs_diff']:.3e}"
        )
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
