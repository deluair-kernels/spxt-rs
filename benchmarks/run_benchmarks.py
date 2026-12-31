#!/usr/bin/env python3
"""Reference comparisons and real-panel same-host benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy
from generate_data import (
    generate_parity_suite,
    queen_grid_csr,
    rook_grid_csr,
)
from prepare import DATA, panel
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
    a = sparse.eye(n, format="csc", dtype=np.float64) - rho * w.tocsc()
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

        opt = minimize_scalar(
            neg_ll, bounds=(-0.95, 0.99), method="bounded", options={"xatol": 1e-11}
        )
        r_init = float(opt.x)

        # Polish to exact concentrated score root d(ll)/d(rho) = 0
        def score_rho(rho: float) -> float:
            h = 5e-4
            d_ld = (
                8.0 * (scipy_logdet(w1, rho + h) - scipy_logdet(w1, rho - h))
                - (scipy_logdet(w1, rho + 2 * h) - scipy_logdet(w1, rho - 2 * h))
            ) / (12.0 * h)
            if two_way:
                d_ld += 1.0 / (1.0 - rho)
            yt = y_vec - rho * wy_vec
            beta, *_ = np.linalg.lstsq(z_mat, yt, rcond=None)
            res = yt - z_mat @ beta
            sse = float(np.dot(res, res))
            return t_s * d_ld + n_obs_eff * float(np.dot(res, wy_vec)) / sse

        rho_hat = float(
            brentq(
                score_rho,
                max(-0.95, r_init - 1e-3),
                min(0.98, r_init + 1e-3),
                xtol=1e-13,
            )
        )
        yt = y_vec - rho_hat * wy_vec
        delta, *_ = np.linalg.lstsq(z_mat, yt, rcond=None)
        res = yt - z_mat @ delta
        s2 = float(np.dot(res, res) / n_obs_eff)
        ld_final = scipy_logdet(w1, rho_hat) - (
            math.log(1.0 - rho_hat) if two_way else 0.0
        )
        ll_final = (
            -0.5 * n_obs_eff * (math.log(2.0 * math.pi) + 1.0 + math.log(s2))
            + t_s * ld_final
        )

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
        return -(
            -0.5 * n_obs_eff * (math.log(2.0 * math.pi) + 1.0 + math.log(s2))
            + t_s * (ld1 + ld2)
        )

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
            d_ld = (
                8.0 * (scipy_logdet(w1, r + h) - scipy_logdet(w1, r - h))
                - (scipy_logdet(w1, r + 2 * h) - scipy_logdet(w1, r - 2 * h))
            ) / (12.0 * h)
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
            d_ld = (
                8.0 * (scipy_logdet(w2, l + h) - scipy_logdet(w2, l - h))
                - (scipy_logdet(w2, l + 2 * h) - scipy_logdet(w2, l - 2 * h))
            ) / (12.0 * h)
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
    ll_sac = -0.5 * n_obs_eff * (math.log(2.0 * math.pi) + 1.0 + math.log(s2)) + t_s * (
        scipy_logdet(w1, rho_hat) + scipy_logdet(w2, lam_hat)
    )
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
    z = np.hstack(
        [
            x.reshape(n_obs, k),
            endog.reshape(n_obs, 1),
            ones,
            wy.reshape(n_obs, 1),
        ]
    )
    h = np.hstack(
        [
            x.reshape(n_obs, k),
            wx1.reshape(n_obs, k),
            wx2.reshape(n_obs, k),
            w2x.reshape(n_obs, k),
            ext.reshape(n_obs, 2),
            wz1.reshape(n_obs, 2),
            wz2.reshape(n_obs, 2),
            ones,
        ]
    )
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

    lam1 = float(
        minimize_scalar(
            obj1, bounds=(-0.95, 0.95), method="bounded", options={"xatol": 1e-11}
        ).x
    )

    def gradient1(l):
        return (g_mat @ [1, 2 * l]) @ np.eye(2) @ (g_vec - g_mat @ [l, l * l])

    lam1 = brentq(gradient1, lam1 - 1e-5, lam1 + 1e-5, xtol=1e-15)
    eps_hat = (u_hat - lam1 * wu).reshape(t, n)

    a1_mat = (w2.T @ w2).toarray()
    np.fill_diagonal(a1_mat, 0.0)
    a2_mat = 0.5 * (w2 + w2.T).toarray()
    np.fill_diagonal(a2_mat, 0.0)

    w2z = np.stack([w2 @ z.reshape(t, n, -1)[s] for s in range(t)], axis=0).reshape(
        n_obs, -1
    )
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

    lam2 = float(
        minimize_scalar(
            obj2, bounds=(-0.95, 0.95), method="bounded", options={"xatol": 1e-11}
        ).x
    )

    def gradient2(l):
        return (g_mat @ [1, 2 * l]) @ psi_inv @ (g_vec - g_mat @ [l, l * l])

    lam2 = brentq(gradient2, lam2 - 1e-5, lam2 + 1e-5, xtol=1e-15)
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
            pairs.append(
                (
                    f"{key}.lambda",
                    float(r_m["lambda"]["estimate"]),
                    float(p_m["lambda"]),
                )
            )
        for idx, b in enumerate(p_m["beta"]):
            pairs.append((f"{key}.beta[{idx}]", float(r_m["beta"][idx]), float(b)))
        if p_m.get("theta_wx"):
            for idx, th in enumerate(p_m["theta_wx"]):
                pairs.append(
                    (f"{key}.theta[{idx}]", float(r_m["theta_wx"][idx]), float(th))
                )
        pairs.append((f"{key}.sigma2", float(r_m["sigma2"]), float(p_m["sigma2"])))
        pairs.append(
            (
                f"{key}.loglik",
                float(r_m["log_likelihood"]),
                float(p_m["log_likelihood"]),
            )
        )
        if "impacts" in p_m:
            for idx, imp in enumerate(p_m["impacts"]):
                r_imp = r_m["impact"]["short_run"][idx]
                pairs.append(
                    (
                        f"{key}.impact[{idx}].direct",
                        float(r_imp["direct"]["estimate"]),
                        float(imp["direct"]),
                    )
                )
                pairs.append(
                    (
                        f"{key}.impact[{idx}].indirect",
                        float(r_imp["indirect"]["estimate"]),
                        float(imp["indirect"]),
                    )
                )
                pairs.append(
                    (
                        f"{key}.impact[{idx}].total",
                        float(r_imp["total"]["estimate"]),
                        float(imp["total"]),
                    )
                )

    # 3. Kelejian-Prucha GS2SLS SAC against SciPy/NumPy
    r_gs = rust_out["gs2sls_sac"]
    p_gs = py_out["gs2sls_sac"]
    pairs.append(("gs2sls.rho", float(r_gs["rho"]["estimate"]), float(p_gs["rho"])))
    pairs.append(
        ("gs2sls.lambda", float(r_gs["lambda"]["estimate"]), float(p_gs["lambda"]))
    )
    for idx, b in enumerate(p_gs["beta"]):
        pairs.append((f"gs2sls.beta[{idx}]", float(r_gs["beta"][idx]), float(b)))
    pairs.append(
        (
            "gs2sls.endog[0]",
            float(r_gs["endog_betas"][0]),
            float(p_gs["endog_betas"][0]),
        )
    )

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
        assert math.isfinite(a) and math.isfinite(b), name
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
        "absolute_errors": {key: abs(x - y) for key, x, y in pairs},
    }
    return max_abs, max_rel, details


def regression():
    payload = generate_parity_suite()
    out = json.loads(
        subprocess.check_output([RUST_BIN, "suite"], input=json.dumps(payload).encode())
    )
    maximum, relative, details = compute_parity(out, python_reference_suite(payload))
    return dict(max_abs_diff=maximum, max_rel_diff=relative, **details)


HERE = Path(__file__).resolve().parent
EXAMPLE = RUST_BIN.parent / "examples" / "bench_chain"
STATA = os.environ.get(
    "STATA", "/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se"
)
R = os.environ.get("RSCRIPT", "Rscript")
ENGINES = ("Rust", "clang", "Python", "R", "Stata Mata", "Stata spxtregress")
THREADS = {
    name: "1"
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    )
}
RUNS = 7
NATIVE_RUNS = 31


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def version(*args):
    return subprocess.check_output(
        args, text=True, stderr=subprocess.STDOUT
    ).splitlines()[0]


def prepare_binaries(folder):
    subprocess.run(
        ["cargo", "build", "--release", "--example", "bench_chain"],
        cwd=REPO_ROOT,
        env={**os.environ, "RUSTFLAGS": "-C target-cpu=native"},
        check=True,
    )
    subprocess.run(
        ["clang", "-O3", "-mcpu=native", HERE / "chain.c", "-o", folder / "chain"],
        check=True,
    )


def sample(folder, name, rows):
    commands = {
        "Rust": [EXAMPLE],
        "clang": [folder / "chain"],
        "Python": [sys.executable, HERE / "chain.py"],
        "R": [R, HERE / "chain.R"],
        "Stata Mata": [STATA, "-b", "do", HERE / "score.do"],
        "Stata spxtregress": [STATA, "-b", "do", HERE / "bench_stata.do"],
    }
    output = {"Stata spxtregress": "stata.txt", "Stata Mata": "score.txt"}.get(name)
    if output:
        (folder / output).unlink(missing_ok=True)
    env = os.environ if output else {**os.environ, **THREADS}
    start = time.perf_counter()
    proc = subprocess.run(
        commands[name],
        cwd=folder,
        capture_output=True,
        text=True,
        env=env,
        check=True,
        timeout=600,
    )
    wall = (time.perf_counter() - start) * 1000
    line = (folder / output).read_text() if output else proc.stdout
    return observation(wall, line.split(), rows)


def observation(wall, values, rows):
    ms, beta, rho, n = map(float, values[:4])
    assert n == rows and 0 < ms <= wall and math.isfinite(beta) and abs(rho) < 1
    return {"compute_ms": ms, "wall_ms": wall, "beta": beta, "rho": rho}


def summarize(samples, ref):
    assert len(samples) >= 7
    med = {
        k: statistics.median(s[k] for s in samples)
        for k in ("compute_ms", "wall_ms", "beta", "rho")
    }
    diffs = {k: max(abs(s[k] - ref[k]) for s in samples) for k in ("beta", "rho")}
    return dict(
        **med, max_abs_diff=max(diffs.values()), absolute_errors=diffs, samples=samples
    )


def empirical(folder, workload):
    n, t = workload["n"], workload["t"]
    result = json.loads(
        subprocess.check_output(
            [
                RUST_BIN,
                "qml",
                "--csv",
                "panel.csv",
                "--w",
                "weights.json",
                "--x",
                "x",
                "--impact",
            ],
            cwd=folder,
        )
    )
    assert result["n_units"] == n and result["t_eff"] == t
    fit = {
        "beta": result["beta"][0],
        "rho": result["rho"]["estimate"],
        "sigma2": result["sigma2"],
    }
    impacts = result["impact"]["short_run"][0]
    fit.update({k: impacts[k]["estimate"] for k in ("direct", "indirect", "total")})
    fit["beta_se"] = result["linear_params"][0]["se"]
    fit["rho_se"] = result["rho"]["se"]
    fit["mc_draws"] = result["impact"]["valid_mc_draws"]
    fit["mc_se"] = {k: impacts[k]["se"] for k in ("direct", "indirect", "total")}
    assert fit["mc_draws"] == 500 and all(
        math.isfinite(v) and v > 0 for v in fit["mc_se"].values()
    )
    # Dense independent reference for the reduced form and observed information.
    d = np.loadtxt(folder / "panel.csv", skiprows=1, delimiter=",")
    y, x = d[:, 2].reshape(n, t), d[:, 3].reshape(n, t)
    y = y - y.mean(axis=1, keepdims=True)
    x = x - x.mean(axis=1, keepdims=True)
    w = (np.abs(np.subtract.outer(np.arange(n), np.arange(n))) == 1).astype(float)
    w /= w.sum(axis=1, keepdims=True)
    wy = w @ y
    beta, rho = fit["beta"], fit["rho"]
    mult = np.linalg.inv(np.eye(n) - rho * w)
    g = mult @ w
    resid = y - rho * wy - beta * x
    s2 = np.sum(resid**2) / (n * (t - 1))
    tr = np.trace(g)
    info = (
        np.array(
            [
                [np.sum(x * x), np.sum(x * wy), 0],
                [
                    np.sum(x * wy),
                    np.sum(wy * wy) + (t - 1) * s2 * np.trace(g @ g),
                    (t - 1) * tr,
                ],
                [0, (t - 1) * tr, n * (t - 1) / (2 * s2)],
            ]
        )
        / s2
    )
    se = np.sqrt(np.diag(np.linalg.inv(info)))
    direct = beta * np.trace(mult) / n
    total = beta * mult.sum() / n
    expected = {
        "sigma2": s2,
        "direct": direct,
        "indirect": total - direct,
        "total": total,
        "beta_se": se[0],
        "rho_se": se[1],
    }
    fit["dense_abs_errors"] = {k: float(abs(v - fit[k])) for k, v in expected.items()}
    assert max(fit["dense_abs_errors"].values()) <= 1e-10, fit
    return fit


def iv_parity(folder, workload):
    # A short observed window permits independent dense cluster-block powers.
    n, t = workload["n"], 60
    raw = np.loadtxt(folder / "panel.csv", skiprows=1, delimiter=",")
    a = raw[raw[:, 1] <= t]
    y, x = (a[:, j].reshape(n, t).T for j in (2, 3))
    w = np.diag(np.ones(n - 1), 1)
    w += w.T.copy()
    w /= w.sum(axis=1)[:, None]
    wx = x @ w.T
    h = np.column_stack([x.ravel(), wx.ravel(), (wx @ w.T).ravel(), np.ones(n * t)])
    z = np.column_stack([x.ravel(), np.ones(n * t), (y @ w.T).ravel()])
    zh = h @ np.linalg.lstsq(h, z, rcond=None)[0]
    beta = np.linalg.lstsq(zh, y.ravel(), rcond=None)[0]
    resid = y.ravel() - z @ beta
    bread = np.linalg.inv(zh.T @ zh)
    influence = zh @ bread
    lever = (influence * zh).sum(axis=1)
    scores = influence * resid[:, None]
    df = n * t - 3
    references = {"classical": bread * (resid @ resid) / df, "hc0": scores.T @ scores}
    references["hc1"] = references["hc0"] * (n * t / df)
    for exp in (1, 2):
        references[f"hc{exp + 1}"] = scores.T @ (scores / (1 - lever[:, None]) ** exp)
    clusters = scores.reshape(t, n, 3).sum(axis=0)
    references["crv1"] = clusters.T @ clusters * (n / (n - 1)) * ((n * t - 1) / df)
    for name, exponent in (("crv2", -0.5), ("crv3", -1.0)):
        meat = np.zeros((3, 3))
        for i in range(n):
            g = zh[i::n]
            vals, vectors = np.linalg.eigh(np.eye(t) - g @ bread @ g.T)
            adj = (vectors * vals**exponent) @ (vectors.T @ resid[i::n])
            v = influence[i::n].T @ adj
            meat += np.outer(v, v)
        references[name] = meat * ((n - 1) / n if name == "crv3" else 1)
    by_time = scores.reshape(t, n, 3).sum(axis=1)
    kernel = np.maximum(
        0, 1 - np.abs(np.subtract.outer(np.arange(t), np.arange(t))) / 5
    )
    references["hac:4"] = by_time.T @ kernel @ by_time
    payload = {
        "n_units": n,
        "n_periods": t,
        "k_vars": 1,
        "y_period_major": y.ravel().tolist(),
        "x_period_major": x.ravel().tolist(),
        "w": json.loads((folder / "weights.json").read_text()),
        "model": "sar",
        "effect": "pooled",
    }
    errors = {}
    for kind in [*references, "wild:499"]:
        result = json.loads(
            subprocess.check_output(
                [RUST_BIN, "spivregress", "--vcov", kind],
                input=json.dumps(payload).encode(),
            )
        )
        coefs = result["linear_params"] + [result["rho"]]
        observed = np.array([c["se"] for c in coefs])
        assert np.all(np.isfinite(observed) & (observed > 0))
        errors["coefficients"] = float(max(abs(beta - [c["estimate"] for c in coefs])))
        if kind in references:
            errors[kind] = float(
                max(abs(observed - np.sqrt(np.diag(references[kind]))))
            )
        else:
            wild = observed.tolist()
    assert max(errors.values()) <= 1e-10, errors
    return {"rows": n * t, "absolute_errors": errors, "wild_499_se": wild}


def host(folder):
    banner = (folder / "bench_stata.log").read_text()
    edition = next(
        s.split("Edition")[0].split()[-1]
        for s in banner.splitlines()
        if "Standard Edition" in s
    )
    stata = next(
        s[s.index("StataNow") :].strip() for s in banner.splitlines() if "StataNow" in s
    )
    return {
        "cpu": version("sysctl", "-n", "machdep.cpu.brand_string"),
        "cores": int(version("sysctl", "-n", "hw.physicalcpu")),
        "memory_bytes": int(version("sysctl", "-n", "hw.memsize")),
        "os": "macOS " + version("sw_vers", "-productVersion"),
        "arch": platform.machine(),
        "versions": {
            "rustc": version("rustc", "-V"),
            "clang": version("clang", "--version"),
            "R": version(R, "--version"),
            "data_table": version(
                R, "-e", 'cat(as.character(packageVersion("data.table")))'
            ),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "stata": stata + " " + edition.split("—")[0],
        },
    }


def engine_results(samples):
    ref = samples["Rust"][0]
    engines = {k: summarize(v, ref) for k, v in samples.items()}
    for e in engines.values():
        for stage in ("compute", "wall"):
            e[stage + "_ratio"] = e[stage + "_ms"] / engines["Rust"][stage + "_ms"]
    return engines


def receipt(folder, workload, samples):
    return {
        "measured_at_utc": datetime.now(UTC).isoformat(),
        "host": host(folder),
        "workload": dict(
            **workload,
            model="individual FE SAR, lagged daily change, adjacent maturities",
            data_sha256=sha(DATA),
            panel_sha256=sha(folder / "panel.csv"),
        ),
        "build": {
            "rust": "release -C target-cpu=native",
            "clang": "-O3 -mcpu=native",
            "threads": "single-thread point estimators, native Stata SE defaults",
        },
        "engines": engine_results(samples),
        "empirical": empirical(folder, workload),
        "regression": regression(),
        "iv": iv_parity(folder, workload),
    }


def tables(data):
    fit = data["empirical"]
    lines = ["| Quantity | Estimate | SE |", "|---|---:|---:|"]
    for k, label in zip(
        ("beta", "rho", "direct", "indirect", "total"),
        ("Previous change (β)", "Neighbor change (ρ)", "Direct", "Indirect", "Total"),
    ):
        se = fit[k + "_se"] if k in ("beta", "rho") else fit["mc_se"][k]
        lines.append(f"| {label} | {fit[k]:.10f} | {se:.10f} |")
    for measurements in (data, data["full_history"]):
        window = measurements["workload"]
        lines += [
            "",
            f"**{window['rows']:,} rows, {window['start']} to {window['end']}**",
        ]
        lines += [
            "",
            "| Engine | Compute ms | Wall ms | Compute / Rust | Wall / Rust | Max abs. Δβ | Max abs. Δρ |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, e in measurements["engines"].items():
            b, r = (e["absolute_errors"][k] for k in ("beta", "rho"))
            lines.append(
                f"| {name} | {e['compute_ms']:,.6f} | {e['wall_ms']:,.6f} | {e['compute_ratio']:,.2f}× | {e['wall_ratio']:,.2f}× | {b:.4e} | {r:.4e} |"
            )
    return "\n".join(lines)


def validate_engines(data, folder, workload, names):
    assert data["workload"]["data_sha256"] == sha(DATA)
    assert data["workload"]["panel_sha256"] == sha(folder / "panel.csv")
    assert all(data["workload"][k] == v for k, v in workload.items())
    engines = data["engines"]
    ref = engines["Rust"]
    assert set(engines) == set(names)
    for name in names:
        e = engines[name]
        assert len(e["samples"]) == (NATIVE_RUNS if name in ("Rust", "clang") else RUNS)
        summary = summarize(e["samples"], ref["samples"][0])
        assert all(e[k] == v for k, v in summary.items())
        for s in e["samples"]:
            assert 0 < s["compute_ms"] <= s["wall_ms"] and all(
                math.isfinite(v) for v in s.values()
            )
        for stage in ("compute", "wall"):
            assert e[stage + "_ratio"] == e[stage + "_ms"] / ref[stage + "_ms"]
        limit = 1e-8 if name == "Stata spxtregress" else 1e-10
        assert e["max_abs_diff"] <= limit, (name, e["absolute_errors"])


def validate(data, folder, workload):
    validate_engines(data, folder, workload, ENGINES)
    ref = data["engines"]["Rust"]
    assert all(abs(ref[k] - data["empirical"][k]) <= 1e-10 for k in ("rho", "beta"))
    assert (
        data["regression"]["max_abs_diff"]
        == max(data["regression"]["absolute_errors"].values())
        <= 1e-10
    )
    assert max(data["iv"]["absolute_errors"].values()) <= 1e-10
    assert max(data["empirical"]["dense_abs_errors"].values()) <= 1e-10


def check(folder, workload):
    tracked = json.loads(RESULTS_PATH.read_text())
    validate(tracked, folder, workload)
    assert tables(tracked) in (REPO_ROOT / "README.md").read_text()
    manifest = (DATA.parent / "MANIFEST.md").read_text()
    assert sha(DATA) in manifest and sha(folder / "panel.csv") in manifest
    ref = tracked["engines"]["Rust"]
    for name in ("Rust", "clang", "Python"):
        live = sample(folder, name, workload["rows"])
        assert all(abs(live[k] - ref[k]) <= 1e-10 for k in ("rho", "beta")), live
    live = empirical(folder, workload)
    for k in (
        "beta",
        "rho",
        "direct",
        "indirect",
        "total",
        "sigma2",
        "beta_se",
        "rho_se",
    ):
        assert abs(live[k] - tracked["empirical"][k]) <= 1e-10, k
    for k, se in live["mc_se"].items():
        assert abs(se - tracked["empirical"]["mc_se"][k]) <= 1e-10, k
    iv = iv_parity(folder, workload)
    assert max(tracked["iv"]["absolute_errors"].values()) <= 1e-10
    assert np.allclose(
        iv["wild_499_se"], tracked["iv"]["wild_499_se"], rtol=0, atol=1e-10
    )
    full = panel(folder, full=True)
    stress = tracked["full_history"]
    validate_engines(stress, folder, full, ENGINES[:-1])
    assert sha(folder / "panel.csv") in manifest
    for name in ("Rust", "clang", "Python"):
        fit = sample(folder, name, full["rows"])
        assert all(
            abs(fit[k] - stress["engines"]["Rust"][k]) <= 1e-10 for k in ("rho", "beta")
        )
    suite = regression()
    assert suite["max_abs_diff"] <= 1e-10, suite
    print(
        f"{workload['rows']} real rows, {suite['checks_count']} regression comparisons, maximum regression error {suite['max_abs_diff']:.3e}"
    )


def measure(folder, workload, names):
    samples = {name: [] for name in names}
    for i in range(NATIVE_RUNS):
        for name in ("Rust", "clang") if i % 2 == 0 else ("clang", "Rust"):
            samples[name].append(sample(folder, name, workload["rows"]))
    for i in range(RUNS):
        for name in names[2:]:
            entry = sample(folder, name, workload["rows"])
            samples[name].append(entry)
            print(i + 1, name, entry, flush=True)
    return samples


def full_history(folder, workload, samples):
    return {
        "workload": dict(
            **workload, data_sha256=sha(DATA), panel_sha256=sha(folder / "panel.csv")
        ),
        "engines": engine_results(samples),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify the receipt and rerun live Rust, clang and SciPy comparisons",
    )
    parser.add_argument("--out", type=Path, default=RESULTS_PATH)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        workload = panel(folder)
        prepare_binaries(folder)
        if args.check:
            check(folder, workload)
            return
        samples = measure(folder, workload, ENGINES)
        data = receipt(folder, workload, samples)
        validate(data, folder, workload)
        full = panel(folder, full=True)
        data["full_history"] = full_history(
            folder, full, measure(folder, full, ENGINES[:-1])
        )
        validate_engines(data["full_history"], folder, full, ENGINES[:-1])
        data["measured_at_utc"] = datetime.now(UTC).isoformat()
        args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        print(tables(data))


if __name__ == "__main__":
    main()
