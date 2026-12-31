#!/usr/bin/env python3
"""Deterministic synthetic spatial panel dataset generator for spxt-rs parity & scale benchmarks."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def rook_grid_csr(rows: int, cols: int, row_std: bool = True) -> sparse.csr_matrix:
    n = rows * cols
    r_idx: list[int] = []
    c_idx: list[int] = []
    vals: list[float] = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            nbrs = []
            if r > 0:
                nbrs.append((r - 1) * cols + c)
            if r + 1 < rows:
                nbrs.append((r + 1) * cols + c)
            if c > 0:
                nbrs.append(r * cols + (c - 1))
            if c + 1 < cols:
                nbrs.append(r * cols + (c + 1))
            w = 1.0 / len(nbrs) if row_std else 1.0
            for v in nbrs:
                r_idx.append(u)
                c_idx.append(v)
                vals.append(w)
    return sparse.csr_matrix((vals, (r_idx, c_idx)), shape=(n, n), dtype=np.float64)


def queen_grid_csr(rows: int, cols: int, row_std: bool = True) -> sparse.csr_matrix:
    n = rows * cols
    r_idx: list[int] = []
    c_idx: list[int] = []
    vals: list[float] = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            nbrs = []
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        nbrs.append(nr * cols + nc)
            w = 1.0 / len(nbrs) if row_std else 1.0
            for v in nbrs:
                r_idx.append(u)
                c_idx.append(v)
                vals.append(w)
    return sparse.csr_matrix((vals, (r_idx, c_idx)), shape=(n, n), dtype=np.float64)


def _sim_static_panel(
    w1: sparse.csr_matrix,
    w2: sparse.csr_matrix,
    n_periods: int,
    rho: float,
    lam: float,
    beta: np.ndarray,
    theta: np.ndarray | None,
    sigma: float,
    sigma_mu: float,
    with_time_fe: bool,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = w1.shape[0]
    k = len(beta)
    eye = sparse.eye(n, format="csc", dtype=np.float64)
    s1 = (eye - rho * w1.tocsc()) if rho != 0.0 else eye
    s2 = (eye - lam * w2.tocsc()) if lam != 0.0 else eye

    mu = sigma_mu * rng.standard_normal(n) if sigma_mu > 0.0 else np.zeros(n)
    gamma_t = 0.35 * np.arange(n_periods, dtype=np.float64) if with_time_fe else np.zeros(n_periods)

    x_pm = np.zeros((n_periods, n, k), dtype=np.float64)
    y_pm = np.zeros((n_periods, n), dtype=np.float64)
    for t in range(n_periods):
        xt = 0.5 * mu[:, None] + rng.standard_normal((n, k))
        x_pm[t] = xt
        eps = sigma * rng.standard_normal(n)
        ut = spsolve(s2, eps) if lam != 0.0 else eps
        rhs = mu + gamma_t[t] + xt @ beta + ut
        if theta is not None:
            rhs = rhs + (w1 @ xt) @ theta
        y_pm[t] = spsolve(s1, rhs) if rho != 0.0 else rhs
    return y_pm.reshape(-1), x_pm.reshape(-1)


def _sim_dynamic_sdm(
    w: sparse.csr_matrix,
    n_periods: int,
    tau: float,
    rho: float,
    eta: float,
    beta: np.ndarray,
    theta: np.ndarray,
    sigma: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = w.shape[0]
    k = len(beta)
    s1 = (sparse.eye(n, format="csc") - rho * w.tocsc())
    mu = 0.8 * rng.standard_normal(n)
    y_prev = np.zeros(n, dtype=np.float64)
    y_pm = np.zeros((n_periods, n), dtype=np.float64)
    x_pm = np.zeros((n_periods, n, k), dtype=np.float64)

    for step in range(15 + n_periods):
        xt = rng.standard_normal((n, k))
        rhs = (
            tau * y_prev
            + eta * (w @ y_prev)
            + xt @ beta
            + (w @ xt) @ theta
            + mu
            + sigma * rng.standard_normal(n)
        )
        yt = spsolve(s1, rhs)
        if step >= 15:
            t = step - 15
            y_pm[t] = yt
            x_pm[t] = xt
        y_prev = yt
    return y_pm.reshape(-1), x_pm.reshape(-1)


def _sim_gs2sls_sac(
    w1: sparse.csr_matrix,
    w2: sparse.csr_matrix,
    n_periods: int,
    rho: float,
    lam: float,
    beta: np.ndarray,
    gamma_endog: float,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    n = w1.shape[0]
    k = len(beta)
    eye = sparse.eye(n, format="csc")
    s1 = eye - rho * w1.tocsc()
    s2 = eye - lam * w2.tocsc()

    y_pm = np.zeros((n_periods, n), dtype=np.float64)
    x_pm = np.zeros((n_periods, n, k), dtype=np.float64)
    endog_pm = np.zeros((n_periods, n), dtype=np.float64)
    ext_pm = np.zeros((n_periods, n, 2), dtype=np.float64)

    for t in range(n_periods):
        xt = rng.standard_normal((n, k))
        zt = rng.standard_normal((n, 2))
        het = 0.3 + 0.5 * (np.arange(n) % 5) / 4.0
        eps = het * rng.standard_normal(n)
        ut = spsolve(s2, eps)
        endog_t = 0.9 * zt[:, 0] - 0.5 * zt[:, 1] + 0.3 * xt[:, 0] + 0.75 * ut + 0.3 * rng.standard_normal(n)
        rhs = 0.4 + xt @ beta + gamma_endog * endog_t + ut
        yt = spsolve(s1, rhs)
        x_pm[t] = xt
        ext_pm[t] = zt
        endog_pm[t] = endog_t
        y_pm[t] = yt

    return {
        "n_units": n,
        "n_periods": n_periods,
        "k_vars": k,
        "y_period_major": y_pm.reshape(-1).tolist(),
        "x_period_major": x_pm.reshape(-1).tolist(),
        "k_endog": 1,
        "endog_period_major": endog_pm.reshape(-1).tolist(),
        "endog_names": ["endog1"],
        "k_ext": 2,
        "ext_iv_period_major": ext_pm.reshape(-1).tolist(),
        "w1": {"kind": "rook_grid", "grid_rows": 12, "grid_cols": 12, "normalization": "row"},
        "w2": {"kind": "queen_grid", "grid_rows": 12, "grid_cols": 12, "normalization": "row"},
    }


def generate_parity_suite() -> dict:
    w_12 = rook_grid_csr(12, 12, True)
    w_10 = rook_grid_csr(10, 10, True)
    w_10_q = queen_grid_csr(10, 10, True)
    w_12_q = queen_grid_csr(12, 12, True)

    y_sar, x_sar = _sim_static_panel(
        w_12, w_12, 8, 0.45, 0.0, np.array([1.2, -0.7]), None, 0.35, 1.2, False, 101
    )
    y_sdm, x_sdm = _sim_static_panel(
        w_12, w_12, 8, 0.38, 0.0, np.array([1.0, -0.5]), np.array([0.6, 0.3]), 0.35, 1.1, False, 102
    )
    y_twfe, x_twfe = _sim_static_panel(
        w_12, w_12, 7, 0.35, 0.0, np.array([0.9, -0.4]), None, 0.35, 1.0, True, 103
    )
    y_sac, x_sac = _sim_static_panel(
        w_10, w_10_q, 8, 0.38, -0.30, np.array([1.4, -0.6]), None, 0.35, 1.0, False, 104
    )
    y_re, x_re = _sim_static_panel(
        w_10, w_10, 8, 0.42, 0.0, np.array([1.1, -0.5]), None, 0.35, 0.9, False, 105
    )
    y_dyn, x_dyn = _sim_dynamic_sdm(
        w_10, 10, 0.45, 0.30, 0.12, np.array([1.0, -0.6]), np.array([0.4, -0.2]), 0.30, 106
    )

    grid_12 = {"kind": "rook_grid", "grid_rows": 12, "grid_cols": 12, "normalization": "row"}
    grid_10 = {"kind": "rook_grid", "grid_rows": 10, "grid_cols": 10, "normalization": "row"}
    grid_10_q = {"kind": "queen_grid", "grid_rows": 10, "grid_cols": 10, "normalization": "row"}

    return {
        "logdet_check": {"w": grid_12, "rho": 0.45, "chebyshev_order": 44},
        "fe_sar": {
            "n_units": 144,
            "n_periods": 8,
            "k_vars": 2,
            "y_period_major": y_sar.tolist(),
            "x_period_major": x_sar.tolist(),
            "w1": grid_12,
            "impact_se": "delta",
        },
        "fe_sdm": {
            "n_units": 144,
            "n_periods": 8,
            "k_vars": 2,
            "y_period_major": y_sdm.tolist(),
            "x_period_major": x_sdm.tolist(),
            "w1": grid_12,
            "impact_se": "delta",
        },
        "twfe_sar": {
            "n_units": 144,
            "n_periods": 7,
            "k_vars": 2,
            "y_period_major": y_twfe.tolist(),
            "x_period_major": x_twfe.tolist(),
            "w1": grid_12,
        },
        "fe_sac": {
            "n_units": 100,
            "n_periods": 8,
            "k_vars": 2,
            "y_period_major": y_sac.tolist(),
            "x_period_major": x_sac.tolist(),
            "w1": grid_10,
            "w2": grid_10_q,
        },
        "re_sar": {
            "n_units": 100,
            "n_periods": 8,
            "k_vars": 2,
            "y_period_major": y_re.tolist(),
            "x_period_major": x_re.tolist(),
            "w1": grid_10,
            "hausman": True,
        },
        "dyn_sdm": {
            "n_units": 100,
            "n_periods": 10,
            "k_vars": 2,
            "y_period_major": y_dyn.tolist(),
            "x_period_major": x_dyn.tolist(),
            "w1": grid_10,
            "impact_se": "delta",
        },
        "gs2sls_sac": _sim_gs2sls_sac(w_12, w_12_q, 4, 0.40, 0.35, np.array([1.5, -0.8]), 1.25, 107),
    }


def generate_scale_fixture(grid_rows: int = 50, grid_cols: int = 60, n_periods: int = 10) -> dict:
    """Generates N=3,000, T=10, K=3 sparse SDM fixture (30,000 panel observations)."""
    w = rook_grid_csr(grid_rows, grid_cols, True)
    y_pm, x_pm = _sim_static_panel(
        w,
        w,
        n_periods,
        0.42,
        0.0,
        np.array([1.2, -0.7, 0.5]),
        np.array([0.45, -0.25, 0.15]),
        0.4,
        1.0,
        False,
        2026,
    )
    return {
        "n_units": grid_rows * grid_cols,
        "n_periods": n_periods,
        "k_vars": 3,
        "y_period_major": y_pm.tolist(),
        "x_period_major": x_pm.tolist(),
        "w1": {
            "kind": "rook_grid",
            "grid_rows": grid_rows,
            "grid_cols": grid_cols,
            "normalization": "row",
        },
        "logdet": "chebyshev",
        "chebyshev_order": 20,
    }
