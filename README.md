# spxt-rs

Sparse-matrix spatial panel econometrics engine in Pure Base Rust (`std`-only, `#![forbid(unsafe_code)]`, zero external runtime dependencies), replacing Stata `spxtregress`, `xsmle`, `spivregress`, and `estat impact` workflows.

## Implemented Estimators & Engines

1. **Sparse Spatial Weights & Log-Determinant Engine (`spxt_core::sparse_w`, `spxt_core::logdet`):**
   - Compressed Sparse Row (`SparseW`) construction from COO, dense, Rook/Queen grids, $k$-NN, and inverse-distance coordinates with `RowStandardized`, `MinMax`, and `Spectral` normalizations.
   - Arnoldi + Wilkinson QR eigenvalue stability interval `(1 / lambda_min, 1 / lambda_max)` for $(I - \rho W)$.
   - **Exact Sparse LU** (`SparseLuFactor`, Gilbert-Peierls left-looking sparse LU with Reverse Cuthill-McKee ordering and partial pivoting) for exact $\ln |I - \rho W|$ and $(I - \rho W)^{-1} b$ solves.
   - **Pace & LeSage (2004) Chebyshev Polynomial Traces** (`ChebyshevLogDet`, parallel rolling doubling $T_{2k} = 2 T_k^2 - I$) matching exact Sparse LU to `3.197e-14`.
   - **Pace & Barry (1999) Monte Carlo Power-Series Traces** (`PaceBarryLogDet`, $O(\text{nnz})$ Rademacher probes with exact analytical $\text{tr}(W)$ and $\text{tr}(W^2)$) for large $N \ge 5{,}000$.

2. **Spatial Panel QML (`spxt_core::qml`, `spxtregress` / `xsmle`):**
   - **SAR**, **SEM**, **SDM**, and **SAC** (with distinct $W_1, W_2$ and optional $W_1 X$ in SAC).
   - **Pooled**, **Individual FE**, **Time FE**, **Two-Way FE** (`LeeYuMode::Transformation` via orthonormal Helmert $F_{T,T-1}$ / $F_{N,N-1}$ and `DirectBiasCorrected`), and **Random Effects** (Baltagi-Song-Koh / Kapoor-Kelejian-Prucha GLS likelihood).
   - **Dynamic Space-Time Panels** ($y_t = \tau y_{t-1} + \rho W y_t + \eta W y_{t-1} + X_t \beta + W X_t \theta + \mu + \varepsilon_t$) with Yu, de Jong & Lee (2008) finite-$T$ analytical bias correction.
   - **OIM**, unit-level **Huber-White**, and **Cluster-robust** sandwich covariance matrices plus the **Mutl-Pfaffermayr Spatial Hausman Test** (`spatial_hausman_test`).

3. **Spatial IV / GS2SLS (`spxt_core::gs2sls`, `spivregress`):**
   - Kelejian & Prucha (1998, 2010) Generalized Spatial 2SLS for SAR, SEM, SDM, and SAC/SARAR with multiple weight matrices $W_1, W_2$, exogenous spatial-lag instruments $[X, W_1 X, W_1^2 X, W_2 X]$, **user-supplied endogenous regressors + external instruments**, 2-step heteroskedasticity-consistent KP-GMM $\hat{\lambda}$ (zero-diagonal moment matrices), and heteroskedastic-consistent 2SLS covariance.

4. **LeSage & Pace (2009) Spillover Impact Decomposition (`spxt_core::impact`, `estat impact`):**
   - Exact sparse-solve (`ExactSparseSolve`) and $O(\text{nnz})$ truncated Neumann power-series (`Neumann`) decomposition of **Average Direct, Indirect, and Total Impacts** for static and dynamic space-time (**Short-Run** and **Long-Run**) models.
   - Parallel (`std::thread::scope`) **Krinsky-Robb Monte Carlo** and analytical **Delta-method** standard errors, $z$-statistics, $p$-values, and 95% confidence intervals.

## CLI Usage

```bash
cargo build --release
./target/release/spxt xsmle --csv panel.csv --w weights.json --x x1,x2 --model sdm --effect ind --impact --hausman --pretty
./target/release/spxt spivregress --csv panel.csv --w1 w1.json --w2 w2.json --x x1 --endog treat --iv z1,z2 --model sac --impact --pretty
./target/release/spxt logdet --input logdet_spec.json --pretty
./target/release/spxt impact --input impact_spec.json --pretty
```

## Measured Benchmarks & Numerical Parity

Receipt: [`benchmarks/results.json`](benchmarks/results.json) (measured `2026-12-31T01:52:12Z` on Apple M5; workload: $N = 3{,}000 \times T = 10$ [`30,000` obs] Individual FE SDM QML with Chebyshev `order=20` + OIM SEs + LeSage-Pace Impact with `500` Krinsky-Robb draws, plus 7-model parity suite).

**Thread-count disclosure:** Pure Rust `spxt` uses `std::thread::available_parallelism()` (10 threads on Apple M5) for parallel Chebyshev trace preparation, sparse LU trace extraction, and Krinsky-Robb Monte Carlo draws; Python (`NumPy` + `SciPy` `splu` / `optimize`) executes on `1` thread (note Rust timing also includes CLI startup and reading/parsing the 120,000-float JSON payload).

| Engine | Threads | Median Time | Peak RSS | Speedup vs Python |
|---|---:|---:|---:|---:|
| **Rust (`spxt scale`, release)** | **10** | **358.522 ms** | **89.5 MiB** | **1.54x** |
| Python (`NumPy` / `SciPy splu`) | 1 | 551.231 ms | 102.844 MiB | 1.00x |

- **Sparse-LU vs Chebyshev log-determinant (`order=44`):** `abs_diff = 3.197e-14` (`<= 1e-10`).
- **Cross-engine parity (`46` checks across Sparse-LU, Lee-Yu FE SAR/SDM/TWFE/SAC, Dynamic Short/Long-Run Impacts, and KP-2010 GS2SLS SAC vs Python `SciPy`):** `max_abs_diff = 2.538e-10`, `max_rel_diff = 5.903e-10` (`<= 1e-9`).

## Local Verification

```bash
./scripts/verify.sh
```
