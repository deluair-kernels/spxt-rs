# Codebase ledger

## 2026-12-31 · Architecture and data

- The workspace contains the standard-library core and CLI. Production estimators accept balanced panels sorted into period-major order. W rows correspond to ascending unit IDs. The path point estimator alone takes unit-major slices. Its endpoint rows give full weight to the only neighbor.
- [Data manifest](../data/MANIFEST.md) identifies the Federal Reserve research data, compressed and decoded hashes, extraction rules and generated CSV hashes. Changes are in percentage points. Maturity adjacency is a network model. Yield estimates share a fitted curve.
- Local verification owns the release build, formatting, lint, release tests, leakage and runner exclusions, receipt arithmetic, README synchronization, live Rust/clang/SciPy comparisons and synthetic regression comparisons. The [measurement runner](../benchmarks/run_benchmarks.py) also invokes R and Stata when generating a fresh receipt.

## 2026-12-31 · Resolved

- The old instrument selector processed columns in input order. OLS and projected IV solves formed normal equations. Column-equilibrated pivoted QR now reorthogonalizes and solves in the independent column space. Structural deficiencies report rank and retained indices. The first-stage diagnostic now compares restricted and unrestricted residual sums for instrumented columns.
- The IV CLI previously ignored covariance selection. The final stage now separates KP weighting from covariance choice. HC and cluster leverage adjustments operate in projected coordinates. Bartlett HAC uses transformed period sums. Wild draws multiply each unit score by a seeded random sign.
- The KP objective now receives analytic derivative refinement. Zero-diagonal moments also apply with common-variance weighting. A singular moment covariance raises an error instead of silently switching to the identity.
- Sparse panel products and LU column traces reuse output buffers. Sparse LU networks through 128 units use exact score and information traces. The path impact calculation uses the full spectrum per draw. Larger general spatial models retain approximate derivatives.
- CSV parsing rejects duplicate headers. Static CSV fits optionally remove whole incomplete dates. Invalid CSR offsets, coordinate values, impact indices and malformed IV dimensions receive explicit errors. The old generated scale timing was retired. Generated inputs remain only for multi-model regression coverage.

## 2026-12-31 · Verification and open issues

- [Recorded comparisons](../benchmarks/results.json) include per-run coefficients and timings. The full sparse FE fit was checked against an independent dense inverse for impacts, variance and coefficient SEs. The first 1,800 panel rows in time order were used for separate pooled IV comparisons. The largest classical, HC, CRV or HAC SE discrepancy was below 1e-10. Wild bootstrap reproducibility is checked against the receipt.
- Local CSV checks on a 60-date subset rejected a missing outcome by default, retained 59 dates with explicit removal, rejected dynamic removal and reported rank 1 of 2 for a repeated regressor.
- **Medium** · StataNow 19.5 SE default spxtregress differed by 5.1924e-9 on ρ. Its separate analytic Mata calculation met 1e-10. One attempt timed out. The 307,500-row native command pilot was stopped and has no reported timing. The command includes inference, unlike the timed point kernels.
- **Medium** · The Rust kernel trails vectorized clang on the 112,200-row window. It leads on the 307,500-row window. Shared-host timings are workload-specific.
- **Medium** · No comprehensive Stata agreement claim for dynamic corrections, RE, spatial IV or inference. IV covariance is conditional on the fitted spatial error filter. Non-path Monte Carlo multipliers still depend on Neumann truncation. Extrapolation near the stability boundary requires a convergence check.
- The release gate passed on 2026-12-31 with 10 CLI and core tests and 46 regression comparisons (maximum absolute error 5.684e-13). A separate field-by-field check matched all 10,252 extracted rows to the staged archive. An independent sorted-middle calculation reproduced the medians across 90 primary and 83 full-history samples.
