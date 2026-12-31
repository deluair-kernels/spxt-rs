# spxt-rs

Spatial panel models, spatial IV and spillover estimates in safe, standard-library Rust. The CLI accepts CSV and JSON. The library exposes the fitted coefficients, covariance matrices and sparse operators.

## US Treasury curve

How much do adjacent maturities move together after accounting for the previous change? The [Federal Reserve curve extract](data/MANIFEST.md) gives 30 maturities and 3,740 usable dates from January 5, 2012 through December 18, 2026. Each observation is a change in a fitted zero-coupon yield, in percentage points. The 112,200-row regression is

```text
change[i,t] = maturity_effect[i] + β change[i,t-1] + ρ (W change[t])[i] + error[i,t].
```

Interior maturities average their two neighbors. Each endpoint uses its sole neighbor. The estimated ρ of 0.9713 reflects strong co-movement along a smoothed curve. The previous change's small negative slope becomes a total response of about −0.028 after spatial feedback. These are descriptive derivatives of the fitted model. Common shocks, curve construction and the lagged outcome preclude a causal interpretation here.

The general sparse QML fit uses the individual FE transformation, observed-information coefficient SEs and 500 retained Monte Carlo draws for impact SEs. Impacts are averages of the diagonal, off-diagonal row sum and full row sum of β(I − ρW)⁻¹. The timing tables cover the same window and the full available history. All three tables come from [results.json](benchmarks/results.json).

| Quantity | Estimate | SE |
|---|---:|---:|
| Previous change (β) | -0.0007954456 | 0.0002505037 |
| Neighbor change (ρ) | 0.9712937702 | 0.0002099681 |
| Direct | -0.0037009492 | 0.0011527904 |
| Indirect | -0.0240089106 | 0.0074881230 |
| Total | -0.0277098598 | 0.0086408306 |

**112,200 rows, 2012-01-05 to 2026-12-18**

| Engine | Compute ms | Wall ms | Compute / Rust | Wall / Rust | Max abs. Δβ | Max abs. Δρ |
|---|---:|---:|---:|---:|---:|---:|
| Rust | 0.075291 | 9.993875 | 1.00× | 1.00× | 0.0000e+00 | 0.0000e+00 |
| clang | 0.067000 | 16.064083 | 0.89× | 1.61× | 3.5779e-18 | 2.2204e-16 |
| Python | 1.088792 | 305.458583 | 14.46× | 30.56× | 3.5779e-18 | 3.3307e-16 |
| R | 10.716200 | 181.007250 | 142.33× | 18.11× | 9.5301e-17 | 1.0991e-14 |
| Stata Mata | 4.000000 | 1,007.480125 | 53.13× | 100.81× | 1.3116e-15 | 8.3933e-14 |
| Stata spxtregress | 94,912.000000 | 96,441.391208 | 1,260,602.20× | 9,650.05× | 8.2005e-11 | 5.1924e-09 |

**307,500 rows, 1985-11-27 to 2026-12-18**

| Engine | Compute ms | Wall ms | Compute / Rust | Wall / Rust | Max abs. Δβ | Max abs. Δρ |
|---|---:|---:|---:|---:|---:|---:|
| Rust | 0.203500 | 30.094125 | 1.00× | 1.00× | 0.0000e+00 | 0.0000e+00 |
| clang | 0.233000 | 48.889000 | 1.14× | 1.62× | 4.2175e-17 | 1.3323e-15 |
| Python | 2.656625 | 335.658792 | 13.05× | 11.15× | 1.1384e-17 | 1.1102e-16 |
| R | 16.331911 | 160.441667 | 80.26× | 5.33× | 4.4904e-15 | 1.7675e-13 |
| Stata Mata | 10.000000 | 1,205.564375 | 49.14× | 40.06× | 1.8814e-15 | 4.3299e-14 |

## Reading the timings

Measured December 31, 2026 on one shared Apple M4 host running macOS 26.7.5. Each median uses 31 fresh processes for Rust and clang, seven for each other row. Ratios divide each engine's median by Rust's. Errors are the largest absolute coefficient differences from the first Rust sample. Raw samples, versions, build settings, checksums and errors are in the receipt.

- The first five rows time the concentrated within SAR fit with one regressor and a row-normalized path. Rust calls `spxt_core::chain::chain_fe_sar` on unit-major arrays. The C comparator uses clang vector intrinsics. Both use four-lane reductions and the path's cosine spectrum. The R, NumPy/SciPy and Mata implementations project out the regressor independently.
- Compute excludes startup, input and formatting. Wall includes process startup, libraries, reading the same CSV, calculation and exit. Generating that CSV and compiling are outside both timers. Rust used native CPU targeting, release optimization level 3, fat LTO and one codegen unit. C used `clang -O3 -mcpu=native`. Both point kernels are single-threaded. Clang had the lower compute median on 112,200 rows. Rust had the lower compute median on 307,500 rows and the lowest wall median on both panels.
- StataNow 19.5 SE ran both [Mata](benchmarks/score.do) and [spxtregress](benchmarks/bench_stata.do) with `timer on 1`. The latter includes native optimization, inference and output. Its ratio compares different amounts of work and does **not** measure a speedup for the full Rust suite. One additional attempt timed out at 180 seconds. All seven completed fits agreed with one another. The separate full-history spxtregress pilot was stopped before completion, so only the five point estimators appear in the larger comparison.
- The analytic implementations agree within 1e-10. Native Stata's default optimizer missed that target on ρ. Verification checks its saved results separately at 1e-8. Millisecond timer resolution and concurrent host activity limit timing precision. The full sparse CLI, other estimators and impact inference have no claimed speed ratio.

## Run locally

Use a recent stable Rust toolchain, Python with NumPy and SciPy, and clang for verification. The installed Rust library and CLI need no Python runtime.

```bash
cargo build --release
uv run --with numpy python benchmarks/prepare.py target
target/release/spxt qml --csv target/panel.csv --w target/weights.json --x x --model sar --effect ind --impact --pretty
target/release/spxt spivregress --csv target/panel.csv --w target/weights.json --x x --model sar --effect pooled --vcov crv2 --pretty
./scripts/verify.sh
```

Add `--full` to the preparation command to use 307,500 rows across the entire extract. The CSV defaults to integer `id,time` and numeric `y`. Set `--id`, `--time`, `--y` and `--x` to select columns. Rows may be unordered. Weights follow sorted unit IDs. A weights CSV uses zero-based `row,col,val` with explicit weights. Grid JSON defaults to row normalization.

Missing or nonfinite inputs fail by default. For static CSV fits, `--drop-missing-periods` removes a whole date if a selected numeric column contains a blank, NA, N/A, NaN, null, a dot or a Stata extended missing code. This preserves the weight alignment. Dynamic models reject this option. Check for time gaps before fitting lags. The parser expects one record per line.

JSON input uses `--input` or stdin. This example computes a log-determinant on the empirical network.

```bash
echo '{"w":{"kind":"rook_grid","grid_rows":1,"grid_cols":30},"rho":0.9712937701903437}' | target/release/spxt logdet
```

## Model and inference coverage

- `qml`, `spxtregress` and `xsmle` share the SAR, SEM, SDM and SAC engine. Effects include pooled, individual, time, two-way and random. Options include Lee–Yu transformations and direct corrections, dynamic space-time terms, OIM or unit sandwich inference, and a Hausman comparison. Group IDs for QML clustering are available through the library.
- `spivregress` supports separate lag and error weights, spatial instruments, `--endog` and `--iv`. Pivoted QR discards redundant instrument directions and reports deficient structural rank. The first-stage diagnostic is the smallest conventional excluded-instrument partial F across instrumented variables. Zero denotes unavailable when there is no estimable first stage. It is not a robust weak-IV test.
- IV `--vcov` accepts `classical`, `hc0` through `hc3`, `crv1` through `crv3`, `hac:4` (Bartlett lag example) and `wild:499` (unit Rademacher score draws). These apply to final-stage coefficients conditional on the spatial error filter. Leverage corrections use projected regressors, clusters are units and HAC uses summed transformed-period scores. The score bootstrap does not reestimate the error parameter. The same menu is unavailable for nonlinear QML.
- Log-determinants use sparse LU, Chebyshev or stochastic power traces. Impact inference supports delta and Monte Carlo SEs with short- and long-run effects. Exact path draws use the finite spectrum. General Monte Carlo draws use truncated Neumann multipliers, which can lose accuracy near a stability boundary.
- These commands cover selected Stata workflows. Panels must be balanced and weights fixed. The real-data benchmark validates one FE SAR specification. Dynamic bias corrections, random effects and the IV covariance conventions have no general Stata equivalence guarantee. The fast path estimates one slope, ρ and variance only.

## Reproduce the comparison

`./scripts/verify.sh` runs local formatting, lint, release tests, receipt validation, live Rust/clang/Python fits, dense impact and covariance checks, and a separate generated multi-model regression suite. No hosted CI is used. Set `SPXT_PYTHON` to select a scientific Python interpreter.

For new measurements, build the release CLI first. On macOS with Stata SE, R plus data.table and the scientific Python environment, run the following from the repository root. Set `STATA` and `RSCRIPT` to override executable locations.

```bash
/tmp/sota-venv/bin/python benchmarks/run_benchmarks.py --out target/results.json
```

The runner prints the Markdown tables. Review new measurements before replacing the tracked receipt and tables.
