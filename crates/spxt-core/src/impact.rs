//! LeSage & Pace (2009) Spillover Impact Decomposition (`estat impact`).
//!
//! Computes Average Direct, Indirect, and Total Impacts for static (`SAR`, `SDM`, `SAC`, `GS2SLS`)
//! and dynamic space-time (Short-Run and Long-Run) spatial panel models:
//! - Static / Short-Run reduced form: `S_k = (I - rho W)^{-1} (beta_k I + theta_k W)`
//! - Long-Run reduced form: `S_k^{LR} = ((1 - tau) I - (rho + eta) W)^{-1} (beta_k I + theta_k W)`
//! - Trace evaluation via **Exact Sparse LU** (`ExactSparseSolve`) or **$O(\text{nnz})$ Truncated Neumann Series**
//!   (`Neumann { order, mc_probes, seed }`).
//! - Uncertainty quantification via parallel (`std::thread::scope`) **Krinsky-Robb Monte Carlo**
//!   and analytical **Delta-method** standard errors, z-statistics, p-values, and 95% CIs.

use crate::error::{Result, SpxtError};
use crate::gs2sls::Gs2slsResult;
use crate::linalg::{mat_vec, psd_sqrt_factor, two_sided_p_normal, Rng64};
use crate::logdet::SparseLuFactor;
use crate::qml::QmlResult;
use crate::sparse_w::SparseW;

/// Method used to evaluate traces `tr((I - r W)^{-1})` and `tr(W (I - r W)^{-1})`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImpactTraceMethod {
    /// Exact Sparse LU solves for point estimates and finite-difference/exact derivatives.
    #[default]
    ExactSparseSolve,
    /// Truncated Neumann series `sum_{m=0}^{order} r^m W^m` (`O(nnz)` for large `N`).
    Neumann {
        /// Series truncation order (default `50`).
        order: usize,
        /// Number of Rademacher MC probes for `m >= 3` (`0` = exact sparse column/matrix traces).
        mc_probes: usize,
        /// Deterministic PRNG seed for MC trace probes.
        seed: u64,
    },
}

/// Standard-error computation method for spillover impacts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImpactSeMethod {
    /// Parallel Krinsky-Robb parametric Monte Carlo (`std::thread::scope`).
    MonteCarlo {
        /// Number of parametric draws (default `500`).
        draws: usize,
        /// Deterministic PRNG seed.
        seed: u64,
    },
    /// Analytical / finite-difference Delta-method covariance propagation.
    Delta,
}

impl Default for ImpactSeMethod {
    fn default() -> Self {
        Self::MonteCarlo {
            draws: 500,
            seed: 42,
        }
    }
}

/// Configuration for `estat impact`.
#[derive(Debug, Clone)]
pub struct ImpactConfig {
    /// Trace evaluation method.
    pub trace_method: ImpactTraceMethod,
    /// SE estimation method.
    pub se_method: ImpactSeMethod,
    /// Number of Neumann moments precomputed for fast Krinsky-Robb draws when `trace_method == ExactSparseSolve`
    /// and `N` is large.
    pub mc_neumann_order: usize,
    /// Number of Rademacher probes for fast Krinsky-Robb scalar precomputation when `N > 600`.
    pub mc_trace_probes: usize,
}

impl Default for ImpactConfig {
    fn default() -> Self {
        Self {
            trace_method: ImpactTraceMethod::ExactSparseSolve,
            se_method: ImpactSeMethod::MonteCarlo {
                draws: 500,
                seed: 42,
            },
            mc_neumann_order: 50,
            mc_trace_probes: 64,
        }
    }
}

/// Single impact metric (Direct, Indirect, or Total) with SE, z-stat, p-value, and 95% CI.
#[derive(Debug, Clone, PartialEq)]
pub struct ImpactMeasure {
    /// Point estimate.
    pub estimate: f64,
    /// Standard error.
    pub se: f64,
    /// z-statistic (`estimate / se`).
    pub z_stat: f64,
    /// Two-sided normal p-value.
    pub p_value: f64,
    /// Lower 95% confidence bound (`estimate - 1.95996 * se`).
    pub ci_low: f64,
    /// Upper 95% confidence bound (`estimate + 1.95996 * se`).
    pub ci_high: f64,
}

/// Per-regressor Direct, Indirect, and Total impact decomposition.
#[derive(Debug, Clone, PartialEq)]
pub struct RegressorImpact {
    /// Regressor name.
    pub variable: String,
    /// Average Direct Impact `(1/N) tr(S_k)`.
    pub direct: ImpactMeasure,
    /// Average Indirect (Spillover) Impact `Total - Direct`.
    pub indirect: ImpactMeasure,
    /// Average Total Impact `(1/N) 1' S_k 1`.
    pub total: ImpactMeasure,
}

/// Complete LeSage & Pace (2009) impact decomposition output.
#[derive(Debug, Clone)]
pub struct ImpactReport {
    /// Static or short-run impacts (always populated).
    pub short_run: Vec<RegressorImpact>,
    /// Long-run impacts (populated when the model is dynamic space-time).
    pub long_run: Option<Vec<RegressorImpact>>,
    /// Number of valid Krinsky-Robb draws retained (if Monte Carlo SEs used).
    pub valid_mc_draws: Option<usize>,
}

/// Model-agnostic parameter snapshot needed to compute LeSage-Pace impacts.
#[derive(Debug, Clone)]
pub struct ImpactModelSpec {
    /// Variable names for `X` (length `K`).
    pub var_names: Vec<String>,
    /// Full parameter vector `params` matching `vcov`.
    pub params: Vec<f64>,
    /// Covariance matrix of `params` (`P x P` row-major).
    pub vcov: Vec<f64>,
    /// Indices of `beta_k` within `params` (length `K`).
    pub beta_indices: Vec<usize>,
    /// Optional indices of `theta_k` (`WX`) within `params` (length `K` if SDM/GNSM).
    pub theta_indices: Option<Vec<usize>>,
    /// Index of spatial lag `rho` within `params` (if SAR/SDM/SAC).
    pub rho_index: Option<usize>,
    /// Index of time lag `tau` within `params` (if dynamic).
    pub tau_index: Option<usize>,
    /// Index of space-time lag `eta` within `params` (if dynamic with `W y_{t-1}`).
    pub eta_index: Option<usize>,
}

impl ImpactModelSpec {
    /// Extracts an `ImpactModelSpec` from a fitted `QmlResult`.
    pub fn from_qml(res: &QmlResult) -> Result<Self> {
        let k = res.k_vars;
        if k == 0 {
            return Err(SpxtError::InvalidInput(
                "cannot compute regressor impacts when k_vars == 0".to_string(),
            ));
        }
        let tau_index = res.full_param_names.iter().position(|n| n == "y_lag1");
        let eta_index = res.full_param_names.iter().position(|n| n == "W_y_lag1");
        let rho_index = res.full_param_names.iter().position(|n| n == "rho");

        let mut beta_indices = Vec::with_capacity(k);
        for name in &res.x_names {
            let idx = res
                .full_param_names
                .iter()
                .position(|n| n == name)
                .ok_or_else(|| {
                    SpxtError::InvalidInput(format!("missing beta '{name}' in QmlResult"))
                })?;
            beta_indices.push(idx);
        }
        let theta_indices = if !res.theta_wx.is_empty() {
            let mut tids = Vec::with_capacity(k);
            for name in &res.x_names {
                let wn = format!("W_{name}");
                let idx = res
                    .full_param_names
                    .iter()
                    .position(|n| n == &wn)
                    .ok_or_else(|| {
                        SpxtError::InvalidInput(format!("missing theta '{wn}' in QmlResult"))
                    })?;
                tids.push(idx);
            }
            Some(tids)
        } else {
            None
        };

        Ok(Self {
            var_names: res.x_names.clone(),
            params: res.full_params.clone(),
            vcov: res.vcov_full.clone(),
            beta_indices,
            theta_indices,
            rho_index,
            tau_index,
            eta_index,
        })
    }

    /// Extracts an `ImpactModelSpec` from a fitted `Gs2slsResult`.
    pub fn from_gs2sls(res: &Gs2slsResult) -> Result<Self> {
        let k = res.k_vars;
        if k == 0 {
            return Err(SpxtError::InvalidInput(
                "cannot compute regressor impacts when k_vars == 0".to_string(),
            ));
        }
        let var_names: Vec<String> = res.full_param_names[..k].to_vec();
        let beta_indices: Vec<usize> = (0..k).collect();
        let theta_indices = if !res.theta_wx.is_empty() {
            Some((k..2 * k).collect())
        } else {
            None
        };
        let rho_index = res.full_param_names.iter().position(|n| n == "rho");

        Ok(Self {
            var_names,
            params: res.full_params.clone(),
            vcov: res.vcov_full.clone(),
            beta_indices,
            theta_indices,
            rho_index,
            tau_index: None,
            eta_index: None,
        })
    }
}

/// Computes LeSage & Pace (2009) impacts from a `QmlResult`.
pub fn compute_impacts_from_qml(
    res: &QmlResult,
    w: &SparseW,
    config: &ImpactConfig,
) -> Result<ImpactReport> {
    let spec = ImpactModelSpec::from_qml(res)?;
    compute_impacts(&spec, w, config)
}

/// Computes LeSage & Pace (2009) impacts from a `Gs2slsResult`.
pub fn compute_impacts_from_gs2sls(
    res: &Gs2slsResult,
    w: &SparseW,
    config: &ImpactConfig,
) -> Result<ImpactReport> {
    let spec = ImpactModelSpec::from_gs2sls(res)?;
    compute_impacts(&spec, w, config)
}

/// Precomputed scalar trace and row-sum moments `(1/N) tr(W^m)` and `(1/N) 1' W^m 1` for fast Neumann evaluation.
#[derive(Debug, Clone)]
struct NeumannMoments {
    tr_norm: Vec<f64>,  // (1/N) tr(W^m) for m = 0..=order+1
    sum_norm: Vec<f64>, // (1/N) 1' W^m 1 for m = 0..=order+1
}

impl NeumannMoments {
    fn prepare(w: &SparseW, order: usize, mc_probes: usize, seed: u64) -> Result<Self> {
        let n = w.n;
        let inv_n = 1.0 / (n as f64);
        let max_m = order + 1;

        // Exact sum_norm[m] = (1/N) 1' W^m 1 via repeated SpMV starting from v = 1 (`O(max_m * nnz)`).
        let mut sum_norm = vec![0.0_f64; max_m + 1];
        let mut ones_pow = vec![1.0_f64; n];
        let mut next = vec![0.0_f64; n];
        sum_norm[0] = 1.0;
        for sm_slot in sum_norm.iter_mut().skip(1) {
            w.mul_vec_into(&ones_pow, &mut next)?;
            *sm_slot = next.iter().sum::<f64>() * inv_n;
            std::mem::swap(&mut ones_pow, &mut next);
        }

        // Traces tr(W^m) / N: m=0 is 1, m=1 is tr(W)/N, m=2 is tr(W^2)/N (all exact).
        let mut tr_norm = vec![0.0_f64; max_m + 1];
        tr_norm[0] = 1.0;
        tr_norm[1] = w.trace() * inv_n;
        if max_m >= 2 {
            tr_norm[2] = w.trace_square() * inv_n;
        }

        if max_m >= 3 {
            if mc_probes == 0 {
                // Exact column-by-column trace via parallel std::thread::scope.
                let n_threads = std::thread::available_parallelism()
                    .map(|p| p.get())
                    .unwrap_or(1)
                    .min(n.max(1));
                let chunk = n.div_ceil(n_threads).max(1);
                let mut partials = vec![vec![0.0_f64; max_m + 1]; n_threads];

                let res: Result<()> = std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(n_threads);
                    for (tid, slot) in partials.iter_mut().enumerate() {
                        let start = tid * chunk;
                        let end = ((tid + 1) * chunk).min(n);
                        if start >= end {
                            continue;
                        }
                        handles.push(s.spawn(move || -> Result<()> {
                            let mut cur = vec![0.0_f64; n];
                            let mut buf = vec![0.0_f64; n];
                            for j in start..end {
                                cur.fill(0.0);
                                cur[j] = 1.0;
                                for (m, tr_slot) in slot.iter_mut().enumerate().skip(1) {
                                    w.mul_vec_into(&cur, &mut buf)?;
                                    if m >= 3 {
                                        *tr_slot += buf[j];
                                    }
                                    std::mem::swap(&mut cur, &mut buf);
                                }
                            }
                            Ok(())
                        }));
                    }
                    for h in handles {
                        match h.join() {
                            Ok(r) => r?,
                            Err(_) => {
                                return Err(SpxtError::InvalidInput(
                                    "thread panicked in NeumannMoments".to_string(),
                                ))
                            }
                        }
                    }
                    Ok(())
                });
                res?;
                for m in 3..=max_m {
                    let s_m: f64 = partials.iter().map(|v| v[m]).sum();
                    tr_norm[m] = s_m * inv_n;
                }
            } else {
                // Parallel Rademacher Monte Carlo traces (`O(mc_probes * max_m * nnz)`).
                let n_threads = std::thread::available_parallelism()
                    .map(|p| p.get())
                    .unwrap_or(1)
                    .min(mc_probes);
                let chunk = mc_probes.div_ceil(n_threads).max(1);
                let mut partials = vec![vec![0.0_f64; max_m + 1]; n_threads];

                let res: Result<()> = std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(n_threads);
                    for (tid, slot) in partials.iter_mut().enumerate() {
                        let start = tid * chunk;
                        let end = ((tid + 1) * chunk).min(mc_probes);
                        if start >= end {
                            continue;
                        }
                        handles.push(s.spawn(move || -> Result<()> {
                            let mut z0 = vec![0.0_f64; n];
                            let mut cur = vec![0.0_f64; n];
                            let mut buf = vec![0.0_f64; n];
                            for r in start..end {
                                let mut rng = Rng64::from_seed(
                                    seed ^ ((r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                                );
                                for x in &mut z0 {
                                    *x = rng.next_rademacher();
                                }
                                cur.copy_from_slice(&z0);
                                for (m, tr_slot) in slot.iter_mut().enumerate().skip(1) {
                                    w.mul_vec_into(&cur, &mut buf)?;
                                    if m >= 3 {
                                        let dot: f64 =
                                            z0.iter().zip(buf.iter()).map(|(a, b)| a * b).sum();
                                        *tr_slot += dot;
                                    }
                                    std::mem::swap(&mut cur, &mut buf);
                                }
                            }
                            Ok(())
                        }));
                    }
                    for h in handles {
                        match h.join() {
                            Ok(r) => r?,
                            Err(_) => {
                                return Err(SpxtError::InvalidInput(
                                    "thread panicked in MC NeumannMoments".to_string(),
                                ))
                            }
                        }
                    }
                    Ok(())
                });
                res?;
                let inv_np = inv_n / (mc_probes as f64);
                for m in 3..=max_m {
                    let s_m: f64 = partials.iter().map(|v| v[m]).sum();
                    tr_norm[m] = s_m * inv_np;
                }
            }
        }

        Ok(Self { tr_norm, sum_norm })
    }

    /// Evaluates `(a0, a1, b0, b1)` at effective spatial coefficient `r`:
    /// - `a0 = (1/N) tr((I - r W)^{-1})`
    /// - `a1 = (1/N) tr(W (I - r W)^{-1})`
    /// - `b0 = (1/N) 1' (I - r W)^{-1} 1`
    /// - `b1 = (1/N) 1' W (I - r W)^{-1} 1`
    fn eval_scalars(&self, r: f64, order: usize) -> (f64, f64, f64, f64) {
        let mut a0 = 0.0_f64;
        let mut a1 = 0.0_f64;
        let mut b0 = 0.0_f64;
        let mut b1 = 0.0_f64;
        let mut r_pow = 1.0_f64;
        for m in 0..=order {
            a0 += r_pow * self.tr_norm[m];
            a1 += r_pow * self.tr_norm[m + 1];
            b0 += r_pow * self.sum_norm[m];
            b1 += r_pow * self.sum_norm[m + 1];
            r_pow *= r;
        }
        (a0, a1, b0, b1)
    }
}

/// Evaluates exact `(a0, a1, b0, b1)` via Sparse LU solves on `(I - r W)`.
fn exact_sparse_scalars(w: &SparseW, r: f64) -> Result<(f64, f64, f64, f64)> {
    let n = w.n;
    let inv_n = 1.0 / (n as f64);
    if r == 0.0 {
        let ones = vec![1.0_f64; n];
        let w1 = w.mul_vec(&ones)?;
        let a0 = 1.0;
        let a1 = w.trace() * inv_n;
        let b0 = 1.0;
        let b1 = w1.iter().sum::<f64>() * inv_n;
        return Ok((a0, a1, b0, b1));
    }
    let lu = SparseLuFactor::factorize_i_minus_rho_w(w, r)?;
    let lu_ref = &lu;
    let ones = vec![1.0_f64; n];
    let inv_ones = lu.solve(&ones)?;
    let w_inv_ones = w.mul_vec(&inv_ones)?;
    let b0 = inv_ones.iter().sum::<f64>() * inv_n;
    let b1 = w_inv_ones.iter().sum::<f64>() * inv_n;

    // Parallel column solves for exact trace of (I - r W)^{-1} and W (I - r W)^{-1}.
    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(n.max(1));
    let chunk = n.div_ceil(n_threads).max(1);
    let mut partials = vec![(0.0_f64, 0.0_f64); n_threads];

    let res: Result<()> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for (tid, slot) in partials.iter_mut().enumerate() {
            let start = tid * chunk;
            let end = ((tid + 1) * chunk).min(n);
            if start >= end {
                continue;
            }
            handles.push(s.spawn(move || -> Result<()> {
                let mut e_j = vec![0.0_f64; n];
                let mut col = vec![0.; n];
                let mut y = vec![0.; n];
                let mut z = vec![0.; n];
                let mut tr0 = 0.0_f64;
                let mut tr1 = 0.0_f64;
                for j in start..end {
                    e_j[j] = 1.0;
                    lu_ref.solve_into(&e_j, &mut col, &mut y, &mut z);
                    e_j[j] = 0.0;
                    tr0 += col[j];
                    // Entry j of W * col = dot(row_j(W), col)
                    let mut wcol_j = 0.0_f64;
                    for p in w.row_ptr[j]..w.row_ptr[j + 1] {
                        wcol_j += w.vals[p] * col[w.col_idx[p]];
                    }
                    tr1 += wcol_j;
                }
                *slot = (tr0, tr1);
                Ok(())
            }));
        }
        for h in handles {
            match h.join() {
                Ok(r) => r?,
                Err(_) => {
                    return Err(SpxtError::InvalidInput(
                        "thread panicked in exact_sparse_scalars".to_string(),
                    ))
                }
            }
        }
        Ok(())
    });
    res?;
    let a0 = partials.iter().map(|x| x.0).sum::<f64>() * inv_n;
    let a1 = partials.iter().map(|x| x.1).sum::<f64>() * inv_n;
    Ok((a0, a1, b0, b1))
}

/// Computes LeSage & Pace (2009) Direct, Indirect, and Total impacts from an `ImpactModelSpec`.
pub fn compute_impacts(
    spec: &ImpactModelSpec,
    w: &SparseW,
    config: &ImpactConfig,
) -> Result<ImpactReport> {
    let k = spec.var_names.len();
    let p = spec.params.len();
    if spec.beta_indices.len() != k
        || spec.theta_indices.as_ref().is_some_and(|v| v.len() != k)
        || spec
            .beta_indices
            .iter()
            .chain(spec.theta_indices.iter().flatten())
            .chain(&spec.rho_index)
            .chain(&spec.tau_index)
            .chain(&spec.eta_index)
            .any(|&idx| idx >= p)
        || spec.params.iter().chain(&spec.vcov).any(|v| !v.is_finite())
    {
        return Err(SpxtError::InvalidInput(
            "invalid impact indices or non-finite parameters/covariance".into(),
        ));
    }
    if spec.vcov.len() != p * p {
        return Err(SpxtError::DimensionMismatch {
            expected: p * p,
            got: spec.vcov.len(),
            context: "ImpactModelSpec vcov".to_string(),
        });
    }
    let bounds = w.eigen_bounds()?;
    let is_dynamic = spec.tau_index.is_some();

    let eval_mode = |params: &[f64], long_run: bool| -> (f64, f64) {
        let rho = spec.rho_index.map(|i| params[i]).unwrap_or(0.0);
        if !long_run {
            (rho, 1.0)
        } else {
            let tau = spec.tau_index.map(|i| params[i]).unwrap_or(0.0);
            let eta = spec.eta_index.map(|i| params[i]).unwrap_or(0.0);
            let denom = 1.0 - tau;
            ((rho + eta) / denom, 1.0 / denom)
        }
    };

    // On a normalized path the finite spectrum gives exact draw-specific
    // multipliers even near the unit root where a short Neumann sum fails.
    let path = matches!(config.trace_method, ImpactTraceMethod::ExactSparseSolve)
        && w.n >= 2
        && (0..w.n).all(|i| {
            let entries = w.row_ptr[i]..w.row_ptr[i + 1];
            let degree = if i == 0 || i + 1 == w.n { 1 } else { 2 };
            entries.len() == degree
                && entries
                    .into_iter()
                    .all(|j| w.col_idx[j].abs_diff(i) == 1 && w.vals[j] == 1. / degree as f64)
        });
    let spectrum = path.then(|| crate::chain::spectrum(w.n));
    let path_scalars = |ev: &[f64], r: f64| {
        let (mut a0, mut a1) = (0., 0.);
        for &v in ev {
            let m = 1. / (1. - r * v);
            a0 += m;
            a1 += v * m;
        }
        let total = 1. / (1. - r);
        (a0 / ev.len() as f64, a1 / ev.len() as f64, total, total)
    };
    // Prepare Neumann moments if needed (either Neumann trace method OR Monte Carlo SEs).
    let neumann_info = match config.trace_method {
        ImpactTraceMethod::Neumann {
            order,
            mc_probes,
            seed,
        } => Some((NeumannMoments::prepare(w, order, mc_probes, seed)?, order)),
        ImpactTraceMethod::ExactSparseSolve => match config.se_method {
            ImpactSeMethod::MonteCarlo { .. } if path => None,
            ImpactSeMethod::MonteCarlo { seed, .. } => {
                let probes = if w.n <= 600 {
                    0
                } else {
                    config.mc_trace_probes
                };
                Some((
                    NeumannMoments::prepare(w, config.mc_neumann_order, probes, seed)?,
                    config.mc_neumann_order,
                ))
            }
            ImpactSeMethod::Delta => None,
        },
    };

    let get_scalars = |r: f64| -> Result<(f64, f64, f64, f64)> {
        match config.trace_method {
            ImpactTraceMethod::ExactSparseSolve => {
                if let Some(ev) = &spectrum {
                    Ok(path_scalars(ev, r))
                } else {
                    exact_sparse_scalars(w, r)
                }
            }
            ImpactTraceMethod::Neumann { order, .. } => {
                let (ref nm, _) = neumann_info.as_ref().ok_or_else(|| {
                    SpxtError::InvalidInput("missing Neumann moments".to_string())
                })?;
                Ok(nm.eval_scalars(r, order))
            }
        }
    };

    let compute_point_vec =
        |params: &[f64], long_run: bool, scalars: (f64, f64, f64, f64)| -> Vec<(f64, f64, f64)> {
            let (_, scale) = eval_mode(params, long_run);
            let (a0, a1, b0, b1) = scalars;
            let mut out = Vec::with_capacity(k);
            for j in 0..k {
                let b = params[spec.beta_indices[j]] * scale;
                let th = spec
                    .theta_indices
                    .as_ref()
                    .map(|tids| params[tids[j]] * scale)
                    .unwrap_or(0.0);
                let di = b * a0 + th * a1;
                let ti = b * b0 + th * b1;
                let ii = ti - di;
                out.push((di, ii, ti));
            }
            out
        };

    let (r_sr, _) = eval_mode(&spec.params, false);
    if !r_sr.is_finite() || r_sr <= bounds.rho_min || r_sr >= bounds.rho_max {
        return Err(SpxtError::InvalidInput(format!(
            "spatial parameter rho={r_sr:.4} lies outside stability bounds ({:.4}, {:.4})",
            bounds.rho_min, bounds.rho_max
        )));
    }
    let sc_sr = get_scalars(r_sr)?;
    let pt_sr = compute_point_vec(&spec.params, false, sc_sr);

    let sc_lr = if is_dynamic {
        let tau0 = spec.tau_index.map(|i| spec.params[i]).unwrap_or(0.0);
        let (r_lr, _) = eval_mode(&spec.params, true);
        if !tau0.is_finite()
            || tau0 >= 1.0
            || !r_lr.is_finite()
            || r_lr <= bounds.rho_min
            || r_lr >= bounds.rho_max
        {
            return Err(SpxtError::InvalidInput(format!(
                "long-run spatial persistence (rho+eta)/(1-tau)={r_lr:.4} lies outside stability bounds ({:.4}, {:.4})",
                bounds.rho_min, bounds.rho_max
            )));
        }
        Some(get_scalars(r_lr)?)
    } else {
        None
    };
    let pt_lr = sc_lr.map(|s| compute_point_vec(&spec.params, true, s));

    // Compute SEs via Monte Carlo (Krinsky-Robb) or Delta method.
    let (ses_sr, ses_lr, valid_mc_draws) = match config.se_method {
        ImpactSeMethod::Delta => {
            let se_sr = compute_delta_ses(spec, bounds, &pt_sr, sc_sr, false, &get_scalars)?;
            let se_lr = if let (Some(pt), Some(sc)) = (&pt_lr, sc_lr) {
                Some(compute_delta_ses(spec, bounds, pt, sc, true, &get_scalars)?)
            } else {
                None
            };
            (se_sr, se_lr, None)
        }
        ImpactSeMethod::MonteCarlo { draws, seed } => {
            if draws < 2 {
                return Err(SpxtError::InvalidInput(
                    "Monte Carlo draws must be >= 2".to_string(),
                ));
            }
            // Exact path spectrum or truncated draw multipliers recentered at the point estimate.
            let draw_scalars = |r: f64| -> Result<(f64, f64, f64, f64)> {
                if let Some(ev) = &spectrum {
                    return Ok(path_scalars(ev, r));
                }
                let (nm, order) = neumann_info.as_ref().ok_or_else(|| {
                    SpxtError::InvalidInput("missing Neumann moments for MC".into())
                })?;
                Ok(nm.eval_scalars(r, *order))
            };
            let nm_sr = draw_scalars(r_sr)?;
            let sr_bias = (
                sc_sr.0 - nm_sr.0,
                sc_sr.1 - nm_sr.1,
                sc_sr.2 - nm_sr.2,
                sc_sr.3 - nm_sr.3,
            );
            let lr_bias = if is_dynamic {
                let (r_lr, _) = eval_mode(&spec.params, true);
                let nm_lr = draw_scalars(r_lr)?;
                let sc = sc_lr.unwrap_or(nm_lr);
                Some((
                    sc.0 - nm_lr.0,
                    sc.1 - nm_lr.1,
                    sc.2 - nm_lr.2,
                    sc.3 - nm_lr.3,
                ))
            } else {
                None
            };

            let factor = psd_sqrt_factor(p, &spec.vcov)?;
            let n_threads = std::thread::available_parallelism()
                .map(|t| t.get())
                .unwrap_or(1)
                .min(draws);
            let chunk = draws.div_ceil(n_threads).max(1);
            type ImpactVec = Vec<(f64, f64, f64)>;
            type McThreadBatch = Vec<(ImpactVec, Option<ImpactVec>)>;
            let mut thread_samples: Vec<McThreadBatch> = vec![Vec::new(); n_threads];

            let res: Result<()> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                for (tid, slot) in thread_samples.iter_mut().enumerate() {
                    let start = tid * chunk;
                    let end = ((tid + 1) * chunk).min(draws);
                    if start >= end {
                        continue;
                    }
                    let factor_ref = &factor;
                    handles.push(s.spawn(move || -> Result<()> {
                        let mut z = vec![0.0_f64; p];
                        let mut draw_p = vec![0.; p];
                        for d_idx in start..end {
                            let mut rng = Rng64::from_seed(
                                seed ^ ((d_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                            );
                            for zi in &mut z {
                                *zi = rng.next_normal();
                            }
                            for ((v, mu), row) in draw_p
                                .iter_mut()
                                .zip(&spec.params)
                                .zip(factor_ref.chunks_exact(p.max(1)))
                            {
                                *v = mu + row.iter().zip(&z).map(|(a, b)| a * b).sum::<f64>();
                            }
                            let (r_d_sr, _) = eval_mode(&draw_p, false);
                            if r_d_sr <= bounds.rho_min + 1e-4 || r_d_sr >= bounds.rho_max - 1e-4 {
                                continue;
                            }
                            let mut sc_d_sr = draw_scalars(r_d_sr)?;
                            sc_d_sr.0 += sr_bias.0;
                            sc_d_sr.1 += sr_bias.1;
                            sc_d_sr.2 += sr_bias.2;
                            sc_d_sr.3 += sr_bias.3;
                            let imp_sr = compute_point_vec(&draw_p, false, sc_d_sr);

                            let imp_lr = if is_dynamic {
                                let tau_d = spec.tau_index.map(|i| draw_p[i]).unwrap_or(0.0);
                                if tau_d >= 0.999 {
                                    continue;
                                }
                                let (r_d_lr, _) = eval_mode(&draw_p, true);
                                if r_d_lr <= bounds.rho_min + 1e-4
                                    || r_d_lr >= bounds.rho_max - 1e-4
                                {
                                    continue;
                                }
                                let mut sc_d_lr = draw_scalars(r_d_lr)?;
                                if let Some(lb) = lr_bias {
                                    sc_d_lr.0 += lb.0;
                                    sc_d_lr.1 += lb.1;
                                    sc_d_lr.2 += lb.2;
                                    sc_d_lr.3 += lb.3;
                                }
                                Some(compute_point_vec(&draw_p, true, sc_d_lr))
                            } else {
                                None
                            };
                            slot.push((imp_sr, imp_lr));
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    match h.join() {
                        Ok(r) => r?,
                        Err(_) => {
                            return Err(SpxtError::InvalidInput(
                                "thread panicked in Krinsky-Robb impact draws".to_string(),
                            ))
                        }
                    }
                }
                Ok(())
            });
            res?;

            let mut all_sr = Vec::new();
            let mut all_lr = Vec::new();
            for ts in thread_samples {
                for (sr, lr) in ts {
                    all_sr.push(sr);
                    if let Some(l) = lr {
                        all_lr.push(l);
                    }
                }
            }
            let n_valid = all_sr.len();
            if n_valid < 2 {
                return Err(SpxtError::NonConvergence {
                    iterations: draws,
                    residual: 0.0,
                });
            }
            let se_sr = sample_sds(k, &all_sr);
            let se_lr = if is_dynamic {
                Some(sample_sds(k, &all_lr))
            } else {
                None
            };
            (se_sr, se_lr, Some(n_valid))
        }
    };

    let build_measures =
        |pts: &[(f64, f64, f64)], ses: &[(f64, f64, f64)]| -> Vec<RegressorImpact> {
            (0..k)
                .map(|j| RegressorImpact {
                    variable: spec.var_names[j].clone(),
                    direct: make_measure(pts[j].0, ses[j].0),
                    indirect: make_measure(pts[j].1, ses[j].1),
                    total: make_measure(pts[j].2, ses[j].2),
                })
                .collect()
        };

    let short_run = build_measures(&pt_sr, &ses_sr);
    let long_run = match (&pt_lr, &ses_lr) {
        (Some(pt), Some(se)) => Some(build_measures(pt, se)),
        _ => None,
    };

    Ok(ImpactReport {
        short_run,
        long_run,
        valid_mc_draws,
    })
}

fn compute_delta_ses<F>(
    spec: &ImpactModelSpec,
    bounds: crate::sparse_w::StabilityBounds,
    _pt: &[(f64, f64, f64)],
    sc0: (f64, f64, f64, f64),
    long_run: bool,
    get_scalars: &F,
) -> Result<Vec<(f64, f64, f64)>>
where
    F: Fn(f64) -> Result<(f64, f64, f64, f64)>,
{
    let k = spec.var_names.len();
    let p = spec.params.len();
    let rho0 = spec.rho_index.map(|i| spec.params[i]).unwrap_or(0.0);
    let tau0 = spec.tau_index.map(|i| spec.params[i]).unwrap_or(0.0);
    let eta0 = spec.eta_index.map(|i| spec.params[i]).unwrap_or(0.0);
    let denom = if long_run { 1.0 - tau0 } else { 1.0 };
    let r0 = if long_run {
        (rho0 + eta0) / denom
    } else {
        rho0
    };
    let scale = 1.0 / denom;

    // Derivative of scalar traces wrt effective spatial persistence `r`: central difference bounded inside stability domain.
    let margin = (r0 - bounds.rho_min).min(bounds.rho_max - r0);
    let h = 1e-5_f64.min(1e-4 * margin);
    let (da0_dr, da1_dr, db0_dr, db1_dr) =
        if spec.rho_index.is_some() || (long_run && spec.eta_index.is_some()) {
            let scp = get_scalars(r0 + h)?;
            let scm = get_scalars(r0 - h)?;
            (
                (scp.0 - scm.0) / (2.0 * h),
                (scp.1 - scm.1) / (2.0 * h),
                (scp.2 - scm.2) / (2.0 * h),
                (scp.3 - scm.3) / (2.0 * h),
            )
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

    let mut out = Vec::with_capacity(k);
    for j in 0..k {
        let b_idx = spec.beta_indices[j];
        let b = spec.params[b_idx];
        let th_idx_opt = spec.theta_indices.as_ref().map(|t| t[j]);
        let th = th_idx_opt.map(|i| spec.params[i]).unwrap_or(0.0);

        let mut g_di = vec![0.0_f64; p];
        let mut g_ti = vec![0.0_f64; p];
        let mut g_ii = vec![0.0_f64; p];

        g_di[b_idx] = scale * sc0.0;
        g_ti[b_idx] = scale * sc0.2;
        if let Some(ti_idx) = th_idx_opt {
            g_di[ti_idx] = scale * sc0.1;
            g_ti[ti_idx] = scale * sc0.3;
        }
        let d_di_dr = scale * (b * da0_dr + th * da1_dr);
        let d_ti_dr = scale * (b * db0_dr + th * db1_dr);
        if let Some(ri) = spec.rho_index {
            g_di[ri] = d_di_dr * scale;
            g_ti[ri] = d_ti_dr * scale;
        }
        if long_run {
            if let Some(ei) = spec.eta_index {
                g_di[ei] = d_di_dr * scale;
                g_ti[ei] = d_ti_dr * scale;
            }
            if let Some(ti) = spec.tau_index {
                let di0 = scale * (b * sc0.0 + th * sc0.1);
                let ti0 = scale * (b * sc0.2 + th * sc0.3);
                g_di[ti] = di0 * scale + d_di_dr * r0 * scale;
                g_ti[ti] = ti0 * scale + d_ti_dr * r0 * scale;
            }
        }
        for i in 0..p {
            g_ii[i] = g_ti[i] - g_di[i];
        }

        let quad = |g: &[f64]| -> f64 {
            let vg = mat_vec(p, p, &spec.vcov, g);
            let var: f64 = g.iter().zip(vg.iter()).map(|(a, b)| a * b).sum();
            var.max(0.0).sqrt()
        };
        out.push((quad(&g_di), quad(&g_ii), quad(&g_ti)));
    }
    Ok(out)
}

fn sample_sds(k: usize, draws: &[Vec<(f64, f64, f64)>]) -> Vec<(f64, f64, f64)> {
    let m = draws.len() as f64;
    let mut out = Vec::with_capacity(k);
    for j in 0..k {
        let mut s_di = 0.0;
        let mut s_ii = 0.0;
        let mut s_ti = 0.0;
        for d in draws {
            s_di += d[j].0;
            s_ii += d[j].1;
            s_ti += d[j].2;
        }
        let m_di = s_di / m;
        let m_ii = s_ii / m;
        let m_ti = s_ti / m;
        let mut v_di = 0.0;
        let mut v_ii = 0.0;
        let mut v_ti = 0.0;
        for d in draws {
            v_di += (d[j].0 - m_di).powi(2);
            v_ii += (d[j].1 - m_ii).powi(2);
            v_ti += (d[j].2 - m_ti).powi(2);
        }
        let denom = (draws.len() - 1) as f64;
        out.push((
            (v_di / denom).sqrt(),
            (v_ii / denom).sqrt(),
            (v_ti / denom).sqrt(),
        ));
    }
    out
}

fn make_measure(estimate: f64, se: f64) -> ImpactMeasure {
    const Z95: f64 = 1.959_963_984_540_054;
    let z = if se > 0.0 { estimate / se } else { 0.0 };
    let p = if se > 0.0 { two_sided_p_normal(z) } else { 1.0 };
    ImpactMeasure {
        estimate,
        se,
        z_stat: z,
        p_value: p,
        ci_low: estimate - Z95 * se,
        ci_high: estimate + Z95 * se,
    }
}
