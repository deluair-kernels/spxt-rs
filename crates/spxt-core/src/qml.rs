//! Spatial Panel Quasi-Maximum Likelihood (QML) estimators (`spxtregress`, `xsmle`).
//!
//! Supports:
//! - Models: **SAR**, **SEM**, **SDM**, and **SAC** (with optional `WX` in SAC/GNSM).
//! - Effects: **Pooled**, **Individual FE**, **Time FE**, **Two-Way FE**, and **Random Effects**.
//! - **Lee & Yu (2010)** orthonormal transformation (`F_{T,T-1}` / `F_{N,N-1}`) and direct analytical
//!   bias correction (`LeeYuMode::Transformation`, `DirectBiasCorrected`, `Uncorrected`).
//! - **Dynamic Space-Time Panels** (`y_t = tau y_{t-1} + rho W y_t + eta W y_{t-1} + X_t beta + ...`)
//!   with **Yu, de Jong & Lee (2008)** finite-`T` Nickell/QML bias correction.
//! - Variance estimators: **OIM**, **Huber-White** unit-robust sandwich, and **Cluster-robust** sandwich.
//! - **Spatial Hausman Test** (`spatial_hausman_test`) comparing FE vs RE QML estimates.

use crate::error::{Result, SpxtError};
use crate::linalg::{
    brent_min_with_scan, chi2_sf, invert_dense, mat_mul, mat_vec, minimize_2d_box, ols_solve,
    two_sided_p_normal,
};
use crate::logdet::{LogDetEvaluator, LogDetMethod};
use crate::sparse_w::{SparseW, StabilityBounds};
use std::collections::BTreeMap;

/// Spatial panel model specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpatialModel {
    /// Spatial Autoregressive model: `y = rho W y + X beta + eps`.
    #[default]
    Sar,
    /// Spatial Error Model: `y = X beta + u`, `u = lambda W u + eps`.
    Sem,
    /// Spatial Durbin Model: `y = rho W y + X beta + W X theta + eps`.
    Sdm,
    /// Spatial Autoregressive Combined (SARAR) model: `y = rho W1 y + X beta + u`, `u = lambda W2 u + eps`.
    Sac,
}

/// Panel fixed/random effects specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PanelEffect {
    /// Pooled spatial panel (includes intercept).
    Pooled,
    /// Individual (spatial unit) fixed effects.
    #[default]
    IndividualFe,
    /// Time fixed effects.
    TimeFe,
    /// Two-way (individual + time) fixed effects.
    TwoWayFe,
    /// Baltagi-Song-Koh / Kapoor-Kelejian-Prucha spatial random effects (includes intercept).
    RandomEffects,
}

/// Lee & Yu (2010) bias-handling mode for fixed-effects QML.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LeeYuMode {
    /// Orthonormal Helmert/eigenvector transformation (`F_{T,T-1}` / `F_{N,N-1}`) eliminating incidental parameters.
    #[default]
    Transformation,
    /// Standard within-demeaned QML followed by Lee & Yu (2010) / Yu-de Jong-Lee (2008) analytical bias subtraction.
    DirectBiasCorrected,
    /// Standard within-demeaned QML without bias adjustment.
    Uncorrected,
}

/// Covariance matrix estimator.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum VcovType {
    /// Observed / Expected Information Matrix (`H^{-1}`).
    #[default]
    Oim,
    /// Unit-level Huber-White heteroskedasticity-robust sandwich.
    HuberWhite,
    /// Cluster-robust sandwich grouped by unit cluster IDs (length `N`).
    Cluster(Vec<usize>),
}

/// Configuration for spatial panel QML estimation.
#[derive(Debug, Clone)]
pub struct QmlConfig {
    /// Spatial model (`Sar`, `Sem`, `Sdm`, `Sac`).
    pub model: SpatialModel,
    /// Panel effects (`Pooled`, `IndividualFe`, `TimeFe`, `TwoWayFe`, `RandomEffects`).
    pub effect: PanelEffect,
    /// Lee & Yu (2010) bias-correction mode.
    pub lee_yu: LeeYuMode,
    /// Whether to include time-lagged dependent variable `tau y_{t-1}` (dynamic space-time).
    pub dynamic: bool,
    /// Whether to include space-time lag `eta W y_{t-1}` when `dynamic == true`.
    pub include_spatial_time_lag: bool,
    /// Whether to also include `W1 X` in `Sac` (GNSM / SDM-SAC).
    pub include_wx_in_sac: bool,
    /// Log-determinant evaluation method for `W1` and `W2`.
    pub logdet_method: LogDetMethod,
    /// Variance-covariance estimator.
    pub vcov: VcovType,
    /// Optimization convergence tolerance.
    pub tol: f64,
}

impl Default for QmlConfig {
    fn default() -> Self {
        Self {
            model: SpatialModel::Sar,
            effect: PanelEffect::IndividualFe,
            lee_yu: LeeYuMode::Transformation,
            dynamic: false,
            include_spatial_time_lag: true,
            include_wx_in_sac: false,
            logdet_method: LogDetMethod::SparseLu,
            vcov: VcovType::Oim,
            tol: 1e-10,
        }
    }
}

/// Balanced spatial panel input data.
#[derive(Debug, Clone)]
pub struct SpatialPanelData {
    /// Number of spatial units `N`.
    pub n_units: usize,
    /// Number of time periods `T`.
    pub n_periods: usize,
    /// Number of exogenous regressors `K`.
    pub k_vars: usize,
    /// Sorted unique unit IDs (length `N`).
    pub unit_ids: Vec<i64>,
    /// Sorted unique time IDs (length `T`).
    pub time_ids: Vec<i64>,
    /// Outcome stored in period-major layout `y[t * N + i]` (length `N * T`).
    pub y_period_major: Vec<f64>,
    /// Exogenous design matrix stored in period-major layout `x[(t * N + i) * K + k]` (length `N * T * K`).
    pub x_period_major: Vec<f64>,
    /// Variable names for `X` (length `K`).
    pub var_names: Vec<String>,
}

impl SpatialPanelData {
    /// Builds a validated balanced `SpatialPanelData` from row-wise observations `(id, time, y, x_row)`.
    pub fn from_observations(
        unit_id: &[i64],
        time_id: &[i64],
        y: &[f64],
        x_row_major: &[f64],
        k_vars: usize,
        var_names: Option<Vec<String>>,
    ) -> Result<Self> {
        let n_obs = y.len();
        if n_obs == 0 {
            return Err(SpxtError::InvalidInput("empty panel dataset".to_string()));
        }
        if unit_id.len() != n_obs || time_id.len() != n_obs {
            return Err(SpxtError::DimensionMismatch {
                expected: n_obs,
                got: unit_id.len().min(time_id.len()),
                context: "SpatialPanelData unit_id/time_id".to_string(),
            });
        }
        if x_row_major.len() != n_obs * k_vars {
            return Err(SpxtError::DimensionMismatch {
                expected: n_obs * k_vars,
                got: x_row_major.len(),
                context: "SpatialPanelData x_row_major".to_string(),
            });
        }
        for &v in y.iter().chain(x_row_major.iter()) {
            if !v.is_finite() {
                return Err(SpxtError::InvalidInput(
                    "non-finite value in panel y or x".to_string(),
                ));
            }
        }

        let mut units = unit_id.to_vec();
        units.sort_unstable();
        units.dedup();
        let mut times = time_id.to_vec();
        times.sort_unstable();
        times.dedup();

        let n_units = units.len();
        let n_periods = times.len();
        if n_units < 2 || n_periods < 1 {
            return Err(SpxtError::InvalidInput(
                "panel requires at least N >= 2 units and T >= 1 periods".to_string(),
            ));
        }
        if n_units * n_periods != n_obs {
            return Err(SpxtError::InvalidInput(format!(
                "panel must be balanced: N={n_units} * T={n_periods} != n_obs={n_obs}"
            )));
        }

        let u_map: BTreeMap<i64, usize> =
            units.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        let t_map: BTreeMap<i64, usize> = times.iter().enumerate().map(|(i, &t)| (t, i)).collect();

        let mut seen = vec![false; n_obs];
        let mut y_pm = vec![0.0_f64; n_obs];
        let mut x_pm = vec![0.0_f64; n_obs * k_vars];

        for row in 0..n_obs {
            let ui = u_map[&unit_id[row]];
            let ti = t_map[&time_id[row]];
            let idx = ti * n_units + ui;
            if seen[idx] {
                return Err(SpxtError::InvalidInput(format!(
                    "duplicate panel cell (unit={}, time={})",
                    unit_id[row], time_id[row]
                )));
            }
            seen[idx] = true;
            y_pm[idx] = y[row];
            if k_vars > 0 {
                x_pm[idx * k_vars..(idx + 1) * k_vars]
                    .copy_from_slice(&x_row_major[row * k_vars..(row + 1) * k_vars]);
            }
        }

        let names = match var_names {
            Some(v) => {
                if v.len() != k_vars {
                    return Err(SpxtError::DimensionMismatch {
                        expected: k_vars,
                        got: v.len(),
                        context: "var_names".to_string(),
                    });
                }
                v
            }
            None => (0..k_vars).map(|j| format!("x{}", j + 1)).collect(),
        };

        Ok(Self {
            n_units,
            n_periods,
            k_vars,
            unit_ids: units,
            time_ids: times,
            y_period_major: y_pm,
            x_period_major: x_pm,
            var_names: names,
        })
    }

    /// Constructs a balanced panel directly from period-major arrays (`y[t * N + i]`, `x[(t * N + i) * K + k]`).
    pub fn from_period_major(
        n_units: usize,
        n_periods: usize,
        k_vars: usize,
        y_period_major: Vec<f64>,
        x_period_major: Vec<f64>,
        var_names: Option<Vec<String>>,
    ) -> Result<Self> {
        if n_units < 2 || n_periods < 1 {
            return Err(SpxtError::InvalidInput(
                "panel requires at least N >= 2 units and T >= 1 periods".to_string(),
            ));
        }
        let n_obs = n_units.checked_mul(n_periods).ok_or_else(|| {
            SpxtError::InvalidInput("panel observation count overflow".to_string())
        })?;
        let x_len = n_obs
            .checked_mul(k_vars)
            .ok_or_else(|| SpxtError::InvalidInput("panel feature count overflow".to_string()))?;
        if y_period_major.len() != n_obs || x_period_major.len() != x_len {
            return Err(SpxtError::DimensionMismatch {
                expected: n_obs,
                got: y_period_major.len(),
                context: "from_period_major".to_string(),
            });
        }
        for &v in y_period_major.iter().chain(x_period_major.iter()) {
            if !v.is_finite() {
                return Err(SpxtError::InvalidInput(
                    "non-finite value in panel y or x".to_string(),
                ));
            }
        }
        let names = match var_names {
            Some(v) => {
                if v.len() != k_vars {
                    return Err(SpxtError::DimensionMismatch {
                        expected: k_vars,
                        got: v.len(),
                        context: "var_names".to_string(),
                    });
                }
                v
            }
            None => (0..k_vars).map(|j| format!("x{}", j + 1)).collect(),
        };
        Ok(Self {
            n_units,
            n_periods,
            k_vars,
            unit_ids: (1..=n_units as i64).collect(),
            time_ids: (1..=n_periods as i64).collect(),
            y_period_major,
            x_period_major,
            var_names: names,
        })
    }
}

/// Fitted coefficient entry with standard error, z-statistic, and two-sided p-value.
#[derive(Debug, Clone, PartialEq)]
pub struct CoefEstimate {
    /// Parameter name.
    pub name: String,
    /// Point estimate.
    pub estimate: f64,
    /// Standard error.
    pub se: f64,
    /// z-statistic (`estimate / se`).
    pub z_stat: f64,
    /// Two-sided normal p-value.
    pub p_value: f64,
}

/// Result of Spatial Panel QML estimation (`spxtregress` / `xsmle`).
#[derive(Debug, Clone)]
pub struct QmlResult {
    /// Spatial model fitted.
    pub model: SpatialModel,
    /// Panel effect structure fitted.
    pub effect: PanelEffect,
    /// Lee & Yu mode applied.
    pub lee_yu: LeeYuMode,
    /// Whether dynamic space-time terms (`tau`, `eta`) were included.
    pub dynamic: bool,
    /// Number of spatial units `N`.
    pub n_units: usize,
    /// Effective estimation periods `T_eff` (`T` static, `T - 1` dynamic).
    pub t_eff: usize,
    /// Number of primary exogenous regressors `K`.
    pub k_vars: usize,
    /// Names of primary exogenous regressors `X`.
    pub x_names: Vec<String>,
    /// Linear slope estimates (`[tau?, eta?, beta..., theta_wx?, intercept?]`).
    pub linear_params: Vec<CoefEstimate>,
    /// Spatial lag parameter `rho` (present for SAR, SDM, SAC).
    pub rho: Option<CoefEstimate>,
    /// Spatial error parameter `lambda` (present for SEM, SAC).
    pub lambda: Option<CoefEstimate>,
    /// Idiosyncratic error variance `sigma_e^2`.
    pub sigma2: f64,
    /// Random-effects variance `sigma_mu^2` (for `PanelEffect::RandomEffects`).
    pub sigma_mu2: Option<f64>,
    /// Optimal RE variance ratio `phi = sigma_e^2 / (sigma_e^2 + T * sigma_mu^2)`.
    pub re_phi: Option<f64>,
    /// Maximized log-likelihood value.
    pub log_likelihood: f64,
    /// Akaike Information Criterion `-2 ll + 2 p`.
    pub aic: f64,
    /// Bayesian Information Criterion `-2 ll + p ln(N * T_eff)`.
    pub bic: f64,
    /// Full parameter names matching `full_params` and `vcov_full`.
    pub full_param_names: Vec<String>,
    /// Full parameter vector `[linear_params..., rho?, lambda?]`.
    pub full_params: Vec<f64>,
    /// Covariance matrix of `full_params` (`P x P` row-major).
    pub vcov_full: Vec<f64>,
    /// Stability bounds of `W1` (and `W2` if SAC).
    pub stability_w1: StabilityBounds,
    /// Dynamic persistence `tau` if estimated.
    pub tau: Option<f64>,
    /// Dynamic space-time lag `eta` if estimated.
    pub eta: Option<f64>,
    /// Estimated `beta` coefficients on `X` (length `K`).
    pub beta: Vec<f64>,
    /// Estimated `theta` coefficients on `W1 X` (length `K` for SDM / GNSM, else empty).
    pub theta_wx: Vec<f64>,
}

/// Spatial Hausman specification test (Mutl & Pfaffermayr 2011) comparing FE vs RE QML.
#[derive(Debug, Clone, PartialEq)]
pub struct HausmanTestResult {
    /// Chi-square test statistic `d' (V_fe - V_re)^{-1} d`.
    pub statistic: f64,
    /// Degrees of freedom.
    pub df: usize,
    /// Asymptotic p-value (`P(chi^2_df >= statistic)`).
    pub p_value: f64,
    /// Parameter names compared.
    pub compared_params: Vec<String>,
}

/// Internal stacked design matrices in transformed coordinates (`n_eff * t_star` rows).
struct PanelDesign {
    n_units: usize,
    t_eff: usize,
    n_star: usize,
    t_star: usize,
    k_vars: usize,
    /// Period-major `y_tr` (`t_star` blocks of `n_units`).
    y: Vec<f64>,
    /// Period-major `W1 y_tr` (`t_star` blocks of `n_units`).
    wy: Vec<f64>,
    /// Period-major `W2 y_tr` (for SAC).
    w2y: Vec<f64>,
    /// Period-major `W2 W1 y_tr` (for SAC).
    w2w1y: Vec<f64>,
    /// Row-major regressor matrix `Z` (`(t_star * n_units) x p_lin`).
    z: Vec<f64>,
    /// Row-major `W2 Z` (`(t_star * n_units) x p_lin`) for SEM/SAC.
    w2z: Vec<f64>,
    /// Linear parameter names (length `p_lin`).
    z_names: Vec<String>,
    /// Indices of `tau` and `eta` within `Z` if dynamic.
    tau_col: Option<usize>,
    eta_col: Option<usize>,
    /// Offset and count of `beta` and `theta_wx`.
    beta_start: usize,
    theta_start: Option<usize>,
    /// Un-transformed dynamic initial/lagged arrays for Yu-de Jong-Lee bias correction.
    lag_y_present: bool,
}

/// Fits a spatial panel QML model (`spxtregress` / `xsmle`).
pub fn estimate_qml(
    panel: &SpatialPanelData,
    w1: &SparseW,
    w2: Option<&SparseW>,
    config: &QmlConfig,
) -> Result<QmlResult> {
    let n = panel.n_units;
    if w1.n != n {
        return Err(SpxtError::DimensionMismatch {
            expected: n,
            got: w1.n,
            context: "W1 dimension vs panel N".to_string(),
        });
    }
    let w2_ref = w2.unwrap_or(w1);
    if w2_ref.n != n {
        return Err(SpxtError::DimensionMismatch {
            expected: n,
            got: w2_ref.n,
            context: "W2 dimension vs panel N".to_string(),
        });
    }
    if config.dynamic && panel.n_periods < 3 {
        return Err(SpxtError::InvalidInput(
            "dynamic space-time panel requires T >= 3 periods".to_string(),
        ));
    }
    if panel.n_periods < 2 && config.effect != PanelEffect::Pooled {
        return Err(SpxtError::InvalidInput(
            "FE and RE panel estimators require T >= 2 periods (use Pooled for cross-sectional T = 1)"
                .to_string(),
        ));
    }
    for &v in panel
        .y_period_major
        .iter()
        .chain(panel.x_period_major.iter())
    {
        if !v.is_finite() {
            return Err(SpxtError::InvalidInput(
                "non-finite value in panel y or x".to_string(),
            ));
        }
    }
    if let VcovType::Cluster(ref cl) = config.vcov {
        if cl.len() != n {
            return Err(SpxtError::DimensionMismatch {
                expected: n,
                got: cl.len(),
                context: "cluster IDs length vs N".to_string(),
            });
        }
    }

    let bounds1 = w1.eigen_bounds()?;
    let bounds2 = if matches!(config.model, SpatialModel::Sem | SpatialModel::Sac) {
        if std::ptr::eq(w1, w2_ref) {
            bounds1
        } else {
            w2_ref.eigen_bounds()?
        }
    } else {
        bounds1
    };

    let eval1 = LogDetEvaluator::prepare(w1, config.logdet_method)?;
    let eval2 = if matches!(config.model, SpatialModel::Sem | SpatialModel::Sac) {
        if std::ptr::eq(w1, w2_ref) {
            eval1.clone()
        } else {
            LogDetEvaluator::prepare(w2_ref, config.logdet_method)?
        }
    } else {
        eval1.clone()
    };

    if config.effect == PanelEffect::RandomEffects {
        return estimate_qml_re(panel, w1, w2_ref, &eval1, &eval2, bounds1, bounds2, config);
    }

    let design = build_fe_or_pooled_design(panel, w1, w2_ref, config)?;
    let p_lin = design.z_names.len();
    let n_obs_eff = design.t_star * design.n_star;

    // Two-Way FE Jacobian correction: ln |F_{N,N-1}' (I - rho W) F_{N,N-1}| = ln|I - rho W| - ln(1 - rho)
    // when active W matrices are row-standardized (Lee & Yu 2010, JoE Theorem 3.1).
    let twfe_spatial_trans = matches!(config.effect, PanelEffect::TimeFe | PanelEffect::TwoWayFe)
        && config.lee_yu == LeeYuMode::Transformation
        && match config.model {
            SpatialModel::Sar | SpatialModel::Sdm => w1.is_row_standardized,
            SpatialModel::Sem => w2_ref.is_row_standardized,
            SpatialModel::Sac => w1.is_row_standardized && w2_ref.is_row_standardized,
        };
    let twfe_adj1 = twfe_spatial_trans
        && matches!(
            config.model,
            SpatialModel::Sar | SpatialModel::Sdm | SpatialModel::Sac
        );
    let twfe_adj2 =
        twfe_spatial_trans && matches!(config.model, SpatialModel::Sem | SpatialModel::Sac);

    let (rho_lo, rho_hi) = safe_param_bounds(bounds1)?;
    let (lam_lo, lam_hi) = safe_param_bounds(bounds2)?;

    let logdet_adj = |eval: &LogDetEvaluator, w: &SparseW, param: f64, adj: bool| -> Result<f64> {
        let ld = eval.eval(w, param)?;
        if adj {
            Ok(ld - (1.0 - param).ln())
        } else {
            Ok(ld)
        }
    };

    let d_logdet_drho = |eval: &LogDetEvaluator,
                         w: &SparseW,
                         bounds: StabilityBounds,
                         param: f64,
                         adj: bool|
     -> Result<f64> {
        let h = safe_central_step(param, bounds, 5e-4, 2.0);
        let fp1 = logdet_adj(eval, w, param + h, adj)?;
        let fm1 = logdet_adj(eval, w, param - h, adj)?;
        let fp2 = logdet_adj(eval, w, param + 2.0 * h, adj)?;
        let fm2 = logdet_adj(eval, w, param - 2.0 * h, adj)?;
        Ok((8.0 * (fp1 - fm1) - (fp2 - fm2)) / (12.0 * h))
    };

    let polish_score_root =
        |mut a: f64, mut b: f64, score_fn: &dyn Fn(f64) -> Result<f64>| -> Result<f64> {
            let mut fa = score_fn(a)?;
            let mut fb = score_fn(b)?;
            if fa * fb > 0.0 {
                return Ok(0.5 * (a + b));
            }
            let mut c = a;
            let mut fc = fa;
            for _ in 0..24 {
                if (b - a).abs() <= 1e-13 {
                    break;
                }
                // Secant / Illinois step clamped inside [a, b]
                let s = if (fb - fa).abs() > 1e-30 {
                    let cand = b - fb * (b - a) / (fb - fa);
                    if cand > a && cand < b {
                        cand
                    } else {
                        0.5 * (a + b)
                    }
                } else {
                    0.5 * (a + b)
                };
                let fs = score_fn(s)?;
                if fs.abs() <= 1e-12 {
                    return Ok(s);
                }
                if fa * fs <= 0.0 {
                    b = s;
                    fb = fs;
                    if fc * fs > 0.0 {
                        fa *= 0.5;
                    }
                } else {
                    a = s;
                    fa = fs;
                    if fc * fs > 0.0 {
                        fb *= 0.5;
                    }
                }
                c = s;
                fc = fs;
            }
            Ok(c)
        };

    // Concentrated negative log-likelihood (modulo constant).
    let (mut rho_hat, mut lam_hat, mut delta_hat, mut resid_hat, mut sigma2_hat, mut loglik) =
        match config.model {
            SpatialModel::Sar | SpatialModel::Sdm => {
                let n_rows = design.t_star * n;
                let (d0, e0, ztz_inv) = ols_solve(n_rows, p_lin, &design.z, &design.y)?;
                let ztwy = crate::linalg::mat_t_mat(n_rows, p_lin, 1, &design.z, &design.wy);
                let d1 = mat_vec(p_lin, p_lin, &ztz_inv, &ztwy);
                let mut e1 = vec![0.0_f64; n_rows];
                for (i, e1_i) in e1.iter_mut().enumerate() {
                    let mut pred = 0.0;
                    let row = &design.z[i * p_lin..(i + 1) * p_lin];
                    for (j, &d1j) in d1.iter().enumerate() {
                        pred += row[j] * d1j;
                    }
                    *e1_i = design.wy[i] - pred;
                }
                let e00: f64 = e0.iter().map(|v| v * v).sum();
                let e01: f64 = e0.iter().zip(e1.iter()).map(|(a, b)| a * b).sum();
                let e11: f64 = e1.iter().map(|v| v * v).sum();

                let neg_ll = |rho: f64| -> Result<f64> {
                    let ld = logdet_adj(&eval1, w1, rho, twfe_adj1)?;
                    let sse = (e00 - 2.0 * rho * e01 + rho * rho * e11).max(1e-30);
                    let s2 = sse / (n_obs_eff as f64);
                    Ok(0.5 * (n_obs_eff as f64) * s2.ln() - (design.t_star as f64) * ld)
                };
                let (mut r_opt, _) =
                    brent_min_with_scan(neg_ll, rho_lo, rho_hi, 17, config.tol.min(1e-11), 80)?;
                let score_rho = |r: f64| -> Result<f64> {
                    let d_ld = d_logdet_drho(&eval1, w1, bounds1, r, twfe_adj1)?;
                    let sse = (e00 - 2.0 * r * e01 + r * r * e11).max(1e-30);
                    Ok((design.t_star as f64) * d_ld + (n_obs_eff as f64) * (e01 - r * e11) / sse)
                };
                let span = 2e-4_f64;
                let a = (r_opt - span).max(rho_lo);
                let b = (r_opt + span).min(rho_hi);
                r_opt = polish_score_root(a, b, &score_rho)?;

                let delta: Vec<f64> = d0
                    .iter()
                    .zip(d1.iter())
                    .map(|(&a, &b)| a - r_opt * b)
                    .collect();
                let resid: Vec<f64> = e0
                    .iter()
                    .zip(e1.iter())
                    .map(|(&a, &b)| a - r_opt * b)
                    .collect();
                let sse: f64 = resid.iter().map(|e| e * e).sum();
                let s2 = sse / (n_obs_eff as f64);
                let ld = logdet_adj(&eval1, w1, r_opt, twfe_adj1)?;
                let ll = -0.5 * (n_obs_eff as f64) * (std::f64::consts::TAU.ln() + 1.0 + s2.ln())
                    + (design.t_star as f64) * ld;
                (Some(r_opt), None, delta, resid, s2, ll)
            }
            SpatialModel::Sem => {
                let n_rows = design.t_star * n;
                let neg_ll = |lam: f64| -> Result<f64> {
                    let ld = logdet_adj(&eval2, w2_ref, lam, twfe_adj2)?;
                    let y_tilde: Vec<f64> = design
                        .y
                        .iter()
                        .zip(design.w2y.iter())
                        .map(|(&yi, &wyi)| yi - lam * wyi)
                        .collect();
                    let z_tilde: Vec<f64> = design
                        .z
                        .iter()
                        .zip(design.w2z.iter())
                        .map(|(&zi, &wzi)| zi - lam * wzi)
                        .collect();
                    let (_, resid, _) = ols_solve(n_rows, p_lin, &z_tilde, &y_tilde)?;
                    let sse: f64 = resid.iter().map(|e| e * e).sum();
                    let s2 = (sse / (n_obs_eff as f64)).max(1e-30);
                    Ok(0.5 * (n_obs_eff as f64) * s2.ln() - (design.t_star as f64) * ld)
                };
                let (l_opt, _) =
                    brent_min_with_scan(neg_ll, lam_lo, lam_hi, 17, config.tol.min(1e-11), 80)?;
                let y_tilde: Vec<f64> = design
                    .y
                    .iter()
                    .zip(design.w2y.iter())
                    .map(|(&yi, &wyi)| yi - l_opt * wyi)
                    .collect();
                let z_tilde: Vec<f64> = design
                    .z
                    .iter()
                    .zip(design.w2z.iter())
                    .map(|(&zi, &wzi)| zi - l_opt * wzi)
                    .collect();
                let (delta, resid, _) = ols_solve(n_rows, p_lin, &z_tilde, &y_tilde)?;
                let sse: f64 = resid.iter().map(|e| e * e).sum();
                let s2 = sse / (n_obs_eff as f64);
                let ld = logdet_adj(&eval2, w2_ref, l_opt, twfe_adj2)?;
                let ll = -0.5 * (n_obs_eff as f64) * (std::f64::consts::TAU.ln() + 1.0 + s2.ln())
                    + (design.t_star as f64) * ld;
                (None, Some(l_opt), delta, resid, s2, ll)
            }
            SpatialModel::Sac => {
                let n_rows = design.t_star * n;
                let neg_ll_2d = |rho: f64, lam: f64| -> Result<f64> {
                    let ld1 = logdet_adj(&eval1, w1, rho, twfe_adj1)?;
                    let ld2 = logdet_adj(&eval2, w2_ref, lam, twfe_adj2)?;
                    let y_tilde: Vec<f64> = (0..n_rows)
                        .map(|i| {
                            (design.y[i] - rho * design.wy[i])
                                - lam * (design.w2y[i] - rho * design.w2w1y[i])
                        })
                        .collect();
                    let z_tilde: Vec<f64> = design
                        .z
                        .iter()
                        .zip(design.w2z.iter())
                        .map(|(&zi, &wzi)| zi - lam * wzi)
                        .collect();
                    let (_, resid, _) = ols_solve(n_rows, p_lin, &z_tilde, &y_tilde)?;
                    let sse: f64 = resid.iter().map(|e| e * e).sum();
                    let s2 = (sse / (n_obs_eff as f64)).max(1e-30);
                    Ok(0.5 * (n_obs_eff as f64) * s2.ln() - (design.t_star as f64) * (ld1 + ld2))
                };
                let (mut r_opt, mut l_opt, _) = minimize_2d_box(
                    neg_ll_2d,
                    (rho_lo, rho_hi),
                    (lam_lo, lam_hi),
                    (0.0, 0.0),
                    config.tol.min(1e-11),
                )?;
                // Alternating score-root polish on (rho | lam) and (lam | rho) to hit < 1e-11 accuracy.
                for _ in 0..4 {
                    let l_fixed = l_opt;
                    let y0_r: Vec<f64> = (0..n_rows)
                        .map(|i| design.y[i] - l_fixed * design.w2y[i])
                        .collect();
                    let y1_r: Vec<f64> = (0..n_rows)
                        .map(|i| design.wy[i] - l_fixed * design.w2w1y[i])
                        .collect();
                    let z_r: Vec<f64> = design
                        .z
                        .iter()
                        .zip(design.w2z.iter())
                        .map(|(&zi, &wzi)| zi - l_fixed * wzi)
                        .collect();
                    let (_, e0, ztz_inv) = ols_solve(n_rows, p_lin, &z_r, &y0_r)?;
                    let zty1 = crate::linalg::mat_t_mat(n_rows, p_lin, 1, &z_r, &y1_r);
                    let d1 = mat_vec(p_lin, p_lin, &ztz_inv, &zty1);
                    let mut e1 = vec![0.0_f64; n_rows];
                    for i in 0..n_rows {
                        let mut p = 0.0;
                        for j in 0..p_lin {
                            p += z_r[i * p_lin + j] * d1[j];
                        }
                        e1[i] = y1_r[i] - p;
                    }
                    let e00: f64 = e0.iter().map(|v| v * v).sum();
                    let e01: f64 = e0.iter().zip(e1.iter()).map(|(a, b)| a * b).sum();
                    let e11: f64 = e1.iter().map(|v| v * v).sum();
                    let nr = polish_score_root(
                        (r_opt - 2e-3).max(rho_lo),
                        (r_opt + 2e-3).min(rho_hi),
                        &|r| {
                            let d_ld = d_logdet_drho(&eval1, w1, bounds1, r, twfe_adj1)?;
                            let sse = (e00 - 2.0 * r * e01 + r * r * e11).max(1e-30);
                            Ok((design.t_star as f64) * d_ld
                                + (n_obs_eff as f64) * (e01 - r * e11) / sse)
                        },
                    )?;

                    let y_s: Vec<f64> = (0..n_rows)
                        .map(|i| design.y[i] - nr * design.wy[i])
                        .collect();
                    let wy_s: Vec<f64> = (0..n_rows)
                        .map(|i| design.w2y[i] - nr * design.w2w1y[i])
                        .collect();
                    let score_lam = |l: f64| -> Result<f64> {
                        let d_ld = d_logdet_drho(&eval2, w2_ref, bounds2, l, twfe_adj2)?;
                        let yt: Vec<f64> = (0..n_rows).map(|i| y_s[i] - l * wy_s[i]).collect();
                        let zt: Vec<f64> = design
                            .z
                            .iter()
                            .zip(design.w2z.iter())
                            .map(|(&zi, &wzi)| zi - l * wzi)
                            .collect();
                        let (delta_l, eps_l, _) = ols_solve(n_rows, p_lin, &zt, &yt)?;
                        let sse: f64 = eps_l.iter().map(|e| e * e).sum();
                        let mut du = vec![0.0_f64; n_rows];
                        for (i, du_i) in du.iter_mut().enumerate() {
                            let mut wz_d = 0.0;
                            for (j, &dlj) in delta_l.iter().enumerate() {
                                wz_d += design.w2z[i * p_lin + j] * dlj;
                            }
                            *du_i = wy_s[i] - wz_d;
                        }
                        let num: f64 = eps_l.iter().zip(du.iter()).map(|(a, b)| a * b).sum();
                        Ok((design.t_star as f64) * d_ld
                            + (n_obs_eff as f64) * num / sse.max(1e-30))
                    };
                    let nl = polish_score_root(
                        (l_opt - 2e-3).max(lam_lo),
                        (l_opt + 2e-3).min(lam_hi),
                        &score_lam,
                    )?;
                    let diff = (nr - r_opt).abs().max((nl - l_opt).abs());
                    r_opt = nr;
                    l_opt = nl;
                    if diff <= 1e-12 {
                        break;
                    }
                }
                let y_tilde: Vec<f64> = (0..n_rows)
                    .map(|i| {
                        (design.y[i] - r_opt * design.wy[i])
                            - l_opt * (design.w2y[i] - r_opt * design.w2w1y[i])
                    })
                    .collect();
                let z_tilde: Vec<f64> = design
                    .z
                    .iter()
                    .zip(design.w2z.iter())
                    .map(|(&zi, &wzi)| zi - l_opt * wzi)
                    .collect();
                let (delta, resid, _) = ols_solve(n_rows, p_lin, &z_tilde, &y_tilde)?;
                let sse: f64 = resid.iter().map(|e| e * e).sum();
                let s2 = sse / (n_obs_eff as f64);
                let ld1 = logdet_adj(&eval1, w1, r_opt, twfe_adj1)?;
                let ld2 = logdet_adj(&eval2, w2_ref, l_opt, twfe_adj2)?;
                let ll = -0.5 * (n_obs_eff as f64) * (std::f64::consts::TAU.ln() + 1.0 + s2.ln())
                    + (design.t_star as f64) * (ld1 + ld2);
                (Some(r_opt), Some(l_opt), delta, resid, s2, ll)
            }
        };

    // Compute OIM Hessian / covariance matrix at the concentrated optimum.
    let (mut vcov_full, mut hessian_inv_opt) = compute_fe_vcov(
        &design, w1, w2_ref, &eval1, &eval2, bounds1, bounds2, twfe_adj1, twfe_adj2, config,
        &delta_hat, rho_hat, lam_hat, sigma2_hat, &resid_hat,
    )?;

    // Apply Direct Lee & Yu (2010) / Yu-de Jong-Lee (2008) analytical bias correction when requested
    // (always applied for dynamic space-time FE unless LeeYuMode::Uncorrected).
    let apply_direct_bc = match config.lee_yu {
        LeeYuMode::DirectBiasCorrected => {
            matches!(
                config.effect,
                PanelEffect::IndividualFe | PanelEffect::TimeFe | PanelEffect::TwoWayFe
            )
        }
        LeeYuMode::Transformation => {
            config.dynamic
                && matches!(
                    config.effect,
                    PanelEffect::IndividualFe | PanelEffect::TwoWayFe
                )
        }
        LeeYuMode::Uncorrected => false,
    };

    if apply_direct_bc {
        let bc = apply_lee_yu_direct_bias_correction(
            &design,
            w1,
            w2_ref,
            &eval1,
            &eval2,
            bounds1,
            bounds2,
            twfe_adj1,
            twfe_adj2,
            config,
            &delta_hat,
            rho_hat,
            lam_hat,
            sigma2_hat,
            &hessian_inv_opt,
        )?;
        delta_hat = bc.delta;
        rho_hat = bc.rho.map(|r| r.clamp(rho_lo, rho_hi));
        lam_hat = bc.lambda.map(|l| l.clamp(lam_lo, lam_hi));
        sigma2_hat = bc.sigma2.max(1e-12);

        // Recompute residuals & log-likelihood at bias-corrected parameters.
        let n_rows = design.t_star * n;
        let r_val = rho_hat.unwrap_or(0.0);
        let l_val = lam_hat.unwrap_or(0.0);
        let new_resid: Vec<f64> = (0..n_rows)
            .map(|i| {
                let sy = design.y[i] - r_val * design.wy[i];
                let lhs = if l_val != 0.0 {
                    sy - l_val * (design.w2y[i] - r_val * design.w2w1y[i])
                } else {
                    sy
                };
                let mut rhs = 0.0;
                for (j, &dj) in delta_hat.iter().enumerate() {
                    let zij = if l_val != 0.0 {
                        design.z[i * p_lin + j] - l_val * design.w2z[i * p_lin + j]
                    } else {
                        design.z[i * p_lin + j]
                    };
                    rhs += zij * dj;
                }
                lhs - rhs
            })
            .collect();
        resid_hat = new_resid;
        let sse: f64 = resid_hat.iter().map(|e| e * e).sum();
        let ld1 = if rho_hat.is_some() {
            logdet_adj(&eval1, w1, r_val, twfe_adj1)?
        } else {
            0.0
        };
        let ld2 = if lam_hat.is_some() {
            logdet_adj(&eval2, w2_ref, l_val, twfe_adj2)?
        } else {
            0.0
        };
        loglik = -0.5 * (n_obs_eff as f64) * (std::f64::consts::TAU.ln() + sigma2_hat.ln())
            - sse / (2.0 * sigma2_hat)
            + (design.t_star as f64) * (ld1 + ld2);

        let (vc_new, hinv_new) = compute_fe_vcov(
            &design, w1, w2_ref, &eval1, &eval2, bounds1, bounds2, twfe_adj1, twfe_adj2, config,
            &delta_hat, rho_hat, lam_hat, sigma2_hat, &resid_hat,
        )?;
        vcov_full = vc_new;
        hessian_inv_opt = hinv_new;
    }
    let _ = hessian_inv_opt;

    build_qml_result(
        panel, config, &design, delta_hat, rho_hat, lam_hat, sigma2_hat, None, None, loglik,
        vcov_full, bounds1,
    )
}

#[allow(clippy::too_many_arguments)]
fn estimate_qml_re(
    panel: &SpatialPanelData,
    w1: &SparseW,
    w2: &SparseW,
    eval1: &LogDetEvaluator,
    eval2: &LogDetEvaluator,
    bounds1: StabilityBounds,
    bounds2: StabilityBounds,
    config: &QmlConfig,
) -> Result<QmlResult> {
    if config.dynamic {
        return Err(SpxtError::InvalidInput(
            "dynamic space-time QML uses IndividualFe or TwoWayFe (RE dynamic requires initial-conditions model)".to_string(),
        ));
    }
    let n = panel.n_units;
    let t = panel.n_periods;
    let k = panel.k_vars;

    // Build within-Helmert (T-1) blocks and scaled between (sqrt(T) * mean) block so total norm is exact.
    let mut y_w = vec![0.0_f64; (t - 1) * n];
    let mut y_b = vec![0.0_f64; n];
    helmert_transform(&panel.y_period_major, n, t, &mut y_w);
    unit_means_scaled(&panel.y_period_major, n, t, &mut y_b);

    let wy_w = apply_w_periods(w1, &y_w, t - 1)?;
    let wy_b = w1.mul_vec(&y_b)?;
    let w2y_w = if std::ptr::eq(w1, w2) {
        wy_w.clone()
    } else {
        apply_w_periods(w2, &y_w, t - 1)?
    };
    let w2y_b = if std::ptr::eq(w1, w2) {
        wy_b.clone()
    } else {
        w2.mul_vec(&y_b)?
    };
    let w2w1y_w = if matches!(config.model, SpatialModel::Sac) {
        apply_w_periods(w2, &wy_w, t - 1)?
    } else {
        Vec::new()
    };
    let w2w1y_b = if matches!(config.model, SpatialModel::Sac) {
        w2.mul_vec(&wy_b)?
    } else {
        Vec::new()
    };

    let include_wx = matches!(config.model, SpatialModel::Sdm)
        || (matches!(config.model, SpatialModel::Sac) && config.include_wx_in_sac);
    let (z_w, z_b, z_names, beta_start, theta_start) = build_re_design_z(panel, w1, include_wx)?;
    let p_lin = z_names.len();

    let w2z_w = if matches!(config.model, SpatialModel::Sem | SpatialModel::Sac) {
        apply_w_periods_row_major(w2, &z_w, t - 1, p_lin)?
    } else {
        Vec::new()
    };
    let w2z_b = if matches!(config.model, SpatialModel::Sem | SpatialModel::Sac) {
        w2.mul_dense_row_major(p_lin, &z_b)?
    } else {
        Vec::new()
    };

    let (rho_lo, rho_hi) = safe_param_bounds(bounds1)?;
    let (lam_lo, lam_hi) = safe_param_bounds(bounds2)?;
    let phi_lo = 1e-4_f64;
    let phi_hi = 1.0_f64;
    let nt = (n * t) as f64;
    let n_rows = n * t;

    let eval_re = |rho: f64, lam: f64, phi: f64| -> Result<(f64, Vec<f64>, Vec<f64>, f64)> {
        let sp = phi.sqrt();
        let ld1 = if matches!(
            config.model,
            SpatialModel::Sar | SpatialModel::Sdm | SpatialModel::Sac
        ) {
            eval1.eval(w1, rho)?
        } else {
            0.0
        };
        let ld2 = if matches!(config.model, SpatialModel::Sem | SpatialModel::Sac) {
            eval2.eval(w2, lam)?
        } else {
            0.0
        };
        let mut y_star = vec![0.0_f64; n_rows];
        let nw = (t - 1) * n;
        for i in 0..nw {
            let sy = y_w[i] - rho * wy_w[i];
            y_star[i] = if lam != 0.0 {
                sy - lam * (w2y_w[i] - rho * w2w1y_w.get(i).copied().unwrap_or(0.0))
            } else {
                sy
            };
        }
        for i in 0..n {
            let sy = y_b[i] - rho * wy_b[i];
            let val = if lam != 0.0 {
                sy - lam * (w2y_b[i] - rho * w2w1y_b.get(i).copied().unwrap_or(0.0))
            } else {
                sy
            };
            y_star[nw + i] = sp * val;
        }

        let mut z_star = vec![0.0_f64; n_rows * p_lin];
        for i in 0..(nw * p_lin) {
            z_star[i] = if lam != 0.0 {
                z_w[i] - lam * w2z_w[i]
            } else {
                z_w[i]
            };
        }
        for i in 0..(n * p_lin) {
            let val = if lam != 0.0 {
                z_b[i] - lam * w2z_b[i]
            } else {
                z_b[i]
            };
            z_star[nw * p_lin + i] = sp * val;
        }

        let (delta, resid, _) = ols_solve(n_rows, p_lin, &z_star, &y_star)?;
        let sse: f64 = resid.iter().map(|e| e * e).sum();
        let s2 = (sse / nt).max(1e-30);
        let ll = -0.5 * nt * (std::f64::consts::TAU.ln() + 1.0 + s2.ln())
            + 0.5 * (n as f64) * phi.ln()
            + (t as f64) * (ld1 + ld2);
        Ok((-ll, delta, resid, s2))
    };

    let (rho_hat, lam_hat, phi_hat, neg_val, delta_hat, resid_hat, sigma2_hat) = match config.model
    {
        SpatialModel::Sar | SpatialModel::Sdm => {
            let (r, ph, nv) = minimize_2d_box(
                |r, ph| Ok(eval_re(r, 0.0, ph)?.0),
                (rho_lo, rho_hi),
                (phi_lo, phi_hi),
                (0.0, 0.5),
                config.tol,
            )?;
            let (nv2, d, res, s2) = eval_re(r, 0.0, ph)?;
            (Some(r), None, ph, nv.min(nv2), d, res, s2)
        }
        SpatialModel::Sem => {
            let (l, ph, nv) = minimize_2d_box(
                |l, ph| Ok(eval_re(0.0, l, ph)?.0),
                (lam_lo, lam_hi),
                (phi_lo, phi_hi),
                (0.0, 0.5),
                config.tol,
            )?;
            let (nv2, d, res, s2) = eval_re(0.0, l, ph)?;
            (None, Some(l), ph, nv.min(nv2), d, res, s2)
        }
        SpatialModel::Sac => {
            let mut ph = 0.5;
            let mut r = 0.0;
            let mut l = 0.0;
            let mut nv = f64::INFINITY;
            for _ in 0..8 {
                let (nr, nl, nv1) = minimize_2d_box(
                    |rr, ll| Ok(eval_re(rr, ll, ph)?.0),
                    (rho_lo, rho_hi),
                    (lam_lo, lam_hi),
                    (r, l),
                    config.tol,
                )?;
                let (nph, nv2) = brent_min_with_scan(
                    |p| Ok(eval_re(nr, nl, p)?.0),
                    phi_lo,
                    phi_hi,
                    11,
                    config.tol,
                    40,
                )?;
                let diff = (nr - r).abs().max((nl - l).abs()).max((nph - ph).abs());
                r = nr;
                l = nl;
                ph = nph;
                nv = nv2.min(nv1);
                if diff <= config.tol {
                    break;
                }
            }
            let (nv2, d, res, s2) = eval_re(r, l, ph)?;
            (Some(r), Some(l), ph, nv.min(nv2), d, res, s2)
        }
    };

    // Build equivalent PanelDesign in GLS-transformed space for OIM/Sandwich SEs.
    let sp = phi_hat.sqrt();
    let nw = (t - 1) * n;
    let mut y_gls = Vec::with_capacity(n_rows);
    y_gls.extend_from_slice(&y_w);
    y_gls.extend(y_b.iter().map(|&v| sp * v));

    let mut wy_gls = Vec::with_capacity(n_rows);
    wy_gls.extend_from_slice(&wy_w);
    wy_gls.extend(wy_b.iter().map(|&v| sp * v));

    let mut w2y_gls = Vec::with_capacity(n_rows);
    w2y_gls.extend_from_slice(&w2y_w);
    w2y_gls.extend(w2y_b.iter().map(|&v| sp * v));

    let mut w2w1y_gls = Vec::with_capacity(w2w1y_w.len() + w2w1y_b.len());
    w2w1y_gls.extend_from_slice(&w2w1y_w);
    w2w1y_gls.extend(w2w1y_b.iter().map(|&v| sp * v));

    let mut z_gls = Vec::with_capacity(n_rows * p_lin);
    z_gls.extend_from_slice(&z_w);
    z_gls.extend(z_b.iter().map(|&v| sp * v));

    let mut w2z_gls = Vec::with_capacity(w2z_w.len() + w2z_b.len());
    w2z_gls.extend_from_slice(&w2z_w);
    w2z_gls.extend(w2z_b.iter().map(|&v| sp * v));

    let _ = nw;
    let design_re = PanelDesign {
        n_units: n,
        t_eff: t,
        n_star: n,
        t_star: t,
        k_vars: k,
        y: y_gls,
        wy: wy_gls,
        w2y: w2y_gls,
        w2w1y: w2w1y_gls,
        z: z_gls,
        w2z: w2z_gls,
        z_names,
        tau_col: None,
        eta_col: None,
        beta_start,
        theta_start,
        lag_y_present: false,
    };

    let (vcov_full, _) = compute_fe_vcov(
        &design_re, w1, w2, eval1, eval2, bounds1, bounds2, false, false, config, &delta_hat,
        rho_hat, lam_hat, sigma2_hat, &resid_hat,
    )?;

    let sigma_mu2 = ((1.0 - phi_hat) / ((t as f64) * phi_hat)) * sigma2_hat;
    build_qml_result(
        panel,
        config,
        &design_re,
        delta_hat,
        rho_hat,
        lam_hat,
        sigma2_hat,
        Some(sigma_mu2),
        Some(phi_hat),
        -neg_val,
        vcov_full,
        bounds1,
    )
}

fn build_fe_or_pooled_design(
    panel: &SpatialPanelData,
    w1: &SparseW,
    w2: &SparseW,
    config: &QmlConfig,
) -> Result<PanelDesign> {
    let n = panel.n_units;
    let t = panel.n_periods;
    let k = panel.k_vars;

    // Extract estimation periods (1..T if dynamic, 0..T if static).
    let t_eff = if config.dynamic { t - 1 } else { t };
    let y_base = if config.dynamic {
        &panel.y_period_major[n..]
    } else {
        &panel.y_period_major[..]
    };
    let y_lag_base = if config.dynamic {
        &panel.y_period_major[..(t - 1) * n]
    } else {
        &[]
    };
    let x_base = if config.dynamic {
        &panel.x_period_major[(n * k)..]
    } else {
        &panel.x_period_major[..]
    };

    let include_wx = matches!(config.model, SpatialModel::Sdm)
        || (matches!(config.model, SpatialModel::Sac) && config.include_wx_in_sac);
    let has_intercept = matches!(config.effect, PanelEffect::Pooled);

    // Build period-major Z_raw (`t_eff * n x p_lin`).
    let mut z_names = Vec::new();
    let mut tau_col = None;
    let mut eta_col = None;
    if config.dynamic {
        tau_col = Some(z_names.len());
        z_names.push("y_lag1".to_string());
        if config.include_spatial_time_lag {
            eta_col = Some(z_names.len());
            z_names.push("W_y_lag1".to_string());
        }
    }
    let beta_start = z_names.len();
    for name in &panel.var_names {
        z_names.push(name.clone());
    }
    let theta_start = if include_wx && k > 0 {
        let s = z_names.len();
        for name in &panel.var_names {
            z_names.push(format!("W_{name}"));
        }
        Some(s)
    } else {
        None
    };
    if has_intercept {
        z_names.push("_cons".to_string());
    }
    let p_lin = z_names.len();
    if p_lin == 0 {
        return Err(SpxtError::InvalidInput(
            "model has zero linear regressors".to_string(),
        ));
    }

    let wy_lag = if config.dynamic && config.include_spatial_time_lag {
        apply_w_periods(w1, y_lag_base, t_eff)?
    } else {
        Vec::new()
    };
    let wx_raw = if include_wx && k > 0 {
        apply_w_periods_row_major(w1, x_base, t_eff, k)?
    } else {
        Vec::new()
    };

    let mut z_raw = vec![0.0_f64; t_eff * n * p_lin];
    for row in 0..(t_eff * n) {
        let dst = &mut z_raw[row * p_lin..(row + 1) * p_lin];
        if let Some(tc) = tau_col {
            dst[tc] = y_lag_base[row];
        }
        if let Some(ec) = eta_col {
            dst[ec] = wy_lag[row];
        }
        if k > 0 {
            dst[beta_start..beta_start + k].copy_from_slice(&x_base[row * k..(row + 1) * k]);
        }
        if let Some(ts) = theta_start {
            dst[ts..ts + k].copy_from_slice(&wx_raw[row * k..(row + 1) * k]);
        }
        if has_intercept {
            dst[p_lin - 1] = 1.0;
        }
    }

    // Apply fixed-effects transformation to (y_base, z_raw).
    let twfe_spatial_trans = matches!(config.effect, PanelEffect::TimeFe | PanelEffect::TwoWayFe)
        && config.lee_yu == LeeYuMode::Transformation
        && match config.model {
            SpatialModel::Sar | SpatialModel::Sdm => w1.is_row_standardized,
            SpatialModel::Sem => w2.is_row_standardized,
            SpatialModel::Sac => w1.is_row_standardized && w2.is_row_standardized,
        };
    let (y_tr, z_tr, t_star, n_star) = match config.effect {
        PanelEffect::Pooled => (y_base.to_vec(), z_raw, t_eff, n),
        PanelEffect::IndividualFe => {
            if config.lee_yu == LeeYuMode::Transformation && !config.dynamic {
                let t_s = t_eff - 1;
                let mut y_h = vec![0.0_f64; t_s * n];
                helmert_transform(y_base, n, t_eff, &mut y_h);
                let mut z_h = vec![0.0_f64; t_s * n * p_lin];
                helmert_transform_cols(&z_raw, n, t_eff, p_lin, &mut z_h);
                (y_h, z_h, t_s, n)
            } else {
                let mut y_d = y_base.to_vec();
                let mut z_d = z_raw;
                demean_individual(&mut y_d, n, t_eff);
                demean_individual_cols(&mut z_d, n, t_eff, p_lin);
                (y_d, z_d, t_eff, n)
            }
        }
        PanelEffect::TimeFe => {
            let mut y_d = y_base.to_vec();
            let mut z_d = z_raw;
            demean_time(&mut y_d, n, t_eff);
            demean_time_cols(&mut z_d, n, t_eff, p_lin);
            let n_s = if twfe_spatial_trans { n - 1 } else { n };
            (y_d, z_d, t_eff, n_s)
        }
        PanelEffect::TwoWayFe => {
            let n_s = if twfe_spatial_trans { n - 1 } else { n };
            if config.lee_yu == LeeYuMode::Transformation && !config.dynamic {
                let t_s = t_eff - 1;
                let mut y_h = vec![0.0_f64; t_s * n];
                helmert_transform(y_base, n, t_eff, &mut y_h);
                let mut z_h = vec![0.0_f64; t_s * n * p_lin];
                helmert_transform_cols(&z_raw, n, t_eff, p_lin, &mut z_h);
                demean_time(&mut y_h, n, t_s);
                demean_time_cols(&mut z_h, n, t_s, p_lin);
                (y_h, z_h, t_s, n_s)
            } else {
                let mut y_d = y_base.to_vec();
                let mut z_d = z_raw;
                demean_individual(&mut y_d, n, t_eff);
                demean_individual_cols(&mut z_d, n, t_eff, p_lin);
                demean_time(&mut y_d, n, t_eff);
                demean_time_cols(&mut z_d, n, t_eff, p_lin);
                (y_d, z_d, t_eff, n_s)
            }
        }
        PanelEffect::RandomEffects => unreachable!(),
    };

    // Note: spatial W1 * y_tr and W2 * y_tr (note for TimeFe/TwoWayFe when W is row-standardized,
    // J_N W J_N y = J_N W y_d because W iota = iota => W J_N y has zero mean? Wait: W y_d does NOT
    // necessarily have zero column mean unless W is doubly-stochastic! So we MUST apply J_N after W
    // when TimeFe/TwoWayFe is active!).
    let mut wy = apply_w_periods(w1, &y_tr, t_star)?;
    let mut w2y = if matches!(config.model, SpatialModel::Sem | SpatialModel::Sac) {
        if std::ptr::eq(w1, w2) {
            wy.clone()
        } else {
            apply_w_periods(w2, &y_tr, t_star)?
        }
    } else {
        Vec::new()
    };
    let mut w2w1y = if matches!(config.model, SpatialModel::Sac) {
        apply_w_periods(w2, &wy, t_star)?
    } else {
        Vec::new()
    };
    let mut w2z = if matches!(config.model, SpatialModel::Sem | SpatialModel::Sac) {
        apply_w_periods_row_major(w2, &z_tr, t_star, p_lin)?
    } else {
        Vec::new()
    };

    if matches!(config.effect, PanelEffect::TimeFe | PanelEffect::TwoWayFe) {
        demean_time(&mut wy, n, t_star);
        if !w2y.is_empty() {
            demean_time(&mut w2y, n, t_star);
        }
        if !w2w1y.is_empty() {
            demean_time(&mut w2w1y, n, t_star);
        }
        if !w2z.is_empty() {
            demean_time_cols(&mut w2z, n, t_star, p_lin);
        }
    }

    Ok(PanelDesign {
        n_units: n,
        t_eff,
        n_star,
        t_star,
        k_vars: k,
        y: y_tr,
        wy,
        w2y,
        w2w1y,
        z: z_tr,
        w2z,
        z_names,
        tau_col,
        eta_col,
        beta_start,
        theta_start,
        lag_y_present: config.dynamic,
    })
}

type ReDesignZ = (Vec<f64>, Vec<f64>, Vec<String>, usize, Option<usize>);

fn build_re_design_z(
    panel: &SpatialPanelData,
    w1: &SparseW,
    include_wx: bool,
) -> Result<ReDesignZ> {
    let n = panel.n_units;
    let t = panel.n_periods;
    let k = panel.k_vars;

    let mut z_names = Vec::new();
    let beta_start = 0usize;
    for name in &panel.var_names {
        z_names.push(name.clone());
    }
    let theta_start = if include_wx && k > 0 {
        let s = z_names.len();
        for name in &panel.var_names {
            z_names.push(format!("W_{name}"));
        }
        Some(s)
    } else {
        None
    };
    z_names.push("_cons".to_string());
    let p_lin = z_names.len();

    let wx = if include_wx && k > 0 {
        apply_w_periods_row_major(w1, &panel.x_period_major, t, k)?
    } else {
        Vec::new()
    };

    let mut z_raw = vec![0.0_f64; t * n * p_lin];
    for row in 0..(t * n) {
        let dst = &mut z_raw[row * p_lin..(row + 1) * p_lin];
        if k > 0 {
            dst[beta_start..beta_start + k]
                .copy_from_slice(&panel.x_period_major[row * k..(row + 1) * k]);
        }
        if let Some(ts) = theta_start {
            dst[ts..ts + k].copy_from_slice(&wx[row * k..(row + 1) * k]);
        }
        dst[p_lin - 1] = 1.0;
    }

    let mut z_w = vec![0.0_f64; (t - 1) * n * p_lin];
    let mut z_b = vec![0.0_f64; n * p_lin];
    helmert_transform_cols(&z_raw, n, t, p_lin, &mut z_w);
    unit_means_scaled_cols(&z_raw, n, t, p_lin, &mut z_b);

    Ok((z_w, z_b, z_names, beta_start, theta_start))
}

#[allow(clippy::too_many_arguments)]
fn compute_fe_vcov(
    design: &PanelDesign,
    w1: &SparseW,
    w2: &SparseW,
    eval1: &LogDetEvaluator,
    eval2: &LogDetEvaluator,
    bounds1: StabilityBounds,
    bounds2: StabilityBounds,
    twfe_adj1: bool,
    twfe_adj2: bool,
    config: &QmlConfig,
    delta: &[f64],
    rho: Option<f64>,
    lambda: Option<f64>,
    sigma2: f64,
    resid: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let p_lin = design.z_names.len();
    let has_rho = rho.is_some();
    let has_lam = lambda.is_some();
    let p_theta = p_lin + usize::from(has_rho) + usize::from(has_lam);
    let p_full = p_theta + 1; // include sigma2 in OIM block so spatial-sigma2 covariance is exact!
    let n = design.n_units;
    let t_s = design.t_star;
    let n_rows = t_s * n;
    let r_val = rho.unwrap_or(0.0);
    let l_val = lambda.unwrap_or(0.0);

    // Second derivative of ln|I - rho W| with respect to rho: -tr(G^2).
    let tr_g1_sq = if has_rho {
        let h = safe_central_step(r_val, bounds1, 1e-4, 1.0);
        let f0 = eval1.eval(w1, r_val)?;
        let fp = eval1.eval(w1, r_val + h)?;
        let fm = eval1.eval(w1, r_val - h)?;
        let mut d2 = -(fp - 2.0 * f0 + fm) / (h * h);
        if twfe_adj1 {
            d2 -= 1.0 / ((1.0 - r_val) * (1.0 - r_val));
        }
        d2.max(0.0)
    } else {
        0.0
    };
    let tr_g2_sq = if has_lam {
        let h = safe_central_step(l_val, bounds2, 1e-4, 1.0);
        let f0 = eval2.eval(w2, l_val)?;
        let fp = eval2.eval(w2, l_val + h)?;
        let fm = eval2.eval(w2, l_val - h)?;
        let mut d2 = -(fp - 2.0 * f0 + fm) / (h * h);
        if twfe_adj2 {
            d2 -= 1.0 / ((1.0 - l_val) * (1.0 - l_val));
        }
        d2.max(0.0)
    } else {
        0.0
    };

    // Approximate tr(G_1) / tr(G_2) via central diff of logdet (used for unit-level scores & sigma2 cross term).
    let tr_g1 = if has_rho {
        let h = safe_central_step(r_val, bounds1, 1e-5, 1.0);
        let fp = eval1.eval(w1, r_val + h)?;
        let fm = eval1.eval(w1, r_val - h)?;
        let mut tr = -(fp - fm) / (2.0 * h);
        if twfe_adj1 {
            tr -= 1.0 / (1.0 - r_val);
        }
        tr
    } else {
        0.0
    };
    let tr_g2 = if has_lam {
        let h = safe_central_step(l_val, bounds2, 1e-5, 1.0);
        let fp = eval2.eval(w2, l_val + h)?;
        let fm = eval2.eval(w2, l_val - h)?;
        let mut tr = -(fp - fm) / (2.0 * h);
        if twfe_adj2 {
            tr -= 1.0 / (1.0 - l_val);
        }
        tr
    } else {
        0.0
    };

    // Construct Information Matrix H (p_full x p_full) = -E[d^2 ll / d theta d theta'].
    let mut info = vec![0.0_f64; p_full * p_full];
    let inv_s2 = 1.0 / sigma2.max(1e-24);

    // Effective regressor derivative wrt delta: z_eff = z - lam * w2z
    let z_eff = |row: usize, j: usize| -> f64 {
        if has_lam {
            design.z[row * p_lin + j] - l_val * design.w2z[row * p_lin + j]
        } else {
            design.z[row * p_lin + j]
        }
    };
    // Residual derivative wrt -rho: d_y_rho = w1y - lam * w2w1y
    let dy_rho = |row: usize| -> f64 {
        if has_lam {
            design.wy[row] - l_val * design.w2w1y[row]
        } else {
            design.wy[row]
        }
    };
    // Residual derivative wrt -lam: d_u_lam = w2y - r * w2w1y - w2z * delta
    let du_lam = |row: usize| -> f64 {
        let mut z_part = 0.0;
        for (j, &dj) in delta.iter().enumerate() {
            z_part += design.w2z[row * p_lin + j] * dj;
        }
        (design.w2y[row] - r_val * design.w2w1y.get(row).copied().unwrap_or(0.0)) - z_part
    };

    // Block (delta, delta)
    for row in 0..n_rows {
        for a in 0..p_lin {
            let za = z_eff(row, a);
            for b in a..p_lin {
                info[a * p_full + b] += za * z_eff(row, b) * inv_s2;
            }
        }
    }
    for a in 0..p_lin {
        for b in 0..a {
            info[a * p_full + b] = info[b * p_full + a];
        }
    }

    let rho_idx = if has_rho { Some(p_lin) } else { None };
    let lam_idx = if has_lam {
        Some(p_lin + usize::from(has_rho))
    } else {
        None
    };
    let s2_idx = p_theta;

    if let Some(ri) = rho_idx {
        let mut sum_sq = 0.0_f64;
        for row in 0..n_rows {
            let d = dy_rho(row);
            sum_sq += d * d;
            for a in 0..p_lin {
                let c = z_eff(row, a) * d * inv_s2;
                info[a * p_full + ri] += c;
                info[ri * p_full + a] += c;
            }
        }
        info[ri * p_full + ri] = (t_s as f64) * tr_g1_sq + sum_sq * inv_s2;
        // Cross term (rho, sigma2) = (t_s / sigma2) * tr(G1)
        let c_rs = (t_s as f64) * tr_g1 * inv_s2;
        info[ri * p_full + s2_idx] = c_rs;
        info[s2_idx * p_full + ri] = c_rs;
    }

    if let Some(li) = lam_idx {
        let mut sum_sq = 0.0_f64;
        for (row, &res_row) in resid.iter().enumerate() {
            let d = du_lam(row);
            sum_sq += d * d;
            for a in 0..p_lin {
                // Note d(-e)/d(lam) = du_lam, and d^2(0.5/s2 e^2)/(d delta d lam) has cross z_eff * du_lam + w2z * e
                let c = (z_eff(row, a) * d + design.w2z[row * p_lin + a] * res_row) * inv_s2;
                info[a * p_full + li] += c;
                info[li * p_full + a] += c;
            }
            if let Some(ri) = rho_idx {
                let c_rl = (dy_rho(row) * d + design.w2w1y[row] * res_row) * inv_s2;
                info[ri * p_full + li] += c_rl;
                info[li * p_full + ri] += c_rl;
            }
        }
        info[li * p_full + li] = (t_s as f64) * tr_g2_sq + sum_sq * inv_s2;
        let c_ls = (t_s as f64) * tr_g2 * inv_s2;
        info[li * p_full + s2_idx] = c_ls;
        info[s2_idx * p_full + li] = c_ls;
    }

    let n_obs_eff = (design.t_star * design.n_star) as f64;
    info[s2_idx * p_full + s2_idx] = 0.5 * n_obs_eff * inv_s2 * inv_s2;

    let h_inv = invert_dense(p_full, &info)?;

    // Extract OIM covariance for `full_params` (excluding sigma2).
    let extract_sub = |m: &[f64]| -> Vec<f64> {
        let mut sub = vec![0.0_f64; p_theta * p_theta];
        for i in 0..p_theta {
            for j in 0..p_theta {
                sub[i * p_theta + j] = m[i * p_full + j];
            }
        }
        sub
    };

    match &config.vcov {
        VcovType::Oim => Ok((extract_sub(&h_inv), h_inv)),
        VcovType::HuberWhite | VcovType::Cluster(_) => {
            // Compute unit-level scores (length p_full per unit i = 0..N).
            let mut unit_scores = vec![0.0_f64; n * p_full];
            let g1_bar = (t_s as f64) * tr_g1 / (n as f64);
            let g2_bar = (t_s as f64) * tr_g2 / (n as f64);
            let s2_const = 0.5 * (t_s as f64) * (design.n_star as f64) / (n as f64) * inv_s2;

            for t_idx in 0..t_s {
                for u_idx in 0..n {
                    let row = t_idx * n + u_idx;
                    let e = resid[row];
                    let sc = &mut unit_scores[u_idx * p_full..(u_idx + 1) * p_full];
                    for (a, sc_a) in sc.iter_mut().enumerate().take(p_lin) {
                        *sc_a += z_eff(row, a) * e * inv_s2;
                    }
                    if let Some(ri) = rho_idx {
                        sc[ri] += dy_rho(row) * e * inv_s2;
                    }
                    if let Some(li) = lam_idx {
                        sc[li] += du_lam(row) * e * inv_s2;
                    }
                    sc[s2_idx] += 0.5 * e * e * inv_s2 * inv_s2;
                }
            }
            for u_idx in 0..n {
                let sc = &mut unit_scores[u_idx * p_full..(u_idx + 1) * p_full];
                if let Some(ri) = rho_idx {
                    sc[ri] -= g1_bar;
                }
                if let Some(li) = lam_idx {
                    sc[li] -= g2_bar;
                }
                sc[s2_idx] -= s2_const;
            }

            let mut meat = vec![0.0_f64; p_full * p_full];
            match &config.vcov {
                VcovType::Cluster(clusters) => {
                    let mut cl_map: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
                    for (u_idx, &cid) in clusters.iter().enumerate() {
                        let entry = cl_map.entry(cid).or_insert_with(|| vec![0.0_f64; p_full]);
                        let sc = &unit_scores[u_idx * p_full..(u_idx + 1) * p_full];
                        for j in 0..p_full {
                            entry[j] += sc[j];
                        }
                    }
                    let g_cl = cl_map.len();
                    let scale = if g_cl > 1 {
                        (g_cl as f64) / ((g_cl - 1) as f64)
                    } else {
                        1.0
                    };
                    for cl_s in cl_map.values() {
                        for a in 0..p_full {
                            for b in 0..p_full {
                                meat[a * p_full + b] += scale * cl_s[a] * cl_s[b];
                            }
                        }
                    }
                }
                VcovType::HuberWhite => {
                    let scale = if n > 1 {
                        (n as f64) / ((n - 1) as f64)
                    } else {
                        1.0
                    };
                    for u_idx in 0..n {
                        let sc = &unit_scores[u_idx * p_full..(u_idx + 1) * p_full];
                        for a in 0..p_full {
                            for b in 0..p_full {
                                meat[a * p_full + b] += scale * sc[a] * sc[b];
                            }
                        }
                    }
                }
                VcovType::Oim => {}
            }

            let tmp = mat_mul(p_full, p_full, p_full, &h_inv, &meat);
            let sandwich = mat_mul(p_full, p_full, p_full, &tmp, &h_inv);
            Ok((extract_sub(&sandwich), h_inv))
        }
    }
}

struct BiasCorrectedParams {
    delta: Vec<f64>,
    rho: Option<f64>,
    lambda: Option<f64>,
    sigma2: f64,
}

#[allow(clippy::too_many_arguments)]
fn apply_lee_yu_direct_bias_correction(
    design: &PanelDesign,
    w1: &SparseW,
    w2: &SparseW,
    eval1: &LogDetEvaluator,
    eval2: &LogDetEvaluator,
    bounds1: StabilityBounds,
    bounds2: StabilityBounds,
    twfe_adj1: bool,
    twfe_adj2: bool,
    config: &QmlConfig,
    delta: &[f64],
    rho: Option<f64>,
    lambda: Option<f64>,
    sigma2: f64,
    h_inv: &[f64],
) -> Result<BiasCorrectedParams> {
    let p_lin = design.z_names.len();
    let has_rho = rho.is_some();
    let has_lam = lambda.is_some();
    let p_full = p_lin + usize::from(has_rho) + usize::from(has_lam) + 1;
    let n = design.n_units;
    let t_eff = design.t_eff;
    let r_val = rho.unwrap_or(0.0);
    let l_val = lambda.unwrap_or(0.0);
    let indiv_fe = matches!(
        config.effect,
        PanelEffect::IndividualFe | PanelEffect::TwoWayFe
    );
    let time_fe = matches!(config.effect, PanelEffect::TimeFe | PanelEffect::TwoWayFe);

    let tr_g1 = if has_rho {
        let h = safe_central_step(r_val, bounds1, 1e-5, 1.0);
        -(eval1.eval(w1, r_val + h)? - eval1.eval(w1, r_val - h)?) / (2.0 * h)
    } else {
        0.0
    };
    let tr_g2 = if has_lam {
        let h = safe_central_step(l_val, bounds2, 1e-5, 1.0);
        -(eval2.eval(w2, l_val + h)? - eval2.eval(w2, l_val - h)?) / (2.0 * h)
    } else {
        0.0
    };

    let mut bias_score = vec![0.0_f64; p_full];

    if design.lag_y_present && indiv_fe {
        // Exact Yu, de Jong & Lee (2008) finite-T dynamic bias on (tau, eta, rho, sigma2),
        // projected onto the J_N subspace when TwoWayFe is active.
        let tau_val = design.tau_col.map(|c| delta[c]).unwrap_or(0.0);
        let eta_val = design.eta_col.map(|c| delta[c]).unwrap_or(0.0);

        let lu1 = crate::logdet::SparseLuFactor::factorize_i_minus_rho_w(w1, r_val)?;
        let lu1_ref = &lu1;
        // Evaluate tr(Psi_T S^{-1}), tr(W Psi_T S^{-1}), tr(W A Psi_T S^{-1}) by accumulating
        // columns of Psi_T S^{-1} = (1 / T_eff) sum_{k=0}^{T_eff - 2} (T_eff - 1 - k) A^k S^{-1}.
        let mut tr_psi_sinv = 0.0_f64;
        let mut tr_w_psi_sinv = 0.0_f64;
        let mut tr_w_a_psi_sinv = 0.0_f64;

        let n_threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(n.max(1));
        let chunk = n.div_ceil(n_threads).max(1);
        let mut partials = vec![(0.0_f64, 0.0_f64, 0.0_f64); n_threads];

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
                    let mut acc = vec![0.0_f64; n];
                    let mut l1 = 0.0_f64;
                    let mut l2 = 0.0_f64;
                    let mut l3 = 0.0_f64;
                    let inv_t = 1.0 / (t_eff as f64);
                    for j in start..end {
                        e_j[j] = 1.0;
                        let mut cur = lu1_ref.solve(&e_j)?; // S^{-1} e_j
                        e_j[j] = 0.0;
                        acc.fill(0.0);
                        for k in 0..t_eff.saturating_sub(1) {
                            let w_k = ((t_eff - 1 - k) as f64) * inv_t;
                            for i in 0..n {
                                acc[i] += w_k * cur[i];
                            }
                            if k + 1 < t_eff.saturating_sub(1) {
                                // cur <- A * cur = S^{-1} (tau * cur + eta * W * cur)
                                let wcur = w1.mul_vec(&cur)?;
                                let mut rhs = vec![0.0_f64; n];
                                for i in 0..n {
                                    rhs[i] = tau_val * cur[i] + eta_val * wcur[i];
                                }
                                cur = lu1_ref.solve(&rhs)?;
                            }
                        }
                        // acc = Psi_T S^{-1} e_j
                        l1 += acc[j];
                        let w_acc = w1.mul_vec(&acc)?;
                        l2 += w_acc[j];
                        if has_rho {
                            let mut rhs = vec![0.0_f64; n];
                            for i in 0..n {
                                rhs[i] = tau_val * acc[i] + eta_val * w_acc[i];
                            }
                            let a_acc = lu1_ref.solve(&rhs)?;
                            let wa_acc = w1.mul_vec(&a_acc)?;
                            l3 += wa_acc[j];
                        }
                    }
                    *slot = (l1, l2, l3);
                    Ok(())
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(r) => r?,
                    Err(_) => {
                        return Err(SpxtError::InvalidInput(
                            "thread panicked during dynamic bias correction".to_string(),
                        ))
                    }
                }
            }
            Ok(())
        });
        res?;
        for &(a, b, c) in &partials {
            tr_psi_sinv += a;
            tr_w_psi_sinv += b;
            tr_w_a_psi_sinv += c;
        }

        // For TwoWayFe, project traces onto J_N = I_N - (1/N) 1 1' using tr(J_N M) = tr(M) - (1/N) 1' M 1.
        let mut tr_g1_eff = tr_g1;
        let mut tr_g1_ones = 0.0_f64;
        if time_fe {
            let inv_n = 1.0 / (n as f64);
            let inv_t = 1.0 / (t_eff as f64);
            let ones = vec![1.0_f64; n];
            let mut cur = lu1.solve(&ones)?;
            let w_sinv_ones = w1.mul_vec(&cur)?;
            tr_g1_ones = w_sinv_ones.iter().sum::<f64>() * inv_n;
            tr_g1_eff -= tr_g1_ones;

            let mut acc = vec![0.0_f64; n];
            for k in 0..t_eff.saturating_sub(1) {
                let w_k = ((t_eff - 1 - k) as f64) * inv_t;
                for i in 0..n {
                    acc[i] += w_k * cur[i];
                }
                if k + 1 < t_eff.saturating_sub(1) {
                    let wcur = w1.mul_vec(&cur)?;
                    let mut rhs = vec![0.0_f64; n];
                    for i in 0..n {
                        rhs[i] = tau_val * cur[i] + eta_val * wcur[i];
                    }
                    cur = lu1.solve(&rhs)?;
                }
            }
            tr_psi_sinv -= acc.iter().sum::<f64>() * inv_n;
            let w_acc = w1.mul_vec(&acc)?;
            tr_w_psi_sinv -= w_acc.iter().sum::<f64>() * inv_n;
            if has_rho {
                let mut rhs = vec![0.0_f64; n];
                for i in 0..n {
                    rhs[i] = tau_val * acc[i] + eta_val * w_acc[i];
                }
                let a_acc = lu1.solve(&rhs)?;
                let wa_acc = w1.mul_vec(&a_acc)?;
                tr_w_a_psi_sinv -= wa_acc.iter().sum::<f64>() * inv_n;
            }
        }

        if let Some(tc) = design.tau_col {
            bias_score[tc] = -tr_psi_sinv;
        }
        if let Some(ec) = design.eta_col {
            bias_score[ec] = -tr_w_psi_sinv;
        }
        if has_rho {
            bias_score[p_lin] -= tr_g1_eff + tr_w_a_psi_sinv;
            if time_fe && !twfe_adj1 {
                bias_score[p_lin] -= (t_eff as f64) * tr_g1_ones;
            }
        }
        if has_lam {
            let li = p_lin + usize::from(has_rho);
            let tr_g2_eff = if time_fe && w2.is_row_standardized {
                tr_g2 - 1.0 / (1.0 - l_val)
            } else {
                tr_g2
            };
            bias_score[li] -= tr_g2_eff;
            if time_fe && !twfe_adj2 && w2.is_row_standardized {
                bias_score[li] -= (t_eff as f64) / (1.0 - l_val);
            }
        }
        let n_indiv_dof = if time_fe { n - 1 } else { n };
        bias_score[p_full - 1] -= (n_indiv_dof as f64) / (2.0 * sigma2);
        if time_fe && design.n_star == n {
            bias_score[p_full - 1] -= (t_eff as f64) / (2.0 * sigma2);
        }
    } else {
        // Static Lee & Yu (2010) direct score bias for uncorrected demeaned FE
        // (and TimeFe dynamic under DirectBiasCorrected, which has no individual FE).
        if indiv_fe {
            if has_rho {
                let tr_g1_eff = if time_fe && w1.is_row_standardized {
                    tr_g1 - 1.0 / (1.0 - r_val)
                } else {
                    tr_g1
                };
                bias_score[p_lin] -= tr_g1_eff;
            }
            if has_lam {
                let li = p_lin + usize::from(has_rho);
                let tr_g2_eff = if time_fe && w2.is_row_standardized {
                    tr_g2 - 1.0 / (1.0 - l_val)
                } else {
                    tr_g2
                };
                bias_score[li] -= tr_g2_eff;
            }
            let n_indiv_dof = if time_fe { n - 1 } else { n };
            bias_score[p_full - 1] -= (n_indiv_dof as f64) / (2.0 * sigma2);
        }
        if time_fe && design.n_star == n {
            if has_rho && w1.is_row_standardized && !twfe_adj1 {
                bias_score[p_lin] -= (t_eff as f64) / (1.0 - r_val);
            }
            if has_lam && w2.is_row_standardized && !twfe_adj2 {
                let li = p_lin + usize::from(has_rho);
                bias_score[li] -= (t_eff as f64) / (1.0 - l_val);
            }
            bias_score[p_full - 1] -= (t_eff as f64) / (2.0 * sigma2);
        }
    }

    // theta_bc = theta_hat - H^{-1} * bias_score
    let shift = mat_vec(p_full, p_full, h_inv, &bias_score);
    let mut new_delta = delta.to_vec();
    for j in 0..p_lin {
        new_delta[j] -= shift[j];
    }
    let new_rho = rho.map(|r| r - shift[p_lin]);
    let new_lam = lambda.map(|l| l - shift[p_lin + usize::from(has_rho)]);
    let new_s2 = sigma2 - shift[p_full - 1];

    Ok(BiasCorrectedParams {
        delta: new_delta,
        rho: new_rho,
        lambda: new_lam,
        sigma2: new_s2,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_qml_result(
    panel: &SpatialPanelData,
    config: &QmlConfig,
    design: &PanelDesign,
    delta: Vec<f64>,
    rho: Option<f64>,
    lambda: Option<f64>,
    sigma2: f64,
    sigma_mu2: Option<f64>,
    re_phi: Option<f64>,
    loglik: f64,
    vcov_full: Vec<f64>,
    bounds1: StabilityBounds,
) -> Result<QmlResult> {
    let p_lin = design.z_names.len();
    let has_rho = rho.is_some();
    let has_lam = lambda.is_some();
    let p_theta = p_lin + usize::from(has_rho) + usize::from(has_lam);

    let mut full_param_names = design.z_names.clone();
    let mut full_params = delta.clone();
    if let Some(r) = rho {
        full_param_names.push("rho".to_string());
        full_params.push(r);
    }
    if let Some(l) = lambda {
        full_param_names.push("lambda".to_string());
        full_params.push(l);
    }

    let make_coef = |idx: usize, name: String, est: f64| -> CoefEstimate {
        let var = vcov_full[idx * p_theta + idx].max(0.0);
        let se = var.sqrt();
        let z = if se > 0.0 { est / se } else { 0.0 };
        let p = if se > 0.0 { two_sided_p_normal(z) } else { 1.0 };
        CoefEstimate {
            name,
            estimate: est,
            se,
            z_stat: z,
            p_value: p,
        }
    };

    let mut linear_params = Vec::with_capacity(p_lin);
    for (j, name) in design.z_names.iter().enumerate() {
        linear_params.push(make_coef(j, name.clone(), delta[j]));
    }
    let rho_est = rho.map(|r| make_coef(p_lin, "rho".to_string(), r));
    let lam_est = lambda.map(|l| make_coef(p_lin + usize::from(has_rho), "lambda".to_string(), l));

    let k = design.k_vars;
    let tau = design.tau_col.map(|c| delta[c]);
    let eta = design.eta_col.map(|c| delta[c]);
    let beta = delta[design.beta_start..design.beta_start + k].to_vec();
    let theta_wx = match design.theta_start {
        Some(ts) => delta[ts..ts + k].to_vec(),
        None => Vec::new(),
    };

    let n_total = (design.n_star * design.t_star) as f64;
    let n_free = (p_theta + 1 + usize::from(sigma_mu2.is_some())) as f64;
    let aic = -2.0 * loglik + 2.0 * n_free;
    let bic = -2.0 * loglik + n_free * n_total.ln();

    Ok(QmlResult {
        model: config.model,
        effect: config.effect,
        lee_yu: config.lee_yu,
        dynamic: config.dynamic,
        n_units: panel.n_units,
        t_eff: design.t_eff,
        k_vars: k,
        x_names: panel.var_names.clone(),
        linear_params,
        rho: rho_est,
        lambda: lam_est,
        sigma2,
        sigma_mu2,
        re_phi,
        log_likelihood: loglik,
        aic,
        bic,
        full_param_names,
        full_params,
        vcov_full,
        stability_w1: bounds1,
        tau,
        eta,
        beta,
        theta_wx,
    })
}

/// Computes the Spatial Hausman test (Mutl & Pfaffermayr 2011) comparing FE vs RE QML estimates
/// over their shared slope & spatial parameters (excluding `_cons`).
pub fn spatial_hausman_test(fe: &QmlResult, re: &QmlResult) -> Result<HausmanTestResult> {
    if fe.model != re.model {
        return Err(SpxtError::InvalidInput(
            "Hausman test requires FE and RE models of the same SpatialModel type".to_string(),
        ));
    }
    let mut fe_idx = Vec::new();
    let mut re_idx = Vec::new();
    let mut names = Vec::new();

    for (i, name) in fe.full_param_names.iter().enumerate() {
        if name == "_cons" {
            continue;
        }
        if let Some(j) = re.full_param_names.iter().position(|n| n == name) {
            fe_idx.push(i);
            re_idx.push(j);
            names.push(name.clone());
        }
    }
    let m = names.len();
    if m == 0 {
        return Err(SpxtError::InvalidInput(
            "no overlapping parameters between FE and RE models".to_string(),
        ));
    }

    let p_fe = fe.full_params.len();
    let p_re = re.full_params.len();
    let mut diff = vec![0.0_f64; m];
    let mut v_diff = vec![0.0_f64; m * m];
    for a in 0..m {
        diff[a] = fe.full_params[fe_idx[a]] - re.full_params[re_idx[a]];
        for b in 0..m {
            v_diff[a * m + b] = fe.vcov_full[fe_idx[a] * p_fe + fe_idx[b]]
                - re.vcov_full[re_idx[a] * p_re + re_idx[b]];
        }
    }

    // Symmetrize v_diff and invert (using PSD eigendecomposition fallback if slightly indefinite).
    for a in 0..m {
        for b in (a + 1)..m {
            let sym = 0.5 * (v_diff[a * m + b] + v_diff[b * m + a]);
            v_diff[a * m + b] = sym;
            v_diff[b * m + a] = sym;
        }
    }
    let (evals, evecs) = crate::linalg::symmetric_eigen(m, &v_diff)?;
    let max_ev = evals.iter().copied().fold(0.0_f64, f64::max);
    let tol = 1e-10 * max_ev.max(1.0);
    let mut stat = 0.0_f64;
    let mut eff_df = 0usize;
    for j in 0..m {
        if evals[j] > tol {
            let mut proj = 0.0_f64;
            for i in 0..m {
                proj += evecs[i * m + j] * diff[i];
            }
            stat += (proj * proj) / evals[j];
            eff_df += 1;
        }
    }
    if eff_df == 0 {
        return Err(SpxtError::SingularMatrix(
            "V_FE - V_RE has no positive eigenvalues in Hausman test".to_string(),
        ));
    }
    let p_value = chi2_sf(stat, eff_df);
    Ok(HausmanTestResult {
        statistic: stat,
        df: eff_df,
        p_value,
        compared_params: names,
    })
}

fn helmert_transform(y_pm: &[f64], n: usize, t: usize, out: &mut [f64]) {
    let mut cum_sum = vec![0.0_f64; n];
    cum_sum.copy_from_slice(&y_pm[..n]);
    for s in 0..(t - 1) {
        let sf = (s + 1) as f64;
        let denom = (sf * (sf + 1.0)).sqrt();
        let next_row = &y_pm[(s + 1) * n..(s + 2) * n];
        let dst = &mut out[s * n..(s + 1) * n];
        for i in 0..n {
            dst[i] = (cum_sum[i] - sf * next_row[i]) / denom;
            cum_sum[i] += next_row[i];
        }
    }
}

fn helmert_transform_cols(z_pm: &[f64], n: usize, t: usize, k: usize, out: &mut [f64]) {
    let stride = n * k;
    let mut cum_sum = vec![0.0_f64; stride];
    cum_sum.copy_from_slice(&z_pm[..stride]);
    for s in 0..(t - 1) {
        let sf = (s + 1) as f64;
        let denom = (sf * (sf + 1.0)).sqrt();
        let next_blk = &z_pm[(s + 1) * stride..(s + 2) * stride];
        let dst = &mut out[s * stride..(s + 1) * stride];
        for i in 0..stride {
            dst[i] = (cum_sum[i] - sf * next_blk[i]) / denom;
            cum_sum[i] += next_blk[i];
        }
    }
}

fn unit_means_scaled(y_pm: &[f64], n: usize, t: usize, out: &mut [f64]) {
    out.fill(0.0);
    for s in 0..t {
        let row = &y_pm[s * n..(s + 1) * n];
        for i in 0..n {
            out[i] += row[i];
        }
    }
    let scale = 1.0 / (t as f64).sqrt();
    for v in out.iter_mut() {
        *v *= scale;
    }
}

fn unit_means_scaled_cols(z_pm: &[f64], n: usize, t: usize, k: usize, out: &mut [f64]) {
    let stride = n * k;
    out.fill(0.0);
    for s in 0..t {
        let blk = &z_pm[s * stride..(s + 1) * stride];
        for i in 0..stride {
            out[i] += blk[i];
        }
    }
    let scale = 1.0 / (t as f64).sqrt();
    for v in out.iter_mut() {
        *v *= scale;
    }
}

fn demean_individual(y_pm: &mut [f64], n: usize, t: usize) {
    let inv_t = 1.0 / (t as f64);
    let mut means = vec![0.0_f64; n];
    for s in 0..t {
        for i in 0..n {
            means[i] += y_pm[s * n + i];
        }
    }
    for m in &mut means {
        *m *= inv_t;
    }
    for s in 0..t {
        for i in 0..n {
            y_pm[s * n + i] -= means[i];
        }
    }
}

fn demean_individual_cols(z_pm: &mut [f64], n: usize, t: usize, k: usize) {
    let stride = n * k;
    let inv_t = 1.0 / (t as f64);
    let mut means = vec![0.0_f64; stride];
    for s in 0..t {
        for i in 0..stride {
            means[i] += z_pm[s * stride + i];
        }
    }
    for m in &mut means {
        *m *= inv_t;
    }
    for s in 0..t {
        for i in 0..stride {
            z_pm[s * stride + i] -= means[i];
        }
    }
}

fn demean_time(y_pm: &mut [f64], n: usize, t: usize) {
    let inv_n = 1.0 / (n as f64);
    for s in 0..t {
        let row = &mut y_pm[s * n..(s + 1) * n];
        let mean: f64 = row.iter().sum::<f64>() * inv_n;
        for v in row.iter_mut() {
            *v -= mean;
        }
    }
}

fn demean_time_cols(z_pm: &mut [f64], n: usize, t: usize, k: usize) {
    let inv_n = 1.0 / (n as f64);
    let stride = n * k;
    let mut means = vec![0.0_f64; k];
    for s in 0..t {
        let blk = &mut z_pm[s * stride..(s + 1) * stride];
        means.fill(0.0);
        for i in 0..n {
            for j in 0..k {
                means[j] += blk[i * k + j];
            }
        }
        for m in &mut means {
            *m *= inv_n;
        }
        for i in 0..n {
            for j in 0..k {
                blk[i * k + j] -= means[j];
            }
        }
    }
}

fn apply_w_periods(w: &SparseW, v_pm: &[f64], t: usize) -> Result<Vec<f64>> {
    let n = w.n;
    let mut out = vec![0.0_f64; t * n];
    for s in 0..t {
        w.mul_vec_into(&v_pm[s * n..(s + 1) * n], &mut out[s * n..(s + 1) * n])?;
    }
    Ok(out)
}

fn apply_w_periods_row_major(w: &SparseW, x_pm: &[f64], t: usize, k: usize) -> Result<Vec<f64>> {
    let n = w.n;
    let stride = n * k;
    let mut out = vec![0.0_f64; t * stride];
    for s in 0..t {
        let blk = w.mul_dense_row_major(k, &x_pm[s * stride..(s + 1) * stride])?;
        out[s * stride..(s + 1) * stride].copy_from_slice(&blk);
    }
    Ok(out)
}

fn safe_param_bounds(bounds: StabilityBounds) -> Result<(f64, f64)> {
    let span = bounds.rho_max - bounds.rho_min;
    if !(span.is_finite() && span > 0.0) {
        return Err(SpxtError::InvalidInput(
            "invalid spatial stability bounds".to_string(),
        ));
    }
    let margin = 1e-4_f64.min(0.05 * span);
    let lo = bounds.rho_min + margin;
    let hi = bounds.rho_max - margin;
    if lo >= hi {
        return Err(SpxtError::InvalidInput(format!(
            "degenerate stability bounds ({:.6}, {:.6})",
            bounds.rho_min, bounds.rho_max
        )));
    }
    Ok((lo, hi))
}

fn safe_central_step(param: f64, bounds: StabilityBounds, desired: f64, order_mult: f64) -> f64 {
    let margin = (param - bounds.rho_min).min(bounds.rho_max - param);
    let max_h = (0.45 * margin / order_mult).max(1e-8);
    desired.min(max_h)
}
