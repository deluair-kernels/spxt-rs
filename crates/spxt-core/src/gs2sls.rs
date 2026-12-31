//! Kelejian & Prucha (1998, 2010) Generalized Spatial Two-Stage Least Squares (GS2SLS / `spivregress`).
//!
//! Supports:
//! - SAR, SEM, SDM, and SAC/SARAR models with distinct `W1` and `W2` spatial weight matrices.
//! - Cross-sectional (`T = 1`) and panel (`T >= 2`, Pooled, Individual FE, Two-Way FE) data.
//! - Exogenous spatial-lag instruments `[X, W1 X, W1^2 X, ...]` (plus `W2 X` when `W2 != W1`).
//! - User-supplied endogenous regressors `Y_endog` and external instruments `Z_ext` (and `[W1 Z_ext, W1^2 Z_ext]`).
//! - Kelejian & Prucha (2010) heteroskedasticity-consistent 2-step GMM estimation of `lambda`
//!   (with zeroed matrix diagonals `diag(W2' W2)`) and heteroskedasticity-consistent 2SLS covariance.

use crate::error::{Result, SpxtError};
use crate::linalg::{
    brent_min_with_scan, mat_mul, mat_t_mat, mat_vec, ols_solve, two_sided_p_normal, PivotQr,
};
use crate::qml::{CoefEstimate, PanelEffect, SpatialModel, SpatialPanelData};
use crate::sparse_w::{SparseW, StabilityBounds, WeightNormalization};

/// Configuration for Kelejian & Prucha (1998, 2010) GS2SLS estimation.
#[derive(Debug, Clone)]
pub struct Gs2slsConfig {
    /// Spatial model (`Sar`, `Sem`, `Sdm`, `Sac`).
    pub model: SpatialModel,
    /// Panel effects (`Pooled`, `IndividualFe`, `TimeFe`, `TwoWayFe`).
    pub effect: PanelEffect,
    /// Order `q` of spatial lags `[W1 X, ..., W1^q X]` included in the instrument matrix (default `2`).
    pub instrument_lag_order: usize,
    /// Whether to apply Kelejian-Prucha (2010) heteroskedasticity-consistent 2-step GMM & sandwich SEs.
    pub heteroskedastic_gmm: bool,
    /// Whether to include an intercept `_cons` (automatically disabled for FE effects).
    pub include_intercept: bool,
    /// Whether to include `W1 X` in `Sac` (GNSM-IV).
    pub include_wx_in_sac: bool,
}

impl Default for Gs2slsConfig {
    fn default() -> Self {
        Self {
            model: SpatialModel::Sac,
            effect: PanelEffect::Pooled,
            instrument_lag_order: 2,
            heteroskedastic_gmm: true,
            include_intercept: true,
            include_wx_in_sac: false,
        }
    }
}

/// Optional endogenous regressors and external instruments for `spivregress`.
#[derive(Debug, Clone, Default)]
pub struct EndogIvInput {
    /// Number of endogenous regressors `K_endog`.
    pub k_endog: usize,
    /// Period-major endogenous regressors `((T * N) x K_endog)` row-major.
    pub endog_period_major: Vec<f64>,
    /// Names of endogenous regressors.
    pub endog_names: Vec<String>,
    /// Number of external instruments `K_ext`.
    pub k_ext: usize,
    /// Period-major external instruments `((T * N) x K_ext)` row-major.
    pub ext_iv_period_major: Vec<f64>,
}

/// Result of Kelejian & Prucha GS2SLS (`spivregress`) estimation.
#[derive(Debug, Clone)]
pub struct Gs2slsResult {
    /// Spatial model fitted.
    pub model: SpatialModel,
    /// Panel effect structure applied.
    pub effect: PanelEffect,
    /// Number of spatial units `N`.
    pub n_units: usize,
    /// Effective periods `T_eff`.
    pub t_eff: usize,
    /// Number of primary exogenous regressors `K`.
    pub k_vars: usize,
    /// Number of retained linearly independent instruments.
    pub n_instruments: usize,
    /// Fitted slope estimates (`[beta..., theta_wx?, endog..., _cons?]`).
    pub linear_params: Vec<CoefEstimate>,
    /// Spatial autoregressive lag parameter `rho` (SAR, SDM, SAC).
    pub rho: Option<CoefEstimate>,
    /// Spatial error parameter `lambda` (SEM, SAC).
    pub lambda: Option<CoefEstimate>,
    /// Estimated innovation variance `sigma_eps^2`.
    pub sigma2: f64,
    /// Estimated `beta` coefficients on `X`.
    pub beta: Vec<f64>,
    /// Estimated `theta` coefficients on `W1 X` (SDM / GNSM).
    pub theta_wx: Vec<f64>,
    /// Estimated coefficients on user-supplied endogenous regressors.
    pub endog_betas: Vec<f64>,
    /// Full parameter names matching `full_params` and `vcov_full`.
    pub full_param_names: Vec<String>,
    /// Full parameter vector `[linear_params..., rho?]`.
    pub full_params: Vec<f64>,
    /// Heteroskedastic-consistent (or homoskedastic) covariance matrix of `full_params`.
    pub vcov_full: Vec<f64>,
    /// Minimum conventional excluded-instrument partial F in stage one (zero when unavailable).
    pub first_stage_f_min: f64,
    /// Stability bounds of `W1`.
    pub stability_w1: StabilityBounds,
}

/// Fits Kelejian-Prucha (1998, 2010) GS2SLS spatial IV (`spivregress`).
pub fn estimate_gs2sls(
    panel: &SpatialPanelData,
    w1: &SparseW,
    w2: Option<&SparseW>,
    iv: Option<&EndogIvInput>,
    config: &Gs2slsConfig,
) -> Result<Gs2slsResult> {
    let kind = if config.heteroskedastic_gmm {
        crate::IvVcov::Hc0
    } else {
        crate::IvVcov::Classical
    };
    estimate_gs2sls_with_vcov(panel, w1, w2, iv, config, kind)
}

/// Fit GS2SLS with explicit final-stage covariance, separate from KP weighting.
pub fn estimate_gs2sls_with_vcov(
    panel: &SpatialPanelData,
    w1: &SparseW,
    w2: Option<&SparseW>,
    iv: Option<&EndogIvInput>,
    config: &Gs2slsConfig,
    kind: crate::IvVcov,
) -> Result<Gs2slsResult> {
    if config.effect == PanelEffect::RandomEffects {
        return Err(SpxtError::InvalidInput(
            "GS2SLS supports Pooled, IndividualFe, TimeFe, and TwoWayFe (use QML for RandomEffects)".to_string(),
        ));
    }
    let n = panel.n_units;
    let t = panel.n_periods;
    let k = panel.k_vars;
    let n_obs = n * t;
    if w1.n != n {
        return Err(SpxtError::DimensionMismatch {
            expected: n,
            got: w1.n,
            context: "W1 vs panel N".to_string(),
        });
    }
    let w2_ref = w2.unwrap_or(w1);
    if w2_ref.n != n {
        return Err(SpxtError::DimensionMismatch {
            expected: n,
            got: w2_ref.n,
            context: "W2 vs panel N".to_string(),
        });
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
    let empty_iv = EndogIvInput::default();
    let iv_ref = iv.unwrap_or(&empty_iv);
    if n_obs.checked_mul(iv_ref.k_endog).is_none() || n_obs.checked_mul(iv_ref.k_ext).is_none() {
        return Err(SpxtError::InvalidInput("IV feature count overflow".into()));
    }
    if iv_ref.endog_period_major.len() != n_obs * iv_ref.k_endog {
        return Err(SpxtError::DimensionMismatch {
            expected: n_obs * iv_ref.k_endog,
            got: iv_ref.endog_period_major.len(),
            context: "endog_period_major".to_string(),
        });
    }
    if iv_ref.ext_iv_period_major.len() != n_obs * iv_ref.k_ext {
        return Err(SpxtError::DimensionMismatch {
            expected: n_obs * iv_ref.k_ext,
            got: iv_ref.ext_iv_period_major.len(),
            context: "ext_iv_period_major".to_string(),
        });
    }
    for &v in &iv_ref.endog_period_major {
        if !v.is_finite() {
            return Err(SpxtError::InvalidInput(
                "non-finite value in endog_period_major".to_string(),
            ));
        }
    }
    for &v in &iv_ref.ext_iv_period_major {
        if !v.is_finite() {
            return Err(SpxtError::InvalidInput(
                "non-finite value in ext_iv_period_major".to_string(),
            ));
        }
    }
    if iv_ref.k_endog > 0 && iv_ref.k_ext < iv_ref.k_endog {
        return Err(SpxtError::InvalidInput(format!(
            "order condition violated: {} endogenous regressors require at least {} external instruments (got {})",
            iv_ref.k_endog, iv_ref.k_endog, iv_ref.k_ext
        )));
    }

    let bounds1 = w1.eigen_bounds()?;
    let bounds2 = if std::ptr::eq(w1, w2_ref) {
        bounds1
    } else {
        w2_ref.eigen_bounds()?
    };

    let has_rho = matches!(
        config.model,
        SpatialModel::Sar | SpatialModel::Sdm | SpatialModel::Sac
    );
    let has_lam = matches!(config.model, SpatialModel::Sem | SpatialModel::Sac);
    let include_wx = matches!(config.model, SpatialModel::Sdm)
        || (matches!(config.model, SpatialModel::Sac) && config.include_wx_in_sac);
    let has_intercept = config.include_intercept && config.effect == PanelEffect::Pooled;

    // Build raw y, X, WX, Y_endog, Z_ext, and instrument blocks before FE transformation.
    let y_raw = panel.y_period_major.clone();
    let wy_raw = apply_w_periods(w1, &y_raw, t)?;
    let wx_raw = if include_wx && k > 0 {
        apply_w_periods_mat(w1, &panel.x_period_major, t, k)?
    } else {
        Vec::new()
    };

    // Build regressor names & matrix Z (linear part + W1 y if has_rho).
    let mut z_names = Vec::new();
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
    let endog_start = z_names.len();
    for j in 0..iv_ref.k_endog {
        let nm = iv_ref
            .endog_names
            .get(j)
            .cloned()
            .unwrap_or_else(|| format!("endog{}", j + 1));
        z_names.push(nm);
    }
    if has_intercept {
        z_names.push("_cons".to_string());
    }
    let p_lin = z_names.len();
    let p_total = p_lin + usize::from(has_rho);

    let mut z_raw = vec![0.0_f64; n_obs * p_total];
    for row in 0..n_obs {
        let dst = &mut z_raw[row * p_total..(row + 1) * p_total];
        if k > 0 {
            dst[..k].copy_from_slice(&panel.x_period_major[row * k..(row + 1) * k]);
        }
        if let Some(ts) = theta_start {
            dst[ts..ts + k].copy_from_slice(&wx_raw[row * k..(row + 1) * k]);
        }
        if iv_ref.k_endog > 0 {
            dst[endog_start..endog_start + iv_ref.k_endog].copy_from_slice(
                &iv_ref.endog_period_major[row * iv_ref.k_endog..(row + 1) * iv_ref.k_endog],
            );
        }
        if has_intercept {
            dst[p_lin - 1] = 1.0;
        }
        if has_rho {
            dst[p_lin] = wy_raw[row];
        }
    }

    // Build exogenous instrument pool H_raw:
    // [X, W1 X, ..., W1^q X, W2 X (if W2 != W1), Z_ext, W1 Z_ext, ..., W1^q Z_ext, _cons?]
    // Higher powers are in the span of I through W^(N-1) by Cayley-Hamilton.
    let q_order = config.instrument_lag_order.max(1).min(n - 1);
    let mut h_blocks: Vec<(usize, Vec<f64>)> = Vec::new();
    if k > 0 {
        h_blocks.push((k, panel.x_period_major.clone()));
        let mut cur = panel.x_period_major.clone();
        for _ in 0..q_order {
            cur = apply_w_periods_mat(w1, &cur, t, k)?;
            h_blocks.push((k, cur.clone()));
        }
        if !std::ptr::eq(w1, w2_ref) {
            h_blocks.push((k, apply_w_periods_mat(w2_ref, &panel.x_period_major, t, k)?));
        }
    }
    if iv_ref.k_ext > 0 {
        h_blocks.push((iv_ref.k_ext, iv_ref.ext_iv_period_major.clone()));
        let mut cur = iv_ref.ext_iv_period_major.clone();
        for _ in 0..q_order {
            cur = apply_w_periods_mat(w1, &cur, t, iv_ref.k_ext)?;
            h_blocks.push((iv_ref.k_ext, cur.clone()));
        }
    }
    if has_intercept {
        h_blocks.push((1, vec![1.0_f64; n_obs]));
    }
    let q_raw_cols: usize = h_blocks.iter().map(|b| b.0).sum();
    let mut h_raw = vec![0.0_f64; n_obs * q_raw_cols];
    for row in 0..n_obs {
        let mut col_off = 0usize;
        for (cols, mat) in &h_blocks {
            h_raw[row * q_raw_cols + col_off..row * q_raw_cols + col_off + *cols]
                .copy_from_slice(&mat[row * *cols..(row + 1) * *cols]);
            col_off += *cols;
        }
    }

    // Apply FE transformation (Helmert for IndividualFe / TwoWayFe when T >= 2, else TimeFe/Pooled).
    let (y_tr, z_tr, h_tr, t_star, n_star) = transform_fe_gs2sls(
        &y_raw,
        &z_raw,
        &h_raw,
        n,
        t,
        p_total,
        q_raw_cols,
        config.effect,
    )?;
    let n_rows = t_star * n;

    // Select full-rank linearly independent columns of H_tr.
    let h_qr = PivotQr::factor(n_rows, q_raw_cols, &h_tr);
    let q_eff = h_qr.order.len();
    let h_full = h_qr.basis(n_rows);
    drop(h_qr);
    if n_star * t_star <= p_total || p_total == 0 {
        return Err(SpxtError::InvalidInput(
            "need regressors and positive residual degrees of freedom".into(),
        ));
    }
    if q_eff < p_total {
        return Err(SpxtError::InvalidInput(format!(
            "underidentified GS2SLS model: {p_total} regressors require >= {p_total} independent instruments (got {q_eff})"
        )));
    }

    // Instruments are the orthonormal basis of their column space.
    // Step 1: 2SLS on (y_tr, z_tr, h_full) -> delta_1, residuals u_hat.
    let (delta_1, u_hat) = two_sls_solve(n_rows, p_total, q_eff, &y_tr, &z_tr, &h_full)?;

    let mut endogenous: Vec<_> = (endog_start..endog_start + iv_ref.k_endog).collect();
    if has_rho {
        endogenous.push(p_lin);
    }
    let fs_f_min = partial_f(n_star * t_star, p_total, q_eff, &z_tr, &h_full, &endogenous)?;
    if !has_lam {
        // Pure SAR / SDM / IV-SAR (no spatial error AR parameter lambda): Step 1 IS the GS2SLS estimator!
        let (vcov, sigma2) = crate::iv_vcov::covariance(
            n,
            n_star * t_star,
            p_total,
            q_eff,
            &z_tr,
            &h_full,
            &u_hat,
            kind,
        )?;
        return build_gs2sls_result(
            config,
            n,
            t_star,
            k,
            q_eff,
            &z_names,
            has_rho,
            theta_start,
            endog_start,
            iv_ref.k_endog,
            delta_1,
            None,
            None,
            sigma2,
            vcov,
            fs_f_min,
            bounds1,
        );
    }

    // Step 2: Kelejian & Prucha (2010) GMM for lambda on u_hat = lambda * W2 * u_hat + eps.
    let lam_span = bounds2.rho_max - bounds2.rho_min;
    if !(lam_span.is_finite() && lam_span > 0.0) {
        return Err(SpxtError::InvalidInput(
            "invalid spatial stability bounds for W2".to_string(),
        ));
    }
    let lam_margin = 1e-4_f64.min(0.05 * lam_span);
    let lam_lo = bounds2.rho_min + lam_margin;
    let lam_hi = bounds2.rho_max - lam_margin;
    let (lam_hat, lam_se) = estimate_kp_gmm_lambda(
        w2_ref,
        n,
        t_star,
        &u_hat,
        &z_tr,
        &h_full,
        p_total,
        q_eff,
        lam_lo,
        lam_hi,
        config.heteroskedastic_gmm,
    )?;

    // Step 3: Cochrane-Orcutt spatial GLS transformation y* = (I - lam W2) y, Z* = (I - lam W2) Z,
    // and re-run 2SLS with instruments H_full.
    let w2y_tr = apply_w_periods(w2_ref, &y_tr, t_star)?;
    let w2z_tr = apply_w_periods_mat(w2_ref, &z_tr, t_star, p_total)?;
    let mut y_star = vec![0.0_f64; n_rows];
    for i in 0..n_rows {
        y_star[i] = y_tr[i] - lam_hat * w2y_tr[i];
    }
    let mut z_star = vec![0.0_f64; n_rows * p_total];
    for i in 0..(n_rows * p_total) {
        z_star[i] = z_tr[i] - lam_hat * w2z_tr[i];
    }

    let (delta_gs, eps_hat) = two_sls_solve(n_rows, p_total, q_eff, &y_star, &z_star, &h_full)?;
    let (vcov_gs, sigma2_gs) = crate::iv_vcov::covariance(
        n,
        n_star * t_star,
        p_total,
        q_eff,
        &z_star,
        &h_full,
        &eps_hat,
        kind,
    )?;

    build_gs2sls_result(
        config,
        n,
        t_star,
        k,
        q_eff,
        &z_names,
        has_rho,
        theta_start,
        endog_start,
        iv_ref.k_endog,
        delta_gs,
        Some(lam_hat),
        Some(lam_se),
        sigma2_gs,
        vcov_gs,
        fs_f_min,
        bounds1,
    )
}

#[allow(clippy::too_many_arguments)]
fn two_sls_solve(
    n_rows: usize,
    p: usize,
    q: usize,
    y: &[f64],
    z: &[f64],
    h: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    // H' Z (q x p) and H' y (q x 1)
    let htz = mat_t_mat(n_rows, q, p, h, z);
    let hty = mat_t_mat(n_rows, q, 1, h, y);
    let (delta, _, _) = ols_solve(q, p, &htz, &hty)?;
    // Residuals u = y - Z * delta
    let mut resid = vec![0.0_f64; n_rows];
    for i in 0..n_rows {
        let mut pred = 0.0;
        let row = &z[i * p..(i + 1) * p];
        for j in 0..p {
            pred += row[j] * delta[j];
        }
        resid[i] = y[i] - pred;
    }

    Ok((delta, resid))
}

fn partial_f(df: usize, p: usize, q: usize, z: &[f64], h: &[f64], endog: &[usize]) -> Result<f64> {
    if endog.is_empty() || df <= q {
        return Ok(0.);
    }
    let n = z.len() / p;
    let k = p - endog.len();
    let mut included = Vec::with_capacity(n * k);
    for row in z.chunks_exact(p) {
        for (j, &value) in row.iter().enumerate() {
            if !endog.contains(&j) {
                included.push(value);
            }
        }
    }
    let mut min_f = f64::INFINITY;
    for &j in endog {
        let target: Vec<_> = z.chunks_exact(p).map(|row| row[j]).collect();
        let (_, restricted, _) = ols_solve(n, k, &included, &target)?;
        let coeff = mat_t_mat(n, q, 1, h, &target);
        let unrestricted: f64 = mat_vec(n, q, h, &coeff)
            .iter()
            .zip(target)
            .map(|(v, y)| (y - v).powi(2))
            .sum();
        let rss: f64 = restricted.iter().map(|v| v * v).sum();
        if unrestricted <= 0. {
            return Err(SpxtError::SingularMatrix("perfect first-stage fit".into()));
        }
        min_f = min_f
            .min((rss - unrestricted).max(0.) / unrestricted * (df - q) as f64 / (q - k) as f64);
    }
    Ok(min_f)
}

#[allow(clippy::too_many_arguments)]
fn estimate_kp_gmm_lambda(
    w2: &SparseW,
    n: usize,
    t_star: usize,
    u: &[f64],
    z: &[f64],
    h: &[f64],
    p_total: usize,
    q_eff: usize,
    lam_lo: f64,
    lam_hi: f64,
    het_robust: bool,
) -> Result<(f64, f64)> {
    let n_rows = t_star * n;
    let wu = apply_w_periods(w2, u, t_star)?;
    let wwu = apply_w_periods(w2, &wu, t_star)?;

    // Diagonal of W2' W2 and diagonal of W2 (for KP 2010 zero-diagonal heteroskedasticity invariance).
    let mut d1 = vec![0.0_f64; n]; // (W2' W2)_{ii} = sum_k W2_{ki}^2
    for i in 0..n {
        for p in w2.row_ptr[i]..w2.row_ptr[i + 1] {
            let c = w2.col_idx[p];
            d1[c] += w2.vals[p] * w2.vals[p];
        }
    }
    let d2 = w2.diagonal();

    // Build 2x2 moment coefficients G_kp * [lam, lam^2]' = g_kp for A1 = W2'W2 - diag(d1) and A2 = W2 - diag(d2).
    let inv_nt = 1.0 / (n_rows as f64);
    let mut g_vec = [0.0_f64; 2];
    let mut g_mat = [0.0_f64; 4]; // 2 x 2 row-major

    for s in 0..t_star {
        for i in 0..n {
            let idx = s * n + i;
            let ui = u[idx];
            let wui = wu[idx];
            let wwui = wwu[idx];
            let dd1 = d1[i];
            let dd2 = d2[i];

            // Moment 1: A1 = W2'W2 - dd1 * I
            g_vec[0] += wui * wui - dd1 * ui * ui;
            g_mat[0] += 2.0 * (wui * wwui - dd1 * ui * wui);
            g_mat[1] -= wwui * wwui - dd1 * wui * wui;

            // Moment 2: A2 = W2 - dd2 * I
            g_vec[1] += ui * wui - dd2 * ui * ui;
            g_mat[2] += ui * wwui + wui * wui - 2.0 * dd2 * ui * wui;
            g_mat[3] -= wui * wwui - dd2 * wui * wui;
        }
    }
    for v in &mut g_vec {
        *v *= inv_nt;
    }
    for v in &mut g_mat {
        *v *= inv_nt;
    }

    // Step 2a: Unweighted nonlinear GMM objective min_lam || g_vec - G_mat [lam, lam^2]' ||^2.
    let obj_weighted = |lam: f64, w_inv: &[f64; 4]| -> f64 {
        let m0 = g_vec[0] - g_mat[0] * lam - g_mat[1] * lam * lam;
        let m1 = g_vec[1] - g_mat[2] * lam - g_mat[3] * lam * lam;
        m0 * (w_inv[0] * m0 + w_inv[1] * m1) + m1 * (w_inv[2] * m0 + w_inv[3] * m1)
    };
    // The objective is quartic. Refine the bracketed minimum using the
    // analytic first and second derivatives to avoid cancellation in Q.
    let optimize = |weight: &[f64; 4]| -> Result<f64> {
        let (mut l, _) = brent_min_with_scan(
            |l| Ok(obj_weighted(l, weight)),
            lam_lo,
            lam_hi,
            21,
            1e-11,
            80,
        )?;
        let product = |x: [f64; 2], y: [f64; 2]| {
            x[0] * (weight[0] * y[0] + weight[1] * y[1])
                + x[1] * (weight[2] * y[0] + weight[3] * y[1])
        };
        for _ in 0..4 {
            let m = [
                g_vec[0] - l * (g_mat[0] + l * g_mat[1]),
                g_vec[1] - l * (g_mat[2] + l * g_mat[3]),
            ];
            let j = [g_mat[0] + 2. * l * g_mat[1], g_mat[2] + 2. * l * g_mat[3]];
            let curvature = product(j, j) - 2. * product([g_mat[1], g_mat[3]], m);
            if curvature <= 0. {
                break;
            }
            let delta = product(j, m) / curvature;
            if !delta.is_finite() || delta.abs() > 1e-5 {
                break;
            }
            l = (l + delta).clamp(lam_lo, lam_hi);
        }
        Ok(l)
    };
    let lam_1 = optimize(&[1., 0., 0., 1.])?;

    // Step 2b: Compute KP (2010) heteroskedastic-consistent moment covariance Psi (2x2).
    let mut eps_hat = vec![0.0_f64; n_rows];
    for i in 0..n_rows {
        eps_hat[i] = u[i] - lam_1 * wu[i];
    }

    let w2t = w2.transpose();
    // Form A1_star = W2' W2 - diag(d1) and A2_star = 0.5*(W2 + W2') - diag(d2) as sparse matrices for O(nnz) Psi.
    let a1_raw = w2t.spgemm(w2)?;
    let a1_star = zero_diagonal(&a1_raw)?;
    let a2_raw = sym_average_csr(w2, &w2t)?;
    let a2_star = zero_diagonal(&a2_raw)?;

    // Compute A_r_star * eps_hat for linear correction vectors a_r.
    let a1_eps = apply_w_periods(&a1_star, &eps_hat, t_star)?;
    let a2_eps = apply_w_periods(&a2_star, &eps_hat, t_star)?;

    let w2z = apply_w_periods_mat(w2, z, t_star, p_total)?;
    let mut z_star_1 = vec![0.0_f64; n_rows * p_total];
    for i in 0..(n_rows * p_total) {
        z_star_1[i] = z[i] - lam_1 * w2z[i];
    }
    let htz = mat_t_mat(n_rows, q_eff, p_total, h, z);
    let (_, _, z_ph_z_inv) = ols_solve(q_eff, p_total, &htz, &vec![0.; q_eff])?;
    let p_h_z = mat_mul(n_rows, q_eff, p_total, h, &htz); // P_H Z (n_rows x p)

    let alpha1 = mat_t_mat(n_rows, p_total, 1, &z_star_1, &a1_eps);
    let alpha2 = mat_t_mat(n_rows, p_total, 1, &z_star_1, &a2_eps);
    let c1 = mat_vec(p_total, p_total, &z_ph_z_inv, &alpha1);
    let c2 = mat_vec(p_total, p_total, &z_ph_z_inv, &alpha2);
    let lin1 = mat_vec(n_rows, p_total, &p_h_z, &c1);
    let lin2 = mat_vec(n_rows, p_total, &p_h_z, &c2);

    let mut psi = [0.0_f64; 4];
    let scale_psi = 1.0 / ((n_rows as f64) * (n_rows as f64));
    let common_sd = if het_robust {
        None
    } else {
        Some(vec![
            (eps_hat.iter().map(|v| v * v).sum::<f64>() * inv_nt)
                .sqrt();
            n
        ])
    };
    for s in 0..t_star {
        let eps_s = common_sd.as_deref().unwrap_or(&eps_hat[s * n..(s + 1) * n]);
        // Quadratic trace term: 2 * sum_{i,j} A_{r,ij} A_{s,ij} eps_i^2 eps_j^2
        psi[0] += 2.0 * weighted_hadamard_trace(&a1_star, &a1_star, eps_s);
        let cross = 2.0 * weighted_hadamard_trace(&a1_star, &a2_star, eps_s);
        psi[1] += cross;
        psi[2] += cross;
        psi[3] += 2.0 * weighted_hadamard_trace(&a2_star, &a2_star, eps_s);
        // Linear correction term: 4 * sum_i lin_r * lin_s * eps_i^2
        for (i, &ei) in eps_s.iter().enumerate() {
            let idx = s * n + i;
            let e2 = ei * ei;
            let l1 = 2.0 * inv_nt * lin1[idx];
            let l2 = 2.0 * inv_nt * lin2[idx];
            psi[0] += (n_rows as f64) * (n_rows as f64) * l1 * l1 * e2;
            let lc = (n_rows as f64) * (n_rows as f64) * l1 * l2 * e2;
            psi[1] += lc;
            psi[2] += lc;
            psi[3] += (n_rows as f64) * (n_rows as f64) * l2 * l2 * e2;
        }
    }
    for v in &mut psi {
        *v *= scale_psi;
    }

    let det_psi = psi[0] * psi[3] - psi[1] * psi[2];
    if !det_psi.is_finite() || det_psi <= 64. * f64::EPSILON * psi[0] * psi[3] {
        return Err(SpxtError::SingularMatrix(
            "KP moment covariance is rank deficient".into(),
        ));
    }
    let psi_inv = [
        psi[3] / det_psi,
        -psi[1] / det_psi,
        -psi[2] / det_psi,
        psi[0] / det_psi,
    ];
    let lam_2 = optimize(&psi_inv)?;

    // Psi already includes the squared sample-size denominator.
    let j0 = g_mat[0] + 2.0 * g_mat[1] * lam_2;
    let j1 = g_mat[2] + 2.0 * g_mat[3] * lam_2;
    let info_lam =
        j0 * (psi_inv[0] * j0 + psi_inv[1] * j1) + j1 * (psi_inv[2] * j0 + psi_inv[3] * j1);
    if !info_lam.is_finite() || info_lam <= 0. {
        return Err(SpxtError::SingularMatrix(
            "unidentified spatial error coefficient".into(),
        ));
    }
    let lam_se = info_lam.sqrt().recip();
    Ok((lam_2, lam_se))
}

fn zero_diagonal(w: &SparseW) -> Result<SparseW> {
    let n = w.n;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::with_capacity(w.nnz());
    let mut vals = Vec::with_capacity(w.nnz());
    row_ptr.push(0);
    for i in 0..n {
        for p in w.row_ptr[i]..w.row_ptr[i + 1] {
            if w.col_idx[p] != i {
                col_idx.push(w.col_idx[p]);
                vals.push(w.vals[p]);
            }
        }
        row_ptr.push(col_idx.len());
    }
    SparseW::from_csr(n, row_ptr, col_idx, vals, WeightNormalization::None)
}

fn sym_average_csr(a: &SparseW, at: &SparseW) -> Result<SparseW> {
    let n = a.n;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::with_capacity(a.nnz() + at.nnz());
    let mut vals = Vec::with_capacity(a.nnz() + at.nnz());
    row_ptr.push(0);
    for i in 0..n {
        let mut pa = a.row_ptr[i];
        let ea = a.row_ptr[i + 1];
        let mut pb = at.row_ptr[i];
        let eb = at.row_ptr[i + 1];
        while pa < ea && pb < eb {
            let ca = a.col_idx[pa];
            let cb = at.col_idx[pb];
            if ca == cb {
                let v = 0.5 * (a.vals[pa] + at.vals[pb]);
                if v != 0.0 {
                    col_idx.push(ca);
                    vals.push(v);
                }
                pa += 1;
                pb += 1;
            } else if ca < cb {
                let v = 0.5 * a.vals[pa];
                col_idx.push(ca);
                vals.push(v);
                pa += 1;
            } else {
                let v = 0.5 * at.vals[pb];
                col_idx.push(cb);
                vals.push(v);
                pb += 1;
            }
        }
        while pa < ea {
            col_idx.push(a.col_idx[pa]);
            vals.push(0.5 * a.vals[pa]);
            pa += 1;
        }
        while pb < eb {
            col_idx.push(at.col_idx[pb]);
            vals.push(0.5 * at.vals[pb]);
            pb += 1;
        }
        row_ptr.push(col_idx.len());
    }
    SparseW::from_csr(n, row_ptr, col_idx, vals, WeightNormalization::None)
}

fn weighted_hadamard_trace(a: &SparseW, b: &SparseW, eps: &[f64]) -> f64 {
    let n = a.n;
    let mut total = 0.0_f64;
    for i in 0..n {
        let ei2 = eps[i] * eps[i];
        let mut pa = a.row_ptr[i];
        let ea = a.row_ptr[i + 1];
        let mut pb = b.row_ptr[i];
        let eb = b.row_ptr[i + 1];
        let mut row_sum = 0.0_f64;
        while pa < ea && pb < eb {
            let ca = a.col_idx[pa];
            let cb = b.col_idx[pb];
            if ca == cb {
                row_sum += a.vals[pa] * b.vals[pb] * eps[ca] * eps[ca];
                pa += 1;
                pb += 1;
            } else if ca < cb {
                pa += 1;
            } else {
                pb += 1;
            }
        }
        total += ei2 * row_sum;
    }
    total
}

type TransformedGs2sls = (Vec<f64>, Vec<f64>, Vec<f64>, usize, usize);

#[allow(clippy::too_many_arguments)]
fn transform_fe_gs2sls(
    y: &[f64],
    z: &[f64],
    h: &[f64],
    n: usize,
    t: usize,
    p: usize,
    q: usize,
    effect: PanelEffect,
) -> Result<TransformedGs2sls> {
    match effect {
        PanelEffect::Pooled => Ok((y.to_vec(), z.to_vec(), h.to_vec(), t, n)),
        PanelEffect::IndividualFe => {
            if t < 2 {
                return Err(SpxtError::InvalidInput(
                    "IndividualFe GS2SLS requires T >= 2 periods".to_string(),
                ));
            }
            let t_s = t - 1;
            let mut y_h = vec![0.0_f64; t_s * n];
            let mut z_h = vec![0.0_f64; t_s * n * p];
            let mut h_h = vec![0.0_f64; t_s * n * q];
            helmert_vec(y, n, t, 1, &mut y_h);
            helmert_vec(z, n, t, p, &mut z_h);
            helmert_vec(h, n, t, q, &mut h_h);
            Ok((y_h, z_h, h_h, t_s, n))
        }
        PanelEffect::TimeFe => {
            if t < 2 {
                return Err(SpxtError::InvalidInput(
                    "TimeFe GS2SLS requires T >= 2 periods".to_string(),
                ));
            }
            let mut y_d = y.to_vec();
            let mut z_d = z.to_vec();
            let mut h_d = h.to_vec();
            demean_time_vec(&mut y_d, n, t, 1);
            demean_time_vec(&mut z_d, n, t, p);
            demean_time_vec(&mut h_d, n, t, q);
            Ok((y_d, z_d, h_d, t, n.saturating_sub(1).max(1)))
        }
        PanelEffect::TwoWayFe => {
            if t < 2 {
                return Err(SpxtError::InvalidInput(
                    "TwoWayFe GS2SLS requires T >= 2 periods".to_string(),
                ));
            }
            let t_s = t - 1;
            let mut y_h = vec![0.0_f64; t_s * n];
            let mut z_h = vec![0.0_f64; t_s * n * p];
            let mut h_h = vec![0.0_f64; t_s * n * q];
            helmert_vec(y, n, t, 1, &mut y_h);
            helmert_vec(z, n, t, p, &mut z_h);
            helmert_vec(h, n, t, q, &mut h_h);
            demean_time_vec(&mut y_h, n, t_s, 1);
            demean_time_vec(&mut z_h, n, t_s, p);
            demean_time_vec(&mut h_h, n, t_s, q);
            Ok((y_h, z_h, h_h, t_s, n.saturating_sub(1).max(1)))
        }
        PanelEffect::RandomEffects => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_gs2sls_result(
    config: &Gs2slsConfig,
    n: usize,
    t_eff: usize,
    k: usize,
    n_instruments: usize,
    z_names: &[String],
    has_rho: bool,
    theta_start: Option<usize>,
    endog_start: usize,
    k_endog: usize,
    delta: Vec<f64>,
    lam_hat: Option<f64>,
    lam_se: Option<f64>,
    sigma2: f64,
    vcov: Vec<f64>,
    fs_f_min: f64,
    bounds1: StabilityBounds,
) -> Result<Gs2slsResult> {
    let p_lin = z_names.len();
    let p_total = delta.len();

    let make_coef = |idx: usize, name: String, est: f64| -> CoefEstimate {
        let se = vcov[idx * p_total + idx].max(0.0).sqrt();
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
    for (j, name) in z_names.iter().enumerate() {
        linear_params.push(make_coef(j, name.clone(), delta[j]));
    }
    let rho = if has_rho {
        Some(make_coef(p_lin, "rho".to_string(), delta[p_lin]))
    } else {
        None
    };
    let lambda = lam_hat.map(|l| {
        let se = lam_se.unwrap_or(0.0);
        let z = if se > 0.0 { l / se } else { 0.0 };
        let p = if se > 0.0 { two_sided_p_normal(z) } else { 1.0 };
        CoefEstimate {
            name: "lambda".to_string(),
            estimate: l,
            se,
            z_stat: z,
            p_value: p,
        }
    });

    let mut full_param_names = z_names.to_vec();
    if has_rho {
        full_param_names.push("rho".to_string());
    }
    let beta = delta[..k].to_vec();
    let theta_wx = match theta_start {
        Some(ts) => delta[ts..ts + k].to_vec(),
        None => Vec::new(),
    };
    let endog_betas = delta[endog_start..endog_start + k_endog].to_vec();

    Ok(Gs2slsResult {
        model: config.model,
        effect: config.effect,
        n_units: n,
        t_eff,
        k_vars: k,
        n_instruments,
        linear_params,
        rho,
        lambda,
        sigma2,
        beta,
        theta_wx,
        endog_betas,
        full_param_names,
        full_params: delta,
        vcov_full: vcov,
        first_stage_f_min: fs_f_min,
        stability_w1: bounds1,
    })
}

fn helmert_vec(arr: &[f64], n: usize, t: usize, cols: usize, out: &mut [f64]) {
    let stride = n * cols;
    let mut cum = vec![0.0_f64; stride];
    cum.copy_from_slice(&arr[..stride]);
    for s in 0..(t - 1) {
        let sf = (s + 1) as f64;
        let denom = (sf * (sf + 1.0)).sqrt();
        let next = &arr[(s + 1) * stride..(s + 2) * stride];
        let dst = &mut out[s * stride..(s + 1) * stride];
        for i in 0..stride {
            dst[i] = (cum[i] - sf * next[i]) / denom;
            cum[i] += next[i];
        }
    }
}

fn demean_time_vec(arr: &mut [f64], n: usize, t: usize, cols: usize) {
    let inv_n = 1.0 / (n as f64);
    let stride = n * cols;
    let mut means = vec![0.0_f64; cols];
    for s in 0..t {
        let blk = &mut arr[s * stride..(s + 1) * stride];
        means.fill(0.0);
        for i in 0..n {
            for c in 0..cols {
                means[c] += blk[i * cols + c];
            }
        }
        for m in &mut means {
            *m *= inv_n;
        }
        for i in 0..n {
            for c in 0..cols {
                blk[i * cols + c] -= means[c];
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

fn apply_w_periods_mat(w: &SparseW, x_pm: &[f64], t: usize, cols: usize) -> Result<Vec<f64>> {
    let n = w.n;
    let stride = n * cols;
    let mut out = vec![0.0_f64; t * stride];
    for s in 0..t {
        w.mul_dense_into(
            cols,
            &x_pm[s * stride..(s + 1) * stride],
            &mut out[s * stride..(s + 1) * stride],
        );
    }
    Ok(out)
}
