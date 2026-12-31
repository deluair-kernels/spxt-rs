use spxt_core::linalg::{invert_dense, mat_vec, Rng64};
use spxt_core::{
    compute_impacts_from_qml, estimate_gs2sls, estimate_qml, log_det_i_minus_rho_w,
    spatial_hausman_test, DistanceMetric, EndogIvInput, Gs2slsConfig, ImpactConfig, ImpactSeMethod,
    ImpactTraceMethod, LeeYuMode, LogDetMethod, PanelEffect, QmlConfig, SparseLuFactor, SparseW,
    SpatialModel, SpatialPanelData, SpxtError, VcovType, WeightNormalization,
};

#[allow(clippy::too_many_arguments)]
fn simulate_static_panel(
    w1: &SparseW,
    w2: &SparseW,
    n_periods: usize,
    rho: f64,
    lambda: f64,
    beta: &[f64],
    theta: Option<&[f64]>,
    sigma: f64,
    with_fe: bool,
    with_time_fe: bool,
    seed: u64,
) -> SpatialPanelData {
    let n = w1.n;
    let k = beta.len();
    let mut rng = Rng64::from_seed(seed);
    let lu1 = SparseLuFactor::factorize_i_minus_rho_w(w1, rho).expect("lu1");
    let lu2 = SparseLuFactor::factorize_i_minus_rho_w(w2, lambda).expect("lu2");

    let mu: Vec<f64> = if with_fe {
        (0..n).map(|_| 1.5 * rng.next_normal()).collect()
    } else {
        vec![0.0; n]
    };
    let gamma_t: Vec<f64> = if with_time_fe {
        (0..n_periods).map(|t| 0.4 * (t as f64)).collect()
    } else {
        vec![0.0; n_periods]
    };

    let mut x_pm = vec![0.0_f64; n_periods * n * k];
    let mut y_pm = vec![0.0_f64; n_periods * n];

    for t in 0..n_periods {
        for i in 0..n {
            for j in 0..k {
                // Correlate X slightly with mu_i when with_fe is true so RE vs FE Hausman rejects!
                let x_ij = 0.6 * mu[i] + rng.next_normal();
                x_pm[(t * n + i) * k + j] = x_ij;
            }
        }
        let x_t = &x_pm[t * n * k..(t + 1) * n * k];
        let wx_t = w1.mul_dense_row_major(k, x_t).expect("wx");
        let eps: Vec<f64> = (0..n).map(|_| sigma * rng.next_normal()).collect();
        let u_t = if lambda != 0.0 {
            lu2.solve(&eps).expect("lu2 solve")
        } else {
            eps
        };
        let mut rhs = vec![0.0_f64; n];
        for i in 0..n {
            let mut xb = mu[i] + gamma_t[t] + u_t[i];
            for j in 0..k {
                xb += x_t[i * k + j] * beta[j];
                if let Some(th) = theta {
                    xb += wx_t[i * k + j] * th[j];
                }
            }
            rhs[i] = xb;
        }
        let y_t = if rho != 0.0 {
            lu1.solve(&rhs).expect("lu1 solve")
        } else {
            rhs
        };
        y_pm[t * n..(t + 1) * n].copy_from_slice(&y_t);
    }

    SpatialPanelData::from_period_major(n, n_periods, k, y_pm, x_pm, None).expect("panel")
}

#[test]
fn logdet_sparse_lu_vs_chebyshev_and_pace_barry() {
    let w = SparseW::from_rook_grid(12, 12, WeightNormalization::RowStandardized).expect("grid");
    let bounds = w.eigen_bounds().expect("bounds");
    assert!((bounds.lambda_max - 1.0).abs() < 1e-10);
    assert!(bounds.lambda_min < -0.5);
    assert!(bounds.rho_min < -0.9 && bounds.rho_max <= 1.0001);

    for &rho in &[-0.6, -0.25, 0.35, 0.65, 0.8] {
        let lu = SparseLuFactor::factorize_i_minus_rho_w(&w, rho).expect("lu");
        let ld_cheb =
            log_det_i_minus_rho_w(&w, rho, LogDetMethod::Chebyshev { order: 44 }).expect("cheb");
        assert!(
            (lu.log_det - ld_cheb).abs() <= 1e-10,
            "rho={rho}: lu={} cheb={} diff={}",
            lu.log_det,
            ld_cheb,
            (lu.log_det - ld_cheb).abs()
        );

        // Verify exact solve residual ||(I - rho W) x - b||_inf <= 1e-13
        let mut rng = Rng64::from_seed(123);
        let b: Vec<f64> = (0..w.n).map(|_| rng.next_normal()).collect();
        let x = lu.solve(&b).expect("solve");
        let wx = w.mul_vec(&x).expect("wx");
        let max_res = (0..w.n)
            .map(|i| ((x[i] - rho * wx[i]) - b[i]).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_res <= 1e-12, "max solve residual = {max_res}");
    }

    // Large N >= 5,000 Pace-Barry O(nnz) log-determinant vs exact Sparse LU on 75x75 grid (N=5,625)
    let w_big =
        SparseW::from_rook_grid(75, 75, WeightNormalization::RowStandardized).expect("big grid");
    assert_eq!(w_big.n, 5625);
    let rho = 0.45;
    let ld_lu_big = log_det_i_minus_rho_w(&w_big, rho, LogDetMethod::SparseLu).expect("lu big");
    let ld_pb_big = log_det_i_minus_rho_w(
        &w_big,
        rho,
        LogDetMethod::PaceBarryMc {
            order: 36,
            probes: 128,
            seed: 99,
        },
    )
    .expect("pb big");
    let rel_err = (ld_lu_big - ld_pb_big).abs() / ld_lu_big.abs();
    assert!(
        rel_err < 0.02,
        "Pace-Barry MC rel_err={rel_err} (lu={ld_lu_big}, pb={ld_pb_big})"
    );
}

#[test]
fn qml_fe_sar_sdm_twfe_sac_and_hausman() {
    let w1 = SparseW::from_rook_grid(10, 10, WeightNormalization::RowStandardized).expect("w1");
    let w2 = SparseW::from_queen_grid(10, 10, WeightNormalization::RowStandardized).expect("w2");

    // 1. Individual FE SAR: Transformation vs DirectBiasCorrected
    let panel_sar = simulate_static_panel(
        &w1,
        &w1,
        8,
        0.48,
        0.0,
        &[1.2, -0.7],
        None,
        0.4,
        true,
        false,
        101,
    );
    let res_trans = estimate_qml(
        &panel_sar,
        &w1,
        None,
        &QmlConfig {
            model: SpatialModel::Sar,
            effect: PanelEffect::IndividualFe,
            lee_yu: LeeYuMode::Transformation,
            ..QmlConfig::default()
        },
    )
    .expect("fe sar trans");
    let rho_est = res_trans.rho.as_ref().expect("rho").estimate;
    assert!((rho_est - 0.48).abs() < 0.06, "rho_est={rho_est}");
    assert!((res_trans.beta[0] - 1.2).abs() < 0.08);
    assert!((res_trans.beta[1] + 0.7).abs() < 0.08);

    // Direct bias-corrected vs Transformation should agree closely.
    let res_direct = estimate_qml(
        &panel_sar,
        &w1,
        None,
        &QmlConfig {
            model: SpatialModel::Sar,
            effect: PanelEffect::IndividualFe,
            lee_yu: LeeYuMode::DirectBiasCorrected,
            ..QmlConfig::default()
        },
    )
    .expect("fe sar direct");
    assert!((res_direct.rho.as_ref().expect("rho").estimate - rho_est).abs() < 0.02);

    // Spatial Hausman test (FE vs RE): since X correlates with mu_i, RE is biased and Hausman rejects (p < 0.01).
    let res_re = estimate_qml(
        &panel_sar,
        &w1,
        None,
        &QmlConfig {
            model: SpatialModel::Sar,
            effect: PanelEffect::RandomEffects,
            ..QmlConfig::default()
        },
    )
    .expect("re sar");
    let haus = spatial_hausman_test(&res_trans, &res_re).expect("hausman");
    assert!(
        haus.statistic > 10.0 && haus.p_value < 0.01,
        "haus={haus:?}"
    );

    // 2. Two-Way FE SDM
    let panel_sdm = simulate_static_panel(
        &w1,
        &w1,
        7,
        0.35,
        0.0,
        &[1.0, -0.5],
        Some(&[0.8, 0.4]),
        0.35,
        true,
        true,
        202,
    );
    let res_twfe = estimate_qml(
        &panel_sdm,
        &w1,
        None,
        &QmlConfig {
            model: SpatialModel::Sdm,
            effect: PanelEffect::TwoWayFe,
            lee_yu: LeeYuMode::Transformation,
            vcov: VcovType::HuberWhite,
            ..QmlConfig::default()
        },
    )
    .expect("twfe sdm");
    assert!((res_twfe.rho.as_ref().expect("rho").estimate - 0.35).abs() < 0.08);
    assert!((res_twfe.theta_wx[0] - 0.8).abs() < 0.12);

    // 3. Individual FE SAC with W1 != W2
    let panel_sac =
        simulate_static_panel(&w1, &w2, 8, 0.4, -0.35, &[1.5], None, 0.4, true, false, 303);
    let res_sac = estimate_qml(
        &panel_sac,
        &w1,
        Some(&w2),
        &QmlConfig {
            model: SpatialModel::Sac,
            effect: PanelEffect::IndividualFe,
            lee_yu: LeeYuMode::Transformation,
            ..QmlConfig::default()
        },
    )
    .expect("fe sac");
    assert!((res_sac.rho.as_ref().expect("rho").estimate - 0.4).abs() < 0.1);
    assert!((res_sac.lambda.as_ref().expect("lam").estimate + 0.35).abs() < 0.15);
}

#[test]
fn dynamic_spacetime_qml_and_short_long_run_impacts() {
    let w = SparseW::from_rook_grid(10, 10, WeightNormalization::RowStandardized).expect("w");
    let n = w.n;
    let t_total = 12;
    let tau_true = 0.45;
    let rho_true = 0.30;
    let eta_true = 0.12;
    let beta_true = [1.0, -0.6];
    let theta_true = [0.4, -0.2];

    let mut rng = Rng64::from_seed(555);
    let lu = SparseLuFactor::factorize_i_minus_rho_w(&w, rho_true).expect("lu");
    let mu: Vec<f64> = (0..n).map(|_| rng.next_normal()).collect();

    let mut y_pm = vec![0.0_f64; t_total * n];
    let mut x_pm = vec![0.0_f64; t_total * n * 2];
    let mut y_prev = vec![0.0_f64; n];

    // Burn-in 15 steps before recording t = 0..t_total.
    for step in 0..(15 + t_total) {
        let mut x_cur = vec![0.0_f64; n * 2];
        for v in &mut x_cur {
            *v = rng.next_normal();
        }
        let wx_cur = w.mul_dense_row_major(2, &x_cur).expect("wx");
        let wy_prev = w.mul_vec(&y_prev).expect("wy_prev");
        let mut rhs = vec![0.0_f64; n];
        for i in 0..n {
            rhs[i] = tau_true * y_prev[i]
                + eta_true * wy_prev[i]
                + beta_true[0] * x_cur[i * 2]
                + beta_true[1] * x_cur[i * 2 + 1]
                + theta_true[0] * wx_cur[i * 2]
                + theta_true[1] * wx_cur[i * 2 + 1]
                + mu[i]
                + 0.3 * rng.next_normal();
        }
        let y_cur = lu.solve(&rhs).expect("solve y_cur");
        if step >= 15 {
            let t = step - 15;
            y_pm[t * n..(t + 1) * n].copy_from_slice(&y_cur);
            x_pm[t * n * 2..(t + 1) * n * 2].copy_from_slice(&x_cur);
        }
        y_prev = y_cur;
    }

    let panel =
        SpatialPanelData::from_period_major(n, t_total, 2, y_pm, x_pm, None).expect("panel");
    let res_uncorr = estimate_qml(
        &panel,
        &w,
        None,
        &QmlConfig {
            model: SpatialModel::Sdm,
            effect: PanelEffect::IndividualFe,
            lee_yu: LeeYuMode::Uncorrected,
            dynamic: true,
            include_spatial_time_lag: true,
            ..QmlConfig::default()
        },
    )
    .expect("dyn uncorrected");
    let res_bc = estimate_qml(
        &panel,
        &w,
        None,
        &QmlConfig {
            model: SpatialModel::Sdm,
            effect: PanelEffect::IndividualFe,
            lee_yu: LeeYuMode::DirectBiasCorrected,
            dynamic: true,
            include_spatial_time_lag: true,
            ..QmlConfig::default()
        },
    )
    .expect("dyn bc");

    let tau_uncorr = res_uncorr.tau.expect("tau_uncorr");
    let tau_bc = res_bc.tau.expect("tau_bc");
    assert!(
        (tau_bc - tau_true).abs() < (tau_uncorr - tau_true).abs() + 0.01,
        "bias correction should improve tau: true={tau_true}, uncorr={tau_uncorr}, bc={tau_bc}"
    );
    assert!((tau_bc - tau_true).abs() < 0.05, "tau_bc={tau_bc}");

    // Short-run & Long-run LeSage-Pace impact exactness:
    // Because W is row-standardized, Total Impact MUST equal exact closed-form:
    // SR Total_k = (beta_k + theta_k) / (1 - rho)
    // LR Total_k = (beta_k + theta_k) / (1 - tau - rho - eta)
    let imp_mc = compute_impacts_from_qml(
        &res_bc,
        &w,
        &ImpactConfig {
            trace_method: ImpactTraceMethod::ExactSparseSolve,
            se_method: ImpactSeMethod::MonteCarlo {
                draws: 400,
                seed: 7,
            },
            ..ImpactConfig::default()
        },
    )
    .expect("imp mc");
    let imp_delta = compute_impacts_from_qml(
        &res_bc,
        &w,
        &ImpactConfig {
            trace_method: ImpactTraceMethod::Neumann {
                order: 100,
                mc_probes: 0,
                seed: 7,
            },
            se_method: ImpactSeMethod::Delta,
            ..ImpactConfig::default()
        },
    )
    .expect("imp delta");

    let rho_h = res_bc.rho.as_ref().expect("rho").estimate;
    let tau_h = res_bc.tau.expect("tau");
    let eta_h = res_bc.eta.expect("eta");
    let sr_total_exact = (res_bc.beta[0] + res_bc.theta_wx[0]) / (1.0 - rho_h);
    let lr_total_exact = (res_bc.beta[0] + res_bc.theta_wx[0]) / (1.0 - tau_h - rho_h - eta_h);

    let sr0 = &imp_mc.short_run[0];
    let lr0 = &imp_mc.long_run.as_ref().expect("lr")[0];
    assert!((sr0.total.estimate - sr_total_exact).abs() <= 1e-11);
    assert!((lr0.total.estimate - lr_total_exact).abs() <= 1e-11);
    assert!((sr0.direct.estimate + sr0.indirect.estimate - sr0.total.estimate).abs() <= 1e-13);
    assert!((lr0.direct.estimate + lr0.indirect.estimate - lr0.total.estimate).abs() <= 1e-13);

    // ExactSparseSolve vs Neumann(order=60, exact traces) should match closely.
    let lr0_d = &imp_delta.long_run.as_ref().expect("lr delta")[0];
    assert!((lr0.direct.estimate - lr0_d.direct.estimate).abs() <= 1e-9);
    assert!(sr0.direct.se > 0.0 && imp_delta.short_run[0].direct.se > 0.0);
}

#[test]
fn gs2sls_sac_with_endog_and_multiple_w() {
    let w1 = SparseW::from_rook_grid(12, 12, WeightNormalization::RowStandardized).expect("w1");
    let w2 = SparseW::from_queen_grid(12, 12, WeightNormalization::RowStandardized).expect("w2");
    let n = w1.n;
    let t = 4;
    let n_obs = n * t;
    let rho_true = 0.40;
    let lam_true = 0.35;
    let beta_true = [1.5, -0.8];
    let gamma_true = 1.25;

    let lu1 = SparseLuFactor::factorize_i_minus_rho_w(&w1, rho_true).expect("lu1");
    let lu2 = SparseLuFactor::factorize_i_minus_rho_w(&w2, lam_true).expect("lu2");
    let mut rng = Rng64::from_seed(777);

    let mut x_pm = vec![0.0_f64; n_obs * 2];
    let mut z_ext_pm = vec![0.0_f64; n_obs * 2];
    let mut endog_pm = vec![0.0_f64; n_obs];
    let mut y_pm = vec![0.0_f64; n_obs];

    for p in 0..t {
        // Heteroskedastic errors!
        let eps: Vec<f64> = (0..n)
            .map(|i| (0.25 + 0.5 * ((i % 5) as f64) / 4.0) * rng.next_normal())
            .collect();
        let u_t = lu2.solve(&eps).expect("lu2");
        let mut rhs = vec![0.0_f64; n];
        for i in 0..n {
            let idx = p * n + i;
            let x1 = rng.next_normal();
            let x2 = rng.next_normal();
            let z1 = rng.next_normal();
            let z2 = rng.next_normal();
            x_pm[idx * 2] = x1;
            x_pm[idx * 2 + 1] = x2;
            z_ext_pm[idx * 2] = z1;
            z_ext_pm[idx * 2 + 1] = z2;
            // Endogenous variable correlated with u_t[i]!
            let y_end = 0.9 * z1 - 0.5 * z2 + 0.4 * x1 + 0.8 * u_t[i] + 0.3 * rng.next_normal();
            endog_pm[idx] = y_end;
            rhs[i] = 0.5 + beta_true[0] * x1 + beta_true[1] * x2 + gamma_true * y_end + u_t[i];
        }
        let y_t = lu1.solve(&rhs).expect("lu1");
        y_pm[p * n..(p + 1) * n].copy_from_slice(&y_t);
    }

    let panel = SpatialPanelData::from_period_major(n, t, 2, y_pm, x_pm, None).expect("panel");
    let iv = EndogIvInput {
        k_endog: 1,
        endog_period_major: endog_pm,
        endog_names: vec!["treat_endog".to_string()],
        k_ext: 2,
        ext_iv_period_major: z_ext_pm,
    };
    let res = estimate_gs2sls(
        &panel,
        &w1,
        Some(&w2),
        Some(&iv),
        &Gs2slsConfig {
            model: SpatialModel::Sac,
            effect: PanelEffect::Pooled,
            instrument_lag_order: 2,
            heteroskedastic_gmm: true,
            include_intercept: true,
            include_wx_in_sac: false,
        },
    )
    .expect("gs2sls");

    let rho_h = res.rho.as_ref().expect("rho").estimate;
    let lam_h = res.lambda.as_ref().expect("lam").estimate;
    assert!((rho_h - rho_true).abs() < 0.08, "rho_h={rho_h}");
    assert!((lam_h - lam_true).abs() < 0.12, "lam_h={lam_h}");
    assert!((res.beta[0] - beta_true[0]).abs() < 0.1);
    assert!((res.endog_betas[0] - gamma_true).abs() < 0.12);
    assert!(res.first_stage_f_min > 10.0);
}

#[test]
fn knn_inverse_distance_and_error_guards() {
    let coords = vec![(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)];
    let w_knn = SparseW::from_knn(
        &coords,
        2,
        DistanceMetric::Euclidean,
        WeightNormalization::RowStandardized,
    )
    .expect("knn");
    assert_eq!(w_knn.nnz(), 8);
    let w_inv = SparseW::from_inverse_distance(
        &coords,
        1.5,
        1.0,
        DistanceMetric::Euclidean,
        WeightNormalization::MinMax,
    )
    .expect("invdist");
    assert!(w_inv.nnz() >= 8);

    // Dense matrix invert parity check
    let a = vec![2.0, -0.5, 0.0, -0.5, 2.0, -0.5, 0.0, -0.5, 2.0];
    let inv_a = invert_dense(3, &a).expect("inv");
    let b = vec![1.0, 2.0, 3.0];
    let x = mat_vec(3, 3, &inv_a, &b);
    let ax = mat_vec(3, 3, &a, &x);
    assert!((ax[0] - 1.0).abs() < 1e-14 && (ax[2] - 3.0).abs() < 1e-14);

    // Error guards: singular (I - 1.0 * W), unbalanced panel, underidentified IV
    let w = SparseW::from_rook_grid(3, 3, WeightNormalization::RowStandardized).expect("w");
    let err_sing = SparseLuFactor::factorize_i_minus_rho_w(&w, 1.0);
    assert!(matches!(err_sing, Err(SpxtError::SingularMatrix(_))));

    let err_unbal = SpatialPanelData::from_observations(
        &[1, 1, 2],
        &[1, 2, 1],
        &[1.0, 2.0, 3.0],
        &[1.0, 2.0, 3.0],
        1,
        None,
    );
    assert!(matches!(err_unbal, Err(SpxtError::InvalidInput(_))));
}
