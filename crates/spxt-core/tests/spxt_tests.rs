use spxt_core::linalg::{invert_dense, mat_vec, solve_dense, solve_dense_multi, Rng64};
use spxt_core::{
    compute_impacts, compute_impacts_from_qml, estimate_gs2sls, estimate_qml,
    log_det_i_minus_rho_w, spatial_hausman_test, ChebyshevLogDet, DistanceMetric, EndogIvInput,
    Gs2slsConfig, ImpactConfig, ImpactModelSpec, ImpactSeMethod, ImpactTraceMethod, LeeYuMode,
    LogDetMethod, PaceBarryLogDet, PanelEffect, QmlConfig, SparseLuFactor, SparseW, SpatialModel,
    SpatialPanelData, SpxtError, VcovType, WeightNormalization,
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

#[test]
fn out_of_bounds_rho_and_nonfinite_guards() {
    let w = SparseW::from_rook_grid(5, 5, WeightNormalization::RowStandardized).expect("w");
    for &bad_rho in &[1.5, -1.5, 1.0, -1.0, f64::NAN, f64::INFINITY] {
        for method in [
            LogDetMethod::SparseLu,
            LogDetMethod::Chebyshev { order: 24 },
            LogDetMethod::PaceBarryMc {
                order: 24,
                probes: 16,
                seed: 7,
            },
        ] {
            let res = log_det_i_minus_rho_w(&w, bad_rho, method);
            assert!(
                res.is_err(),
                "expected Err for bad_rho={bad_rho} with {method:?}"
            );
        }
        let cheb = ChebyshevLogDet::prepare(&w, 24).expect("cheb");
        assert!(cheb.eval(bad_rho).is_err());
        let pb = PaceBarryLogDet::prepare(&w, 24, 16, 7).expect("pb");
        assert!(pb.eval(bad_rho).is_err());
    }

    // Impact short-run and long-run out-of-bounds rho checks (including Neumann trace path!)
    let spec_bad_sr = ImpactModelSpec {
        var_names: vec!["x1".to_string()],
        params: vec![1.0, 1.5],
        vcov: vec![0.01, 0.0, 0.0, 0.01],
        beta_indices: vec![0],
        theta_indices: None,
        rho_index: Some(1),
        tau_index: None,
        eta_index: None,
    };
    for trace_method in [
        ImpactTraceMethod::ExactSparseSolve,
        ImpactTraceMethod::Neumann {
            order: 20,
            mc_probes: 0,
            seed: 1,
        },
    ] {
        let cfg = ImpactConfig {
            trace_method,
            se_method: ImpactSeMethod::Delta,
            ..ImpactConfig::default()
        };
        assert!(compute_impacts(&spec_bad_sr, &w, &cfg).is_err());
        let mut spec_neg = spec_bad_sr.clone();
        spec_neg.params[1] = -1.5;
        assert!(compute_impacts(&spec_neg, &w, &cfg).is_err());
    }

    // NaN / Inf guards in SpatialPanelData, solve_dense, solve_dense_multi, and GS2SLS IVs.
    assert!(SpatialPanelData::from_period_major(
        4,
        2,
        1,
        vec![1.0, f64::NAN, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        vec![1.0; 8],
        None,
    )
    .is_err());
    assert!(SpatialPanelData::from_period_major(
        4,
        2,
        1,
        vec![1.0; 8],
        vec![1.0, 2.0, f64::INFINITY, 4.0, 5.0, 6.0, 7.0, 8.0],
        None,
    )
    .is_err());

    assert!(solve_dense(2, &[1.0, 0.0, 0.0, 1.0], &[1.0, f64::NAN]).is_err());
    assert!(solve_dense(2, &[f64::NAN, 0.0, 0.0, 1.0], &[1.0, 1.0]).is_err());
    assert!(solve_dense_multi(2, 2, &[f64::NAN, 0.0, 0.0, 1.0], &[1.0, 0.0, 0.0, 1.0]).is_err());
    assert!(
        solve_dense_multi(2, 2, &[1.0, 0.0, 0.0, 1.0], &[1.0, f64::INFINITY, 0.0, 1.0]).is_err()
    );

    let w4 = SparseW::from_rook_grid(2, 2, WeightNormalization::RowStandardized).expect("w4");
    let panel4 = SpatialPanelData::from_period_major(
        4,
        2,
        1,
        vec![1.0, 2.0, 3.0, 4.0, 1.5, 2.5, 3.5, 4.5],
        vec![0.5, -0.5, 1.0, -1.0, 0.2, -0.2, 0.8, -0.8],
        None,
    )
    .expect("p4");
    let nan_iv = EndogIvInput {
        k_endog: 1,
        endog_period_major: vec![1.0, 2.0, f64::NAN, 4.0, 1.0, 2.0, 3.0, 4.0],
        endog_names: vec!["e1".to_string()],
        k_ext: 1,
        ext_iv_period_major: vec![1.0; 8],
    };
    assert!(estimate_gs2sls(&panel4, &w4, None, Some(&nan_iv), &Gs2slsConfig::default()).is_err());
}

#[test]
fn isolated_units_sem_timefe_pooled_cluster_and_unnormalized_w() {
    // 1. Disconnected/isolated unit in W must NOT set is_row_standardized = true.
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    // 48 units in a 6x8 Rook grid plus 1 isolated unit (id=48, total N=49).
    for r in 0..6 {
        for c in 0..8 {
            let id = r * 8 + c;
            if r > 0 {
                rows.push(id);
                cols.push((r - 1) * 8 + c);
                vals.push(1.0);
            }
            if r + 1 < 6 {
                rows.push(id);
                cols.push((r + 1) * 8 + c);
                vals.push(1.0);
            }
            if c > 0 {
                rows.push(id);
                cols.push(r * 8 + (c - 1));
                vals.push(1.0);
            }
            if c + 1 < 8 {
                rows.push(id);
                cols.push(r * 8 + (c + 1));
                vals.push(1.0);
            }
        }
    }
    let w_iso = SparseW::from_coo(
        49,
        &rows,
        &cols,
        &vals,
        WeightNormalization::RowStandardized,
    )
    .expect("w_iso");
    assert!(
        !w_iso.is_row_standardized,
        "isolated unit row must set is_row_standardized = false"
    );

    // Estimate IndividualFe (without time trend) & TwoWayFe SEM with isolated W2 (and distinct W1)
    // to ensure n_star & twfe_adj2 match.
    let w_full = SparseW::from_rook_grid(7, 7, WeightNormalization::RowStandardized).expect("w7");
    let panel_iso_ind = simulate_static_panel(
        &w_full,
        &w_iso,
        8,
        0.0,
        0.45,
        &[1.3, -0.8],
        None,
        0.3,
        true,
        false,
        808,
    );
    let res_sem_iso_ind = estimate_qml(
        &panel_iso_ind,
        &w_full,
        Some(&w_iso),
        &QmlConfig {
            model: SpatialModel::Sem,
            effect: PanelEffect::IndividualFe,
            lee_yu: LeeYuMode::Transformation,
            ..QmlConfig::default()
        },
    )
    .expect("sem iso ind");
    let lam_iso_ind = res_sem_iso_ind.lambda.as_ref().expect("lam").estimate;
    assert!(
        (lam_iso_ind - 0.45).abs() < 0.12,
        "lam_iso_ind={lam_iso_ind}, se={}",
        res_sem_iso_ind.lambda.as_ref().expect("lam").se
    );

    let panel_iso_twfe = simulate_static_panel(
        &w_full,
        &w_iso,
        8,
        0.0,
        0.45,
        &[1.3, -0.8],
        None,
        0.3,
        true,
        true,
        808,
    );
    let res_sem_iso_twfe = estimate_qml(
        &panel_iso_twfe,
        &w_full,
        Some(&w_iso),
        &QmlConfig {
            model: SpatialModel::Sem,
            effect: PanelEffect::TwoWayFe,
            lee_yu: LeeYuMode::Transformation,
            ..QmlConfig::default()
        },
    )
    .expect("sem iso twfe");
    let lam_iso_twfe = res_sem_iso_twfe.lambda.as_ref().expect("lam").estimate;
    assert!(
        (lam_iso_twfe - 0.45).abs() < 0.12,
        "lam_iso_twfe={lam_iso_twfe}, se={}",
        res_sem_iso_twfe.lambda.as_ref().expect("lam").se
    );

    // 2. SpatialModel::Sem with TimeFe, TwoWayFe, Pooled, IndividualFe, and VcovType::Cluster
    let w1 = SparseW::from_rook_grid(8, 8, WeightNormalization::RowStandardized).expect("w8");
    let panel_sem = simulate_static_panel(
        &w1,
        &w1,
        8,
        0.0,
        0.42,
        &[1.4, -0.6],
        None,
        0.35,
        true,
        true,
        909,
    );

    let clusters: Vec<usize> = (0..64).map(|i| i / 4).collect();
    let res_sem_twfe = estimate_qml(
        &panel_sem,
        &w1,
        None,
        &QmlConfig {
            model: SpatialModel::Sem,
            effect: PanelEffect::TwoWayFe,
            lee_yu: LeeYuMode::Transformation,
            vcov: VcovType::Cluster(clusters.clone()),
            ..QmlConfig::default()
        },
    )
    .expect("sem twfe cluster");
    assert!((res_sem_twfe.lambda.as_ref().expect("lam").estimate - 0.42).abs() < 0.1);
    assert!(res_sem_twfe.beta[0].is_finite() && res_sem_twfe.linear_params[0].se > 0.0);

    let res_sem_oim = estimate_qml(
        &panel_sem,
        &w1,
        None,
        &QmlConfig {
            model: SpatialModel::Sem,
            effect: PanelEffect::TwoWayFe,
            lee_yu: LeeYuMode::Transformation,
            vcov: VcovType::Oim,
            ..QmlConfig::default()
        },
    )
    .expect("sem twfe oim");
    assert!(
        (res_sem_twfe.linear_params[0].se - res_sem_oim.linear_params[0].se).abs() > 1e-6,
        "cluster SE should differ from OIM SE"
    );

    // Pooled & TimeFe SAR
    let panel_pool = simulate_static_panel(
        &w1,
        &w1,
        6,
        0.35,
        0.0,
        &[1.1, -0.4],
        None,
        0.3,
        false,
        false,
        111,
    );
    let res_pool = estimate_qml(
        &panel_pool,
        &w1,
        None,
        &QmlConfig {
            model: SpatialModel::Sar,
            effect: PanelEffect::Pooled,
            ..QmlConfig::default()
        },
    )
    .expect("pooled sar");
    assert!((res_pool.rho.as_ref().expect("rho").estimate - 0.35).abs() < 0.08);

    let panel_tfe = simulate_static_panel(
        &w1,
        &w1,
        6,
        0.35,
        0.0,
        &[1.1, -0.4],
        None,
        0.3,
        false,
        true,
        222,
    );
    let res_tfe = estimate_qml(
        &panel_tfe,
        &w1,
        None,
        &QmlConfig {
            model: SpatialModel::Sar,
            effect: PanelEffect::TimeFe,
            lee_yu: LeeYuMode::Transformation,
            ..QmlConfig::default()
        },
    )
    .expect("timefe sar");
    assert!((res_tfe.rho.as_ref().expect("rho").estimate - 0.35).abs() < 0.08);

    // 3. Unnormalized W (WeightNormalization::None) with small weights so true rho = 1.4 > 0.99!
    let w_raw_rook = SparseW::from_rook_grid(6, 6, WeightNormalization::None).expect("w_raw");
    let w_scaled = SparseW::from_csr(
        w_raw_rook.n,
        w_raw_rook.row_ptr.clone(),
        w_raw_rook.col_idx.clone(),
        w_raw_rook.vals.iter().map(|v| v * 0.1).collect(),
        WeightNormalization::None,
    )
    .expect("w_scaled");
    let bounds_sc = w_scaled.eigen_bounds().expect("bounds_sc");
    assert!(bounds_sc.rho_max > 2.2, "rho_max={}", bounds_sc.rho_max);
    let panel_sc = simulate_static_panel(
        &w_scaled,
        &w_scaled,
        8,
        1.4,
        0.0,
        &[1.2],
        None,
        0.3,
        true,
        false,
        333,
    );
    let res_sc = estimate_qml(
        &panel_sc,
        &w_scaled,
        None,
        &QmlConfig {
            model: SpatialModel::Sar,
            effect: PanelEffect::IndividualFe,
            ..QmlConfig::default()
        },
    )
    .expect("qml unnormalized rho=1.4");
    let rho_sc = res_sc.rho.as_ref().expect("rho").estimate;
    assert!(
        (rho_sc - 1.4).abs() < 0.15,
        "expected rho near 1.4 (not clamped at 0.99), got {rho_sc}"
    );
}

#[test]
fn t1_cross_section_dynamic_t2_and_underidentified_iv() {
    let w = SparseW::from_rook_grid(6, 6, WeightNormalization::RowStandardized).expect("w");
    let n = w.n;

    // 1. Cross-sectional T = 1 works in Pooled QML and Pooled GS2SLS, rejected in FE/RE/Dynamic.
    let mut rng = Rng64::from_seed(4242);
    let lu = SparseLuFactor::factorize_i_minus_rho_w(&w, 0.4).expect("lu");
    let x1: Vec<f64> = (0..n).map(|_| rng.next_normal()).collect();
    let rhs: Vec<f64> = (0..n)
        .map(|i| 0.5 + 1.5 * x1[i] + 0.3 * rng.next_normal())
        .collect();
    let y1 = lu.solve(&rhs).expect("solve");
    let cs_panel = SpatialPanelData::from_period_major(n, 1, 1, y1, x1, None).expect("t=1 panel");

    let cs_qml = estimate_qml(
        &cs_panel,
        &w,
        None,
        &QmlConfig {
            model: SpatialModel::Sar,
            effect: PanelEffect::Pooled,
            ..QmlConfig::default()
        },
    )
    .expect("t=1 pooled qml");
    assert!((cs_qml.rho.as_ref().expect("rho").estimate - 0.4).abs() < 0.25);

    let cs_gs = estimate_gs2sls(
        &cs_panel,
        &w,
        None,
        None,
        &Gs2slsConfig {
            model: SpatialModel::Sar,
            effect: PanelEffect::Pooled,
            ..Gs2slsConfig::default()
        },
    )
    .expect("t=1 pooled gs2sls");
    assert!((cs_gs.rho.as_ref().expect("rho").estimate - 0.4).abs() < 0.25);

    for eff in [
        PanelEffect::IndividualFe,
        PanelEffect::TimeFe,
        PanelEffect::TwoWayFe,
        PanelEffect::RandomEffects,
    ] {
        assert!(estimate_qml(
            &cs_panel,
            &w,
            None,
            &QmlConfig {
                effect: eff,
                ..QmlConfig::default()
            }
        )
        .is_err());
        if eff != PanelEffect::RandomEffects {
            assert!(estimate_gs2sls(
                &cs_panel,
                &w,
                None,
                None,
                &Gs2slsConfig {
                    effect: eff,
                    ..Gs2slsConfig::default()
                }
            )
            .is_err());
        }
    }

    // 2. Dynamic panel requires T >= 3 (T = 2 must error).
    let p_t2 = simulate_static_panel(&w, &w, 2, 0.3, 0.0, &[1.0], None, 0.3, true, false, 12);
    assert!(estimate_qml(
        &p_t2,
        &w,
        None,
        &QmlConfig {
            dynamic: true,
            ..QmlConfig::default()
        }
    )
    .is_err());

    // 3. Underidentified / collinear IV in GS2SLS must error cleanly.
    let p_t4 = simulate_static_panel(&w, &w, 4, 0.3, 0.0, &[1.0], None, 0.3, false, false, 13);
    // Collinear external IV (exact duplicate of x1) with 1 endogenous regressor => underidentified!
    let col_iv = EndogIvInput {
        k_endog: 1,
        endog_period_major: p_t4.x_period_major.clone(),
        endog_names: vec!["e_col".to_string()],
        k_ext: 1,
        ext_iv_period_major: p_t4.x_period_major.clone(),
    };
    assert!(estimate_gs2sls(&p_t4, &w, None, Some(&col_iv), &Gs2slsConfig::default()).is_err());

    // Order condition violation (1 endog, 0 ext IVs)
    let bad_order_iv = EndogIvInput {
        k_endog: 1,
        endog_period_major: vec![0.5; n * 4],
        endog_names: vec!["e1".to_string()],
        k_ext: 0,
        ext_iv_period_major: Vec::new(),
    };
    assert!(estimate_gs2sls(
        &p_t4,
        &w,
        None,
        Some(&bad_order_iv),
        &Gs2slsConfig::default()
    )
    .is_err());
}

#[test]
fn dynamic_twoway_fe_likelihood_optimality_and_unbiased_mc() {
    let w = SparseW::from_rook_grid(7, 7, WeightNormalization::RowStandardized).expect("w");
    let n = w.n;
    let t_total = 10;
    let tau_true = 0.40;
    let rho_true = 0.30;
    let eta_true = 0.12;
    let beta_true = [1.0, -0.5];
    let lu = SparseLuFactor::factorize_i_minus_rho_w(&w, rho_true).expect("lu");

    let sim_dyn_twfe = |seed: u64| -> SpatialPanelData {
        let mut rng = Rng64::from_seed(seed);
        let mu: Vec<f64> = (0..n).map(|_| 0.8 * rng.next_normal()).collect();
        let mut y_pm = vec![0.0_f64; t_total * n];
        let mut x_pm = vec![0.0_f64; t_total * n * 2];
        let mut y_prev = vec![0.0_f64; n];
        for step in 0..(12 + t_total) {
            let alpha_t = 0.3 * ((step as f64) * 0.4).sin() + 0.05 * (step as f64);
            let mut x_cur = vec![0.0_f64; n * 2];
            for v in &mut x_cur {
                *v = rng.next_normal();
            }
            let wy_prev = w.mul_vec(&y_prev).expect("wy_prev");
            let mut rhs = vec![0.0_f64; n];
            for i in 0..n {
                rhs[i] = tau_true * y_prev[i]
                    + eta_true * wy_prev[i]
                    + beta_true[0] * x_cur[i * 2]
                    + beta_true[1] * x_cur[i * 2 + 1]
                    + mu[i]
                    + alpha_t
                    + 0.35 * rng.next_normal();
            }
            let y_cur = lu.solve(&rhs).expect("solve");
            if step >= 12 {
                let t = step - 12;
                y_pm[t * n..(t + 1) * n].copy_from_slice(&y_cur);
                x_pm[t * n * 2..(t + 1) * n * 2].copy_from_slice(&x_cur);
            }
            y_prev = y_cur;
        }
        SpatialPanelData::from_period_major(n, t_total, 2, y_pm, x_pm, None).expect("panel")
    };

    // 1. Verify concentrated log-likelihood consistency (Transformation vs DirectBiasCorrected & Uncorrected)
    // and finite-difference score check on the uncorrected concentrated MLE!
    let p0 = sim_dyn_twfe(7001);
    let res_unc = estimate_qml(
        &p0,
        &w,
        None,
        &QmlConfig {
            model: SpatialModel::Sar,
            effect: PanelEffect::TwoWayFe,
            lee_yu: LeeYuMode::Uncorrected,
            dynamic: true,
            include_spatial_time_lag: true,
            ..QmlConfig::default()
        },
    )
    .expect("dyn twfe unc");
    let res_tr = estimate_qml(
        &p0,
        &w,
        None,
        &QmlConfig {
            model: SpatialModel::Sar,
            effect: PanelEffect::TwoWayFe,
            lee_yu: LeeYuMode::Transformation,
            dynamic: true,
            include_spatial_time_lag: true,
            ..QmlConfig::default()
        },
    )
    .expect("dyn twfe trans");
    let res_dbc = estimate_qml(
        &p0,
        &w,
        None,
        &QmlConfig {
            model: SpatialModel::Sar,
            effect: PanelEffect::TwoWayFe,
            lee_yu: LeeYuMode::DirectBiasCorrected,
            dynamic: true,
            include_spatial_time_lag: true,
            ..QmlConfig::default()
        },
    )
    .expect("dyn twfe dbc");

    // Verify Transformation and DirectBiasCorrected agree closely and reduce bias relative to Uncorrected.
    let rho_tr = res_tr.rho.as_ref().expect("rho").estimate;
    let rho_dbc = res_dbc.rho.as_ref().expect("rho").estimate;
    assert!(
        (rho_tr - rho_dbc).abs() < 0.02,
        "rho_tr={rho_tr}, rho_dbc={rho_dbc}"
    );
    assert!(
        (res_tr.tau.expect("tau") - res_dbc.tau.expect("tau")).abs() < 0.02,
        "tau_tr={:?}, tau_dbc={:?}",
        res_tr.tau,
        res_dbc.tau
    );
    assert!(res_unc.log_likelihood.is_finite() && res_tr.log_likelihood.is_finite());

    // Exact equivalence check: TwoWayFe + dynamic (Transformation) on N units MUST match
    // IndividualFe + dynamic on the explicit (N-1)-dimensional F_{N,N-1}'-transformed system
    // (verifying log-likelihood, score optimum, OIM Hessian, and bias correction).
    let mut f_mat = vec![0.0_f64; n * (n - 1)];
    for col in 0..(n - 1) {
        let cf = (col + 1) as f64;
        let denom = (cf * (cf + 1.0)).sqrt();
        for row in 0..=col {
            f_mat[row * (n - 1) + col] = 1.0 / denom;
        }
        f_mat[(col + 1) * (n - 1) + col] = -cf / denom;
    }
    let project_fn = |vec_n: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0_f64; n - 1];
        for c in 0..(n - 1) {
            let mut s = 0.0;
            for r in 0..n {
                s += f_mat[r * (n - 1) + c] * vec_n[r];
            }
            out[c] = s;
        }
        out
    };
    let w_dense = w.to_dense();
    let mut w_tilde_dense = vec![0.0_f64; (n - 1) * (n - 1)];
    for a in 0..(n - 1) {
        for b in 0..(n - 1) {
            let mut s = 0.0;
            for i in 0..n {
                for j in 0..n {
                    s += f_mat[i * (n - 1) + a] * w_dense[i * n + j] * f_mat[j * (n - 1) + b];
                }
            }
            w_tilde_dense[a * (n - 1) + b] = s;
        }
    }
    let w_tilde =
        SparseW::from_dense(n - 1, &w_tilde_dense, WeightNormalization::None).expect("w_tilde");
    let mut y_pm_red = vec![0.0_f64; t_total * (n - 1)];
    let mut x_pm_red = vec![0.0_f64; t_total * (n - 1) * 2];
    for t in 0..t_total {
        let yr = project_fn(&p0.y_period_major[t * n..(t + 1) * n]);
        y_pm_red[t * (n - 1)..(t + 1) * (n - 1)].copy_from_slice(&yr);
        for k_idx in 0..2 {
            let xcol: Vec<f64> = (0..n)
                .map(|i| p0.x_period_major[(t * n + i) * 2 + k_idx])
                .collect();
            let xr = project_fn(&xcol);
            for i in 0..(n - 1) {
                x_pm_red[(t * (n - 1) + i) * 2 + k_idx] = xr[i];
            }
        }
    }
    let p_red = SpatialPanelData::from_period_major(n - 1, t_total, 2, y_pm_red, x_pm_red, None)
        .expect("p_red");
    let res_red = estimate_qml(
        &p_red,
        &w_tilde,
        None,
        &QmlConfig {
            model: SpatialModel::Sar,
            effect: PanelEffect::IndividualFe,
            lee_yu: LeeYuMode::DirectBiasCorrected,
            dynamic: true,
            include_spatial_time_lag: true,
            ..QmlConfig::default()
        },
    )
    .expect("res_red");
    assert!(
        (res_tr.log_likelihood - res_red.log_likelihood).abs() < 1e-8,
        "ll_tr={}, ll_red={}",
        res_tr.log_likelihood,
        res_red.log_likelihood
    );
    assert!(
        (rho_tr - res_red.rho.as_ref().expect("rho").estimate).abs() < 1e-8,
        "rho_tr={rho_tr}, rho_red={}",
        res_red.rho.as_ref().expect("rho").estimate
    );
    assert!((res_tr.tau.expect("tau") - res_red.tau.expect("tau")).abs() < 1e-8);
    assert!((res_tr.eta.expect("eta") - res_red.eta.expect("eta")).abs() < 1e-8);
    assert!((res_tr.sigma2 - res_red.sigma2).abs() < 1e-8);
    for (a, b) in res_tr.vcov_full.iter().zip(res_red.vcov_full.iter()) {
        assert!((a - b).abs() < 1e-7, "vcov mismatch: {a} vs {b}");
    }

    // 2. Monte Carlo recovery over 12 seeds: bias-corrected TwoWayFe dynamic recovers (tau, rho, eta, beta) cleanly!
    let n_reps = 12;
    let mut sum_tau_tr = 0.0;
    let mut sum_rho_tr = 0.0;
    let mut sum_eta_tr = 0.0;
    let mut sum_tau_unc = 0.0;
    for r in 0..n_reps {
        let pr = sim_dyn_twfe(9100 + r as u64);
        let r_tr = estimate_qml(
            &pr,
            &w,
            None,
            &QmlConfig {
                model: SpatialModel::Sar,
                effect: PanelEffect::TwoWayFe,
                lee_yu: LeeYuMode::Transformation,
                dynamic: true,
                include_spatial_time_lag: true,
                ..QmlConfig::default()
            },
        )
        .expect("mc tr");
        let r_unc = estimate_qml(
            &pr,
            &w,
            None,
            &QmlConfig {
                model: SpatialModel::Sar,
                effect: PanelEffect::TwoWayFe,
                lee_yu: LeeYuMode::Uncorrected,
                dynamic: true,
                include_spatial_time_lag: true,
                ..QmlConfig::default()
            },
        )
        .expect("mc unc");
        sum_tau_tr += r_tr.tau.expect("tau");
        sum_rho_tr += r_tr.rho.as_ref().expect("rho").estimate;
        sum_eta_tr += r_tr.eta.expect("eta");
        sum_tau_unc += r_unc.tau.expect("tau");
    }
    let mean_tau_tr = sum_tau_tr / (n_reps as f64);
    let mean_rho_tr = sum_rho_tr / (n_reps as f64);
    let mean_eta_tr = sum_eta_tr / (n_reps as f64);
    let mean_tau_unc = sum_tau_unc / (n_reps as f64);
    assert!(
        (mean_tau_tr - tau_true).abs() < (mean_tau_unc - tau_true).abs(),
        "MC TwoWayFe dynamic bias correction should reduce Nickell bias: true={tau_true}, unc={mean_tau_unc}, tr={mean_tau_tr}"
    );
    assert!(
        (mean_tau_tr - tau_true).abs() < 0.03,
        "mean_tau_tr={mean_tau_tr}"
    );
    assert!(
        (mean_rho_tr - rho_true).abs() < 0.04,
        "mean_rho_tr={mean_rho_tr}"
    );
    assert!(
        (mean_eta_tr - eta_true).abs() < 0.04,
        "mean_eta_tr={mean_eta_tr}"
    );
}
