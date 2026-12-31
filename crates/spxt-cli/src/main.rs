//! CLI frontend for `spxt-core` (`spxtregress`, `xsmle`, `spivregress`, `estat impact`).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, Read};
use std::process::ExitCode;

use spxt_core::json::{json_f64_vec, json_i64_vec, json_usize_vec, CsvTable, JsonValue};
use spxt_core::{
    compute_impacts, compute_impacts_from_gs2sls, compute_impacts_from_qml,
    estimate_gs2sls_with_vcov, estimate_qml, log_det_i_minus_rho_w, spatial_hausman_test,
    CoefEstimate, EndogIvInput, Gs2slsConfig, Gs2slsResult, HausmanTestResult, ImpactConfig,
    ImpactMeasure, ImpactModelSpec, ImpactReport, ImpactSeMethod, ImpactTraceMethod, IvVcov,
    LeeYuMode, LogDetMethod, PanelEffect, QmlConfig, QmlResult, RegressorImpact, Result, SparseW,
    SpatialModel, SpatialPanelData, SpxtError, VcovType, WeightNormalization,
};

fn main() -> ExitCode {
    match run() {
        Ok(out) => {
            println!("{out}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        return Ok(help_text());
    }
    if args.iter().any(|a| a == "-V" || a == "--version") {
        return Ok(format!("spxt {}", env!("CARGO_PKG_VERSION")));
    }

    let subcmd = args[0].as_str();
    let mut input_path: Option<String> = None;
    let mut csv_path: Option<String> = None;
    let mut w_path: Option<String> = None;
    let mut w2_path: Option<String> = None;
    let mut id_col = "id".to_string();
    let mut time_col = "time".to_string();
    let mut y_col = "y".to_string();
    let mut x_cols: Vec<String> = Vec::new();
    let mut endog_cols: Vec<String> = Vec::new();
    let mut ext_iv_cols: Vec<String> = Vec::new();
    let mut model_flag: Option<String> = None;
    let mut effect_flag: Option<String> = None;
    let mut lee_yu_flag: Option<String> = None;
    let mut logdet_flag: Option<String> = None;
    let mut vcov_flag: Option<String> = None;
    let mut dynamic_flag = false;
    let mut impact_flag = false;
    let mut hausman_flag = false;
    let mut drop_missing = false;
    let mut pretty = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => {
                i += 1;
                input_path = Some(req_arg(&args, i, "--input")?);
            }
            "--drop-missing-periods" => drop_missing = true,
            "--csv" => {
                i += 1;
                csv_path = Some(req_arg(&args, i, "--csv")?);
            }
            "--w" | "--w1" => {
                i += 1;
                w_path = Some(req_arg(&args, i, "--w")?);
            }
            "--w2" => {
                i += 1;
                w2_path = Some(req_arg(&args, i, "--w2")?);
            }
            "--id" => {
                i += 1;
                id_col = req_arg(&args, i, "--id")?;
            }
            "--time" => {
                i += 1;
                time_col = req_arg(&args, i, "--time")?;
            }
            "--y" => {
                i += 1;
                y_col = req_arg(&args, i, "--y")?;
            }
            "--x" => {
                i += 1;
                x_cols = split_list(&req_arg(&args, i, "--x")?);
            }
            "--endog" => {
                i += 1;
                endog_cols = split_list(&req_arg(&args, i, "--endog")?);
            }
            "--iv" => {
                i += 1;
                ext_iv_cols = split_list(&req_arg(&args, i, "--iv")?);
            }
            "--model" => {
                i += 1;
                model_flag = Some(req_arg(&args, i, "--model")?);
            }
            "--effect" => {
                i += 1;
                effect_flag = Some(req_arg(&args, i, "--effect")?);
            }
            "--lee-yu" => {
                i += 1;
                lee_yu_flag = Some(req_arg(&args, i, "--lee-yu")?);
            }
            "--logdet" => {
                i += 1;
                logdet_flag = Some(req_arg(&args, i, "--logdet")?);
            }
            "--vcov" => {
                i += 1;
                vcov_flag = Some(req_arg(&args, i, "--vcov")?);
            }
            "--dynamic" => dynamic_flag = true,
            "--impact" => impact_flag = true,
            "--hausman" => hausman_flag = true,
            "--pretty" => pretty = true,
            other => {
                return Err(SpxtError::InvalidInput(format!(
                    "unknown argument '{other}'"
                )));
            }
        }
        i += 1;
    }

    let out_json = if let Some(cpath) = csv_path {
        let w1_file = w_path.ok_or_else(|| {
            SpxtError::InvalidInput("--csv workflow requires --w <weights.csv|json>".to_string())
        })?;
        run_csv_workflow(
            subcmd,
            &cpath,
            drop_missing,
            &w1_file,
            w2_path.as_deref(),
            &id_col,
            &time_col,
            &y_col,
            &x_cols,
            &endog_cols,
            &ext_iv_cols,
            model_flag.as_deref(),
            effect_flag.as_deref(),
            lee_yu_flag.as_deref(),
            logdet_flag.as_deref(),
            vcov_flag.as_deref(),
            dynamic_flag,
            impact_flag,
            hausman_flag,
        )?
    } else {
        if drop_missing {
            return Err(SpxtError::InvalidInput(
                "--drop-missing-periods requires CSV".into(),
            ));
        }
        let raw = match input_path {
            Some(path) => fs::read_to_string(&path)?,
            None => {
                let mut buf = String::new();
                io::stdin().read_to_string(&mut buf)?;
                buf
            }
        };
        let payload = JsonValue::parse(&raw)?;
        match subcmd {
            "spxtregress" | "xsmle" | "qml" => run_qml_json(
                &payload,
                model_flag.as_deref(),
                effect_flag.as_deref(),
                lee_yu_flag.as_deref(),
                logdet_flag.as_deref(),
                vcov_flag.as_deref(),
                dynamic_flag,
                impact_flag,
                hausman_flag,
            )?,
            "spivregress" | "gs2sls" => run_gs2sls_json(
                &payload,
                model_flag.as_deref(),
                effect_flag.as_deref(),
                vcov_flag.as_deref(),
                impact_flag,
            )?,
            "impact" | "estat-impact" => run_impact_json(&payload)?,
            "logdet" => run_logdet_json(&payload)?,
            "suite" => run_suite(&payload)?,
            "scale" => run_scale_bench(&payload)?,
            other => {
                return Err(SpxtError::InvalidInput(format!(
                    "unknown subcommand '{other}' (expected spxtregress | xsmle | spivregress | impact | logdet | suite | scale)"
                )));
            }
        }
    };

    Ok(out_json.to_json_string(pretty))
}

fn req_arg(args: &[String], idx: usize, flag: &str) -> Result<String> {
    args.get(idx)
        .cloned()
        .ok_or_else(|| SpxtError::InvalidInput(format!("{flag} requires a value")))
}

fn split_list(s: &str) -> Vec<String> {
    s.split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .map(ToString::to_string)
        .collect()
}

fn help_text() -> String {
    [
        "spxt - Sparse-matrix spatial panel econometrics CLI (Lee-Yu QML, GS2SLS, LeSage-Pace impacts)",
        "",
        "USAGE:",
        "  spxt <SUBCOMMAND> --input <payload.json> [--pretty]",
        "  spxt <SUBCOMMAND> --csv <panel.csv> --w <weights.csv|json> --x x1,x2 [OPTIONS]",
        "",
        "  CSV: --drop-missing-periods (static models only)",
        "  QML: --vcov oim|robust",
        "  IV: --vcov classical|hc0|hc1|hc2|hc3|crv1|crv2|crv3|hac:LAGS|wild:DRAWS",
        "SUBCOMMANDS:",
        "  spxtregress   Spatial panel QML (SAR/SEM/SDM/SAC, FE/RE, Lee-Yu 2010, dynamic space-time)",
        "  xsmle         Stata-compatible alias for spatial panel QML with optional --impact / --hausman",
        "  spivregress   Kelejian-Prucha GS2SLS with W1/W2, endogenous regressors, and external IVs",
        "  impact        LeSage-Pace (2009) direct, indirect, and total spillover decomposition",
        "  logdet        Sparse-LU, Chebyshev, and Pace-Barry MC log-determinants + stability bounds",
        "  suite         Multi-model parity & verification suite from JSON payload",
        "  scale         Sparse N x T SDM + LeSage-Pace impact scale workload",
    ]
    .join("\n")
}

#[allow(clippy::too_many_arguments)]
fn run_csv_workflow(
    subcmd: &str,
    csv_path: &str,
    drop_missing: bool,
    w1_path: &str,
    w2_path: Option<&str>,
    id_col: &str,
    time_col: &str,
    y_col: &str,
    x_cols: &[String],
    endog_cols: &[String],
    ext_iv_cols: &[String],
    model_flag: Option<&str>,
    effect_flag: Option<&str>,
    lee_yu_flag: Option<&str>,
    logdet_flag: Option<&str>,
    vcov_flag: Option<&str>,
    dynamic_flag: bool,
    impact_flag: bool,
    hausman_flag: bool,
) -> Result<JsonValue> {
    let csv_raw = fs::read_to_string(csv_path)?;
    let mut table = CsvTable::parse(&csv_raw)?;
    if drop_missing {
        if dynamic_flag {
            return Err(SpxtError::InvalidInput(
                "dropping periods would alter dynamic lags".into(),
            ));
        }
        let names = std::iter::once(y_col).chain(
            x_cols
                .iter()
                .chain(endog_cols)
                .chain(ext_iv_cols)
                .map(String::as_str),
        );
        let indices = names
            .map(|name| table.col_index(name))
            .collect::<Result<Vec<_>>>()?;
        let times = table.col_i64(time_col)?;
        let mut bad = std::collections::BTreeSet::new();
        for (row, &t) in table.rows.iter().zip(&times) {
            for &j in &indices {
                let s = &row[j];
                if matches!(
                    s.to_ascii_lowercase().as_str(),
                    "" | "na" | "n/a" | "nan" | "null" | "."
                ) || (s.len() == 2 && s.starts_with('.') && s.as_bytes()[1].is_ascii_lowercase())
                {
                    bad.insert(t);
                }
            }
        }
        if !bad.is_empty() {
            eprintln!(
                "dropped {} complete periods containing missing values",
                bad.len()
            );
            table.rows = table
                .rows
                .into_iter()
                .zip(times)
                .filter_map(|(r, t)| (!bad.contains(&t)).then_some(r))
                .collect();
        }
    }
    let ids = table.col_i64(id_col)?;
    let times = table.col_i64(time_col)?;
    let y = table.col_f64(y_col)?;
    let n_obs = y.len();
    let k = x_cols.len();
    let mut x_cols_data = Vec::with_capacity(k);
    for col in x_cols {
        x_cols_data.push(table.col_f64(col)?);
    }
    let mut x_rm = vec![0.0_f64; n_obs * k];
    for r in 0..n_obs {
        for j in 0..k {
            x_rm[r * k + j] = x_cols_data[j][r];
        }
    }
    let panel =
        SpatialPanelData::from_observations(&ids, &times, &y, &x_rm, k, Some(x_cols.to_vec()))?;
    let w1 = load_sparse_w_file(w1_path, panel.n_units)?;
    let w2 = match w2_path {
        Some(p) => Some(load_sparse_w_file(p, panel.n_units)?),
        None => None,
    };

    match subcmd {
        "spxtregress" | "xsmle" | "qml" => {
            let cfg = QmlConfig {
                model: parse_model(model_flag.unwrap_or("sar"))?,
                effect: parse_effect(effect_flag.unwrap_or("ind"))?,
                lee_yu: parse_lee_yu(lee_yu_flag.unwrap_or("transformation"))?,
                dynamic: dynamic_flag,
                logdet_method: parse_logdet(logdet_flag.unwrap_or("sparse_lu"), 40, 64, 42)?,
                vcov: parse_vcov(vcov_flag.unwrap_or("oim"))?,
                ..QmlConfig::default()
            };
            let res = estimate_qml(&panel, &w1, w2.as_ref(), &cfg)?;
            let impact_rep = if impact_flag {
                Some(compute_impacts_from_qml(
                    &res,
                    &w1,
                    &ImpactConfig::default(),
                )?)
            } else {
                None
            };
            let hausman = if hausman_flag && cfg.effect != PanelEffect::RandomEffects {
                let mut re_cfg = cfg.clone();
                re_cfg.effect = PanelEffect::RandomEffects;
                let re_res = estimate_qml(&panel, &w1, w2.as_ref(), &re_cfg)?;
                Some(spatial_hausman_test(&res, &re_res)?)
            } else {
                None
            };
            Ok(qml_to_json(&res, impact_rep.as_ref(), hausman.as_ref()))
        }
        "spivregress" | "gs2sls" => {
            let iv_input =
                build_csv_iv_input(&table, &ids, &times, &panel, endog_cols, ext_iv_cols)?;
            let cfg = Gs2slsConfig {
                model: parse_model(model_flag.unwrap_or("sac"))?,
                effect: parse_effect(effect_flag.unwrap_or("pooled"))?,
                ..Gs2slsConfig::default()
            };
            let res = estimate_gs2sls_with_vcov(
                &panel,
                &w1,
                w2.as_ref(),
                iv_input.as_ref(),
                &cfg,
                parse_iv_vcov(vcov_flag.unwrap_or("hc0"))?,
            )?;
            let impact_rep = if impact_flag {
                Some(compute_impacts_from_gs2sls(
                    &res,
                    &w1,
                    &ImpactConfig::default(),
                )?)
            } else {
                None
            };
            Ok(gs2sls_to_json(&res, impact_rep.as_ref()))
        }
        other => Err(SpxtError::InvalidInput(format!(
            "CSV workflow does not support subcommand '{other}'"
        ))),
    }
}

fn build_csv_iv_input(
    table: &CsvTable,
    ids: &[i64],
    times: &[i64],
    panel: &SpatialPanelData,
    endog_cols: &[String],
    ext_iv_cols: &[String],
) -> Result<Option<EndogIvInput>> {
    if endog_cols.is_empty() && ext_iv_cols.is_empty() {
        return Ok(None);
    }
    let n_obs = ids.len();
    let reorder = |cols: &[String]| -> Result<Vec<f64>> {
        let m = cols.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        let mut raw_cols = Vec::with_capacity(m);
        for c in cols {
            raw_cols.push(table.col_f64(c)?);
        }
        let mut rm = vec![0.0_f64; n_obs * m];
        for r in 0..n_obs {
            for j in 0..m {
                rm[r * m + j] = raw_cols[j][r];
            }
        }
        // Reuse SpatialPanelData::from_observations to canonicalize into period-major order.
        let dummy_y = vec![0.0_f64; n_obs];
        let p_tmp = SpatialPanelData::from_observations(ids, times, &dummy_y, &rm, m, None)?;
        if p_tmp.unit_ids != panel.unit_ids || p_tmp.time_ids != panel.time_ids {
            return Err(SpxtError::InvalidInput(
                "IV column panel alignment mismatch".to_string(),
            ));
        }
        Ok(p_tmp.x_period_major)
    };
    let endog_pm = reorder(endog_cols)?;
    let ext_pm = reorder(ext_iv_cols)?;
    Ok(Some(EndogIvInput {
        k_endog: endog_cols.len(),
        endog_period_major: endog_pm,
        endog_names: endog_cols.to_vec(),
        k_ext: ext_iv_cols.len(),
        ext_iv_period_major: ext_pm,
    }))
}

fn load_sparse_w_file(path: &str, n_units: usize) -> Result<SparseW> {
    let raw = fs::read_to_string(path)?;
    if path.ends_with(".json") || raw.trim_start().starts_with('{') {
        let val = JsonValue::parse(&raw)?;
        return parse_sparse_w_json(&val);
    }
    let table = CsvTable::parse(&raw)?;
    let r_col = if table.headers.iter().any(|h| h == "row") {
        "row"
    } else {
        "i"
    };
    let c_col = if table.headers.iter().any(|h| h == "col") {
        "col"
    } else {
        "j"
    };
    let v_col = if table.headers.iter().any(|h| h == "val") {
        "val"
    } else if table.headers.iter().any(|h| h == "weight") {
        "weight"
    } else {
        "w"
    };
    let rows_i = table.col_i64(r_col)?;
    let cols_i = table.col_i64(c_col)?;
    let vals = table.col_f64(v_col)?;
    let mut rows = Vec::with_capacity(rows_i.len());
    let mut cols = Vec::with_capacity(cols_i.len());
    for (&r, &c) in rows_i.iter().zip(cols_i.iter()) {
        if r < 0 || c < 0 {
            return Err(SpxtError::InvalidInput(
                "negative index in sparse W CSV".to_string(),
            ));
        }
        rows.push(r as usize);
        cols.push(c as usize);
    }
    SparseW::from_coo(n_units, &rows, &cols, &vals, WeightNormalization::None)
}

fn parse_sparse_w_json(v: &JsonValue) -> Result<SparseW> {
    let norm = match v.get("normalization").and_then(JsonValue::as_str) {
        Some("none") => WeightNormalization::None,
        Some("row") | Some("row_standardized") | None => WeightNormalization::RowStandardized,
        Some("minmax") => WeightNormalization::MinMax,
        Some("spectral") => WeightNormalization::Spectral,
        Some(other) => {
            return Err(SpxtError::InvalidInput(format!(
                "unknown weight normalization '{other}'"
            )))
        }
    };
    if let Some(kind) = v.get("kind").and_then(JsonValue::as_str) {
        match kind {
            "rook_grid" => {
                let gr = v
                    .get("grid_rows")
                    .and_then(JsonValue::as_usize)
                    .ok_or_else(|| {
                        SpxtError::InvalidInput("rook_grid needs grid_rows".to_string())
                    })?;
                let gc = v
                    .get("grid_cols")
                    .and_then(JsonValue::as_usize)
                    .ok_or_else(|| {
                        SpxtError::InvalidInput("rook_grid needs grid_cols".to_string())
                    })?;
                return SparseW::from_rook_grid(gr, gc, norm);
            }
            "queen_grid" => {
                let gr = v
                    .get("grid_rows")
                    .and_then(JsonValue::as_usize)
                    .ok_or_else(|| {
                        SpxtError::InvalidInput("queen_grid needs grid_rows".to_string())
                    })?;
                let gc = v
                    .get("grid_cols")
                    .and_then(JsonValue::as_usize)
                    .ok_or_else(|| {
                        SpxtError::InvalidInput("queen_grid needs grid_cols".to_string())
                    })?;
                return SparseW::from_queen_grid(gr, gc, norm);
            }
            _ => {}
        }
    }
    let n = v
        .get("n")
        .and_then(JsonValue::as_usize)
        .ok_or_else(|| SpxtError::InvalidInput("sparse W JSON requires 'n'".to_string()))?;
    if let (Some(rp), Some(ci), Some(vals)) = (v.get("row_ptr"), v.get("col_idx"), v.get("vals")) {
        return SparseW::from_csr(
            n,
            json_usize_vec(rp, "row_ptr")?,
            json_usize_vec(ci, "col_idx")?,
            json_f64_vec(vals, "vals")?,
            norm,
        );
    }
    let rows = json_usize_vec(
        v.get("rows")
            .ok_or_else(|| SpxtError::InvalidInput("sparse W JSON requires 'rows'".to_string()))?,
        "rows",
    )?;
    let cols = json_usize_vec(
        v.get("cols")
            .ok_or_else(|| SpxtError::InvalidInput("sparse W JSON requires 'cols'".to_string()))?,
        "cols",
    )?;
    let vals = json_f64_vec(
        v.get("vals")
            .ok_or_else(|| SpxtError::InvalidInput("sparse W JSON requires 'vals'".to_string()))?,
        "vals",
    )?;
    SparseW::from_coo(n, &rows, &cols, &vals, norm)
}

fn parse_panel_json(v: &JsonValue) -> Result<SpatialPanelData> {
    let k = v
        .get("k_vars")
        .and_then(JsonValue::as_usize)
        .ok_or_else(|| SpxtError::InvalidInput("panel JSON requires 'k_vars'".to_string()))?;
    let var_names = match v.get("var_names") {
        Some(arr) => {
            let items = arr
                .as_array()
                .ok_or_else(|| SpxtError::InvalidInput("var_names must be array".to_string()))?;
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(
                    item.as_str()
                        .ok_or_else(|| {
                            SpxtError::InvalidInput("var_names entry must be string".to_string())
                        })?
                        .to_string(),
                );
            }
            Some(out)
        }
        None => None,
    };

    if let (Some(n_units), Some(n_periods), Some(y_pm), Some(x_pm)) = (
        v.get("n_units").and_then(JsonValue::as_usize),
        v.get("n_periods").and_then(JsonValue::as_usize),
        v.get("y_period_major"),
        v.get("x_period_major"),
    ) {
        return SpatialPanelData::from_period_major(
            n_units,
            n_periods,
            k,
            json_f64_vec(y_pm, "y_period_major")?,
            json_f64_vec(x_pm, "x_period_major")?,
            var_names,
        );
    }

    let unit_id = json_i64_vec(
        v.get("unit_id")
            .ok_or_else(|| SpxtError::InvalidInput("panel JSON requires 'unit_id'".to_string()))?,
        "unit_id",
    )?;
    let time_id = json_i64_vec(
        v.get("time_id")
            .ok_or_else(|| SpxtError::InvalidInput("panel JSON requires 'time_id'".to_string()))?,
        "time_id",
    )?;
    let y = json_f64_vec(
        v.get("y")
            .ok_or_else(|| SpxtError::InvalidInput("panel JSON requires 'y'".to_string()))?,
        "y",
    )?;
    let x = json_f64_vec(
        v.get("x")
            .ok_or_else(|| SpxtError::InvalidInput("panel JSON requires 'x'".to_string()))?,
        "x",
    )?;
    SpatialPanelData::from_observations(&unit_id, &time_id, &y, &x, k, var_names)
}

#[allow(clippy::too_many_arguments)]
fn run_qml_json(
    payload: &JsonValue,
    model_flag: Option<&str>,
    effect_flag: Option<&str>,
    lee_yu_flag: Option<&str>,
    logdet_flag: Option<&str>,
    vcov_flag: Option<&str>,
    dynamic_flag: bool,
    impact_flag: bool,
    hausman_flag: bool,
) -> Result<JsonValue> {
    let panel = parse_panel_json(payload)?;
    let w1_val = payload
        .get("w1")
        .or_else(|| payload.get("w"))
        .ok_or_else(|| SpxtError::InvalidInput("payload requires 'w1' or 'w'".to_string()))?;
    let w1 = parse_sparse_w_json(w1_val)?;
    let w2 = match payload.get("w2") {
        Some(v) => Some(parse_sparse_w_json(v)?),
        None => None,
    };

    let model_s = model_flag
        .or_else(|| payload.get("model").and_then(JsonValue::as_str))
        .unwrap_or("sar");
    let eff_s = effect_flag
        .or_else(|| payload.get("effect").and_then(JsonValue::as_str))
        .unwrap_or("ind");
    let ly_s = lee_yu_flag
        .or_else(|| payload.get("lee_yu").and_then(JsonValue::as_str))
        .unwrap_or("transformation");
    let ld_s = logdet_flag
        .or_else(|| payload.get("logdet").and_then(JsonValue::as_str))
        .unwrap_or("sparse_lu");
    let vc_s = vcov_flag
        .or_else(|| payload.get("vcov").and_then(JsonValue::as_str))
        .unwrap_or("oim");
    let dyn_b = dynamic_flag
        || payload
            .get("dynamic")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
    let st_lag = payload
        .get("include_spatial_time_lag")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);
    let wx_sac = payload
        .get("include_wx_in_sac")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let cheb_ord = payload
        .get("chebyshev_order")
        .and_then(JsonValue::as_usize)
        .unwrap_or(40);
    let pb_probes = payload
        .get("pace_barry_probes")
        .and_then(JsonValue::as_usize)
        .unwrap_or(64);

    let cfg = QmlConfig {
        model: parse_model(model_s)?,
        effect: parse_effect(eff_s)?,
        lee_yu: parse_lee_yu(ly_s)?,
        dynamic: dyn_b,
        include_spatial_time_lag: st_lag,
        include_wx_in_sac: wx_sac,
        logdet_method: parse_logdet(ld_s, cheb_ord, pb_probes, 42)?,
        vcov: parse_vcov(vc_s)?,
        tol: 1e-10,
    };

    let res = estimate_qml(&panel, &w1, w2.as_ref(), &cfg)?;
    let with_imp = impact_flag
        || payload
            .get("compute_impact")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
    let imp = if with_imp {
        let imp_cfg = parse_impact_config(payload)?;
        Some(compute_impacts_from_qml(&res, &w1, &imp_cfg)?)
    } else {
        None
    };
    let with_haus = hausman_flag
        || payload
            .get("hausman")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
    let haus = if with_haus && cfg.effect != PanelEffect::RandomEffects {
        let mut re_cfg = cfg.clone();
        re_cfg.effect = PanelEffect::RandomEffects;
        let re_res = estimate_qml(&panel, &w1, w2.as_ref(), &re_cfg)?;
        Some(spatial_hausman_test(&res, &re_res)?)
    } else {
        None
    };
    Ok(qml_to_json(&res, imp.as_ref(), haus.as_ref()))
}

fn run_gs2sls_json(
    payload: &JsonValue,
    model_flag: Option<&str>,
    effect_flag: Option<&str>,
    vcov_flag: Option<&str>,
    impact_flag: bool,
) -> Result<JsonValue> {
    let panel = parse_panel_json(payload)?;
    let w1_val = payload
        .get("w1")
        .or_else(|| payload.get("w"))
        .ok_or_else(|| SpxtError::InvalidInput("payload requires 'w1' or 'w'".to_string()))?;
    let w1 = parse_sparse_w_json(w1_val)?;
    let w2 = match payload.get("w2") {
        Some(v) => Some(parse_sparse_w_json(v)?),
        None => None,
    };
    let model_s = model_flag
        .or_else(|| payload.get("model").and_then(JsonValue::as_str))
        .unwrap_or("sac");
    let eff_s = effect_flag
        .or_else(|| payload.get("effect").and_then(JsonValue::as_str))
        .unwrap_or("pooled");
    let het = payload
        .get("heteroskedastic_gmm")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);
    let lag_ord = payload
        .get("instrument_lag_order")
        .and_then(JsonValue::as_usize)
        .unwrap_or(2);
    let inc_int = payload
        .get("include_intercept")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);
    let wx_sac = payload
        .get("include_wx_in_sac")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);

    let k_e_opt = payload.get("k_endog").and_then(JsonValue::as_usize);
    let k_z_opt = payload.get("k_ext").and_then(JsonValue::as_usize);
    let has_endog_arr = payload.get("endog_period_major").is_some();
    let has_ext_arr = payload.get("ext_iv_period_major").is_some();
    if payload.get("k_endog").is_some() && k_e_opt.is_none() {
        return Err(SpxtError::InvalidInput(
            "k_endog must be a non-negative integer".to_string(),
        ));
    }
    if payload.get("k_ext").is_some() && k_z_opt.is_none() {
        return Err(SpxtError::InvalidInput(
            "k_ext must be a non-negative integer".to_string(),
        ));
    }
    let iv = if k_e_opt.is_some() || k_z_opt.is_some() || has_endog_arr || has_ext_arr {
        let k_e = k_e_opt.unwrap_or(0);
        let k_z = k_z_opt.unwrap_or(0);
        let endog_pm = if k_e > 0 || has_endog_arr {
            json_f64_vec(
                payload.get("endog_period_major").ok_or_else(|| {
                    SpxtError::InvalidInput("missing endog_period_major".to_string())
                })?,
                "endog_period_major",
            )?
        } else {
            Vec::new()
        };
        let ext_pm = if k_z > 0 || has_ext_arr {
            json_f64_vec(
                payload.get("ext_iv_period_major").ok_or_else(|| {
                    SpxtError::InvalidInput("missing ext_iv_period_major".to_string())
                })?,
                "ext_iv_period_major",
            )?
        } else {
            Vec::new()
        };
        let rows = panel.y_period_major.len();
        if rows.checked_mul(k_e) != Some(endog_pm.len())
            || rows.checked_mul(k_z) != Some(ext_pm.len())
        {
            return Err(SpxtError::InvalidInput(
                "IV arrays must have N*T entries per column".into(),
            ));
        }
        let endog_names = match payload.get("endog_names") {
            Some(arr) => {
                let items = arr.as_array().ok_or_else(|| {
                    SpxtError::InvalidInput("endog_names must be array".to_string())
                })?;
                let mut names = Vec::with_capacity(items.len());
                for item in items {
                    names.push(
                        item.as_str()
                            .ok_or_else(|| {
                                SpxtError::InvalidInput(
                                    "endog_names entry must be string".to_string(),
                                )
                            })?
                            .to_string(),
                    );
                }
                names
            }
            None => (0..k_e).map(|j| format!("endog{}", j + 1)).collect(),
        };
        Some(EndogIvInput {
            k_endog: k_e,
            endog_period_major: endog_pm,
            endog_names,
            k_ext: k_z,
            ext_iv_period_major: ext_pm,
        })
    } else {
        None
    };

    let cfg = Gs2slsConfig {
        model: parse_model(model_s)?,
        effect: parse_effect(eff_s)?,
        instrument_lag_order: lag_ord,
        heteroskedastic_gmm: het,
        include_intercept: inc_int,
        include_wx_in_sac: wx_sac,
    };

    let kind = vcov_flag
        .or_else(|| payload.get("vcov").and_then(JsonValue::as_str))
        .unwrap_or(if het { "hc0" } else { "classical" });
    let res = estimate_gs2sls_with_vcov(
        &panel,
        &w1,
        w2.as_ref(),
        iv.as_ref(),
        &cfg,
        parse_iv_vcov(kind)?,
    )?;
    let with_imp = impact_flag
        || payload
            .get("compute_impact")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
    let imp = if with_imp {
        let imp_cfg = parse_impact_config(payload)?;
        Some(compute_impacts_from_gs2sls(&res, &w1, &imp_cfg)?)
    } else {
        None
    };
    Ok(gs2sls_to_json(&res, imp.as_ref()))
}

fn run_impact_json(payload: &JsonValue) -> Result<JsonValue> {
    let w1_val = payload
        .get("w1")
        .or_else(|| payload.get("w"))
        .ok_or_else(|| SpxtError::InvalidInput("impact requires 'w1' or 'w'".to_string()))?;
    let w1 = parse_sparse_w_json(w1_val)?;
    let var_names: Vec<String> = payload
        .get("var_names")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| SpxtError::InvalidInput("impact requires 'var_names'".to_string()))?
        .iter()
        .filter_map(JsonValue::as_str)
        .map(ToString::to_string)
        .collect();
    let params = json_f64_vec(
        payload
            .get("params")
            .ok_or_else(|| SpxtError::InvalidInput("impact requires 'params'".to_string()))?,
        "params",
    )?;
    let vcov = json_f64_vec(
        payload
            .get("vcov")
            .ok_or_else(|| SpxtError::InvalidInput("impact requires 'vcov'".to_string()))?,
        "vcov",
    )?;
    let beta_indices = json_usize_vec(
        payload
            .get("beta_indices")
            .ok_or_else(|| SpxtError::InvalidInput("impact requires 'beta_indices'".to_string()))?,
        "beta_indices",
    )?;
    let theta_indices = match payload.get("theta_indices") {
        Some(JsonValue::Null) | None => None,
        Some(v) => Some(json_usize_vec(v, "theta_indices")?),
    };
    let rho_index = payload.get("rho_index").and_then(JsonValue::as_usize);
    let tau_index = payload.get("tau_index").and_then(JsonValue::as_usize);
    let eta_index = payload.get("eta_index").and_then(JsonValue::as_usize);

    let spec = ImpactModelSpec {
        var_names,
        params,
        vcov,
        beta_indices,
        theta_indices,
        rho_index,
        tau_index,
        eta_index,
    };
    let cfg = parse_impact_config(payload)?;
    let rep = compute_impacts(&spec, &w1, &cfg)?;
    Ok(impact_to_json(&rep))
}

fn run_logdet_json(payload: &JsonValue) -> Result<JsonValue> {
    let w_val = payload
        .get("w")
        .or_else(|| payload.get("w1"))
        .ok_or_else(|| SpxtError::InvalidInput("logdet requires 'w'".to_string()))?;
    let w = parse_sparse_w_json(w_val)?;
    let rho = payload
        .get("rho")
        .and_then(JsonValue::as_f64)
        .ok_or_else(|| SpxtError::InvalidInput("logdet requires 'rho'".to_string()))?;
    let cheb_ord = payload
        .get("chebyshev_order")
        .and_then(JsonValue::as_usize)
        .unwrap_or(40);
    let pb_ord = payload
        .get("pace_barry_order")
        .and_then(JsonValue::as_usize)
        .unwrap_or(40);
    let pb_probes = payload
        .get("pace_barry_probes")
        .and_then(JsonValue::as_usize)
        .unwrap_or(64);

    let ld_lu = log_det_i_minus_rho_w(&w, rho, LogDetMethod::SparseLu)?;
    let ld_cheb = log_det_i_minus_rho_w(&w, rho, LogDetMethod::Chebyshev { order: cheb_ord })?;
    let ld_pb = log_det_i_minus_rho_w(
        &w,
        rho,
        LogDetMethod::PaceBarryMc {
            order: pb_ord,
            probes: pb_probes,
            seed: 42,
        },
    )?;
    let bounds = w.eigen_bounds()?;

    let mut m = BTreeMap::new();
    m.insert("n".to_string(), JsonValue::Number(w.n as f64));
    m.insert("nnz".to_string(), JsonValue::Number(w.nnz() as f64));
    m.insert("rho".to_string(), JsonValue::Number(rho));
    m.insert("sparse_lu".to_string(), JsonValue::Number(ld_lu));
    m.insert("chebyshev".to_string(), JsonValue::Number(ld_cheb));
    m.insert("pace_barry_mc".to_string(), JsonValue::Number(ld_pb));
    m.insert(
        "lu_vs_chebyshev_abs_diff".to_string(),
        JsonValue::Number((ld_lu - ld_cheb).abs()),
    );
    m.insert(
        "lambda_min".to_string(),
        JsonValue::Number(bounds.lambda_min),
    );
    m.insert(
        "lambda_max".to_string(),
        JsonValue::Number(bounds.lambda_max),
    );
    m.insert("rho_min".to_string(), JsonValue::Number(bounds.rho_min));
    m.insert("rho_max".to_string(), JsonValue::Number(bounds.rho_max));
    Ok(JsonValue::Object(m))
}

fn run_suite(payload: &JsonValue) -> Result<JsonValue> {
    let mut out = BTreeMap::new();

    if let Some(ld_p) = payload.get("logdet_check") {
        out.insert("logdet_check".to_string(), run_logdet_json(ld_p)?);
    }
    if let Some(p) = payload.get("fe_sar") {
        out.insert(
            "fe_sar".to_string(),
            run_qml_json(
                p,
                Some("sar"),
                Some("ind"),
                Some("transformation"),
                None,
                None,
                false,
                true,
                false,
            )?,
        );
    }
    if let Some(p) = payload.get("fe_sdm") {
        out.insert(
            "fe_sdm".to_string(),
            run_qml_json(
                p,
                Some("sdm"),
                Some("ind"),
                Some("transformation"),
                None,
                None,
                false,
                true,
                false,
            )?,
        );
    }
    if let Some(p) = payload.get("twfe_sar") {
        out.insert(
            "twfe_sar".to_string(),
            run_qml_json(
                p,
                Some("sar"),
                Some("two_way"),
                Some("transformation"),
                None,
                None,
                false,
                false,
                false,
            )?,
        );
    }
    if let Some(p) = payload.get("fe_sac") {
        out.insert(
            "fe_sac".to_string(),
            run_qml_json(
                p,
                Some("sac"),
                Some("ind"),
                Some("transformation"),
                None,
                None,
                false,
                false,
                false,
            )?,
        );
    }
    if let Some(p) = payload.get("re_sar") {
        out.insert(
            "re_sar".to_string(),
            run_qml_json(
                p,
                Some("sar"),
                Some("re"),
                Some("transformation"),
                None,
                None,
                false,
                false,
                true,
            )?,
        );
    }
    if let Some(p) = payload.get("dyn_sdm") {
        out.insert(
            "dyn_sdm".to_string(),
            run_qml_json(
                p,
                Some("sdm"),
                Some("ind"),
                Some("direct"),
                None,
                None,
                true,
                true,
                false,
            )?,
        );
    }
    if let Some(p) = payload.get("gs2sls_sac") {
        out.insert(
            "gs2sls_sac".to_string(),
            run_gs2sls_json(p, Some("sac"), Some("pooled"), None, true)?,
        );
    }

    Ok(JsonValue::Object(out))
}

fn run_scale_bench(payload: &JsonValue) -> Result<JsonValue> {
    let panel = parse_panel_json(payload)?;
    let w1 = parse_sparse_w_json(
        payload
            .get("w1")
            .or_else(|| payload.get("w"))
            .ok_or_else(|| SpxtError::InvalidInput("scale payload requires w1".to_string()))?,
    )?;
    let ld_s = payload
        .get("logdet")
        .and_then(JsonValue::as_str)
        .unwrap_or("chebyshev");
    let cheb_ord = payload
        .get("chebyshev_order")
        .and_then(JsonValue::as_usize)
        .unwrap_or(36);
    let cfg = QmlConfig {
        model: SpatialModel::Sdm,
        effect: PanelEffect::IndividualFe,
        lee_yu: LeeYuMode::Transformation,
        logdet_method: parse_logdet(ld_s, cheb_ord, 64, 42)?,
        vcov: VcovType::Oim,
        tol: 1e-8,
        ..QmlConfig::default()
    };
    let res = estimate_qml(&panel, &w1, None, &cfg)?;
    let imp_cfg = ImpactConfig {
        trace_method: ImpactTraceMethod::Neumann {
            order: 40,
            mc_probes: 64,
            seed: 42,
        },
        se_method: ImpactSeMethod::MonteCarlo {
            draws: 500,
            seed: 42,
        },
        ..ImpactConfig::default()
    };
    let imp = compute_impacts_from_qml(&res, &w1, &imp_cfg)?;
    Ok(qml_to_json(&res, Some(&imp), None))
}

fn parse_model(s: &str) -> Result<SpatialModel> {
    match s.to_ascii_lowercase().as_str() {
        "sar" => Ok(SpatialModel::Sar),
        "sem" => Ok(SpatialModel::Sem),
        "sdm" => Ok(SpatialModel::Sdm),
        "sac" | "sarar" => Ok(SpatialModel::Sac),
        other => Err(SpxtError::InvalidInput(format!("unknown model '{other}'"))),
    }
}

fn parse_effect(s: &str) -> Result<PanelEffect> {
    match s.to_ascii_lowercase().as_str() {
        "pooled" | "none" => Ok(PanelEffect::Pooled),
        "ind" | "individual" | "fe" | "individual_fe" => Ok(PanelEffect::IndividualFe),
        "time" | "time_fe" => Ok(PanelEffect::TimeFe),
        "both" | "twoway" | "two_way" | "two_way_fe" => Ok(PanelEffect::TwoWayFe),
        "re" | "random" | "random_effects" => Ok(PanelEffect::RandomEffects),
        other => Err(SpxtError::InvalidInput(format!("unknown effect '{other}'"))),
    }
}

fn parse_lee_yu(s: &str) -> Result<LeeYuMode> {
    match s.to_ascii_lowercase().as_str() {
        "transformation" | "trans" | "lee_yu" => Ok(LeeYuMode::Transformation),
        "direct" | "direct_bias_corrected" | "bc" => Ok(LeeYuMode::DirectBiasCorrected),
        "uncorrected" | "none" => Ok(LeeYuMode::Uncorrected),
        other => Err(SpxtError::InvalidInput(format!(
            "unknown lee_yu mode '{other}'"
        ))),
    }
}

fn parse_logdet(s: &str, cheb_ord: usize, pb_probes: usize, seed: u64) -> Result<LogDetMethod> {
    match s.to_ascii_lowercase().as_str() {
        "sparse_lu" | "lu" | "exact" => Ok(LogDetMethod::SparseLu),
        "chebyshev" | "cheb" => Ok(LogDetMethod::Chebyshev { order: cheb_ord }),
        "pace_barry" | "pace_barry_mc" | "mc" => Ok(LogDetMethod::PaceBarryMc {
            order: cheb_ord,
            probes: pb_probes,
            seed,
        }),
        other => Err(SpxtError::InvalidInput(format!(
            "unknown logdet method '{other}'"
        ))),
    }
}

fn parse_iv_vcov(s: &str) -> Result<IvVcov> {
    let invalid = || SpxtError::InvalidInput(format!("unknown IV covariance '{s}'"));
    match s.to_ascii_lowercase().as_str() {
        "hc0" | "robust" => Ok(IvVcov::Hc0),
        "hc1" => Ok(IvVcov::Hc1),
        "hc2" => Ok(IvVcov::Hc2),
        "hc3" => Ok(IvVcov::Hc3),
        "crv1" => Ok(IvVcov::Crv1),
        "crv2" => Ok(IvVcov::Crv2),
        "crv3" => Ok(IvVcov::Crv3),
        "classical" => Ok(IvVcov::Classical),
        other => {
            let (name, n) = other.split_once(':').ok_or_else(invalid)?;
            let n = n.parse().map_err(|_| invalid())?;
            match name {
                "hac" => Ok(IvVcov::Hac(n)),
                "wild" => Ok(IvVcov::Wild(n, 42)),
                _ => Err(invalid()),
            }
        }
    }
}

fn parse_vcov(s: &str) -> Result<VcovType> {
    match s.to_ascii_lowercase().as_str() {
        "oim" | "hessian" => Ok(VcovType::Oim),
        "robust" | "huber_white" | "hc" => Ok(VcovType::HuberWhite),
        other => Err(SpxtError::InvalidInput(format!("unknown vcov '{other}'"))),
    }
}

fn parse_impact_config(payload: &JsonValue) -> Result<ImpactConfig> {
    let trace_s = payload
        .get("impact_trace")
        .and_then(JsonValue::as_str)
        .unwrap_or("exact");
    let trace_method = match trace_s.to_ascii_lowercase().as_str() {
        "exact" | "sparse_lu" => ImpactTraceMethod::ExactSparseSolve,
        "neumann" | "mc" => ImpactTraceMethod::Neumann {
            order: payload
                .get("impact_order")
                .and_then(JsonValue::as_usize)
                .unwrap_or(50),
            mc_probes: payload
                .get("impact_probes")
                .and_then(JsonValue::as_usize)
                .unwrap_or(64),
            seed: 42,
        },
        other => {
            return Err(SpxtError::InvalidInput(format!(
                "unknown impact_trace '{other}'"
            )))
        }
    };
    let se_s = payload
        .get("impact_se")
        .and_then(JsonValue::as_str)
        .unwrap_or("mc");
    let se_method = match se_s.to_ascii_lowercase().as_str() {
        "mc" | "monte_carlo" => ImpactSeMethod::MonteCarlo {
            draws: payload
                .get("impact_draws")
                .and_then(JsonValue::as_usize)
                .unwrap_or(500),
            seed: 42,
        },
        "delta" => ImpactSeMethod::Delta,
        other => {
            return Err(SpxtError::InvalidInput(format!(
                "unknown impact_se '{other}'"
            )))
        }
    };
    Ok(ImpactConfig {
        trace_method,
        se_method,
        mc_neumann_order: 50,
        mc_trace_probes: 64,
    })
}

fn coef_to_json(c: &CoefEstimate) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("name".to_string(), JsonValue::String(c.name.clone()));
    m.insert("estimate".to_string(), JsonValue::Number(c.estimate));
    m.insert("se".to_string(), JsonValue::Number(c.se));
    m.insert("z_stat".to_string(), JsonValue::Number(c.z_stat));
    m.insert("p_value".to_string(), JsonValue::Number(c.p_value));
    JsonValue::Object(m)
}

fn measure_to_json(im: &ImpactMeasure) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("estimate".to_string(), JsonValue::Number(im.estimate));
    m.insert("se".to_string(), JsonValue::Number(im.se));
    m.insert("z_stat".to_string(), JsonValue::Number(im.z_stat));
    m.insert("p_value".to_string(), JsonValue::Number(im.p_value));
    m.insert("ci_low".to_string(), JsonValue::Number(im.ci_low));
    m.insert("ci_high".to_string(), JsonValue::Number(im.ci_high));
    JsonValue::Object(m)
}

fn reg_impact_to_json(ri: &RegressorImpact) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert(
        "variable".to_string(),
        JsonValue::String(ri.variable.clone()),
    );
    m.insert("direct".to_string(), measure_to_json(&ri.direct));
    m.insert("indirect".to_string(), measure_to_json(&ri.indirect));
    m.insert("total".to_string(), measure_to_json(&ri.total));
    JsonValue::Object(m)
}

fn impact_to_json(rep: &ImpactReport) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert(
        "short_run".to_string(),
        JsonValue::Array(rep.short_run.iter().map(reg_impact_to_json).collect()),
    );
    if let Some(ref lr) = rep.long_run {
        m.insert(
            "long_run".to_string(),
            JsonValue::Array(lr.iter().map(reg_impact_to_json).collect()),
        );
    }
    if let Some(d) = rep.valid_mc_draws {
        m.insert("valid_mc_draws".to_string(), JsonValue::Number(d as f64));
    }
    JsonValue::Object(m)
}

fn hausman_to_json(h: &HausmanTestResult) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("statistic".to_string(), JsonValue::Number(h.statistic));
    m.insert("df".to_string(), JsonValue::Number(h.df as f64));
    m.insert("p_value".to_string(), JsonValue::Number(h.p_value));
    m.insert(
        "compared_params".to_string(),
        JsonValue::Array(
            h.compared_params
                .iter()
                .map(|s| JsonValue::String(s.clone()))
                .collect(),
        ),
    );
    JsonValue::Object(m)
}

fn qml_to_json(
    res: &QmlResult,
    impact: Option<&ImpactReport>,
    hausman: Option<&HausmanTestResult>,
) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("n_units".to_string(), JsonValue::Number(res.n_units as f64));
    m.insert("t_eff".to_string(), JsonValue::Number(res.t_eff as f64));
    m.insert("dynamic".to_string(), JsonValue::Bool(res.dynamic));
    m.insert(
        "linear_params".to_string(),
        JsonValue::Array(res.linear_params.iter().map(coef_to_json).collect()),
    );
    m.insert(
        "beta".to_string(),
        JsonValue::Array(res.beta.iter().copied().map(JsonValue::Number).collect()),
    );
    m.insert(
        "theta_wx".to_string(),
        JsonValue::Array(
            res.theta_wx
                .iter()
                .copied()
                .map(JsonValue::Number)
                .collect(),
        ),
    );
    if let Some(t) = res.tau {
        m.insert("tau".to_string(), JsonValue::Number(t));
    }
    if let Some(e) = res.eta {
        m.insert("eta".to_string(), JsonValue::Number(e));
    }
    if let Some(ref r) = res.rho {
        m.insert("rho".to_string(), coef_to_json(r));
    }
    if let Some(ref l) = res.lambda {
        m.insert("lambda".to_string(), coef_to_json(l));
    }
    m.insert("sigma2".to_string(), JsonValue::Number(res.sigma2));
    if let Some(sm) = res.sigma_mu2 {
        m.insert("sigma_mu2".to_string(), JsonValue::Number(sm));
    }
    if let Some(ph) = res.re_phi {
        m.insert("re_phi".to_string(), JsonValue::Number(ph));
    }
    m.insert(
        "log_likelihood".to_string(),
        JsonValue::Number(res.log_likelihood),
    );
    m.insert("aic".to_string(), JsonValue::Number(res.aic));
    m.insert("bic".to_string(), JsonValue::Number(res.bic));
    m.insert(
        "stability_bounds".to_string(),
        JsonValue::Array(vec![
            JsonValue::Number(res.stability_w1.rho_min),
            JsonValue::Number(res.stability_w1.rho_max),
        ]),
    );
    if let Some(imp) = impact {
        m.insert("impact".to_string(), impact_to_json(imp));
    }
    if let Some(h) = hausman {
        m.insert("hausman".to_string(), hausman_to_json(h));
    }
    JsonValue::Object(m)
}

fn gs2sls_to_json(res: &Gs2slsResult, impact: Option<&ImpactReport>) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("n_units".to_string(), JsonValue::Number(res.n_units as f64));
    m.insert("t_eff".to_string(), JsonValue::Number(res.t_eff as f64));
    m.insert(
        "n_instruments".to_string(),
        JsonValue::Number(res.n_instruments as f64),
    );
    m.insert(
        "linear_params".to_string(),
        JsonValue::Array(res.linear_params.iter().map(coef_to_json).collect()),
    );
    m.insert(
        "beta".to_string(),
        JsonValue::Array(res.beta.iter().copied().map(JsonValue::Number).collect()),
    );
    m.insert(
        "endog_betas".to_string(),
        JsonValue::Array(
            res.endog_betas
                .iter()
                .copied()
                .map(JsonValue::Number)
                .collect(),
        ),
    );
    if let Some(ref r) = res.rho {
        m.insert("rho".to_string(), coef_to_json(r));
    }
    if let Some(ref l) = res.lambda {
        m.insert("lambda".to_string(), coef_to_json(l));
    }
    m.insert("sigma2".to_string(), JsonValue::Number(res.sigma2));
    m.insert(
        "first_stage_f_min".to_string(),
        JsonValue::Number(res.first_stage_f_min),
    );
    if let Some(imp) = impact {
        m.insert("impact".to_string(), impact_to_json(imp));
    }
    JsonValue::Object(m)
}
