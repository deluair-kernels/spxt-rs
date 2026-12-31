use std::fs;
use std::process::Command;

#[test]
fn cli_help_version_and_json_csv_workflows() {
    let bin = env!("CARGO_BIN_EXE_spxt");

    let out_help = Command::new(bin).arg("--help").output().expect("help");
    assert!(out_help.status.success());
    let help_str = String::from_utf8_lossy(&out_help.stdout);
    assert!(help_str.contains("spxtregress") && help_str.contains("spivregress"));

    let out_ver = Command::new(bin)
        .arg("--version")
        .output()
        .expect("version");
    assert!(out_ver.status.success());
    assert!(String::from_utf8_lossy(&out_ver.stdout).contains("spxt"));

    // Invalid subcommand returns non-zero exit code 2.
    let bad = Command::new(bin)
        .args(["badcmd", "--input", "nonexistent.json"])
        .output()
        .expect("bad");
    assert!(!bad.status.success());

    // Logdet JSON workflow
    let tmp = std::env::temp_dir().join(format!("spxt_cli_test_{}", std::process::id()));
    fs::create_dir_all(&tmp).expect("mkdir");
    let ld_path = tmp.join("logdet.json");
    fs::write(
        &ld_path,
        r#"{"w":{"kind":"rook_grid","grid_rows":5,"grid_cols":5,"normalization":"row"},"rho":0.4}"#,
    )
    .expect("write logdet");
    let out_ld = Command::new(bin)
        .args([
            "logdet",
            "--input",
            ld_path.to_str().expect("p"),
            "--pretty",
        ])
        .output()
        .expect("run logdet");
    assert!(
        out_ld.status.success(),
        "{:?}",
        String::from_utf8_lossy(&out_ld.stderr)
    );
    let ld_str = String::from_utf8_lossy(&out_ld.stdout);
    assert!(ld_str.contains("sparse_lu") && ld_str.contains("chebyshev"));

    // CSV workflow for xsmle / spxtregress + spivregress
    let panel_csv = tmp.join("panel.csv");
    let mut csv_lines = vec!["id,time,y,x1,endog1,z1".to_string()];
    // 9 units (3x3 grid), 4 periods
    for t in 1..=4 {
        for i in 0..9 {
            let x1 = ((i as f64) * 0.3 + (t as f64) * 0.7).sin();
            let z1 = ((i as f64) * 0.5 - (t as f64) * 0.4).cos();
            let e1 = 0.8 * z1 + 0.2 * x1 + 0.1 * (i as f64) * 0.1;
            let y = 1.2 * x1 + 0.9 * e1 + 0.1 * (t as f64) + 0.05 * (i as f64);
            csv_lines.push(format!("{i},{t},{y:.8},{x1:.8},{e1:.8},{z1:.8}"));
        }
    }
    fs::write(&panel_csv, csv_lines.join("\n")).expect("write csv");

    let w_json = tmp.join("w.json");
    fs::write(
        &w_json,
        r#"{"kind":"rook_grid","grid_rows":3,"grid_cols":3,"normalization":"row"}"#,
    )
    .expect("write w");

    let out_xsmle = Command::new(bin)
        .args([
            "xsmle",
            "--csv",
            panel_csv.to_str().expect("p"),
            "--w",
            w_json.to_str().expect("w"),
            "--x",
            "x1",
            "--model",
            "sdm",
            "--effect",
            "ind",
            "--impact",
            "--hausman",
        ])
        .output()
        .expect("run xsmle");
    assert!(
        out_xsmle.status.success(),
        "{}",
        String::from_utf8_lossy(&out_xsmle.stderr)
    );
    let xsmle_str = String::from_utf8_lossy(&out_xsmle.stdout);
    assert!(
        xsmle_str.contains("\"impact\"") && xsmle_str.contains("\"hausman\""),
        "{xsmle_str}"
    );

    let out_iv = Command::new(bin)
        .args([
            "spivregress",
            "--csv",
            panel_csv.to_str().expect("p"),
            "--w1",
            w_json.to_str().expect("w"),
            "--x",
            "x1",
            "--endog",
            "endog1",
            "--iv",
            "z1",
            "--model",
            "sac",
            "--effect",
            "pooled",
            "--impact",
        ])
        .output()
        .expect("run spivregress");
    assert!(
        out_iv.status.success(),
        "{}",
        String::from_utf8_lossy(&out_iv.stderr)
    );
    let iv_str = String::from_utf8_lossy(&out_iv.stdout);
    assert!(
        iv_str.contains("endog1") && iv_str.contains("\"impact\""),
        "{iv_str}"
    );

    // Partial JSON IV specs in spivregress:
    // (a) k_ext only (external IVs for W y, no k_endog) must succeed.
    let n = 9usize;
    let mut y_cs = Vec::with_capacity(n);
    let mut x_cs = Vec::with_capacity(n);
    let mut z_cs = Vec::with_capacity(n);
    for i in 0..n {
        let x1 = ((i as f64) * 0.4).sin();
        let z1 = ((i as f64) * 0.7).cos();
        x_cs.push(x1);
        z_cs.push(z1);
        y_cs.push(0.5 + 1.2 * x1 + 0.3 * z1 + 0.05 * (i as f64));
    }
    let fmt_vec = |v: &[f64]| -> String {
        v.iter()
            .map(|x| format!("{x:.8}"))
            .collect::<Vec<_>>()
            .join(",")
    };
    let ext_only_json = tmp.join("ext_only.json");
    fs::write(
        &ext_only_json,
        format!(
            "{{\"n_units\":{n},\"n_periods\":1,\"k_vars\":1,\"y_period_major\":[{}],\"x_period_major\":[{}],\"w1\":{{\"kind\":\"rook_grid\",\"grid_rows\":3,\"grid_cols\":3,\"normalization\":\"row\"}},\"k_ext\":1,\"ext_iv_period_major\":[{}]}}",
            fmt_vec(&y_cs),
            fmt_vec(&x_cs),
            fmt_vec(&z_cs),
        ),
    )
    .expect("write ext_only");
    let out_ext_only = Command::new(bin)
        .args([
            "spivregress",
            "--input",
            ext_only_json.to_str().expect("p"),
            "--model",
            "sar",
            "--effect",
            "pooled",
        ])
        .output()
        .expect("run ext_only");
    assert!(
        out_ext_only.status.success(),
        "{}",
        String::from_utf8_lossy(&out_ext_only.stderr)
    );

    // (b) k_endog only (missing k_ext) must fail order condition explicitly.
    let endog_only_json = tmp.join("endog_only.json");
    fs::write(
        &endog_only_json,
        format!(
            "{{\"n_units\":{n},\"n_periods\":1,\"k_vars\":1,\"y_period_major\":[{}],\"x_period_major\":[{}],\"w1\":{{\"kind\":\"rook_grid\",\"grid_rows\":3,\"grid_cols\":3,\"normalization\":\"row\"}},\"k_endog\":1,\"endog_period_major\":[{}]}}",
            fmt_vec(&y_cs),
            fmt_vec(&x_cs),
            fmt_vec(&z_cs),
        ),
    )
    .expect("write endog_only");
    let out_endog_only = Command::new(bin)
        .args([
            "spivregress",
            "--input",
            endog_only_json.to_str().expect("p"),
            "--model",
            "sar",
            "--effect",
            "pooled",
        ])
        .output()
        .expect("run endog_only");
    assert!(!out_endog_only.status.success());
    let err_endog = String::from_utf8_lossy(&out_endog_only.stderr);
    assert!(
        err_endog.contains("order condition"),
        "expected order condition error, got: {err_endog}"
    );

    // (c) Malformed JSON, jagged CSV, and non-numeric CSV must fail cleanly with non-zero status.
    let bad_json = tmp.join("bad.json");
    fs::write(&bad_json, r#"{"w": {"kind": "rook_grid", }"#).expect("write bad json");
    let out_bad_json = Command::new(bin)
        .args(["logdet", "--input", bad_json.to_str().expect("p")])
        .output()
        .expect("run bad json");
    assert!(!out_bad_json.status.success());

    let jagged_csv = tmp.join("jagged.csv");
    fs::write(&jagged_csv, "id,time,y,x1\n0,1,1.0,2.0\n1,1,3.0\n").expect("write jagged");
    let out_jagged = Command::new(bin)
        .args([
            "spxtregress",
            "--csv",
            jagged_csv.to_str().expect("p"),
            "--w",
            w_json.to_str().expect("w"),
            "--x",
            "x1",
        ])
        .output()
        .expect("run jagged");
    assert!(!out_jagged.status.success());

    let nonnum_csv = tmp.join("nonnum.csv");
    fs::write(&nonnum_csv, "id,time,y,x1\n0,1,abc,2.0\n1,1,3.0,4.0\n").expect("write nonnum");
    let out_nonnum = Command::new(bin)
        .args([
            "spxtregress",
            "--csv",
            nonnum_csv.to_str().expect("p"),
            "--w",
            w_json.to_str().expect("w"),
            "--x",
            "x1",
        ])
        .output()
        .expect("run nonnum");
    assert!(!out_nonnum.status.success());

    let _ = fs::remove_dir_all(&tmp);
}
