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

    let _ = fs::remove_dir_all(&tmp);
}
