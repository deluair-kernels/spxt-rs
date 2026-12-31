//! Conditional IV sandwich estimators in orthonormal projected-design coordinates.
use crate::linalg::{mat_mul, mat_t_mat, mat_vec, symmetric_eigen, PivotQr, Rng64};
use crate::{Result, SpxtError};

/// Covariance for final linear and spatial lag coefficients, holding the
/// spatial error filter fixed. Clustering uses the original spatial units.
#[derive(Clone, Copy, Debug)]
pub enum IvVcov {
    /// Homoskedastic residual variance with residual degrees of freedom.
    Classical,
    /// Unscaled heteroskedastic sandwich.
    Hc0,
    /// Residual degrees of freedom correction.
    Hc1,
    /// Divide squared residuals by one minus projected leverage.
    Hc2,
    /// Divide residuals by one minus projected leverage.
    Hc3,
    /// Unit clusters with G/(G-1) and (N-1)/(N-p) corrections.
    Crv1,
    /// Unit clusters with inverse square root block adjustment.
    Crv2,
    /// Unit clusters with inverse block adjustment and (G-1)/G scaling.
    Crv3,
    /// Bartlett HAC on summed period scores, with given maximum lag.
    Hac(usize),
    /// Rademacher unit wild score bootstrap, given draw count and seed.
    Wild(usize, u64),
}

fn outer(m: &mut [f64], a: &[f64], b: &[f64], scale: f64) {
    for (row, &x) in m.chunks_exact_mut(a.len()).zip(a) {
        for (v, &y) in row.iter_mut().zip(b) {
            *v += scale * x * y;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn covariance(
    n: usize,
    df: usize,
    p: usize,
    q: usize,
    z: &[f64],
    h: &[f64],
    e: &[f64],
    kind: IvVcov,
) -> Result<(Vec<f64>, f64)> {
    let rows = e.len();
    let periods = rows / n;
    let sigma2 = e.iter().map(|u| u * u).sum::<f64>() / (df - p) as f64;
    let hz = mat_t_mat(rows, q, p, h, z);
    let qr = PivotQr::factor(q, p, &hz);
    let inv = qr.inverse_factor()?;
    let u = mat_mul(rows, q, p, h, &qr.basis(q));
    let mut meat = vec![0.; p * p];
    let singular = || SpxtError::SingularMatrix("projected leverage too close to one".into());
    match kind {
        IvVcov::Classical => {
            for i in 0..p {
                meat[i * p + i] = sigma2;
            }
        }
        IvVcov::Hc0 | IvVcov::Hc1 | IvVcov::Hc2 | IvVcov::Hc3 => {
            for (v, err) in u.chunks_exact(p).zip(e) {
                let d = 1. - v.iter().map(|a| a * a).sum::<f64>();
                if matches!(kind, IvVcov::Hc2 | IvVcov::Hc3) && d <= 1e-12 {
                    return Err(singular());
                }
                let factor = match kind {
                    IvVcov::Hc1 => df as f64 / (df - p) as f64,
                    IvVcov::Hc2 => 1. / d,
                    IvVcov::Hc3 => 1. / (d * d),
                    _ => 1.,
                };
                outer(&mut meat, v, v, err * err * factor);
            }
        }
        IvVcov::Hac(lag) => {
            if lag >= periods {
                return Err(SpxtError::InvalidInput(
                    "HAC lag must be below effective period count".into(),
                ));
            }
            let mut scores = vec![0.; periods * p];
            for (i, (v, err)) in u.chunks_exact(p).zip(e).enumerate() {
                for j in 0..p {
                    scores[(i / n) * p + j] += v[j] * err;
                }
            }
            for (i, v) in scores.chunks_exact(p).enumerate() {
                outer(&mut meat, v, v, 1.);
                for l in 1..=lag.min(i) {
                    let w = 1. - l as f64 / (lag + 1) as f64;
                    let prev = &scores[(i - l) * p..(i - l + 1) * p];
                    outer(&mut meat, v, prev, w);
                    outer(&mut meat, prev, v, w);
                }
            }
        }
        IvVcov::Crv1 | IvVcov::Crv2 | IvVcov::Crv3 | IvVcov::Wild(..) => {
            let mut scores = vec![0.; n * p];
            for (i, (v, err)) in u.chunks_exact(p).zip(e).enumerate() {
                for j in 0..p {
                    scores[(i % n) * p + j] += v[j] * err;
                }
            }
            let g = n as f64;
            match kind {
                IvVcov::Wild(draws, seed) => {
                    if draws < 2 {
                        return Err(SpxtError::InvalidInput(
                            "wild bootstrap needs at least two draws".into(),
                        ));
                    }
                    let mut rng = Rng64::from_seed(seed);
                    let mut avg = vec![0.; p];
                    let mut draw = vec![0.; p];
                    for _ in 0..draws {
                        draw.fill(0.);
                        for score in scores.chunks_exact(p) {
                            let sign = rng.next_rademacher();
                            for j in 0..p {
                                draw[j] += sign * score[j];
                            }
                        }
                        for j in 0..p {
                            avg[j] += draw[j] / draws as f64;
                        }
                        outer(&mut meat, &draw, &draw, 1. / (draws - 1) as f64);
                    }
                    outer(&mut meat, &avg, &avg, -(draws as f64) / (draws - 1) as f64);
                }
                IvVcov::Crv1 => {
                    let scale = g / (g - 1.) * (df - 1) as f64 / (df - p) as f64;
                    for v in scores.chunks_exact(p) {
                        outer(&mut meat, v, v, scale);
                    }
                }
                _ => {
                    // U_g' f(U_g U_g') = f(U_g' U_g) U_g'. Work in p dimensions.
                    let mut block = vec![0.; p * p];
                    for (i, v) in scores.chunks_exact(p).enumerate() {
                        block.fill(0.);
                        for row in u.chunks_exact(p).skip(i).step_by(n) {
                            outer(&mut block, row, row, 1.);
                        }
                        let (eig, basis) = symmetric_eigen(p, &block)?;
                        let mut rotated = mat_t_mat(p, p, 1, &basis, v);
                        let cr3 = matches!(kind, IvVcov::Crv3);
                        for (a, b) in rotated.iter_mut().zip(eig) {
                            if b >= 1. - 1e-12 {
                                return Err(singular());
                            }
                            *a /= if cr3 { 1. - b } else { (1. - b).sqrt() };
                        }
                        let adj = mat_vec(p, p, &basis, &rotated);
                        outer(&mut meat, &adj, &adj, if cr3 { (g - 1.) / g } else { 1. });
                    }
                }
            }
        }
    }
    let tmp = mat_mul(p, p, p, &inv, &meat);
    let mut vcov = vec![0.; p * p];
    for (i, a) in tmp.chunks_exact(p).enumerate() {
        for (j, b) in inv.chunks_exact(p).enumerate() {
            vcov[i * p + j] = a.iter().zip(b).map(|(x, y)| x * y).sum();
        }
    }
    Ok((vcov, sigma2))
}
