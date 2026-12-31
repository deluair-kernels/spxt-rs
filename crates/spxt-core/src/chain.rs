//! Concentrated individual FE SAR for a row-normalized path, one covariate.
use crate::{Result, SpxtError};

/// Point estimates from the within likelihood.
#[derive(Debug, Clone, Copy)]
pub struct ChainFit {
    /// Slope on the covariate.
    pub beta: f64,
    /// Coefficient on contemporaneous neighboring outcomes.
    pub rho: f64,
    /// Innovation variance after removal of unit effects.
    pub sigma2: f64,
}

// Eight independent reductions avoid a serial dependency across dates.
fn means(x: &[f64], y: &[f64]) -> (f64, f64) {
    let (xb, xt) = x.as_chunks::<8>();
    let (yb, yt) = y.as_chunks::<8>();
    let mut xs = [0.; 8];
    let mut ys = [0.; 8];
    for (xx, yy) in xb.iter().zip(yb) {
        for j in 0..8 {
            xs[j] += xx[j];
            ys[j] += yy[j];
        }
    }
    let t = x.len() as f64;
    (
        (xs.iter().sum::<f64>() + xt.iter().sum::<f64>()) / t,
        (ys.iter().sum::<f64>() + yt.iter().sum::<f64>()) / t,
    )
}

/// Estimate y = rho Wy + x beta + unit effects + error. Inputs are balanced,
/// unit-major, ordered along a chain. Endpoints have just one neighbor.
pub fn chain_fe_sar(n: usize, y: &[f64], x: &[f64]) -> Result<ChainFit> {
    if n < 2 || y.len() != x.len() || !y.len().is_multiple_of(n) || y.len() / n < 2 {
        return Err(SpxtError::InvalidInput(
            "expected equal N by T arrays with N,T >= 2".into(),
        ));
    }
    let t = y.len() / n;
    let mut sums = [0.; 6];
    let (mut mx, mut my) = means(&x[..t], &y[..t]);
    let mut prev = 0.;
    for i in 0..n {
        let left = if i == 0 { 1 } else { i - 1 };
        let right = if i + 1 == n { i - 1 } else { i + 1 };
        let a = &x[i * t..(i + 1) * t];
        let b = &y[i * t..(i + 1) * t];
        let l = &y[left * t..(left + 1) * t];
        let r = &y[right * t..(right + 1) * t];
        let (next_x, next) = if i + 1 < n {
            means(&x[(i + 1) * t..(i + 2) * t], r)
        } else {
            (0., prev)
        };
        let mw = if i == 0 { next } else { (prev + next) * 0.5 };

        let mut acc = [[0_f64; 4]; 6];
        let end = t / 4 * 4;
        let (ab, _) = a.as_chunks::<4>();
        let (bb, _) = b.as_chunks::<4>();
        let (lb, _) = l.as_chunks::<4>();
        let (rb, _) = r.as_chunks::<4>();
        for (((ax, by), ly), ry) in ab.iter().zip(bb).zip(lb).zip(rb) {
            let u = ax.map(|v| v - mx);
            let v = by.map(|v| v - my);
            let w: [f64; 4] = std::array::from_fn(|j| (ly[j] + ry[j]).mul_add(0.5, -mw));
            for (dst, (lhs, rhs)) in
                acc.iter_mut()
                    .zip([(&u, &u), (&u, &v), (&u, &w), (&v, &v), (&v, &w), (&w, &w)])
            {
                for k in 0..4 {
                    dst[k] = lhs[k].mul_add(rhs[k], dst[k]);
                }
            }
        }
        for (s, lanes) in sums.iter_mut().zip(acc) {
            *s += lanes.iter().sum::<f64>();
        }
        for h in end..t {
            let u = a[h] - mx;
            let v = b[h] - my;
            let w = (l[h] + r[h]) * 0.5 - mw;
            for (s, value) in sums
                .iter_mut()
                .zip([u * u, u * v, u * w, v * v, v * w, w * w])
            {
                *s += value;
            }
        }
        prev = my;
        my = next;
        mx = next_x;
    }
    let [xx, xy, xw, yy, yw, ww] = sums;
    let (a, b, c) = (yy - xy * xy / xx, yw - xy * xw / xx, ww - xw * xw / xx);
    if !sums.iter().all(|v| v.is_finite())
        || xx <= 0.
        || !(a > 0. && c > 0. && a * c - b * b > 64. * f64::EPSILON * a * c)
    {
        return Err(SpxtError::SingularMatrix(
            "nonfinite or degenerate within moments".into(),
        ));
    }
    // Random walk on a path has cosine eigenmodes. The common T-1
    // multiplier cancels from the profile likelihood score.
    // Pair opposite eigenvalues before evaluating the score.
    let ev: Vec<_> = (0..n / 2)
        .map(|j| {
            (std::f64::consts::PI * j as f64 / (n - 1) as f64)
                .cos()
                .powi(2)
        })
        .collect();
    let mut lo = -1.;
    let mut hi = 1.;
    for _ in 0..53 {
        let r = (lo + hi) * 0.5;
        let mut tr = [0.; 4];
        let (chunks, tail) = ev.as_chunks::<4>();
        for block in chunks {
            for j in 0..4 {
                tr[j] += block[j] / (1. - r * r * block[j]);
            }
        }
        let trace = 2.
            * r
            * (tr.iter().sum::<f64>() + tail.iter().map(|v| v / (1. - r * r * v)).sum::<f64>());
        if n as f64 * (b - r * c) > trace * (a - r * (2. * b - r * c)) {
            lo = r;
        } else {
            hi = r;
        }
    }
    let rho = (lo + hi) * 0.5;
    let sigma2 = (a - rho * (2. * b - rho * c)) / (n * (t - 1)) as f64;
    if rho.abs() >= 1. || !sigma2.is_finite() || sigma2 <= 0. {
        return Err(SpxtError::SingularMatrix(
            "degenerate SAR likelihood".into(),
        ));
    }
    Ok(ChainFit {
        beta: (xy - rho * xw) / xx,
        rho,
        sigma2,
    })
}

pub(crate) fn spectrum(n: usize) -> Vec<f64> {
    (0..n)
        .map(|j| (std::f64::consts::PI * j as f64 / (n - 1) as f64).cos())
        .collect()
}
