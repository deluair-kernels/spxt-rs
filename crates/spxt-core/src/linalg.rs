//! Dense linear algebra, probability distributions, PRNG, and numerical optimizers.

use crate::error::{Result, SpxtError};

/// Solves `A x = b` for dense `n x n` row-major `a` via Gaussian elimination with partial pivoting.
pub fn solve_dense(n: usize, a_in: &[f64], b_in: &[f64]) -> Result<Vec<f64>> {
    if a_in.len() != n * n {
        return Err(SpxtError::DimensionMismatch {
            expected: n * n,
            got: a_in.len(),
            context: "solve_dense matrix".to_string(),
        });
    }
    if b_in.len() != n {
        return Err(SpxtError::DimensionMismatch {
            expected: n,
            got: b_in.len(),
            context: "solve_dense rhs".to_string(),
        });
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for &v in &b {
        if !v.is_finite() {
            return Err(SpxtError::InvalidInput("non-finite rhs entry".to_string()));
        }
    }
    let mut max_norm = 0.0_f64;
    for &v in &a {
        if !v.is_finite() {
            return Err(SpxtError::InvalidInput(
                "non-finite matrix entry".to_string(),
            ));
        }
        max_norm = max_norm.max(v.abs());
    }
    let tol = 1e-13 * max_norm.max(1.0);

    for k in 0..n {
        let mut piv_row = k;
        let mut piv_val = a[k * n + k].abs();
        for i in (k + 1)..n {
            let v = a[i * n + k].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = i;
            }
        }
        if !piv_val.is_finite() || piv_val <= tol {
            return Err(SpxtError::SingularMatrix(format!(
                "zero pivot at column {k} (|piv|={piv_val:.3e})"
            )));
        }
        if piv_row != k {
            for j in k..n {
                a.swap(k * n + j, piv_row * n + j);
            }
            b.swap(k, piv_row);
        }
        let diag = a[k * n + k];
        for i in (k + 1)..n {
            let factor = a[i * n + k] / diag;
            if factor == 0.0 {
                continue;
            }
            a[i * n + k] = 0.0;
            for j in (k + 1)..n {
                a[i * n + j] -= factor * a[k * n + j];
            }
            b[i] -= factor * b[k];
        }
    }

    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i * n + j] * x[j];
        }
        x[i] = sum / a[i * n + i];
    }
    Ok(x)
}

/// Solves `A X = B` for dense `n x n` `a` and `n x m` row-major `b`.
pub fn solve_dense_multi(n: usize, m: usize, a_in: &[f64], b_in: &[f64]) -> Result<Vec<f64>> {
    if a_in.len() != n * n {
        return Err(SpxtError::DimensionMismatch {
            expected: n * n,
            got: a_in.len(),
            context: "solve_dense_multi matrix".to_string(),
        });
    }
    if b_in.len() != n * m {
        return Err(SpxtError::DimensionMismatch {
            expected: n * m,
            got: b_in.len(),
            context: "solve_dense_multi rhs".to_string(),
        });
    }
    if n == 0 || m == 0 {
        return Ok(vec![0.0; n * m]);
    }
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for &v in &b {
        if !v.is_finite() {
            return Err(SpxtError::InvalidInput("non-finite rhs entry".to_string()));
        }
    }
    let mut max_norm = 0.0_f64;
    for &v in &a {
        if !v.is_finite() {
            return Err(SpxtError::InvalidInput(
                "non-finite matrix entry".to_string(),
            ));
        }
        max_norm = max_norm.max(v.abs());
    }
    let tol = 1e-13 * max_norm.max(1.0);

    for k in 0..n {
        let mut piv_row = k;
        let mut piv_val = a[k * n + k].abs();
        for i in (k + 1)..n {
            let v = a[i * n + k].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = i;
            }
        }
        if !piv_val.is_finite() || piv_val <= tol {
            return Err(SpxtError::SingularMatrix(format!(
                "zero pivot at column {k} (|piv|={piv_val:.3e})"
            )));
        }
        if piv_row != k {
            for j in k..n {
                a.swap(k * n + j, piv_row * n + j);
            }
            for c in 0..m {
                b.swap(k * m + c, piv_row * m + c);
            }
        }
        let diag = a[k * n + k];
        for i in (k + 1)..n {
            let factor = a[i * n + k] / diag;
            if factor == 0.0 {
                continue;
            }
            a[i * n + k] = 0.0;
            for j in (k + 1)..n {
                a[i * n + j] -= factor * a[k * n + j];
            }
            for c in 0..m {
                b[i * m + c] -= factor * b[k * m + c];
            }
        }
    }

    let mut x = vec![0.0_f64; n * m];
    for i in (0..n).rev() {
        let diag = a[i * n + i];
        for c in 0..m {
            let mut sum = b[i * m + c];
            for j in (i + 1)..n {
                sum -= a[i * n + j] * x[j * m + c];
            }
            x[i * m + c] = sum / diag;
        }
    }
    Ok(x)
}

/// Inverts a dense `n x n` matrix.
pub fn invert_dense(n: usize, a_in: &[f64]) -> Result<Vec<f64>> {
    let mut eye = vec![0.0_f64; n * n];
    for i in 0..n {
        eye[i * n + i] = 1.0;
    }
    solve_dense_multi(n, n, a_in, &eye)
}

/// Computes `(X^T X)` (`k x k`) and `(X^T y)` (`k`) for row-major `X` (`n x k`).
pub fn cross_products(n: usize, k: usize, x: &[f64], y: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    if x.len() != n * k {
        return Err(SpxtError::DimensionMismatch {
            expected: n * k,
            got: x.len(),
            context: "cross_products X".to_string(),
        });
    }
    if y.len() != n {
        return Err(SpxtError::DimensionMismatch {
            expected: n,
            got: y.len(),
            context: "cross_products y".to_string(),
        });
    }
    let mut xtx = vec![0.0_f64; k * k];
    let mut xty = vec![0.0_f64; k];
    for i in 0..n {
        let row = &x[i * k..(i + 1) * k];
        let yi = y[i];
        for a in 0..k {
            let xa = row[a];
            xty[a] += xa * yi;
            for b in a..k {
                xtx[a * k + b] += xa * row[b];
            }
        }
    }
    for a in 0..k {
        for b in 0..a {
            xtx[a * k + b] = xtx[b * k + a];
        }
    }
    Ok((xtx, xty))
}

/// Computes dense matrix multiplication `C = A^T B` where `A` is `n x k1` and `B` is `n x k2`.
pub fn mat_t_mat(n: usize, k1: usize, k2: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; k1 * k2];
    for i in 0..n {
        let ra = &a[i * k1..(i + 1) * k1];
        let rb = &b[i * k2..(i + 1) * k2];
        for p in 0..k1 {
            let vap = ra[p];
            if vap == 0.0 {
                continue;
            }
            for q in 0..k2 {
                out[p * k2 + q] += vap * rb[q];
            }
        }
    }
    out
}

/// Computes `C = A B` where `A` is `r x m` and `B` is `m x c`.
pub fn mat_mul(r: usize, m: usize, c: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; r * c];
    for i in 0..r {
        for k in 0..m {
            let aik = a[i * m + k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..c {
                out[i * c + j] += aik * b[k * c + j];
            }
        }
    }
    out
}

/// Computes `y = A x` for `r x c` row-major `A` and length-`c` `x`.
pub fn mat_vec(r: usize, c: usize, a: &[f64], x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; r];
    for i in 0..r {
        let row = &a[i * c..(i + 1) * c];
        let mut s = 0.0;
        for j in 0..c {
            s += row[j] * x[j];
        }
        out[i] = s;
    }
    out
}

// Reorthogonalized, column-pivoted MGS on equilibrated columns. Q columns
// are contiguous. R is stored in original column order until backsolve.
pub(crate) struct PivotQr {
    pub(crate) order: Vec<usize>,
    pub(crate) q: Vec<Vec<f64>>,
    r: Vec<f64>,
    scale: Vec<f64>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl PivotQr {
    pub(crate) fn factor(n: usize, p: usize, x: &[f64]) -> Self {
        let mut cols: Vec<Vec<_>> = (0..p)
            .map(|j| (0..n).map(|i| x[i * p + j]).collect())
            .collect();
        let mut scale = Vec::with_capacity(p);
        for col in &mut cols {
            let max = col.iter().map(|v| v.abs()).fold(0., f64::max);
            if max > 0. {
                for v in col.iter_mut() {
                    *v /= max;
                }
            }
            let norm = dot(col, col).sqrt();
            scale.push(max * norm);
            if norm > 0. {
                for v in col {
                    *v /= norm;
                }
            }
        }
        let mut order: Vec<_> = (0..p).collect();
        let mut q = Vec::with_capacity(p);
        let mut r = vec![0.; p * p];
        let tol = f64::EPSILON * n.max(p) as f64;
        for j in 0..p.min(n) {
            let mut pivot = j;
            let mut norm2 = 0.;
            for (i, &idx) in order.iter().enumerate().skip(j) {
                let d = dot(&cols[idx], &cols[idx]);
                if d > norm2 {
                    pivot = i;
                    norm2 = d;
                }
            }
            let norm = norm2.sqrt();
            if norm <= tol {
                break;
            }
            order.swap(j, pivot);
            let idx = order[j];
            let mut v = std::mem::take(&mut cols[idx]);
            for vi in &mut v {
                *vi /= norm;
            }
            r[j * p + idx] = norm;
            for &col in &order[j + 1..] {
                let u = &mut cols[col];
                for _ in 0..2 {
                    let proj = dot(&v, u);
                    r[j * p + col] += proj;
                    for (ui, vi) in u.iter_mut().zip(&v) {
                        *ui -= proj * vi;
                    }
                }
            }
            q.push(v);
        }
        order.truncate(q.len());
        Self { order, q, r, scale }
    }

    pub(crate) fn basis(&self, n: usize) -> Vec<f64> {
        let rank = self.q.len();
        let mut out = vec![0.; n * rank];
        for (j, col) in self.q.iter().enumerate() {
            for (i, &v) in col.iter().enumerate() {
                out[i * rank + j] = v;
            }
        }
        out
    }

    // X = Q R P' D, return D^-1 P R^-1 so X times this matrix equals Q.
    pub(crate) fn inverse_factor(&self) -> Result<Vec<f64>> {
        let p = self.scale.len();
        if self.order.len() != p {
            return Err(SpxtError::SingularMatrix(format!(
                "pivoted QR rank {} of {p}, retained zero-based columns {:?}",
                self.order.len(),
                self.order
            )));
        }
        let mut out = vec![0.; p * p];
        for i in (0..p).rev() {
            let idx = self.order[i];
            for j in i..p {
                let mut v = f64::from(i == j);
                for &col in &self.order[i + 1..] {
                    v -= self.r[i * p + col] * out[col * p + j];
                }
                out[idx * p + j] = v / self.r[i * p + idx];
            }
        }
        for (i, row) in out.chunks_mut(p.max(1)).enumerate() {
            for v in row {
                *v /= self.scale[i];
            }
        }
        Ok(out)
    }
}

/// Computes OLS coefficients, residuals and inverse Gram matrix by pivoted QR.
pub fn ols_solve(
    n: usize,
    k: usize,
    x: &[f64],
    y: &[f64],
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    if n.checked_mul(k) != Some(x.len())
        || y.len() != n
        || !x.iter().chain(y).all(|v| v.is_finite())
    {
        return Err(SpxtError::InvalidInput(
            "invalid OLS dimensions or nonfinite inputs".into(),
        ));
    }
    if k == 0 {
        return Ok((Vec::new(), y.to_vec(), Vec::new()));
    }
    let qr = PivotQr::factor(n, k, x);
    let inv = qr.inverse_factor()?;
    let qty: Vec<_> = qr.q.iter().map(|v| dot(v, y)).collect();
    let beta = mat_vec(k, k, &inv, &qty);
    let mut resid = y.to_vec();
    for (q, b) in qr.q.iter().zip(qty) {
        for (e, v) in resid.iter_mut().zip(q) {
            *e -= b * v;
        }
    }
    let mut gram = vec![0.; k * k];
    for (i, row) in inv.chunks_exact(k).enumerate() {
        for (j, col) in inv.chunks_exact(k).enumerate() {
            gram[i * k + j] = dot(row, col);
        }
    }
    Ok((beta, resid, gram))
}

/// Returns independent column indices in pivot order and the corresponding original columns.
pub fn select_full_rank_columns(n: usize, p: usize, mat: &[f64]) -> (Vec<usize>, Vec<f64>) {
    let order = PivotQr::factor(n, p, mat).order;
    let mut out = Vec::with_capacity(n * order.len());
    for i in 0..n {
        for &j in &order {
            out.push(mat[i * p + j]);
        }
    }
    (order, out)
}

/// Computes symmetric eigendecomposition `A = V diag(lambda) V^T` via cyclic Jacobi rotations.
/// Returns `(eigenvalues, eigenvectors_row_major)` sorted descending by eigenvalue.
pub fn symmetric_eigen(n: usize, a_in: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    if a_in.len() != n * n {
        return Err(SpxtError::DimensionMismatch {
            expected: n * n,
            got: a_in.len(),
            context: "symmetric_eigen".to_string(),
        });
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut a = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = 0.5 * (a_in[i * n + j] + a_in[j * n + i]);
        }
    }
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    let max_sweeps = 60;
    for _ in 0..max_sweeps {
        let mut off_max = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                off_max = off_max.max(a[p * n + q].abs());
            }
        }
        if off_max <= 1e-14 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() <= 1e-15 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * n + p];
                    let arq = a[r * n + q];
                    let np = c * arp - s * arq;
                    let nq = s * arp + c * arq;
                    a[r * n + p] = np;
                    a[p * n + r] = np;
                    a[r * n + q] = nq;
                    a[q * n + r] = nq;
                }
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (a[i * n + i], i)).collect();
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
    let mut evals = Vec::with_capacity(n);
    let mut evecs = vec![0.0_f64; n * n];
    for (new_j, &(val, old_j)) in pairs.iter().enumerate() {
        evals.push(val);
        for i in 0..n {
            evecs[i * n + new_j] = v[i * n + old_j];
        }
    }
    Ok((evals, evecs))
}

/// Computes a square-root factor `L` (`n x n`) such that `L L^T = Sigma` (clipped at 0 if slightly negative PSD).
pub fn psd_sqrt_factor(n: usize, sigma: &[f64]) -> Result<Vec<f64>> {
    if sigma.len() != n * n {
        return Err(SpxtError::DimensionMismatch {
            expected: n * n,
            got: sigma.len(),
            context: "psd_sqrt_factor".to_string(),
        });
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    // Attempt Cholesky first; fall back to symmetric eigendecomposition for rank-deficient PSD matrices.
    let mut l = vec![0.0_f64; n * n];
    let mut chol_ok = true;
    'chol: for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.5 * (sigma[i * n + j] + sigma[j * n + i]);
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum < -1e-12 {
                    chol_ok = false;
                    break 'chol;
                }
                l[i * n + j] = sum.max(0.0).sqrt();
            } else {
                let d = l[j * n + j];
                if d <= 1e-14 {
                    if sum.abs() > 1e-10 {
                        chol_ok = false;
                        break 'chol;
                    }
                    l[i * n + j] = 0.0;
                } else {
                    l[i * n + j] = sum / d;
                }
            }
        }
    }
    if chol_ok {
        return Ok(l);
    }

    let (evals, evecs) = symmetric_eigen(n, sigma)?;
    let mut factor = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let s = evals[j].max(0.0).sqrt();
            factor[i * n + j] = evecs[i * n + j] * s;
        }
    }
    Ok(factor)
}

/// Deterministic fast 64-bit PRNG (`Xoshiro256++` seeded via `SplitMix64`).
#[derive(Debug, Clone)]
pub struct Rng64 {
    state: [u64; 4],
    spare: Option<f64>,
}

impl Rng64 {
    /// Creates a new PRNG from a 64-bit seed.
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next_sm = || {
            sm = sm.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Self {
            state: [next_sm(), next_sm(), next_sm(), next_sm()],
            spare: None,
        }
    }

    /// Returns a uniformly distributed `u64`.
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.state[0].wrapping_add(self.state[3]))
            .rotate_left(23)
            .wrapping_add(self.state[0]);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// Returns a uniform `f64` in `(0, 1)`.
    pub fn next_unit_open(&mut self) -> f64 {
        let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
        u.clamp(1e-16, 1.0 - 1e-16)
    }

    /// Returns a Rademacher draw (`-1.0` or `+1.0`).
    pub fn next_rademacher(&mut self) -> f64 {
        if (self.next_u64() & 1) == 0 {
            1.0
        } else {
            -1.0
        }
    }

    /// Returns an independent standard normal `N(0, 1)` draw via Box-Muller.
    pub fn next_normal(&mut self) -> f64 {
        if let Some(z) = self.spare.take() {
            return z;
        }
        let u1 = self.next_unit_open();
        let u2 = self.next_unit_open();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }
}

/// Complementary error function `erfc(x)` accurate to ~1e-15.
pub fn erfc_approx(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_sign_negative() { 2.0 } else { 0.0 };
    }
    if x < 0.0 {
        return 2.0 - erfc_approx(-x);
    }
    if x > 27.0 {
        return 0.0;
    }
    if x < 3.5 {
        // Power series for erf(x) = (2/sqrt(pi)) * sum_{k=0} (-1)^k x^{2k+1} / (k! (2k+1))
        let x2 = x * x;
        let mut term = x;
        let mut sum = x;
        for k in 1..200 {
            term *= -x2 / (k as f64);
            let add = term / (2 * k + 1) as f64;
            sum += add;
            if add.abs() <= 1e-16 * sum.abs().max(1e-30) {
                break;
            }
        }
        let erf = (2.0 / std::f64::consts::PI.sqrt()) * sum;
        (1.0 - erf).clamp(0.0, 1.0)
    } else {
        // Continued fraction for erfc(x) = exp(-x^2) / sqrt(pi) * (1 / (x + (1/2)/(x + 1/(x + ...))))
        let mut b = x;
        let mut c = 1.0e30;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..200 {
            let a = -0.5 * (i as f64);
            b = x;
            // Transform to standard lentz: a_i = i/2, b_i = x -> 1/(x + (1/2)/(x + (2/2)/(x + ...)))
            // Note standard form: x + (0.5)/(x + (1.0)/(x + (1.5)/(x + ...))) => a_i = +i/2
            let _ = a;
            let an = 0.5 * (i as f64);
            d = an * d + b;
            if d.abs() < 1e-30 {
                d = 1e-30;
            }
            c = b + an / c;
            if c.abs() < 1e-30 {
                c = 1e-30;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-15 {
                break;
            }
        }
        ((-x * x).exp() / std::f64::consts::PI.sqrt()) * h
    }
}

/// Standard normal CDF `Phi(z)`.
pub fn normal_cdf(z: f64) -> f64 {
    0.5 * erfc_approx(-z / std::f64::consts::SQRT_2)
}

/// Two-sided p-value from a standard normal z-statistic.
pub fn two_sided_p_normal(z: f64) -> f64 {
    if !z.is_finite() {
        return 0.0;
    }
    erfc_approx(z.abs() / std::f64::consts::SQRT_2).clamp(0.0, 1.0)
}

/// Lanczos approximation for `ln(Gamma(z))` (`z > 0`).
pub fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * std::f64::consts::TAU.ln() + (z + 0.5) * t.ln() - t + x.ln()
}

/// Survival function `P(chi^2_df >= x)` via regularized upper incomplete gamma `Q(df/2, x/2)`.
pub fn chi2_sf(x: f64, df: usize) -> f64 {
    if df == 0 || !x.is_finite() {
        return 1.0;
    }
    if x <= 0.0 {
        return 1.0;
    }
    let a = 0.5 * (df as f64);
    let z = 0.5 * x;
    let log_pref = a * z.ln() - z - ln_gamma(a);
    if z < a + 1.0 {
        let mut ap = a;
        let mut term = 1.0 / a;
        let mut sum = term;
        for _ in 0..1000 {
            ap += 1.0;
            term *= z / ap;
            sum += term;
            if term.abs() <= 1e-15 * sum.abs() {
                break;
            }
        }
        let p = (log_pref.exp() * sum).clamp(0.0, 1.0);
        (1.0 - p).clamp(0.0, 1.0)
    } else {
        let mut b = z + 1.0 - a;
        let mut c = 1.0e30;
        let mut d = 1.0 / b.max(1e-30);
        let mut h = d;
        for i in 1..1000 {
            let an = -(i as f64) * ((i as f64) - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < 1e-30 {
                d = 1e-30;
            }
            c = b + an / c;
            if c.abs() < 1e-30 {
                c = 1e-30;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-15 {
                break;
            }
        }
        (log_pref.exp() * h).clamp(0.0, 1.0)
    }
}

/// Brent's 1D minimization on `[lo, hi]`, returning `(x_min, f_min)`.
/// Evaluates a coarse initial scan of `scan_pts` to avoid getting trapped in local ripples.
pub fn brent_min_with_scan<F>(
    mut f: F,
    lo: f64,
    hi: f64,
    scan_pts: usize,
    tol: f64,
    max_iter: usize,
) -> Result<(f64, f64)>
where
    F: FnMut(f64) -> Result<f64>,
{
    if !(lo.is_finite() && hi.is_finite() && hi > lo) {
        return Err(SpxtError::InvalidInput(format!(
            "invalid optimization bracket [{lo}, {hi}]"
        )));
    }
    let m = scan_pts.max(5);
    let mut best_idx = 0usize;
    let mut xs = Vec::with_capacity(m);
    let mut fs = Vec::with_capacity(m);
    for i in 0..m {
        let frac = (i as f64) / ((m - 1) as f64);
        let x = lo + frac * (hi - lo);
        let val = f(x)?;
        if i == 0 || val < fs[best_idx] {
            best_idx = i;
        }
        xs.push(x);
        fs.push(val);
    }
    let sub_lo = if best_idx == 0 { lo } else { xs[best_idx - 1] };
    let sub_hi = if best_idx + 1 >= m {
        hi
    } else {
        xs[best_idx + 1]
    };
    brent_min_bracket(f, sub_lo, sub_hi, tol, max_iter)
}

/// Brent's 1D minimization on `[a_in, b_in]`.
pub fn brent_min_bracket<F>(
    mut f: F,
    a_in: f64,
    b_in: f64,
    tol: f64,
    max_iter: usize,
) -> Result<(f64, f64)>
where
    F: FnMut(f64) -> Result<f64>,
{
    let phi = 0.5 * (3.0 - 5.0_f64.sqrt());
    let mut a = a_in;
    let mut b = b_in;
    let mut x = a + phi * (b - a);
    let mut w = x;
    let mut v = x;
    let mut fx = f(x)?;
    let mut fw = fx;
    let mut fv = fx;
    let mut d = 0.0_f64;
    let mut e = 0.0_f64;

    for _ in 0..max_iter {
        let xm = 0.5 * (a + b);
        let tol1 = tol * x.abs() + 1e-12;
        let tol2 = 2.0 * tol1;
        if (x - xm).abs() <= tol2 - 0.5 * (b - a) {
            return Ok((x, fx));
        }

        let mut use_golden = true;
        if e.abs() > tol1 {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            } else {
                q = -q;
            }
            let etemp = e;
            e = d;
            if p.abs() < (0.5 * q * etemp).abs() && p > q * (a - x) && p < q * (b - x) {
                d = p / q;
                let u = x + d;
                if (u - a) < tol2 || (b - u) < tol2 {
                    d = if xm - x >= 0.0 { tol1 } else { -tol1 };
                }
                use_golden = false;
            }
        }
        if use_golden {
            e = if x >= xm { a - x } else { b - x };
            d = phi * e;
        }

        let u = if d.abs() >= tol1 {
            x + d
        } else if d >= 0.0 {
            x + tol1
        } else {
            x - tol1
        };
        let fu = f(u)?;
        if fu <= fx {
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || (w - x).abs() <= 1e-16 {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || (v - x).abs() <= 1e-16 || (v - w).abs() <= 1e-16 {
                v = u;
                fv = fu;
            }
        }
    }
    Ok((x, fx))
}

/// Box-constrained 2D alternating Brent + Nelder-Mead refinement on `[lo0, hi0] x [lo1, hi1]`.
pub fn minimize_2d_box<F>(
    mut f: F,
    bounds0: (f64, f64),
    bounds1: (f64, f64),
    init: (f64, f64),
    tol: f64,
) -> Result<(f64, f64, f64)>
where
    F: FnMut(f64, f64) -> Result<f64>,
{
    let (lo0, hi0) = bounds0;
    let (lo1, hi1) = bounds1;
    let mut x0 = init.0.clamp(lo0, hi0);
    let mut x1 = init.1.clamp(lo1, hi1);
    let mut best_f = f(x0, x1)?;

    // Coarse 5x5 multi-start check to find good basin.
    for i in 0..5 {
        let a = lo0 + (i as f64 + 0.5) / 5.0 * (hi0 - lo0);
        for j in 0..5 {
            let b = lo1 + (j as f64 + 0.5) / 5.0 * (hi1 - lo1);
            if let Ok(val) = f(a, b) {
                if val < best_f {
                    best_f = val;
                    x0 = a;
                    x1 = b;
                }
            }
        }
    }

    // Alternating coordinate Brent passes followed by Nelder-Mead polish.
    for iter in 0..16 {
        let prev0 = x0;
        let prev1 = x1;
        let span0 = if iter == 0 {
            0.35 * (hi0 - lo0)
        } else {
            0.1 * (hi0 - lo0) * 0.5_f64.powi(iter)
        }
        .max(1e-4 * (hi0 - lo0));
        let (nx0, _) = brent_min_bracket(
            |u| f(u, x1),
            (x0 - span0).max(lo0),
            (x0 + span0).min(hi0),
            tol,
            40,
        )?;
        x0 = nx0;

        let span1 = if iter == 0 {
            0.35 * (hi1 - lo1)
        } else {
            0.1 * (hi1 - lo1) * 0.5_f64.powi(iter)
        }
        .max(1e-4 * (hi1 - lo1));
        let (nx1, nf) = brent_min_bracket(
            |v| f(x0, v),
            (x1 - span1).max(lo1),
            (x1 + span1).min(hi1),
            tol,
            40,
        )?;
        x1 = nx1;
        best_f = nf;

        if (x0 - prev0).abs() <= tol && (x1 - prev1).abs() <= tol {
            break;
        }
    }

    // Small Nelder-Mead simplex polish for diagonal valleys.
    let d0 = (0.02 * (hi0 - lo0))
        .min(0.5 * (hi0 - x0))
        .min(0.5 * (x0 - lo0))
        .max(1e-6);
    let d1 = (0.02 * (hi1 - lo1))
        .min(0.5 * (hi1 - x1))
        .min(0.5 * (x1 - lo1))
        .max(1e-6);
    let mut simp = [
        (x0, x1, best_f),
        (
            (x0 + d0).clamp(lo0, hi0),
            x1,
            f((x0 + d0).clamp(lo0, hi0), x1)?,
        ),
        (
            x0,
            (x1 + d1).clamp(lo1, hi1),
            f(x0, (x1 + d1).clamp(lo1, hi1))?,
        ),
    ];
    let eval_clamped = |f: &mut F, a: f64, b: f64| -> Result<(f64, f64, f64)> {
        let ca = a.clamp(lo0, hi0);
        let cb = b.clamp(lo1, hi1);
        let val = f(ca, cb)?;
        Ok((ca, cb, val))
    };

    for _ in 0..120 {
        simp.sort_by(|a, b| a.2.total_cmp(&b.2));
        let diam = (simp[1].0 - simp[0].0)
            .abs()
            .max((simp[1].1 - simp[0].1).abs())
            .max((simp[2].0 - simp[0].0).abs())
            .max((simp[2].1 - simp[0].1).abs());
        if diam <= tol {
            break;
        }
        let cx = 0.5 * (simp[0].0 + simp[1].0);
        let cy = 0.5 * (simp[0].1 + simp[1].1);
        let r = eval_clamped(&mut f, 2.0 * cx - simp[2].0, 2.0 * cy - simp[2].1)?;
        if r.2 < simp[0].2 {
            let e = eval_clamped(&mut f, cx + 2.0 * (r.0 - cx), cy + 2.0 * (r.1 - cy))?;
            simp[2] = if e.2 < r.2 { e } else { r };
        } else if r.2 < simp[1].2 {
            simp[2] = r;
        } else {
            let c_pt = if r.2 < simp[2].2 {
                eval_clamped(&mut f, cx + 0.5 * (r.0 - cx), cy + 0.5 * (r.1 - cy))?
            } else {
                eval_clamped(
                    &mut f,
                    cx + 0.5 * (simp[2].0 - cx),
                    cy + 0.5 * (simp[2].1 - cy),
                )?
            };
            if c_pt.2 < simp[2].2 {
                simp[2] = c_pt;
            } else {
                simp[1] = eval_clamped(
                    &mut f,
                    0.5 * (simp[0].0 + simp[1].0),
                    0.5 * (simp[0].1 + simp[1].1),
                )?;
                simp[2] = eval_clamped(
                    &mut f,
                    0.5 * (simp[0].0 + simp[2].0),
                    0.5 * (simp[0].1 + simp[2].1),
                )?;
            }
        }
    }
    simp.sort_by(|a, b| a.2.total_cmp(&b.2));
    Ok(simp[0])
}
