//! Compressed Sparse Row (CSR) spatial weight matrices `W` and spectral bounds.

use crate::error::{Result, SpxtError};
use crate::linalg::Rng64;
use std::collections::BTreeMap;

/// Normalization scheme applied when constructing a spatial weight matrix `W`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WeightNormalization {
    /// Leave raw edge weights unnormalized.
    None,
    /// Divide each non-zero row by its row sum (`sum_j w_ij = 1`).
    #[default]
    RowStandardized,
    /// Divide all weights by `min(max_row_sum, max_col_sum)` (Kelejian-Prucha min-max).
    MinMax,
    /// Divide all weights by the spectral radius `rho(W)` estimated via power/Arnoldi iteration.
    Spectral,
}

/// Coordinate distance metric for k-NN and inverse-distance weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DistanceMetric {
    /// 2D Euclidean distance `sqrt((x1 - x2)^2 + (y1 - y2)^2)`.
    #[default]
    Euclidean,
    /// Spherical Haversine distance in kilometers for `(lat_deg, lon_deg)` coordinates.
    HaversineKm,
}

/// Stability interval `(rho_min, rho_max)` where `I - rho * W` is nonsingular.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StabilityBounds {
    /// Most negative real eigenvalue (or `-1.0` fallback if all eigenvalues are non-negative).
    pub lambda_min: f64,
    /// Largest real eigenvalue.
    pub lambda_max: f64,
    /// Lower stability bound `1.0 / lambda_min` (negative).
    pub rho_min: f64,
    /// Upper stability bound `1.0 / lambda_max` (positive).
    pub rho_max: f64,
}

/// Compressed Sparse Row (CSR) spatial weight matrix `W` (`n x n`).
#[derive(Debug, Clone, PartialEq)]
pub struct SparseW {
    /// Number of spatial units `N`.
    pub n: usize,
    /// CSR row pointers (length `n + 1`).
    pub row_ptr: Vec<usize>,
    /// CSR column indices (length `nnz`, strictly ascending within each row).
    pub col_idx: Vec<usize>,
    /// CSR non-zero values (length `nnz`).
    pub vals: Vec<f64>,
    /// Whether every non-empty row sums to `1.0` within tolerance.
    pub is_row_standardized: bool,
    /// Whether `W == W^T` within tolerance.
    pub is_symmetric: bool,
}

impl SparseW {
    /// Constructs a `SparseW` from COO `(rows, cols, vals)` triplets (`0 <= row, col < n`).
    /// Duplicate `(row, col)` entries are summed; exact zeros and self-loops are optional
    /// (here explicit zeros are dropped; caller controls self-loops, though standard spatial `W`
    /// has zero diagonal).
    pub fn from_coo(
        n: usize,
        rows: &[usize],
        cols: &[usize],
        vals: &[f64],
        normalization: WeightNormalization,
    ) -> Result<Self> {
        if n == 0 {
            return Err(SpxtError::InvalidInput(
                "spatial weight matrix dimension n must be positive".to_string(),
            ));
        }
        if rows.len() != cols.len() || rows.len() != vals.len() {
            return Err(SpxtError::DimensionMismatch {
                expected: rows.len(),
                got: cols.len().min(vals.len()),
                context: "SparseW::from_coo".to_string(),
            });
        }
        let mut row_maps: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); n];
        for ((&r, &c), &v) in rows.iter().zip(cols.iter()).zip(vals.iter()) {
            if r >= n || c >= n {
                return Err(SpxtError::InvalidInput(format!(
                    "COO index ({r}, {c}) out of bounds for n={n}"
                )));
            }
            if !v.is_finite() {
                return Err(SpxtError::InvalidInput(format!(
                    "non-finite weight at ({r}, {c})"
                )));
            }
            if v != 0.0 {
                let entry = row_maps[r].entry(c).or_insert(0.0);
                *entry += v;
                if !entry.is_finite() {
                    return Err(SpxtError::InvalidInput("weight sum overflow".into()));
                }
            }
        }

        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::new();
        let mut out_vals = Vec::new();
        row_ptr.push(0);
        for map in &row_maps {
            for (&c, &v) in map {
                if v.abs() > 0.0 {
                    col_idx.push(c);
                    out_vals.push(v);
                }
            }
            row_ptr.push(col_idx.len());
        }

        let mut w = Self {
            n,
            row_ptr,
            col_idx,
            vals: out_vals,
            is_row_standardized: false,
            is_symmetric: false,
        };
        w.apply_normalization(normalization)?;
        Ok(w)
    }

    /// Constructs a `SparseW` directly from pre-sorted CSR arrays.
    pub fn from_csr(
        n: usize,
        row_ptr: Vec<usize>,
        col_idx: Vec<usize>,
        vals: Vec<f64>,
        normalization: WeightNormalization,
    ) -> Result<Self> {
        if n == 0 || n.checked_add(1) != Some(row_ptr.len()) || col_idx.len() != vals.len() {
            return Err(SpxtError::InvalidInput("invalid CSR arrays".to_string()));
        }
        if row_ptr[0] != 0 || row_ptr[n] != col_idx.len() {
            return Err(SpxtError::InvalidInput(
                "invalid CSR row_ptr bounds".to_string(),
            ));
        }
        for i in 0..n {
            if row_ptr[i] > row_ptr[i + 1] || row_ptr[i + 1] > vals.len() {
                return Err(SpxtError::InvalidInput(
                    "non-monotonic CSR row_ptr".to_string(),
                ));
            }
            let slice = &col_idx[row_ptr[i]..row_ptr[i + 1]];
            for win in slice.windows(2) {
                if win[0] >= win[1] {
                    return Err(SpxtError::InvalidInput(
                        "CSR column indices must be strictly ascending within each row".to_string(),
                    ));
                }
            }
            for &c in slice {
                if c >= n {
                    return Err(SpxtError::InvalidInput(format!(
                        "CSR column index {c} >= {n}"
                    )));
                }
            }
        }
        for &v in &vals {
            if !v.is_finite() {
                return Err(SpxtError::InvalidInput(
                    "non-finite CSR weight value".to_string(),
                ));
            }
        }
        let mut w = Self {
            n,
            row_ptr,
            col_idx,
            vals,
            is_row_standardized: false,
            is_symmetric: false,
        };
        w.apply_normalization(normalization)?;
        Ok(w)
    }

    /// Constructs a `SparseW` from an `n x n` row-major dense matrix.
    pub fn from_dense(n: usize, dense: &[f64], normalization: WeightNormalization) -> Result<Self> {
        if n.checked_mul(n).is_none() {
            return Err(SpxtError::InvalidInput(
                "dense matrix dimension overflow".into(),
            ));
        }
        if dense.len() != n * n {
            return Err(SpxtError::DimensionMismatch {
                expected: n * n,
                got: dense.len(),
                context: "SparseW::from_dense".to_string(),
            });
        }
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for i in 0..n {
            for j in 0..n {
                let v = dense[i * n + j];
                if v != 0.0 {
                    rows.push(i);
                    cols.push(j);
                    vals.push(v);
                }
            }
        }
        Self::from_coo(n, &rows, &cols, &vals, normalization)
    }

    /// Constructs a 2D Rook contiguity grid `W` of size `(grid_rows * grid_cols)`.
    pub fn from_rook_grid(
        grid_rows: usize,
        grid_cols: usize,
        normalization: WeightNormalization,
    ) -> Result<Self> {
        if grid_rows == 0 || grid_cols == 0 {
            return Err(SpxtError::InvalidInput(
                "grid dimensions must be positive".to_string(),
            ));
        }
        let n = grid_rows
            .checked_mul(grid_cols)
            .filter(|&v| v <= isize::MAX as usize / 64)
            .ok_or_else(|| SpxtError::InvalidInput("grid size overflow".into()))?;
        let mut rows = Vec::with_capacity(4 * n);
        let mut cols = Vec::with_capacity(4 * n);
        let mut vals = Vec::with_capacity(4 * n);
        for r in 0..grid_rows {
            for c in 0..grid_cols {
                let id = r * grid_cols + c;
                if r > 0 {
                    rows.push(id);
                    cols.push((r - 1) * grid_cols + c);
                    vals.push(1.0);
                }
                if r + 1 < grid_rows {
                    rows.push(id);
                    cols.push((r + 1) * grid_cols + c);
                    vals.push(1.0);
                }
                if c > 0 {
                    rows.push(id);
                    cols.push(r * grid_cols + (c - 1));
                    vals.push(1.0);
                }
                if c + 1 < grid_cols {
                    rows.push(id);
                    cols.push(r * grid_cols + (c + 1));
                    vals.push(1.0);
                }
            }
        }
        Self::from_coo(n, &rows, &cols, &vals, normalization)
    }

    /// Constructs a 2D Queen contiguity grid `W` of size `(grid_rows * grid_cols)`.
    pub fn from_queen_grid(
        grid_rows: usize,
        grid_cols: usize,
        normalization: WeightNormalization,
    ) -> Result<Self> {
        if grid_rows == 0 || grid_cols == 0 {
            return Err(SpxtError::InvalidInput(
                "grid dimensions must be positive".to_string(),
            ));
        }
        let n = grid_rows
            .checked_mul(grid_cols)
            .filter(|&v| v <= isize::MAX as usize / 64)
            .ok_or_else(|| SpxtError::InvalidInput("grid size overflow".into()))?;
        let mut rows = Vec::with_capacity(8 * n);
        let mut cols = Vec::with_capacity(8 * n);
        let mut vals = Vec::with_capacity(8 * n);
        for r in 0..grid_rows {
            for c in 0..grid_cols {
                let id = r * grid_cols + c;
                for dr in -1_isize..=1 {
                    for dc in -1_isize..=1 {
                        if dr == 0 && dc == 0 {
                            continue;
                        }
                        let nr = r as isize + dr;
                        let nc = c as isize + dc;
                        if nr >= 0 && nr < grid_rows as isize && nc >= 0 && nc < grid_cols as isize
                        {
                            rows.push(id);
                            cols.push((nr as usize) * grid_cols + (nc as usize));
                            vals.push(1.0);
                        }
                    }
                }
            }
        }
        Self::from_coo(n, &rows, &cols, &vals, normalization)
    }

    /// Constructs a k-nearest-neighbor spatial weight matrix from `(x, y)` or `(lat, lon)` coordinates.
    pub fn from_knn(
        coords: &[(f64, f64)],
        k: usize,
        metric: DistanceMetric,
        normalization: WeightNormalization,
    ) -> Result<Self> {
        if coords
            .iter()
            .any(|&(a, b)| !a.is_finite() || !b.is_finite())
        {
            return Err(SpxtError::InvalidInput(
                "non-finite spatial coordinate".into(),
            ));
        }
        let n = coords.len();
        if n < 2 || k == 0 || k >= n {
            return Err(SpxtError::InvalidInput(format!(
                "invalid k={k} for n={n} spatial units"
            )));
        }
        let mut rows = Vec::with_capacity(n * k);
        let mut cols = Vec::with_capacity(n * k);
        let mut vals = Vec::with_capacity(n * k);
        let mut dists: Vec<(f64, usize)> = Vec::with_capacity(n - 1);

        for i in 0..n {
            dists.clear();
            for j in 0..n {
                if i == j {
                    continue;
                }
                let d = pair_distance(coords[i], coords[j], metric);
                dists.push((d, j));
            }
            dists.select_nth_unstable_by(k - 1, |a, b| {
                a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
            });
            for &(_, j) in dists.iter().take(k) {
                rows.push(i);
                cols.push(j);
                vals.push(1.0);
            }
        }
        Self::from_coo(n, &rows, &cols, &vals, normalization)
    }

    /// Constructs an inverse-distance weight matrix `w_ij = 1 / d_ij^power` within `cutoff`.
    pub fn from_inverse_distance(
        coords: &[(f64, f64)],
        cutoff: f64,
        power: f64,
        metric: DistanceMetric,
        normalization: WeightNormalization,
    ) -> Result<Self> {
        if coords
            .iter()
            .any(|&(a, b)| !a.is_finite() || !b.is_finite())
        {
            return Err(SpxtError::InvalidInput(
                "non-finite spatial coordinate".into(),
            ));
        }
        let n = coords.len();
        if n < 2 || !(cutoff.is_finite() && cutoff > 0.0) || !(power.is_finite() && power > 0.0) {
            return Err(SpxtError::InvalidInput(
                "invalid coordinates, cutoff, or power for inverse-distance weights".to_string(),
            ));
        }
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                let d = pair_distance(coords[i], coords[j], metric);
                if d > 0.0 && d <= cutoff {
                    let w = d.powf(-power);
                    rows.push(i);
                    cols.push(j);
                    vals.push(w);
                    rows.push(j);
                    cols.push(i);
                    vals.push(w);
                }
            }
        }
        Self::from_coo(n, &rows, &cols, &vals, normalization)
    }

    /// Number of non-zeros.
    pub fn nnz(&self) -> usize {
        self.vals.len()
    }

    /// Applies weight normalization in-place and updates metadata flags.
    pub fn apply_normalization(&mut self, normalization: WeightNormalization) -> Result<()> {
        match normalization {
            WeightNormalization::None => {}
            WeightNormalization::RowStandardized => {
                for i in 0..self.n {
                    let start = self.row_ptr[i];
                    let end = self.row_ptr[i + 1];
                    let rsum: f64 = self.vals[start..end].iter().sum();
                    if rsum > 0.0 {
                        let inv = 1.0 / rsum;
                        for v in &mut self.vals[start..end] {
                            *v *= inv;
                        }
                    } else if start < end {
                        return Err(SpxtError::InvalidInput(format!(
                            "row {i} has non-zero entries summing to {rsum}, cannot row-standardize"
                        )));
                    }
                }
            }
            WeightNormalization::MinMax => {
                let mut row_sums = vec![0.0_f64; self.n];
                let mut col_sums = vec![0.0_f64; self.n];
                for (i, rsum_slot) in row_sums.iter_mut().enumerate() {
                    for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                        let v = self.vals[p].abs();
                        *rsum_slot += v;
                        col_sums[self.col_idx[p]] += v;
                    }
                }
                let max_r = row_sums.iter().copied().fold(0.0_f64, f64::max);
                let max_c = col_sums.iter().copied().fold(0.0_f64, f64::max);
                let denom = max_r.min(max_c);
                if denom <= 0.0 {
                    return Err(SpxtError::InvalidInput(
                        "cannot apply min-max normalization to zero matrix".to_string(),
                    ));
                }
                let inv = 1.0 / denom;
                for v in &mut self.vals {
                    *v *= inv;
                }
            }
            WeightNormalization::Spectral => {
                let bounds = self.eigen_bounds()?;
                let rad = bounds.lambda_min.abs().max(bounds.lambda_max.abs());
                if rad <= 0.0 {
                    return Err(SpxtError::InvalidInput(
                        "cannot spectrally normalize zero-spectrum matrix".to_string(),
                    ));
                }
                let inv = 1.0 / rad;
                for v in &mut self.vals {
                    *v *= inv;
                }
            }
        }
        self.refresh_flags();
        Ok(())
    }

    fn refresh_flags(&mut self) {
        let mut all_row_one = self.n > 0;
        for i in 0..self.n {
            let s = self.row_ptr[i];
            let e = self.row_ptr[i + 1];
            if s == e {
                all_row_one = false;
                break;
            }
            let rsum: f64 = self.vals[s..e].iter().sum();
            if (rsum - 1.0).abs() > 1e-10 {
                all_row_one = false;
                break;
            }
        }
        self.is_row_standardized = all_row_one;
        self.is_symmetric = self.check_symmetric();
    }

    fn check_symmetric(&self) -> bool {
        for i in 0..self.n {
            for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                let j = self.col_idx[p];
                let vij = self.vals[p];
                let row_j = &self.col_idx[self.row_ptr[j]..self.row_ptr[j + 1]];
                match row_j.binary_search(&i) {
                    Ok(pos) => {
                        let vji = self.vals[self.row_ptr[j] + pos];
                        if (vij - vji).abs() > 1e-11 * vij.abs().max(1.0) {
                            return false;
                        }
                    }
                    Err(_) => {
                        if vij.abs() > 1e-12 {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    /// Returns `true` if every diagonal entry `W_{ii}` is zero.
    pub fn has_zero_diagonal(&self) -> bool {
        for i in 0..self.n {
            let cols = &self.col_idx[self.row_ptr[i]..self.row_ptr[i + 1]];
            if let Ok(pos) = cols.binary_search(&i) {
                if self.vals[self.row_ptr[i] + pos].abs() > 1e-14 {
                    return false;
                }
            }
        }
        true
    }

    /// Returns the diagonal entries of `W`.
    pub fn diagonal(&self) -> Vec<f64> {
        let mut d = vec![0.0_f64; self.n];
        for (i, di) in d.iter_mut().enumerate() {
            let cols = &self.col_idx[self.row_ptr[i]..self.row_ptr[i + 1]];
            if let Ok(pos) = cols.binary_search(&i) {
                *di = self.vals[self.row_ptr[i] + pos];
            }
        }
        d
    }

    /// Computes `tr(W)`.
    pub fn trace(&self) -> f64 {
        let mut tr = 0.0;
        for i in 0..self.n {
            let cols = &self.col_idx[self.row_ptr[i]..self.row_ptr[i + 1]];
            if let Ok(pos) = cols.binary_search(&i) {
                tr += self.vals[self.row_ptr[i] + pos];
            }
        }
        tr
    }

    /// Computes `tr(self * other)` using `other_t = other.transpose()` in `O(nnz(self) + nnz(other))`.
    pub fn trace_product_with_transpose(&self, other_t: &SparseW) -> Result<f64> {
        if self.n != other_t.n {
            return Err(SpxtError::DimensionMismatch {
                expected: self.n,
                got: other_t.n,
                context: "trace_product_with_transpose".to_string(),
            });
        }
        let mut tr = 0.0;
        for i in 0..self.n {
            let mut p1 = self.row_ptr[i];
            let e1 = self.row_ptr[i + 1];
            let mut p2 = other_t.row_ptr[i];
            let e2 = other_t.row_ptr[i + 1];
            while p1 < e1 && p2 < e2 {
                let c1 = self.col_idx[p1];
                let c2 = other_t.col_idx[p2];
                if c1 == c2 {
                    tr += self.vals[p1] * other_t.vals[p2];
                    p1 += 1;
                    p2 += 1;
                } else if c1 < c2 {
                    p1 += 1;
                } else {
                    p2 += 1;
                }
            }
        }
        Ok(tr)
    }

    /// Computes `y = W x` into a pre-allocated buffer `y`.
    pub fn mul_vec_into(&self, x: &[f64], y: &mut [f64]) -> Result<()> {
        if x.len() != self.n || y.len() != self.n {
            return Err(SpxtError::DimensionMismatch {
                expected: self.n,
                got: x.len().min(y.len()),
                context: "SparseW::mul_vec_into".to_string(),
            });
        }
        for (i, yi) in y.iter_mut().enumerate() {
            let mut sum = 0.0;
            for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                sum += self.vals[p] * x[self.col_idx[p]];
            }
            *yi = sum;
        }
        Ok(())
    }

    /// Computes `y = W x`.
    pub fn mul_vec(&self, x: &[f64]) -> Result<Vec<f64>> {
        let mut y = vec![0.0_f64; self.n];
        self.mul_vec_into(x, &mut y)?;
        Ok(y)
    }

    /// Multiplies `W` against a dense `n x k` row-major matrix `X`, returning `n x k` row-major `W X`.
    pub fn mul_dense_row_major(&self, k: usize, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.n * k {
            return Err(SpxtError::DimensionMismatch {
                expected: self.n * k,
                got: x.len(),
                context: "SparseW::mul_dense_row_major".to_string(),
            });
        }
        let mut out = vec![0.; x.len()];
        self.mul_dense_into(k, x, &mut out);
        Ok(out)
    }

    pub(crate) fn mul_dense_into(&self, k: usize, x: &[f64], out: &mut [f64]) {
        if k == 0 {
            return;
        }
        out.fill(0.);
        for i in 0..self.n {
            let out_row = &mut out[i * k..(i + 1) * k];
            for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                let w_ij = self.vals[p];
                let x_row = &x[self.col_idx[p] * k..(self.col_idx[p] + 1) * k];
                for c in 0..k {
                    out_row[c] += w_ij * x_row[c];
                }
            }
        }
    }

    /// Computes the transpose `W^T` in CSR format.
    pub fn transpose(&self) -> Self {
        let n = self.n;
        let nnz = self.nnz();
        let mut counts = vec![0usize; n];
        for &c in &self.col_idx {
            counts[c] += 1;
        }
        let mut row_ptr = Vec::with_capacity(n + 1);
        row_ptr.push(0);
        for c in 0..n {
            row_ptr.push(row_ptr[c] + counts[c]);
        }
        let mut cur = row_ptr[..n].to_vec();
        let mut col_idx = vec![0usize; nnz];
        let mut vals = vec![0.0_f64; nnz];
        for i in 0..n {
            for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                let j = self.col_idx[p];
                let dest = cur[j];
                col_idx[dest] = i;
                vals[dest] = self.vals[p];
                cur[j] += 1;
            }
        }
        Self {
            n,
            row_ptr,
            col_idx,
            vals,
            is_row_standardized: false,
            is_symmetric: self.is_symmetric,
        }
    }

    /// Sparse matrix-matrix product `C = self * other` using Gustavson row-wise scatter.
    pub fn spgemm(&self, other: &SparseW) -> Result<Self> {
        if self.n != other.n {
            return Err(SpxtError::DimensionMismatch {
                expected: self.n,
                got: other.n,
                context: "SparseW::spgemm".to_string(),
            });
        }
        let n = self.n;
        let mut marker = vec![usize::MAX; n];
        let mut acc = vec![0.0_f64; n];
        let mut row_cols: Vec<usize> = Vec::new();

        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::new();
        let mut vals = Vec::new();
        row_ptr.push(0);

        for i in 0..n {
            row_cols.clear();
            for p_a in self.row_ptr[i]..self.row_ptr[i + 1] {
                let k = self.col_idx[p_a];
                let a_ik = self.vals[p_a];
                for p_b in other.row_ptr[k]..other.row_ptr[k + 1] {
                    let j = other.col_idx[p_b];
                    let prod = a_ik * other.vals[p_b];
                    if marker[j] != i {
                        marker[j] = i;
                        acc[j] = prod;
                        row_cols.push(j);
                    } else {
                        acc[j] += prod;
                    }
                }
            }
            row_cols.sort_unstable();
            for &j in &row_cols {
                let v = acc[j];
                if v.abs() > 1e-16 {
                    col_idx.push(j);
                    vals.push(v);
                }
            }
            row_ptr.push(col_idx.len());
        }

        let mut out = Self {
            n,
            row_ptr,
            col_idx,
            vals,
            is_row_standardized: false,
            is_symmetric: false,
        };
        out.refresh_flags();
        Ok(out)
    }

    /// Computes `tr(W^2)` directly in `O(nnz)` without forming `W^2`.
    pub fn trace_square(&self) -> f64 {
        let wt = self.transpose();
        self.trace_product_with_transpose(&wt).unwrap_or(0.0)
    }

    /// Computes `(lambda_min, lambda_max)` and the stability interval `(1/lambda_min, 1/lambda_max)`.
    pub fn eigen_bounds(&self) -> Result<StabilityBounds> {
        let n = self.n;
        if self.nnz() == 0 {
            return Ok(StabilityBounds {
                lambda_min: -1.0,
                lambda_max: 1.0,
                rho_min: -1.0,
                rho_max: 1.0,
            });
        }
        // Check if non-negative and row-standardized -> Perron-Frobenius gives lambda_max = 1.0 exactly.
        let all_nonneg = self.vals.iter().all(|&v| v >= 0.0);
        let known_lmax = if self.is_row_standardized && all_nonneg {
            Some(1.0)
        } else {
            None
        };

        // Run Arnoldi iteration on W (m = min(n, 44)) to capture extreme eigenvalues.
        let m = n.min(44);
        let ritz = arnoldi_real_eigenvalues(self, m, 0.0, 0xA1B2_C3D4_E5F6_0719);
        let mut lmax = known_lmax.unwrap_or_else(|| {
            ritz.iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
                .max(1e-6)
        });
        let mut lmin = ritz
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            .min(-1e-6);

        // Second Arnoldi pass shifted by -lmax so the most negative eigenvalue becomes dominant!
        let ritz_shifted = arnoldi_real_eigenvalues(self, m, -lmax, 0x55AA_33CC_9911_7722);
        for &val in &ritz_shifted {
            let lam = val + lmax;
            if lam < lmin {
                lmin = lam;
            }
            if known_lmax.is_none() && lam > lmax {
                lmax = lam;
            }
        }

        // Third pass shifted by -lmin to sharpen lmax if not known analytically.
        if known_lmax.is_none() {
            let ritz_pos = arnoldi_real_eigenvalues(self, m, -lmin, 0x1234_5678_9ABC_DEF0);
            for &val in &ritz_pos {
                let lam = val + lmin;
                if lam > lmax {
                    lmax = lam;
                }
            }
        }

        if lmin >= -1e-12 {
            lmin = -1.0;
        }
        if lmax <= 1e-12 {
            lmax = 1.0;
        }
        Ok(StabilityBounds {
            lambda_min: lmin,
            lambda_max: lmax,
            rho_min: 1.0 / lmin,
            rho_max: 1.0 / lmax,
        })
    }

    /// Converts `W` to a dense row-major `n x n` matrix (for small-N reference checks).
    pub fn to_dense(&self) -> Vec<f64> {
        let mut out = vec![0.0_f64; self.n * self.n];
        for i in 0..self.n {
            for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                out[i * self.n + self.col_idx[p]] = self.vals[p];
            }
        }
        out
    }
}

fn pair_distance(a: (f64, f64), b: (f64, f64), metric: DistanceMetric) -> f64 {
    match metric {
        DistanceMetric::Euclidean => ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt(),
        DistanceMetric::HaversineKm => {
            const EARTH_RADIUS_KM: f64 = 6_371.008_8;
            let lat1 = a.0.to_radians();
            let lat2 = b.0.to_radians();
            let dlat = (b.0 - a.0).to_radians();
            let dlon = (b.1 - a.1).to_radians();
            let sin_dlat = (0.5 * dlat).sin();
            let sin_dlon = (0.5 * dlon).sin();
            let h = sin_dlat * sin_dlat + lat1.cos() * lat2.cos() * sin_dlon * sin_dlon;
            2.0 * EARTH_RADIUS_KM * h.clamp(0.0, 1.0).sqrt().asin()
        }
    }
}

/// Runs `m`-step Arnoldi on `(W + shift * I)` and returns real parts of converged/extreme Ritz values
/// (filtering to real or nearly-real Ritz eigenvalues for stability interval estimation).
fn arnoldi_real_eigenvalues(w: &SparseW, m: usize, shift: f64, seed: u64) -> Vec<f64> {
    let n = w.n;
    let mut rng = Rng64::from_seed(seed);
    let mut q: Vec<Vec<f64>> = Vec::with_capacity(m + 1);
    let mut q0 = vec![0.0_f64; n];
    for x in &mut q0 {
        *x = rng.next_normal();
    }
    let norm0 = q0.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-15);
    for x in &mut q0 {
        *x /= norm0;
    }
    q.push(q0);

    let mut h = vec![0.0_f64; (m + 1) * m];
    let mut k_actual = 0usize;
    let mut buf = vec![0.0_f64; n];

    for j in 0..m {
        if w.mul_vec_into(&q[j], &mut buf).is_err() {
            break;
        }
        if shift != 0.0 {
            for i in 0..n {
                buf[i] += shift * q[j][i];
            }
        }
        // Modified Gram-Schmidt with reorthogonalization.
        for _ in 0..2 {
            for i in 0..=j {
                let hij: f64 = q[i].iter().zip(buf.iter()).map(|(a, b)| a * b).sum();
                h[i * m + j] += hij;
                for (bi, qi) in buf.iter_mut().zip(q[i].iter()) {
                    *bi -= hij * *qi;
                }
            }
        }
        let h_next = buf.iter().map(|v| v * v).sum::<f64>().sqrt();
        k_actual = j + 1;
        if h_next <= 1e-13 || j + 1 == m {
            break;
        }
        h[(j + 1) * m + j] = h_next;
        let inv = 1.0 / h_next;
        let next_q: Vec<f64> = buf.iter().map(|&v| v * inv).collect();
        q.push(next_q);
    }

    if k_actual == 0 {
        return Vec::new();
    }
    let mut h_sub = vec![0.0_f64; k_actual * k_actual];
    for i in 0..k_actual {
        for j in 0..k_actual {
            h_sub[i * k_actual + j] = h[i * m + j];
        }
    }
    qr_real_eigenvalues(k_actual, &mut h_sub)
}

/// Implicit-shift / Wilkinson QR iteration on small `k x k` matrix to extract real eigenvalues
/// (and real parts of `2x2` blocks when eigenvalues are complex).
fn qr_real_eigenvalues(k: usize, a: &mut [f64]) -> Vec<f64> {
    if k == 0 {
        return Vec::new();
    }
    if k == 1 {
        return vec![a[0]];
    }
    // Reduce to upper Hessenberg if needed (already Hessenberg from Arnoldi, so just run shifted QR).
    let mut n = k;
    let mut evals = Vec::with_capacity(k);
    let mut iter_count = 0usize;
    let max_iters = 60 * k;

    while n > 0 && iter_count < max_iters {
        iter_count += 1;
        if n == 1 {
            evals.push(a[0]);
            break;
        }
        // Check deflation at subdiagonal (n-1, n-2).
        let sub = a[(n - 1) * k + (n - 2)].abs();
        let scale = a[(n - 2) * k + (n - 2)].abs() + a[(n - 1) * k + (n - 1)].abs();
        if sub <= 1e-12 * scale.max(1.0) {
            evals.push(a[(n - 1) * k + (n - 1)]);
            n -= 1;
            continue;
        }
        // Check 2x2 block at bottom right.
        if n >= 2 {
            let p_sub = if n >= 3 {
                a[(n - 2) * k + (n - 3)].abs()
            } else {
                0.0
            };
            let p_scale = if n >= 3 {
                a[(n - 3) * k + (n - 3)].abs() + a[(n - 2) * k + (n - 2)].abs()
            } else {
                1.0
            };
            if n == 2 || p_sub <= 1e-12 * p_scale.max(1.0) {
                let a11 = a[(n - 2) * k + (n - 2)];
                let a12 = a[(n - 2) * k + (n - 1)];
                let a21 = a[(n - 1) * k + (n - 2)];
                let a22 = a[(n - 1) * k + (n - 1)];
                let tr = a11 + a22;
                let det = a11 * a22 - a12 * a21;
                let disc = tr * tr - 4.0 * det;
                if disc >= 0.0 {
                    let s = disc.sqrt();
                    evals.push(0.5 * (tr + s));
                    evals.push(0.5 * (tr - s));
                } else {
                    // Complex conjugate pair: only real eigenvalues define real rho stability bounds;
                    // record real part conservatively only if imaginary part is tiny.
                    if (-disc).sqrt() < 1e-8 {
                        evals.push(0.5 * tr);
                    }
                }
                n -= 2;
                continue;
            }
        }

        // Wilkinson shift from trailing 2x2.
        let a11 = a[(n - 2) * k + (n - 2)];
        let a12 = a[(n - 2) * k + (n - 1)];
        let a21 = a[(n - 1) * k + (n - 2)];
        let a22 = a[(n - 1) * k + (n - 1)];
        let tr = a11 + a22;
        let det = a11 * a22 - a12 * a21;
        let disc = tr * tr - 4.0 * det;
        let mu = if disc >= 0.0 {
            let s = disc.sqrt();
            let l1 = 0.5 * (tr + s);
            let l2 = 0.5 * (tr - s);
            if (l1 - a22).abs() < (l2 - a22).abs() {
                l1
            } else {
                l2
            }
        } else {
            a22
        };

        // Shifted QR step via Givens rotations on top-left n x n submatrix.
        for i in 0..n {
            a[i * k + i] -= mu;
        }
        let mut cs = vec![0.0_f64; n - 1];
        let mut sn = vec![0.0_f64; n - 1];
        for i in 0..(n - 1) {
            let x = a[i * k + i];
            let y = a[(i + 1) * k + i];
            let r = x.hypot(y);
            if r > 0.0 {
                let c = x / r;
                let s = y / r;
                cs[i] = c;
                sn[i] = s;
                for j in i..n {
                    let t1 = c * a[i * k + j] + s * a[(i + 1) * k + j];
                    let t2 = -s * a[i * k + j] + c * a[(i + 1) * k + j];
                    a[i * k + j] = t1;
                    a[(i + 1) * k + j] = t2;
                }
            } else {
                cs[i] = 1.0;
                sn[i] = 0.0;
            }
        }
        for i in 0..(n - 1) {
            let c = cs[i];
            let s = sn[i];
            let lim = (i + 2).min(n - 1);
            for row in 0..=lim {
                let t1 = c * a[row * k + i] + s * a[row * k + (i + 1)];
                let t2 = -s * a[row * k + i] + c * a[row * k + (i + 1)];
                a[row * k + i] = t1;
                a[row * k + (i + 1)] = t2;
            }
        }
        for i in 0..n {
            a[i * k + i] += mu;
        }
    }
    evals
}
