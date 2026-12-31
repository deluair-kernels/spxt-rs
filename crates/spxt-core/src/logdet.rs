//! Sparse log-determinant and linear-solve engines for `(I - rho * W)`.
//!
//! Provides:
//! 1. **Exact Sparse LU (`SparseLuFactor`)**: Gilbert-Peierls left-looking sparse LU with
//!    Reverse Cuthill-McKee (RCM) fill-reducing permutation and partial pivoting. Computes exact
//!    `ln |I - rho W|` and solves `(I - rho W) x = b` in `O(nnz(L) + nnz(U))`.
//! 2. **Chebyshev Polynomial Approximation (`ChebyshevLogDet`)**: Pace & LeSage (2004) Chebyshev
//!    series on `[lambda_min, lambda_max]` using exact sparse Chebyshev doubling traces
//!    `T_{2k} = 2 T_k^2 - I` and `T_{2k+1} = 2 T_{k+1} T_k - W_tilde`.
//! 3. **Pace & Barry (1999) Monte Carlo Trace (`PaceBarryLogDet`)**: `O(nnz)` Rademacher trace
//!    estimator with exact analytical `tr(W)` and `tr(W^2)` variance reduction for large `N`.

use crate::error::{Result, SpxtError};
use crate::linalg::Rng64;
use crate::sparse_w::{SparseW, StabilityBounds};
use std::collections::VecDeque;

/// Log-determinant evaluation strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LogDetMethod {
    /// Exact sparse LU factorization of `(I - rho W)`.
    #[default]
    SparseLu,
    /// Pace-LeSage (2004) Chebyshev polynomial trace approximation of degree `order`.
    Chebyshev {
        /// Chebyshev polynomial degree (default 40).
        order: usize,
    },
    /// Pace-Barry (1999) Monte Carlo power-series trace approximation (`O(nnz)` for large `N`).
    PaceBarryMc {
        /// Series truncation order (default 40).
        order: usize,
        /// Number of Rademacher probe vectors (default 64).
        probes: usize,
        /// Deterministic PRNG seed.
        seed: u64,
    },
}

/// Computes `ln |I - rho W|` using the selected `LogDetMethod`.
pub fn log_det_i_minus_rho_w(w: &SparseW, rho: f64, method: LogDetMethod) -> Result<f64> {
    if !rho.is_finite() {
        return Err(SpxtError::InvalidInput("rho must be finite".to_string()));
    }
    if rho == 0.0 {
        return Ok(0.0);
    }
    let bounds = w.eigen_bounds()?;
    if rho <= bounds.rho_min || rho >= bounds.rho_max {
        return Err(SpxtError::InvalidInput(format!(
            "rho={rho} lies outside stability bounds ({:.6}, {:.6})",
            bounds.rho_min, bounds.rho_max
        )));
    }
    match method {
        LogDetMethod::SparseLu => {
            let lu = SparseLuFactor::factorize_i_minus_rho_w(w, rho)?;
            Ok(lu.log_det)
        }
        LogDetMethod::Chebyshev { order } => {
            let cheb = ChebyshevLogDet::prepare(w, order)?;
            cheb.eval(rho)
        }
        LogDetMethod::PaceBarryMc {
            order,
            probes,
            seed,
        } => {
            let pb = PaceBarryLogDet::prepare(w, order, probes, seed)?;
            pb.eval(rho)
        }
    }
}

/// Precomputed Reverse Cuthill-McKee ordering for `W + W^T` so repeated Sparse LU
/// factorizations during QML optimization reuse the same fill-reducing permutation.
#[derive(Debug, Clone)]
pub struct RcmOrdering {
    /// `perm[new_idx] = old_idx`.
    pub perm: Vec<usize>,
    /// `inv_perm[old_idx] = new_idx`.
    pub inv_perm: Vec<usize>,
}

impl RcmOrdering {
    /// Computes an RCM fill-reducing ordering for the symmetric sparsity graph of `w`.
    pub fn from_sparse_w(w: &SparseW) -> Self {
        let n = w.n;
        let wt = w.transpose();
        // Build undirected adjacency lists sorted by vertex degree.
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, adj_slot) in adj.iter_mut().enumerate() {
            let mut nbrs: Vec<usize> = Vec::new();
            for &c in &w.col_idx[w.row_ptr[i]..w.row_ptr[i + 1]] {
                if c != i {
                    nbrs.push(c);
                }
            }
            for &c in &wt.col_idx[wt.row_ptr[i]..wt.row_ptr[i + 1]] {
                if c != i {
                    nbrs.push(c);
                }
            }
            nbrs.sort_unstable();
            nbrs.dedup();
            *adj_slot = nbrs;
        }
        let deg: Vec<usize> = adj.iter().map(Vec::len).collect();
        for nbrs in &mut adj {
            nbrs.sort_by_key(|&u| (deg[u], u));
        }

        let mut visited = vec![false; n];
        let mut order = Vec::with_capacity(n);
        let mut by_deg: Vec<usize> = (0..n).collect();
        by_deg.sort_by_key(|&u| (deg[u], u));

        let mut queue = VecDeque::new();
        for start in by_deg {
            if visited[start] {
                continue;
            }
            // One pseudo-peripheral step: BFS from `start` to farthest minimum-degree node.
            let root = find_pseudo_peripheral(&adj, &deg, start);
            visited[root] = true;
            queue.push_back(root);
            let comp_start = order.len();
            while let Some(u) = queue.pop_front() {
                order.push(u);
                for &v in &adj[u] {
                    if !visited[v] {
                        visited[v] = true;
                        queue.push_back(v);
                    }
                }
            }
            order[comp_start..].reverse();
        }

        let mut inv_perm = vec![0usize; n];
        for (new_idx, &old_idx) in order.iter().enumerate() {
            inv_perm[old_idx] = new_idx;
        }
        Self {
            perm: order,
            inv_perm,
        }
    }
}

fn find_pseudo_peripheral(adj: &[Vec<usize>], deg: &[usize], start: usize) -> usize {
    let n = adj.len();
    let mut dist = vec![usize::MAX; n];
    let mut q = VecDeque::new();
    let mut cur = start;
    for _ in 0..3 {
        dist.fill(usize::MAX);
        dist[cur] = 0;
        q.push_back(cur);
        let mut max_d = 0usize;
        let mut cand = cur;
        while let Some(u) = q.pop_front() {
            let du = dist[u];
            if du > max_d || (du == max_d && deg[u] < deg[cand]) {
                max_d = du;
                cand = u;
            }
            for &v in &adj[u] {
                if dist[v] == usize::MAX {
                    dist[v] = du + 1;
                    q.push_back(v);
                }
            }
        }
        if cand == cur {
            break;
        }
        cur = cand;
    }
    cur
}

/// Exact Sparse LU factorization of `A = I_N - rho * W` (stored in permuted RCM coordinates).
#[derive(Debug, Clone)]
pub struct SparseLuFactor {
    /// Matrix dimension `N`.
    pub n: usize,
    /// RCM ordering (`perm[new] = old`, `inv_perm[old] = new`).
    pub ordering: RcmOrdering,
    /// Pivot permutation on permuted rows: `row_perm[k]` is the original permuted row chosen at step `k`.
    row_perm: Vec<usize>,
    /// Strictly lower triangular entries of `L` in CSC (`l_col_ptr[j]..l_col_ptr[j+1]`), unit diagonal implied.
    l_col_ptr: Vec<usize>,
    l_row_idx: Vec<usize>,
    l_vals: Vec<f64>,
    /// Upper triangular entries of `U` in CSC (`u_col_ptr[j]..u_col_ptr[j+1]`), diagonal `u_diag[j]` stored separately.
    u_col_ptr: Vec<usize>,
    u_row_idx: Vec<usize>,
    u_vals: Vec<f64>,
    u_diag: Vec<f64>,
    /// Exact `ln |det(I - rho W)|`.
    pub log_det: f64,
    /// Exact sign of `det(I - rho W)` (`+1` or `-1`).
    pub det_sign: i8,
}

impl SparseLuFactor {
    /// Factorizes `I_N - rho * W` using a freshly computed RCM ordering.
    pub fn factorize_i_minus_rho_w(w: &SparseW, rho: f64) -> Result<Self> {
        let ord = RcmOrdering::from_sparse_w(w);
        Self::factorize_with_ordering(w, rho, ord)
    }

    /// Factorizes `I_N - rho * W` reusing a precomputed `RcmOrdering`.
    pub fn factorize_with_ordering(w: &SparseW, rho: f64, ordering: RcmOrdering) -> Result<Self> {
        let n = w.n;
        if !rho.is_finite() {
            return Err(SpxtError::InvalidInput("rho must be finite".to_string()));
        }
        if ordering.perm.len() != n
            || ordering.inv_perm.len() != n
            || ordering
                .perm
                .iter()
                .enumerate()
                .any(|(i, &j)| ordering.inv_perm.get(j) != Some(&i))
        {
            return Err(SpxtError::InvalidInput("invalid RCM permutation".into()));
        }
        // Build CSC of permuted matrix A = P * (I - rho * W) * P^T.
        let mut col_counts = vec![0usize; n];
        for new_r in 0..n {
            let old_r = ordering.perm[new_r];
            let mut has_diag = false;
            for p in w.row_ptr[old_r]..w.row_ptr[old_r + 1] {
                let new_c = ordering.inv_perm[w.col_idx[p]];
                if new_c == new_r {
                    has_diag = true;
                }
                col_counts[new_c] += 1;
            }
            if !has_diag {
                col_counts[new_r] += 1;
            }
        }
        let mut a_col_ptr = Vec::with_capacity(n + 1);
        a_col_ptr.push(0);
        for c in 0..n {
            a_col_ptr.push(a_col_ptr[c] + col_counts[c]);
        }
        let nnz_a = a_col_ptr[n];
        let mut cur = a_col_ptr[..n].to_vec();
        let mut a_row_idx = vec![0usize; nnz_a];
        let mut a_vals = vec![0.0_f64; nnz_a];

        for new_r in 0..n {
            let old_r = ordering.perm[new_r];
            let mut has_diag = false;
            for p in w.row_ptr[old_r]..w.row_ptr[old_r + 1] {
                let new_c = ordering.inv_perm[w.col_idx[p]];
                let val = if new_c == new_r {
                    has_diag = true;
                    1.0 - rho * w.vals[p]
                } else {
                    -rho * w.vals[p]
                };
                let dst = cur[new_c];
                a_row_idx[dst] = new_r;
                a_vals[dst] = val;
                cur[new_c] += 1;
            }
            if !has_diag {
                let dst = cur[new_r];
                a_row_idx[dst] = new_r;
                a_vals[dst] = 1.0;
                cur[new_r] += 1;
            }
        }

        // Gilbert-Peierls left-looking sparse LU with partial pivoting.
        let mut pinv = vec![usize::MAX; n]; // pinv[orig_row] = pivot_step k (usize::MAX if unpivoted)
        let mut row_perm = vec![0usize; n];
        let mut work = vec![0.0_f64; n];
        let mut mark = vec![0usize; n]; // reachability stamp
        let mut dfs_stack: Vec<(usize, usize)> = Vec::new();
        let mut xi: Vec<usize> = Vec::new(); // topological order of pivoted columns j < k
        let mut unpivoted_rows: Vec<usize> = Vec::new();

        let mut l_col_ptr = Vec::with_capacity(n + 1);
        l_col_ptr.push(0);
        let mut l_row_idx: Vec<usize> = Vec::with_capacity(nnz_a * 2);
        let mut l_vals: Vec<f64> = Vec::with_capacity(nnz_a * 2);

        let mut u_col_ptr = Vec::with_capacity(n + 1);
        u_col_ptr.push(0);
        let mut u_row_idx: Vec<usize> = Vec::with_capacity(nnz_a * 2);
        let mut u_vals: Vec<f64> = Vec::with_capacity(nnz_a * 2);
        let mut u_diag = vec![0.0_f64; n];

        let mut log_det = 0.0_f64;
        let mut neg_count = 0usize;
        let mut stamp = 1usize;

        for k in 0..n {
            stamp += 1;
            xi.clear();
            unpivoted_rows.clear();

            // Symbolic reachability DFS in L[:, 0..k] starting from nonzeros of A[:, k].
            for p in a_col_ptr[k]..a_col_ptr[k + 1] {
                let row = a_row_idx[p];
                work[row] = a_vals[p];
                if mark[row] != stamp {
                    let piv_step = pinv[row];
                    if piv_step == usize::MAX {
                        mark[row] = stamp;
                        unpivoted_rows.push(row);
                    } else {
                        dfs_stack.push((row, l_col_ptr[piv_step]));
                        mark[row] = stamp;
                        while let Some((cur_row, mut pos)) = dfs_stack.pop() {
                            let j = pinv[cur_row];
                            let end = l_col_ptr[j + 1];
                            let mut pushed = false;
                            while pos < end {
                                let next_row = l_row_idx[pos];
                                pos += 1;
                                if mark[next_row] != stamp {
                                    let next_piv = pinv[next_row];
                                    mark[next_row] = stamp;
                                    if next_piv == usize::MAX {
                                        unpivoted_rows.push(next_row);
                                    } else {
                                        dfs_stack.push((cur_row, pos));
                                        dfs_stack.push((next_row, l_col_ptr[next_piv]));
                                        pushed = true;
                                        break;
                                    }
                                }
                            }
                            if !pushed {
                                xi.push(j);
                            }
                        }
                    }
                }
            }

            // Numerical triangular solve over topological order (xi in reverse = ascending topo order).
            for &j in xi.iter().rev() {
                let piv_row = row_perm[j];
                let x_j = work[piv_row];
                if x_j != 0.0 {
                    for p in l_col_ptr[j]..l_col_ptr[j + 1] {
                        let i = l_row_idx[p];
                        work[i] -= l_vals[p] * x_j;
                    }
                }
            }

            // Partial pivoting among unpivoted rows.
            let mut best_row = usize::MAX;
            let mut best_abs = 0.0_f64;
            for &r in &unpivoted_rows {
                let a = work[r].abs();
                if a > best_abs {
                    best_abs = a;
                    best_row = r;
                }
            }
            if best_row == usize::MAX || best_abs <= 1e-13 {
                return Err(SpxtError::SingularMatrix(format!(
                    "(I - rho W) is singular at rho={rho} (step={k}, pivot={best_abs:.3e})"
                )));
            }
            let piv_val = work[best_row];
            pinv[best_row] = k;
            row_perm[k] = best_row;
            u_diag[k] = piv_val;
            log_det += piv_val.abs().ln();
            if piv_val < 0.0 {
                neg_count += 1;
            }

            // Store U[:, k] for j in xi (reversed).
            for &j in xi.iter().rev() {
                let r = row_perm[j];
                let v = work[r];
                work[r] = 0.0;
                if v != 0.0 {
                    u_row_idx.push(j);
                    u_vals.push(v);
                }
            }
            u_col_ptr.push(u_row_idx.len());

            // Store L[:, k] for unpivoted rows != best_row.
            let inv_piv = 1.0 / piv_val;
            work[best_row] = 0.0;
            for &r in &unpivoted_rows {
                if r != best_row {
                    let v = work[r] * inv_piv;
                    work[r] = 0.0;
                    if v != 0.0 {
                        l_row_idx.push(r);
                        l_vals.push(v);
                    }
                }
            }
            l_col_ptr.push(l_row_idx.len());
        }

        // Compute sign of row_perm permutation via cycle decomposition.
        let mut vis = vec![false; n];
        let mut swaps = 0usize;
        for i in 0..n {
            if !vis[i] {
                let mut len = 0usize;
                let mut c = i;
                while !vis[c] {
                    vis[c] = true;
                    c = row_perm[c];
                    len += 1;
                }
                if len > 1 {
                    swaps += len - 1;
                }
            }
        }
        let det_sign = if (neg_count + swaps).is_multiple_of(2) {
            1
        } else {
            -1
        };

        Ok(Self {
            n,
            ordering,
            row_perm,
            l_col_ptr,
            l_row_idx,
            l_vals,
            u_col_ptr,
            u_row_idx,
            u_vals,
            u_diag,
            log_det,
            det_sign,
        })
    }

    /// Solves `(I - rho W) x = b` using the factorized `L` and `U`.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        if b.len() != self.n {
            return Err(SpxtError::DimensionMismatch {
                expected: self.n,
                got: b.len(),
                context: "SparseLuFactor::solve".to_string(),
            });
        }
        let mut x = vec![0.; self.n];
        self.solve_into(b, &mut x, &mut vec![0.; self.n], &mut vec![0.; self.n]);
        Ok(x)
    }

    pub(crate) fn solve_into(&self, b: &[f64], x: &mut [f64], y: &mut [f64], z: &mut [f64]) {
        let n = self.n;
        // Permute b into RCM coordinates: y[new_r] = b[perm[new_r]].

        for (new_r, yi) in y.iter_mut().enumerate() {
            *yi = b[self.ordering.perm[new_r]];
        }
        // Forward substitution with L (unit diagonal at row_perm[k]).
        for j in 0..n {
            let yj = y[self.row_perm[j]];
            if yj != 0.0 {
                for p in self.l_col_ptr[j]..self.l_col_ptr[j + 1] {
                    y[self.l_row_idx[p]] -= self.l_vals[p] * yj;
                }
            }
        }
        // Reorder y into pivot-step order z[k] = y[row_perm[k]].

        for k in 0..n {
            z[k] = y[self.row_perm[k]];
        }
        // Backward substitution with U (CSC column-oriented).
        for k in (0..n).rev() {
            let zk = z[k] / self.u_diag[k];
            z[k] = zk;
            if zk != 0.0 {
                for p in self.u_col_ptr[k]..self.u_col_ptr[k + 1] {
                    z[self.u_row_idx[p]] -= self.u_vals[p] * zk;
                }
            }
        }
        // Unpermute back from RCM coordinates.

        for (new_c, &zc) in z.iter().enumerate() {
            x[self.ordering.perm[new_c]] = zc;
        }
    }

    /// Computes exact `tr(W (I - rho W)^{-1})` and `tr((W (I - rho W)^{-1})^2)` for OIM SEs
    /// by solving column-by-column in parallel via `std::thread::scope`.
    pub fn trace_g_and_g2(&self, w: &SparseW) -> Result<(f64, f64)> {
        let n = self.n;
        if w.n != n {
            return Err(SpxtError::InvalidInput(
                "trace matrix and factor sizes differ".into(),
            ));
        }
        let n_threads = if n < 128 {
            1
        } else {
            std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(1)
                .min(n)
        };
        let chunk = n.div_ceil(n_threads).max(1);
        let mut partials = vec![(0.0_f64, 0.0_f64); n_threads];

        let res: Result<()> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for (tid, slot) in partials.iter_mut().enumerate() {
                let start = tid * chunk;
                let end = ((tid + 1) * chunk).min(n);
                if start >= end {
                    continue;
                }
                handles.push(s.spawn(move || -> Result<()> {
                    let mut e_j = vec![0.; n];
                    let mut rhs = vec![0.; n];
                    let mut col = vec![0.; n];
                    let mut y = vec![0.; n];
                    let mut z = vec![0.; n];
                    let (mut local_tr1, mut local_tr2) = (0., 0.);
                    for j in start..end {
                        e_j[j] = 1.;
                        w.mul_vec_into(&e_j, &mut rhs)?;
                        e_j[j] = 0.;
                        self.solve_into(&rhs, &mut col, &mut y, &mut z);
                        local_tr1 += col[j];
                        w.mul_vec_into(&col, &mut rhs)?;
                        self.solve_into(&rhs, &mut col, &mut y, &mut z);
                        local_tr2 += col[j];
                    }
                    *slot = (local_tr1, local_tr2);
                    Ok(())
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(r) => r?,
                    Err(_) => {
                        return Err(SpxtError::InvalidInput(
                            "thread panicked during trace_g_and_g2".to_string(),
                        ))
                    }
                }
            }
            Ok(())
        });
        res?;
        let tr1 = partials.iter().map(|x| x.0).sum();
        let tr2 = partials.iter().map(|x| x.1).sum();
        Ok((tr1, tr2))
    }
}

/// Pace & LeSage (2004) Chebyshev polynomial trace evaluator for `ln |I - rho W|`.
#[derive(Debug, Clone)]
pub struct ChebyshevLogDet {
    /// Dimension `N`.
    pub n: usize,
    /// Chebyshev polynomial degree `M`.
    pub order: usize,
    /// Spectral bounds `[lambda_min, lambda_max]` mapped onto `[-1, 1]`.
    pub bounds: StabilityBounds,
    /// Exact traces `tr(T_k(W_tilde))` for `k = 0..=order`.
    pub traces: Vec<f64>,
}

impl ChebyshevLogDet {
    /// Precomputes exact Chebyshev traces `tr(T_k(W_tilde))` using doubling identities
    /// `T_{2k} = 2 T_k^2 - I` and `T_{2k+1} = 2 T_{k+1} T_k - T_1` (`O(M/2)` sparse products).
    pub fn prepare(w: &SparseW, order: usize) -> Result<Self> {
        if order < 4 {
            return Err(SpxtError::InvalidInput(
                "Chebyshev order must be >= 4".to_string(),
            ));
        }
        let bounds = w.eigen_bounds()?;
        let a = bounds.lambda_min;
        let b = bounds.lambda_max;
        let alpha = 0.5 * (b - a);
        let beta = 0.5 * (a + b);

        // Build W_tilde = (W - beta * I) / alpha in CSR format.
        let w_tilde = build_shifted_scaled_w(w, -beta / alpha, 1.0 / alpha)?;
        let n = w.n;
        let half = order / 2 + 1;

        let mut traces = vec![0.0_f64; order + 1];
        traces[0] = n as f64;
        let tr_w_tilde = w_tilde.trace();
        traces[1] = tr_w_tilde;

        let mut t_prev = SparseW {
            n,
            row_ptr: (0..=n).collect(),
            col_idx: (0..n).collect(),
            vals: vec![1.0; n],
            is_row_standardized: true,
            is_symmetric: true,
        };
        let mut t_cur = w_tilde.clone();

        for k in 1..half {
            let need_even = 2 * k <= order;
            let need_odd = 2 * k < order;
            if need_even || need_odd {
                let t_cur_t = t_cur.transpose();
                if need_even {
                    let tr_sq = t_cur.trace_product_with_transpose(&t_cur_t)?;
                    traces[2 * k] = 2.0 * tr_sq - (n as f64);
                }
                if k < half && (need_odd || k + 1 < half) {
                    let t_next = chebyshev_step_parallel(&w_tilde, &t_cur, &t_prev)?;
                    if need_odd {
                        let tr_prod = t_next.trace_product_with_transpose(&t_cur_t)?;
                        traces[2 * k + 1] = 2.0 * tr_prod - tr_w_tilde;
                    }
                    t_prev = t_cur;
                    t_cur = t_next;
                }
            }
        }

        Ok(Self {
            n,
            order,
            bounds,
            traces,
        })
    }

    /// Evaluates `ln |I - rho W|` at `rho` in `O(order)` scalar operations.
    pub fn eval(&self, rho: f64) -> Result<f64> {
        if !rho.is_finite() {
            return Err(SpxtError::InvalidInput("rho must be finite".to_string()));
        }
        if rho <= self.bounds.rho_min || rho >= self.bounds.rho_max {
            return Err(SpxtError::InvalidInput(format!(
                "rho={rho} lies outside stability bounds ({:.6}, {:.6})",
                self.bounds.rho_min, self.bounds.rho_max
            )));
        }
        if rho == 0.0 {
            return Ok(0.0);
        }
        let a = self.bounds.lambda_min;
        let b = self.bounds.lambda_max;
        let alpha = 0.5 * (b - a);
        let beta = 0.5 * (a + b);

        // Compute Chebyshev coefficients c_k for f(t) = ln(1 - rho * (alpha * t + beta)) on t in [-1, 1].
        let m = self.order;
        let n_nodes = m + 1;
        let mut f_vals = Vec::with_capacity(n_nodes);
        let mut cos_theta = Vec::with_capacity(n_nodes);
        for j in 0..n_nodes {
            let theta = ((j as f64) + 0.5) * std::f64::consts::PI / (n_nodes as f64);
            let t = theta.cos();
            let arg = 1.0 - rho * (alpha * t + beta);
            if arg <= 0.0 {
                return Err(SpxtError::SingularMatrix(format!(
                    "Chebyshev node outside stability domain at rho={rho} (1 - rho*lambda={arg})"
                )));
            }
            cos_theta.push(theta);
            f_vals.push(arg.ln());
        }

        let scale = 2.0 / (n_nodes as f64);
        let mut total = 0.0_f64;
        for (k, &tr_k) in self.traces.iter().enumerate() {
            let mut sum = 0.0_f64;
            for j in 0..n_nodes {
                sum += f_vals[j] * ((k as f64) * cos_theta[j]).cos();
            }
            let ck = scale * sum;
            if k == 0 {
                total += 0.5 * ck * tr_k;
            } else {
                total += ck * tr_k;
            }
        }
        Ok(total)
    }
}

/// Pace & Barry (1999) Monte Carlo power-series trace evaluator (`O(nnz)` per probe).
#[derive(Debug, Clone)]
pub struct PaceBarryLogDet {
    /// Dimension `N`.
    pub n: usize,
    /// Power-series truncation order `M`.
    pub order: usize,
    /// Stability bounds `(rho_min, rho_max)` of `W`.
    pub bounds: StabilityBounds,
    /// Estimated/exact traces `tr(W^k)` for `k = 1..=order`.
    pub traces: Vec<f64>,
}

impl PaceBarryLogDet {
    /// Precomputes `tr(W)` (exact), `tr(W^2)` (exact), and Monte Carlo Rademacher traces
    /// for `k = 3..=order` in parallel using `std::thread::scope`.
    pub fn prepare(w: &SparseW, order: usize, probes: usize, seed: u64) -> Result<Self> {
        if order < 2 || probes == 0 {
            return Err(SpxtError::InvalidInput(
                "PaceBarry order must be >= 2 and probes >= 1".to_string(),
            ));
        }
        let bounds = w.eigen_bounds()?;
        let n = w.n;
        let mut traces = vec![0.0_f64; order + 1]; // traces[k] = tr(W^k)
        traces[1] = w.trace();
        traces[2] = w.trace_square();

        if order >= 3 {
            let n_threads = std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(1)
                .min(probes);
            let chunk = probes.div_ceil(n_threads).max(1);
            let mut thread_sums = vec![vec![0.0_f64; order + 1]; n_threads];

            let res: Result<()> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                for (tid, slot) in thread_sums.iter_mut().enumerate() {
                    let start = tid * chunk;
                    let end = ((tid + 1) * chunk).min(probes);
                    if start >= end {
                        continue;
                    }
                    handles.push(s.spawn(move || -> Result<()> {
                        let mut z0 = vec![0.0_f64; n];
                        let mut cur = vec![0.0_f64; n];
                        let mut next = vec![0.0_f64; n];
                        for r in start..end {
                            let mut rng = Rng64::from_seed(
                                seed ^ ((r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                            );
                            for x in &mut z0 {
                                *x = rng.next_rademacher();
                            }
                            cur.copy_from_slice(&z0);
                            for (k, slot_k) in slot.iter_mut().enumerate().skip(1) {
                                w.mul_vec_into(&cur, &mut next)?;
                                if k >= 3 {
                                    let dot: f64 =
                                        z0.iter().zip(next.iter()).map(|(a, b)| a * b).sum();
                                    *slot_k += dot;
                                }
                                std::mem::swap(&mut cur, &mut next);
                            }
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    match h.join() {
                        Ok(r) => r?,
                        Err(_) => {
                            return Err(SpxtError::InvalidInput(
                                "thread panicked during PaceBarryLogDet".to_string(),
                            ))
                        }
                    }
                }
                Ok(())
            });
            res?;

            let inv_p = 1.0 / (probes as f64);
            for k in 3..=order {
                let sum: f64 = thread_sums.iter().map(|v| v[k]).sum();
                traces[k] = sum * inv_p;
            }
        }

        Ok(Self {
            n,
            order,
            bounds,
            traces,
        })
    }

    /// Evaluates `ln |I - rho W| = -sum_{k=1..order} (rho^k / k) * tr(W^k)`.
    pub fn eval(&self, rho: f64) -> Result<f64> {
        if !rho.is_finite() {
            return Err(SpxtError::InvalidInput("rho must be finite".to_string()));
        }
        if rho <= self.bounds.rho_min || rho >= self.bounds.rho_max {
            return Err(SpxtError::InvalidInput(format!(
                "rho={rho} lies outside stability bounds ({:.6}, {:.6})",
                self.bounds.rho_min, self.bounds.rho_max
            )));
        }
        if rho == 0.0 {
            return Ok(0.0);
        }
        let mut sum = 0.0_f64;
        let mut rho_pow = rho;
        for (k, &trace) in self.traces.iter().enumerate().take(self.order + 1).skip(1) {
            sum -= (rho_pow / (k as f64)) * trace;
            rho_pow *= rho;
        }
        Ok(sum)
    }
}

/// Unified precomputed log-determinant evaluator across QML optimizer iterations.
#[derive(Debug, Clone)]
pub enum LogDetEvaluator {
    /// Exact Sparse LU reusing a precomputed RCM permutation.
    SparseLu {
        /// Precomputed RCM ordering.
        ordering: RcmOrdering,
    },
    /// Precomputed Chebyshev polynomial traces.
    Chebyshev(ChebyshevLogDet),
    /// Precomputed Pace-Barry MC traces.
    PaceBarry(PaceBarryLogDet),
}

impl LogDetEvaluator {
    /// Prepares the chosen log-determinant evaluator once for `w`.
    pub fn prepare(w: &SparseW, method: LogDetMethod) -> Result<Self> {
        match method {
            LogDetMethod::SparseLu => Ok(Self::SparseLu {
                ordering: RcmOrdering::from_sparse_w(w),
            }),
            LogDetMethod::Chebyshev { order } => {
                Ok(Self::Chebyshev(ChebyshevLogDet::prepare(w, order)?))
            }
            LogDetMethod::PaceBarryMc {
                order,
                probes,
                seed,
            } => Ok(Self::PaceBarry(PaceBarryLogDet::prepare(
                w, order, probes, seed,
            )?)),
        }
    }

    /// Evaluates `ln |I - rho W|`.
    pub fn eval(&self, w: &SparseW, rho: f64) -> Result<f64> {
        if rho == 0.0 {
            return Ok(0.0);
        }
        match self {
            Self::SparseLu { ordering } => {
                let lu = SparseLuFactor::factorize_with_ordering(w, rho, ordering.clone())?;
                Ok(lu.log_det)
            }
            Self::Chebyshev(c) => c.eval(rho),
            Self::PaceBarry(pb) => pb.eval(rho),
        }
    }
}

fn build_shifted_scaled_w(w: &SparseW, diag_shift: f64, scale: f64) -> Result<SparseW> {
    let n = w.n;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::with_capacity(w.nnz() + n);
    let mut vals = Vec::with_capacity(w.nnz() + n);
    row_ptr.push(0);

    for i in 0..n {
        let s = w.row_ptr[i];
        let e = w.row_ptr[i + 1];
        let mut inserted_diag = false;
        for p in s..e {
            let c = w.col_idx[p];
            if !inserted_diag && c > i {
                if diag_shift != 0.0 {
                    col_idx.push(i);
                    vals.push(diag_shift);
                }
                inserted_diag = true;
            }
            if c == i {
                let v = scale * w.vals[p] + diag_shift;
                if v != 0.0 {
                    col_idx.push(c);
                    vals.push(v);
                }
                inserted_diag = true;
            } else {
                let v = scale * w.vals[p];
                if v != 0.0 {
                    col_idx.push(c);
                    vals.push(v);
                }
            }
        }
        if !inserted_diag && diag_shift != 0.0 {
            col_idx.push(i);
            vals.push(diag_shift);
        }
        row_ptr.push(col_idx.len());
    }
    SparseW::from_csr(
        n,
        row_ptr,
        col_idx,
        vals,
        crate::sparse_w::WeightNormalization::None,
    )
}

fn chebyshev_step_parallel(
    w_tilde: &SparseW,
    t_cur: &SparseW,
    t_prev: &SparseW,
) -> Result<SparseW> {
    let n = w_tilde.n;
    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(n.max(1));
    let chunk = n.div_ceil(n_threads).max(1);

    type ChunkRows = (Vec<usize>, Vec<usize>, Vec<f64>);
    let mut chunks: Vec<ChunkRows> = vec![(Vec::new(), Vec::new(), Vec::new()); n_threads];

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for (tid, slot) in chunks.iter_mut().enumerate() {
            let start = tid * chunk;
            let end = ((tid + 1) * chunk).min(n);
            if start >= end {
                continue;
            }
            handles.push(s.spawn(move || {
                let mut marker = vec![usize::MAX; n];
                let mut acc = vec![0.0_f64; n];
                let mut row_cols: Vec<usize> = Vec::with_capacity(64);
                let mut r_counts = Vec::with_capacity(end - start);
                let mut cols = Vec::new();
                let mut vals = Vec::new();

                for i in start..end {
                    row_cols.clear();
                    for p in t_prev.row_ptr[i]..t_prev.row_ptr[i + 1] {
                        let j = t_prev.col_idx[p];
                        marker[j] = i;
                        acc[j] = -t_prev.vals[p];
                        row_cols.push(j);
                    }
                    for p_a in w_tilde.row_ptr[i]..w_tilde.row_ptr[i + 1] {
                        let m = w_tilde.col_idx[p_a];
                        let w_val = 2.0 * w_tilde.vals[p_a];
                        for p_b in t_cur.row_ptr[m]..t_cur.row_ptr[m + 1] {
                            let j = t_cur.col_idx[p_b];
                            let prod = w_val * t_cur.vals[p_b];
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
                    let before = cols.len();
                    for &j in &row_cols {
                        let v = acc[j];
                        if v.abs() > 1e-16 {
                            cols.push(j);
                            vals.push(v);
                        }
                    }
                    r_counts.push(cols.len() - before);
                }
                *slot = (r_counts, cols, vals);
            }));
        }
        for h in handles {
            let _ = h.join();
        }
    });

    let total_nnz: usize = chunks.iter().map(|c| c.1.len()).sum();
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::with_capacity(total_nnz);
    let mut vals = Vec::with_capacity(total_nnz);
    row_ptr.push(0);
    for (r_counts, c_chunk, v_chunk) in chunks {
        for cnt in r_counts {
            row_ptr.push(row_ptr[row_ptr.len() - 1] + cnt);
        }
        col_idx.extend_from_slice(&c_chunk);
        vals.extend_from_slice(&v_chunk);
    }

    Ok(SparseW {
        n,
        row_ptr,
        col_idx,
        vals,
        is_row_standardized: false,
        is_symmetric: false,
    })
}
