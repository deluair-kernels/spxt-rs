//! Sparse-matrix spatial panel econometrics engine in Pure Base Rust (`std`-only).
//!
//! # Capabilities
//! - [`sparse_w`]: Compressed Sparse Row (CSR) spatial weight matrices (`RowStandardized`,
//!   `MinMax`, `Spectral`, Rook/Queen grids, k-NN, inverse-distance), sparse matrix products,
//!   and Arnoldi/QR eigenvalue stability intervals `(1 / lambda_min, 1 / lambda_max)`.
//! - [`logdet`]: Exact Gilbert-Peierls sparse LU (`I - rho W`) with Reverse Cuthill-McKee
//!   ordering, Pace & LeSage (2004) Chebyshev polynomial trace approximation, and Pace & Barry
//!   (1999) `O(nnz)` Rademacher Monte Carlo trace log-determinants.
//! - [`qml`]: Spatial Panel Quasi-Maximum Likelihood (`spxtregress`, `xsmle`) supporting
//!   `SAR`, `SEM`, `SDM`, and `SAC` with `Pooled`, `IndividualFe`, `TimeFe`, `TwoWayFe`
//!   (Lee & Yu 2010 orthonormal transformation and analytical bias correction), Baltagi-Song-Koh /
//!   Kapoor-Kelejian-Prucha `RandomEffects`, dynamic space-time panels with Yu, de Jong & Lee
//!   (2008) finite-`T` bias correction, `OIM` / `HuberWhite` / `Cluster` covariance, and the
//!   Mutl & Pfaffermayr (2011) Spatial Hausman test.
//! - [`gs2sls`]: Kelejian & Prucha (1998, 2010) Generalized Spatial 2SLS (`spivregress`) with
//!   multiple weight matrices `W1, W2`, spatial-lag instruments `[X, WX, W^2X]`, user-supplied
//!   endogenous regressors & external instruments, and heteroskedastic-consistent KP-GMM.
//! - [`impact`]: LeSage & Pace (2009) spillover impact decomposition (`estat impact`) for static
//!   and dynamic (short-run + long-run) models using exact sparse LU solves or Neumann power
//!   series with parallel (`std::thread::scope`) Krinsky-Robb Monte Carlo and Delta-method SEs.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod chain;
pub mod error;
pub mod gs2sls;
pub mod impact;
mod iv_vcov;
pub use iv_vcov::IvVcov;
pub mod json;
pub mod linalg;
pub mod logdet;
pub mod qml;
pub mod sparse_w;

pub use error::{Result, SpxtError};
pub use gs2sls::{
    estimate_gs2sls, estimate_gs2sls_with_vcov, EndogIvInput, Gs2slsConfig, Gs2slsResult,
};
pub use impact::{
    compute_impacts, compute_impacts_from_gs2sls, compute_impacts_from_qml, ImpactConfig,
    ImpactMeasure, ImpactModelSpec, ImpactReport, ImpactSeMethod, ImpactTraceMethod,
    RegressorImpact,
};
pub use logdet::{
    log_det_i_minus_rho_w, ChebyshevLogDet, LogDetEvaluator, LogDetMethod, PaceBarryLogDet,
    RcmOrdering, SparseLuFactor,
};
pub use qml::{
    estimate_qml, spatial_hausman_test, CoefEstimate, HausmanTestResult, LeeYuMode, PanelEffect,
    QmlConfig, QmlResult, SpatialModel, SpatialPanelData, VcovType,
};
pub use sparse_w::{DistanceMetric, SparseW, StabilityBounds, WeightNormalization};
