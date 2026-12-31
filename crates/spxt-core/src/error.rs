//! Error types for `spxt-core`.

use std::fmt;

/// Result alias for `spxt-core` operations.
pub type Result<T> = std::result::Result<T, SpxtError>;

/// Errors returned by `spxt-core` estimators, sparse linear algebra, and parsers.
#[derive(Debug, Clone, PartialEq)]
pub enum SpxtError {
    /// Input arrays, model options, or spatial parameters are invalid.
    InvalidInput(String),
    /// Vector or matrix dimensions do not match.
    DimensionMismatch {
        /// Expected dimension or length.
        expected: usize,
        /// Observed dimension or length.
        got: usize,
        /// Descriptive context.
        context: String,
    },
    /// Matrix or spatial operator `(I - rho W)` is singular or numerically rank-deficient.
    SingularMatrix(String),
    /// Iterative optimizer or solver failed to converge.
    NonConvergence {
        /// Number of iterations attempted.
        iterations: usize,
        /// Final residual or step norm.
        residual: f64,
    },
    /// JSON or CSV parsing error.
    ParseError(String),
    /// I/O failure.
    IoError(String),
}

impl fmt::Display for SpxtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::DimensionMismatch {
                expected,
                got,
                context,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected}, got {got}"
            ),
            Self::SingularMatrix(msg) => write!(f, "singular matrix: {msg}"),
            Self::NonConvergence {
                iterations,
                residual,
            } => write!(
                f,
                "solver did not converge after {iterations} iterations (residual={residual:.3e})"
            ),
            Self::ParseError(msg) => write!(f, "parse error: {msg}"),
            Self::IoError(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for SpxtError {}

impl From<std::io::Error> for SpxtError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError(err.to_string())
    }
}
