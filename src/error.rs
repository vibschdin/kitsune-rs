//! Unified error types and [`Result`] alias for `kitsune-rs`.

use std::io;
use thiserror::Error;

/// Unified error type for `kitsune-rs`.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum KitsuneError {
    /// Underlying I/O error while reading packet captures or model files.
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),

    /// Malformed or unsupported packet capture / TSV input.
    #[error("Parse error: {0}")]
    Parse(String),

    /// Stream table capacity limit exceeded in [`IncStatDB`](crate::after_image::IncStatDB).
    #[error("AfterImage stream table capacity exceeded (key='{key}', limit={limit})")]
    CapacityExceeded {
        /// Composite `(id, lambda)` key that triggered the capacity limit.
        key: String,
        /// Configured maximum number of live 1D entries in the table.
        limit: usize,
    },

    /// Invalid configuration parameter or input vector dimension mismatch.
    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),

    /// Attempted to execute `KitNET` before a feature map was learned or provided.
    #[error(
        "KitNET cannot execute because a feature mapping has not yet been learned or provided; call process() or train() first"
    )]
    ModelNotReady,

    /// Serialization / deserialization error when `serde` feature is enabled.
    #[cfg(feature = "serde")]
    #[error("Serialization error: {0}")]
    Serde(#[from] serde_json::Error),
}

/// Convenience result alias for `kitsune-rs`.
pub type Result<T> = std::result::Result<T, KitsuneError>;
