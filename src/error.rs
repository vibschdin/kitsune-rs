//! Unified error types and [`Result`] alias for `kitsune-rs`.

use std::fmt;
use std::io;

/// Unified error type for `kitsune-rs`.
#[derive(Debug)]
#[non_exhaustive]
pub enum KitsuneError {
    /// Underlying I/O error while reading packet captures or model files.
    Io(io::Error),

    /// Malformed or unsupported packet capture / TSV input.
    Parse(String),

    /// Stream table capacity limit exceeded in [`IncStatDB`](crate::after_image::IncStatDB).
    CapacityExceeded {
        /// Composite `(id, lambda)` key that triggered the capacity limit.
        key: String,
        /// Configured maximum number of live 1D entries in the table.
        limit: usize,
    },

    /// Invalid configuration parameter or input vector dimension mismatch.
    InvalidParameter(String),

    /// Attempted to execute `KitNET` before a feature map was learned or provided.
    ModelNotReady,

    /// Serialization / deserialization error when `serde` feature is enabled.
    #[cfg(feature = "serde")]
    Serde(serde_json::Error),
}

impl fmt::Display for KitsuneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::Parse(msg) => write!(f, "Parse error: {msg}"),
            Self::CapacityExceeded { key, limit } => {
                write!(
                    f,
                    "AfterImage stream table capacity exceeded (key='{key}', limit={limit})"
                )
            }
            Self::InvalidParameter(msg) => write!(f, "Invalid parameter: {msg}"),
            Self::ModelNotReady => f.write_str(
                "KitNET cannot execute because a feature mapping has not yet been learned or provided; call process() or train() first",
            ),
            #[cfg(feature = "serde")]
            Self::Serde(err) => write!(f, "Serialization error: {err}"),
        }
    }
}

impl std::error::Error for KitsuneError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            #[cfg(feature = "serde")]
            Self::Serde(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for KitsuneError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

#[cfg(feature = "serde")]
impl From<serde_json::Error> for KitsuneError {
    fn from(err: serde_json::Error) -> Self {
        Self::Serde(err)
    }
}

/// Convenience result alias for `kitsune-rs`.
pub type Result<T> = std::result::Result<T, KitsuneError>;
