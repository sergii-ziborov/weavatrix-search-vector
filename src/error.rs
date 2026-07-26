use std::fmt;

/// Typed build and query failures.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SearchError {
    /// The supplied [`crate::IndexConfig`] cannot construct a valid index.
    InvalidConfig(&'static str),
    /// A vector or query did not match the configured dimensionality.
    DimensionMismatch {
        /// Required number of components.
        expected: usize,
        /// Observed number of components.
        actual: usize,
        /// Input-vector position, or `None` when validating a query.
        vector: Option<usize>,
    },
    /// A vector or query component was NaN or infinite.
    NonFiniteValue {
        /// Input-vector position, or `None` when validating a query.
        vector: Option<usize>,
        /// Position of the invalid component.
        dimension: usize,
    },
    /// A stored vector or query had zero magnitude.
    ZeroVector {
        /// Input-vector position, or `None` when validating a query.
        vector: Option<usize>,
    },
    /// More than one stored vector used the same caller-provided key.
    DuplicateKey(u64),
    /// Index sizes or degree arithmetic exceeded supported capacity.
    CapacityOverflow,
    /// A fallible reservation for index or query storage failed.
    AllocationFailed,
    /// A bounded build or query worker panicked.
    WorkerPanic,
}

impl fmt::Display for SearchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(formatter, "invalid index config: {message}"),
            Self::DimensionMismatch {
                expected,
                actual,
                vector,
            } => match vector {
                Some(vector) => write!(
                    formatter,
                    "vector {vector} has {actual} dimensions; expected {expected}"
                ),
                None => write!(
                    formatter,
                    "query has {actual} dimensions; expected {expected}"
                ),
            },
            Self::NonFiniteValue { vector, dimension } => match vector {
                Some(vector) => {
                    write!(
                        formatter,
                        "vector {vector} has a non-finite value at dimension {dimension}"
                    )
                }
                None => write!(
                    formatter,
                    "query has a non-finite value at dimension {dimension}"
                ),
            },
            Self::ZeroVector {
                vector: Some(vector),
            } => {
                write!(formatter, "vector {vector} has zero magnitude")
            }
            Self::ZeroVector { vector: None } => formatter.write_str("query has zero magnitude"),
            Self::DuplicateKey(key) => write!(formatter, "duplicate vector key {key}"),
            Self::CapacityOverflow => formatter.write_str("index capacity arithmetic overflowed"),
            Self::AllocationFailed => formatter.write_str("index allocation failed"),
            Self::WorkerPanic => formatter.write_str("a bounded vector-search worker panicked"),
        }
    }
}

impl std::error::Error for SearchError {}
