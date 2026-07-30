mod compact;
mod scalar;
mod storage;

pub use compact::{QuantizationKind, QuantizedIndex};
pub use scalar::ScalarQuantizedIndex;
pub(crate) use storage::QuantizedStorage;
