#![deny(unsafe_code)]
#![doc = include_str!("../README.md")]

mod bundle;
mod config;
mod distributed;
mod embedding;
mod error;
mod exact;
mod graph;
mod hnsw;
mod metadata;
#[allow(unsafe_code)]
mod mmap;
mod multi;
mod multi_io;
mod mutable;
mod parallel;
mod quantized;
mod quantized_io;
#[allow(unsafe_code)]
mod simd;
mod storage;
mod vector;

pub use bundle::IndexBundle;
pub use config::{DistanceMetric, IndexConfig};
pub use distributed::{DistributedConfig, DistributedIndex, SearchShard};
pub use embedding::{EmbeddingIndex, EmbeddingProvider};
pub use error::SearchError;
pub use exact::ExactIndex;
pub use graph::{KnnGraph, NeighborEdge};
pub use hnsw::{FilterSearchPolicy, SearchPolicy, VectorIndex};
pub use metadata::{Metadata, MetadataFilter, MetadataIndex, MetadataValue};
pub use multi::{MultiSearchHit, MultiVectorIndex, MultiVectorKey, MultiVectorRef};
pub use mutable::{MutableVectorIndex, MutationOutcome, VectorRecord};
pub use quantized::{QuantizationKind, QuantizedIndex, ScalarQuantizedIndex};
pub use storage::{MappedVectorIndex, SnapshotMetadata, SnapshotValidation};

/// One nearest-neighbor result. Lower distance is better.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchHit {
    /// Stable caller-provided vector key.
    pub key: u64,
    /// Distance under the configured metric. Cosine is in `0.0..=2.0`,
    /// squared Euclidean is non-negative, and dot distance is the negative
    /// inner product.
    pub distance: f32,
}
