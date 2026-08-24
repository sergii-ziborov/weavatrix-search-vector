#![deny(unsafe_op_in_unsafe_fn)]

mod convert;
mod mutable;

use convert::{
    ConfigView, SnapshotView, argument, decode_config, decode_keys, decode_policy, encode_hits,
    engine, serialization, split_vectors,
};
use napi::Result;
use napi::bindgen_prelude::{Float32Array, Float64Array};
use napi_derive::napi;
use weavatrix_search_vector::VectorIndex;

pub use mutable::NativeMutableIndex;

/// One flattened batch result: `[key, distance, ...]` plus per-query counts.
#[napi(object)]
pub struct BatchHits {
    pub flat: Float64Array,
    pub counts: Vec<u32>,
}

/// An immutable, deterministic HNSW candidate index.
#[napi]
pub struct NativeVectorIndex {
    index: VectorIndex,
}

#[napi]
impl NativeVectorIndex {
    /// Builds an index from a flat scalar buffer and its parallel key array.
    #[napi(factory)]
    pub fn build(keys: Float64Array, vectors: Float32Array, config_json: String) -> Result<Self> {
        let config = decode_config(&config_json)?;
        let keys = decode_keys(&keys)?;
        let pairs = split_vectors(&vectors, &keys, config.dimensions)?;
        let index = VectorIndex::build(config, &pairs).map_err(engine)?;
        Ok(Self { index })
    }

    /// Opens a saved snapshot into resident memory.
    #[napi(factory)]
    pub fn load(path: String) -> Result<Self> {
        Ok(Self {
            index: VectorIndex::load(path).map_err(engine)?,
        })
    }

    /// Reads a snapshot header without loading vectors or graphs.
    #[napi]
    pub fn read_metadata(path: String) -> Result<String> {
        let metadata = VectorIndex::read_metadata(path).map_err(engine)?;
        serde_json::to_string(&SnapshotView::from(&metadata)).map_err(serialization)
    }

    #[napi(getter)]
    pub fn size(&self) -> Result<u32> {
        u32::try_from(self.index.len()).map_err(engine)
    }

    #[napi(getter)]
    pub fn dimensions(&self) -> Result<u32> {
        u32::try_from(self.index.dimensions()).map_err(engine)
    }

    #[napi(getter)]
    pub fn estimated_memory_bytes(&self) -> f64 {
        self.index.estimated_memory_bytes() as f64
    }

    #[napi]
    pub fn config_json(&self) -> Result<String> {
        serde_json::to_string(&ConfigView::from(self.index.config())).map_err(serialization)
    }

    /// Returns every stable key in ascending order.
    #[napi]
    pub fn keys(&self) -> Float64Array {
        Float64Array::new(self.index.keys().map(|key| key as f64).collect())
    }

    /// Returns the normalized stored vector for `key`.
    #[napi]
    pub fn vector(&self, key: f64) -> Result<Option<Float32Array>> {
        let key = convert::decode_key(key)?;
        Ok(self
            .index
            .vector(key)
            .map(|vector| Float32Array::new(vector.to_vec())))
    }

    /// Returns approximate top-`count` hits, or exact hits under
    /// `{ "exact": true }`.
    #[napi]
    pub fn search(
        &self,
        query: Float32Array,
        count: u32,
        policy_json: Option<String>,
    ) -> Result<Float64Array> {
        let policy = decode_policy(policy_json.as_deref())?;
        let count = count as usize;
        let hits = if policy.is_exact() {
            self.index.search_exact(&query, count)
        } else {
            self.index
                .search_with_policy(&query, count, policy.policy(self.index.config()))
        }
        .map_err(engine)?;
        Ok(Float64Array::new(encode_hits(&hits)))
    }

    /// Searches independent queries laid out back to back in one buffer.
    #[napi]
    pub fn search_batch(
        &self,
        queries: Float32Array,
        count: u32,
        policy_json: Option<String>,
    ) -> Result<BatchHits> {
        let policy = decode_policy(policy_json.as_deref())?;
        let dimensions = self.index.dimensions();
        if dimensions == 0 || !queries.len().is_multiple_of(dimensions) {
            return Err(argument(
                "the query buffer length must be a multiple of the index dimensions",
            ));
        }
        let slices = queries.chunks_exact(dimensions).collect::<Vec<_>>();
        let batches = self
            .index
            .search_batch_with_policy(&slices, count as usize, policy.policy(self.index.config()))
            .map_err(engine)?;
        let mut flat = Vec::new();
        let mut counts = Vec::with_capacity(batches.len());
        for hits in &batches {
            counts.push(u32::try_from(hits.len()).map_err(engine)?);
            flat.extend(encode_hits(hits));
        }
        Ok(BatchHits {
            flat: Float64Array::new(flat),
            counts,
        })
    }

    /// Saves the index atomically under one checksum.
    #[napi]
    pub fn save(&self, path: String) -> Result<()> {
        self.index.save(path).map_err(engine)
    }
}
