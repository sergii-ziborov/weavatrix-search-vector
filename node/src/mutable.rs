//! The mutable, persistable index class exposed to Node.js and Bun.

use crate::convert::{
    ConfigView, decode_config, decode_filter, decode_key, decode_keys, decode_metadata,
    decode_metadata_list, encode_hits, encode_metadata, engine, outcome_name, serialization,
    split_vectors,
};
use napi::Result;
use napi::bindgen_prelude::{Float32Array, Float64Array};
use napi_derive::napi;
use weavatrix_search_vector::{MutableVectorIndex, VectorRecord};

/// A thread-safe mutable overlay with an exact delta and tombstones.
#[napi]
pub struct NativeMutableIndex {
    index: MutableVectorIndex,
}

#[napi]
impl NativeMutableIndex {
    #[napi(factory)]
    pub fn build(
        keys: Float64Array,
        vectors: Float32Array,
        config_json: String,
        metadata_json: Option<String>,
    ) -> Result<Self> {
        let config = decode_config(&config_json)?;
        let keys = decode_keys(&keys)?;
        let pairs = split_vectors(&vectors, &keys, config.dimensions)?;
        let metadata = decode_metadata_list(metadata_json.as_deref(), pairs.len())?;
        let records = pairs
            .into_iter()
            .zip(metadata)
            .map(|((key, vector), metadata)| VectorRecord {
                key,
                vector: vector.to_vec(),
                metadata,
            })
            .collect::<Vec<_>>();
        Ok(Self {
            index: MutableVectorIndex::build(config, &records).map_err(engine)?,
        })
    }

    /// Loads vectors, graphs, delta, and metadata from one bundle file.
    #[napi(factory)]
    pub fn load(path: String) -> Result<Self> {
        Ok(Self {
            index: MutableVectorIndex::load(path).map_err(engine)?,
        })
    }

    /// Saves base and sealed graphs, staged vectors, tombstones, and metadata
    /// atomically under one checksum, without forcing compaction.
    #[napi]
    pub fn save(&self, path: String) -> Result<()> {
        self.index.save(path).map_err(engine)
    }

    #[napi(getter)]
    pub fn size(&self) -> Result<u32> {
        u32::try_from(self.index.len()).map_err(engine)
    }

    #[napi(getter)]
    pub fn delta_size(&self) -> Result<u32> {
        u32::try_from(self.index.delta_len()).map_err(engine)
    }

    #[napi(getter)]
    pub fn staged_size(&self) -> Result<u32> {
        u32::try_from(self.index.staged_len()).map_err(engine)
    }

    #[napi(getter)]
    pub fn sealed_size(&self) -> Result<u32> {
        u32::try_from(self.index.sealed_len()).map_err(engine)
    }

    #[napi]
    pub fn config_json(&self) -> Result<String> {
        serde_json::to_string(&ConfigView::from(self.index.config())).map_err(serialization)
    }

    #[napi]
    pub fn insert(
        &self,
        key: f64,
        vector: Float32Array,
        metadata_json: Option<String>,
    ) -> Result<()> {
        self.index
            .insert(
                decode_key(key)?,
                &vector,
                decode_metadata(metadata_json.as_deref())?,
            )
            .map_err(engine)
    }

    #[napi]
    pub fn upsert(
        &self,
        key: f64,
        vector: Float32Array,
        metadata_json: Option<String>,
    ) -> Result<String> {
        self.index
            .upsert(
                decode_key(key)?,
                &vector,
                decode_metadata(metadata_json.as_deref())?,
            )
            .map(|outcome| outcome_name(outcome).to_owned())
            .map_err(engine)
    }

    #[napi]
    pub fn insert_batch(
        &self,
        keys: Float64Array,
        vectors: Float32Array,
        metadata_json: Option<String>,
    ) -> Result<()> {
        let records = self.records(&keys, &vectors, metadata_json.as_deref())?;
        self.index.insert_batch(&records).map_err(engine)
    }

    #[napi]
    pub fn upsert_batch(
        &self,
        keys: Float64Array,
        vectors: Float32Array,
        metadata_json: Option<String>,
    ) -> Result<Vec<String>> {
        let records = self.records(&keys, &vectors, metadata_json.as_deref())?;
        Ok(self
            .index
            .upsert_batch(&records)
            .map_err(engine)?
            .into_iter()
            .map(|outcome| outcome_name(outcome).to_owned())
            .collect())
    }

    #[napi]
    pub fn delete(&self, key: f64) -> Result<bool> {
        Ok(self.index.delete(decode_key(key)?))
    }

    #[napi]
    pub fn delete_batch(&self, keys: Float64Array) -> Result<u32> {
        let keys = decode_keys(&keys)?;
        u32::try_from(self.index.delete_batch(&keys)).map_err(engine)
    }

    #[napi]
    pub fn rename(&self, from: f64, to: f64) -> Result<bool> {
        self.index
            .rename(decode_key(from)?, decode_key(to)?)
            .map_err(engine)
    }

    #[napi]
    pub fn set_metadata(&self, key: f64, metadata_json: Option<String>) -> Result<()> {
        self.index
            .set_metadata(decode_key(key)?, decode_metadata(metadata_json.as_deref())?)
            .map_err(engine)
    }

    #[napi]
    pub fn metadata_json(&self, key: f64) -> Result<Option<String>> {
        self.index
            .metadata(decode_key(key)?)
            .map(|metadata| encode_metadata(&metadata))
            .transpose()
    }

    #[napi]
    pub fn search(&self, query: Float32Array, count: u32) -> Result<Float64Array> {
        let hits = self.index.search(&query, count as usize).map_err(engine)?;
        Ok(Float64Array::new(encode_hits(&hits)))
    }

    #[napi]
    pub fn search_filtered(
        &self,
        query: Float32Array,
        count: u32,
        filter_json: String,
    ) -> Result<Float64Array> {
        let filter = decode_filter(&filter_json)?;
        let hits = self
            .index
            .search_filtered(&query, count as usize, &filter)
            .map_err(engine)?;
        Ok(Float64Array::new(encode_hits(&hits)))
    }

    /// Folds the exact delta into an immutable sealed layer.
    #[napi]
    pub fn seal_delta(&self) -> Result<()> {
        self.index.seal_delta().map_err(engine)
    }

    /// Rebuilds one immutable base from base, sealed layer, and delta.
    #[napi]
    pub fn compact(&self) -> Result<()> {
        self.index.compact().map_err(engine)
    }

    #[napi]
    pub fn should_compact(&self, maximum_delta: u32) -> bool {
        self.index.should_compact(maximum_delta as usize)
    }

    fn records(
        &self,
        keys: &[f64],
        vectors: &[f32],
        metadata_json: Option<&str>,
    ) -> Result<Vec<VectorRecord>> {
        let keys = decode_keys(keys)?;
        let pairs = split_vectors(vectors, &keys, self.index.config().dimensions)?;
        let metadata = decode_metadata_list(metadata_json, pairs.len())?;
        Ok(pairs
            .into_iter()
            .zip(metadata)
            .map(|((key, vector), metadata)| VectorRecord {
                key,
                vector: vector.to_vec(),
                metadata,
            })
            .collect())
    }
}
