use crate::metadata::{Metadata, MetadataFilter, MetadataIndex};
use crate::simd::DistanceKernel;
use crate::vector::{distance, squared_norm};
use crate::{DistanceMetric, IndexConfig, SearchError, SearchHit, VectorIndex};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{Arc, RwLock};

/// Owned vector plus optional filter metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorRecord {
    pub key: u64,
    pub vector: Vec<f32>,
    pub metadata: Metadata,
}

impl VectorRecord {
    #[must_use]
    pub fn new(key: u64, vector: Vec<f32>) -> Self {
        Self {
            key,
            vector,
            metadata: Metadata::new(),
        }
    }
}

/// Result of an upsert operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MutationOutcome {
    Inserted,
    Updated,
}

/// Thread-safe mutable overlay over an immutable HNSW base.
///
/// Inserts and updates are searched exactly from a bounded delta. Deletions
/// are tombstones. [`Self::compact`] deterministically folds both into a new
/// immutable base without making readers observe a partial rebuild.
#[derive(Debug)]
pub struct MutableVectorIndex {
    config: IndexConfig,
    state: RwLock<MutableState>,
    distance_kernel: DistanceKernel,
}

#[derive(Debug)]
struct MutableState {
    base: Arc<VectorIndex>,
    pending: BTreeMap<u64, Vec<f32>>,
    deleted: BTreeSet<u64>,
    metadata: MetadataIndex,
    generation: u64,
}

impl MutableVectorIndex {
    /// Builds a mutable index and preserves supplied metadata.
    ///
    /// # Errors
    ///
    /// Returns typed config, vector, allocation, capacity, or duplicate-key
    /// errors.
    pub fn build(config: IndexConfig, records: &[VectorRecord]) -> Result<Self, SearchError> {
        let vectors = records
            .iter()
            .map(|record| (record.key, record.vector.as_slice()))
            .collect::<Vec<_>>();
        let base = Arc::new(VectorIndex::build(config.clone(), &vectors)?);
        let mut metadata = MetadataIndex::new();
        for record in records {
            if !record.metadata.is_empty() {
                metadata.insert(record.key, record.metadata.clone());
            }
        }
        Ok(Self {
            config,
            state: RwLock::new(MutableState {
                base,
                pending: BTreeMap::new(),
                deleted: BTreeSet::new(),
                metadata,
                generation: 0,
            }),
            distance_kernel: DistanceKernel::detect(),
        })
    }

    /// Wraps an existing immutable index with an empty mutable delta.
    #[must_use]
    pub fn from_index(index: VectorIndex) -> Self {
        let config = index.config().clone();
        Self {
            config,
            state: RwLock::new(MutableState {
                base: Arc::new(index),
                pending: BTreeMap::new(),
                deleted: BTreeSet::new(),
                metadata: MetadataIndex::new(),
                generation: 0,
            }),
            distance_kernel: DistanceKernel::detect(),
        }
    }

    /// Loads an immutable snapshot and opens an empty mutable delta.
    ///
    /// # Errors
    ///
    /// Returns typed snapshot or storage errors.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, SearchError> {
        Ok(Self::from_index(VectorIndex::load(path)?))
    }

    #[must_use]
    pub const fn config(&self) -> &IndexConfig {
        &self.config
    }

    #[must_use]
    pub fn len(&self) -> usize {
        let state = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        current_len(&state)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn delta_len(&self) -> usize {
        let state = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.pending.len().saturating_add(state.deleted.len())
    }

    #[must_use]
    pub fn should_compact(&self, maximum_delta: usize) -> bool {
        self.delta_len() >= maximum_delta
    }

    /// Inserts a new key.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::DuplicateKey`] when the live key already exists,
    /// or a typed vector validation error.
    pub fn insert(&self, key: u64, vector: &[f32], metadata: Metadata) -> Result<(), SearchError> {
        let normalized = prepare_vector(self.config.dimensions, self.config.metric, vector)?;
        let mut state = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if key_exists(&state, key) {
            return Err(SearchError::DuplicateKey(key));
        }
        state.deleted.remove(&key);
        state.pending.insert(key, normalized);
        if metadata.is_empty() {
            state.metadata.remove(key);
        } else {
            state.metadata.insert(key, metadata);
        }
        state.generation = state.generation.wrapping_add(1);
        Ok(())
    }

    /// Inserts or replaces one key without rebuilding the immutable base.
    ///
    /// # Errors
    ///
    /// Returns a typed vector validation error.
    pub fn upsert(
        &self,
        key: u64,
        vector: &[f32],
        metadata: Metadata,
    ) -> Result<MutationOutcome, SearchError> {
        let normalized = prepare_vector(self.config.dimensions, self.config.metric, vector)?;
        let mut state = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let outcome = if key_exists(&state, key) {
            MutationOutcome::Updated
        } else {
            MutationOutcome::Inserted
        };
        state.deleted.remove(&key);
        state.pending.insert(key, normalized);
        if metadata.is_empty() {
            state.metadata.remove(key);
        } else {
            state.metadata.insert(key, metadata);
        }
        state.generation = state.generation.wrapping_add(1);
        Ok(outcome)
    }

    /// Tombstones a live key. Returns whether a vector was removed.
    pub fn delete(&self, key: u64) -> bool {
        let mut state = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !key_exists(&state, key) {
            return false;
        }
        state.pending.remove(&key);
        if state.base.vector(key).is_some() {
            state.deleted.insert(key);
        }
        state.metadata.remove(key);
        state.generation = state.generation.wrapping_add(1);
        true
    }

    /// Replaces metadata without changing the vector.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::MissingKey`] when `key` is not live.
    pub fn set_metadata(&self, key: u64, metadata: Metadata) -> Result<(), SearchError> {
        let mut state = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !key_exists(&state, key) {
            return Err(SearchError::MissingKey(key));
        }
        if metadata.is_empty() {
            state.metadata.remove(key);
        } else {
            state.metadata.insert(key, metadata);
        }
        state.generation = state.generation.wrapping_add(1);
        Ok(())
    }

    #[must_use]
    pub fn metadata(&self, key: u64) -> Option<Metadata> {
        let state = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.metadata.get(key).cloned()
    }

    /// Searches the immutable base and exact delta, then deterministically
    /// merges equal keys.
    ///
    /// # Errors
    ///
    /// Returns a typed query or allocation error.
    pub fn search(&self, query: &[f32], count: usize) -> Result<Vec<SearchHit>, SearchError> {
        self.search_where(query, count, |_| true)
    }

    /// Searches only records matching `filter`.
    ///
    /// # Errors
    ///
    /// Returns a typed query or allocation error.
    pub fn search_filtered(
        &self,
        query: &[f32],
        count: usize,
        filter: &MetadataFilter,
    ) -> Result<Vec<SearchHit>, SearchError> {
        let state = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.search_locked(&state, query, count, |key| {
            state.metadata.matches(key, filter)
        })
    }

    /// Deterministically rebuilds the immutable base. Concurrent mutations are
    /// detected and retried without losing updates.
    ///
    /// # Errors
    ///
    /// Returns a build error or [`SearchError::MutationConflict`] after three
    /// conflicting rebuilds.
    pub fn compact(&self) -> Result<(), SearchError> {
        for _ in 0..3 {
            let (generation, base, pending, deleted) = {
                let state = self
                    .state
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                (
                    state.generation,
                    Arc::clone(&state.base),
                    state.pending.clone(),
                    state.deleted.clone(),
                )
            };
            let mut owned = Vec::new();
            owned
                .try_reserve_exact(
                    base.len()
                        .saturating_sub(deleted.len())
                        .saturating_add(pending.len()),
                )
                .map_err(|_| SearchError::AllocationFailed)?;
            for key in base.keys() {
                if deleted.contains(&key) || pending.contains_key(&key) {
                    continue;
                }
                let vector = base.vector(key).ok_or(SearchError::MissingKey(key))?;
                owned.push((key, vector.to_vec()));
            }
            owned.extend(pending.iter().map(|(key, vector)| (*key, vector.clone())));
            owned.sort_unstable_by_key(|record| record.0);
            let borrowed = owned
                .iter()
                .map(|(key, vector)| (*key, vector.as_slice()))
                .collect::<Vec<_>>();
            let rebuilt = Arc::new(VectorIndex::build(self.config.clone(), &borrowed)?);
            let mut state = self
                .state
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.generation != generation {
                continue;
            }
            state.base = rebuilt;
            state.pending.clear();
            state.deleted.clear();
            return Ok(());
        }
        Err(SearchError::MutationConflict)
    }

    /// Compacts and saves a complete immutable snapshot.
    ///
    /// # Errors
    ///
    /// Returns a compaction or storage error.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), SearchError> {
        self.compact()?;
        let state = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.base.save(path)
    }

    fn search_where<F>(
        &self,
        query: &[f32],
        count: usize,
        accepts: F,
    ) -> Result<Vec<SearchHit>, SearchError>
    where
        F: Fn(u64) -> bool,
    {
        let state = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.search_locked(&state, query, count, accepts)
    }

    fn search_locked<F>(
        &self,
        state: &MutableState,
        query: &[f32],
        count: usize,
        accepts: F,
    ) -> Result<Vec<SearchHit>, SearchError>
    where
        F: Fn(u64) -> bool,
    {
        if query.len() != self.config.dimensions {
            return Err(SearchError::DimensionMismatch {
                expected: self.config.dimensions,
                actual: query.len(),
                vector: None,
            });
        }
        let query_squared_norm = squared_norm(query, None)?;
        if self.config.metric == DistanceMetric::Cosine && query_squared_norm == 0.0 {
            return Err(SearchError::ZeroVector { vector: None });
        }
        let live_count = current_len(state);
        let limit = count.min(live_count);
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut hits = state.base.search_filtered(query, limit, |key| {
            !state.deleted.contains(&key) && !state.pending.contains_key(&key) && accepts(key)
        })?;
        hits.try_reserve(state.pending.len())
            .map_err(|_| SearchError::AllocationFailed)?;
        hits.extend(
            state
                .pending
                .iter()
                .filter(|(key, _)| accepts(**key))
                .map(|(key, vector)| {
                    let vector_squared_norm = if self.config.metric == DistanceMetric::Cosine {
                        1.0
                    } else {
                        squared_norm(vector, None).expect("validated pending vector")
                    };
                    SearchHit {
                        key: *key,
                        distance: distance(
                            self.distance_kernel,
                            self.config.metric,
                            vector,
                            vector_squared_norm,
                            query,
                            query_squared_norm,
                        ),
                    }
                }),
        );
        hits.sort_unstable_by(|left, right| {
            left.distance
                .total_cmp(&right.distance)
                .then_with(|| left.key.cmp(&right.key))
        });
        hits.dedup_by_key(|hit| hit.key);
        hits.truncate(limit);
        Ok(hits)
    }
}

fn prepare_vector(
    dimensions: usize,
    metric: DistanceMetric,
    vector: &[f32],
) -> Result<Vec<f32>, SearchError> {
    if vector.len() != dimensions {
        return Err(SearchError::DimensionMismatch {
            expected: dimensions,
            actual: vector.len(),
            vector: Some(0),
        });
    }
    let squared = squared_norm(vector, Some(0))?;
    if metric == DistanceMetric::Cosine && squared == 0.0 {
        return Err(SearchError::ZeroVector { vector: Some(0) });
    }
    let mut prepared = Vec::new();
    prepared
        .try_reserve_exact(dimensions)
        .map_err(|_| SearchError::AllocationFailed)?;
    if metric == DistanceMetric::Cosine {
        let inverse = squared.sqrt().recip();
        prepared.extend(vector.iter().map(|value| value * inverse));
    } else {
        prepared.extend_from_slice(vector);
    }
    Ok(prepared)
}

fn key_exists(state: &MutableState, key: u64) -> bool {
    state.pending.contains_key(&key)
        || (!state.deleted.contains(&key) && state.base.vector(key).is_some())
}

fn current_len(state: &MutableState) -> usize {
    let retained_base = state
        .base
        .len()
        .saturating_sub(state.deleted.len())
        .saturating_sub(
            state
                .pending
                .keys()
                .filter(|key| state.base.vector(**key).is_some())
                .count(),
        );
    retained_base.saturating_add(state.pending.len())
}
