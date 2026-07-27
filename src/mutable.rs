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
    sealed: Option<Arc<VectorIndex>>,
    pending: BTreeMap<u64, Vec<f32>>,
    deleted: BTreeSet<u64>,
    metadata: MetadataIndex,
    generation: u64,
}

pub(crate) struct MutableSnapshot {
    pub(crate) config: IndexConfig,
    pub(crate) base: Arc<VectorIndex>,
    pub(crate) sealed: Option<Arc<VectorIndex>>,
    pub(crate) pending: BTreeMap<u64, Vec<f32>>,
    pub(crate) deleted: BTreeSet<u64>,
    pub(crate) metadata: MetadataIndex,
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
                sealed: None,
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
                sealed: None,
                pending: BTreeMap::new(),
                deleted: BTreeSet::new(),
                metadata: MetadataIndex::new(),
                generation: 0,
            }),
            distance_kernel: DistanceKernel::detect(),
        }
    }

    /// Loads a complete mutable bundle. Legacy immutable vector snapshots are
    /// accepted with empty metadata and deltas.
    ///
    /// # Errors
    ///
    /// Returns typed snapshot or storage errors.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, SearchError> {
        crate::bundle::load_mutable(path.as_ref())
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
        state
            .sealed
            .as_ref()
            .map_or(0, |index| index.len())
            .saturating_add(state.pending.len())
            .saturating_add(state.deleted.len())
    }

    /// Number of writes still using exact delta search.
    #[must_use]
    pub fn staged_len(&self) -> usize {
        let state = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.pending.len()
    }

    /// Number of live vectors in the sealed HNSW delta.
    #[must_use]
    pub fn sealed_len(&self) -> usize {
        let state = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.sealed.as_ref().map_or(0, |index| index.len())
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

    /// Atomically inserts a batch after validating every record.
    ///
    /// # Errors
    ///
    /// Returns without applying any record when the batch contains duplicate
    /// keys, an existing live key, or an invalid vector.
    pub fn insert_batch(&self, records: &[VectorRecord]) -> Result<(), SearchError> {
        let prepared = prepare_records(&self.config, records)?;
        let mut state = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (key, _, _) in &prepared {
            if key_exists(&state, *key) {
                return Err(SearchError::DuplicateKey(*key));
            }
        }
        for (key, vector, metadata) in prepared {
            state.deleted.remove(&key);
            state.pending.insert(key, vector);
            replace_metadata(&mut state.metadata, key, metadata);
        }
        state.generation = state.generation.wrapping_add(1);
        Ok(())
    }

    /// Atomically inserts or replaces a batch after validating every record.
    ///
    /// Results follow input order.
    ///
    /// # Errors
    ///
    /// Returns without applying any record when the batch contains duplicate
    /// keys or an invalid vector.
    pub fn upsert_batch(
        &self,
        records: &[VectorRecord],
    ) -> Result<Vec<MutationOutcome>, SearchError> {
        let prepared = prepare_records(&self.config, records)?;
        let mut state = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let outcomes = prepared
            .iter()
            .map(|(key, _, _)| {
                if key_exists(&state, *key) {
                    MutationOutcome::Updated
                } else {
                    MutationOutcome::Inserted
                }
            })
            .collect::<Vec<_>>();
        for (key, vector, metadata) in prepared {
            state.deleted.remove(&key);
            state.pending.insert(key, vector);
            replace_metadata(&mut state.metadata, key, metadata);
        }
        state.generation = state.generation.wrapping_add(1);
        Ok(outcomes)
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
        if state.base.vector(key).is_some()
            || state
                .sealed
                .as_ref()
                .is_some_and(|index| index.vector(key).is_some())
        {
            state.deleted.insert(key);
        }
        state.metadata.remove(key);
        state.generation = state.generation.wrapping_add(1);
        true
    }

    /// Tombstones every live key in `keys` and returns the number removed.
    pub fn delete_batch(&self, keys: &[u64]) -> usize {
        let mut state = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut removed = 0;
        for key in keys {
            if !key_exists(&state, *key) {
                continue;
            }
            state.pending.remove(key);
            if state.base.vector(*key).is_some()
                || state
                    .sealed
                    .as_ref()
                    .is_some_and(|index| index.vector(*key).is_some())
            {
                state.deleted.insert(*key);
            }
            state.metadata.remove(*key);
            removed += 1;
        }
        if removed != 0 {
            state.generation = state.generation.wrapping_add(1);
        }
        removed
    }

    /// Renames one live vector key without rebuilding either graph.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::DuplicateKey`] when `to` is already live.
    pub fn rename(&self, from: u64, to: u64) -> Result<bool, SearchError> {
        if from == to {
            let state = self
                .state
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            return Ok(key_exists(&state, from));
        }
        let mut state = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !key_exists(&state, from) {
            return Ok(false);
        }
        if key_exists(&state, to) {
            return Err(SearchError::DuplicateKey(to));
        }
        let vector = current_vector(&state, from)
            .ok_or(SearchError::MissingKey(from))?
            .to_vec();
        let metadata = state.metadata.remove(from);
        state.pending.remove(&from);
        if state.base.vector(from).is_some()
            || state
                .sealed
                .as_ref()
                .is_some_and(|index| index.vector(from).is_some())
        {
            state.deleted.insert(from);
        }
        state.deleted.remove(&to);
        state.pending.insert(to, vector);
        if let Some(metadata) = metadata {
            state.metadata.insert(to, metadata);
        }
        state.generation = state.generation.wrapping_add(1);
        Ok(true)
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

    /// Rebuilds only the mutable delta into its own HNSW graph.
    ///
    /// This bounds exact staged scanning without rebuilding the immutable
    /// base. Concurrent mutations are retried and never lost.
    ///
    /// # Errors
    ///
    /// Returns a build error or [`SearchError::MutationConflict`] after three
    /// conflicting attempts.
    pub fn seal_delta(&self) -> Result<(), SearchError> {
        for _ in 0..3 {
            let (generation, sealed, pending, deleted) = {
                let state = self
                    .state
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                (
                    state.generation,
                    state.sealed.clone(),
                    state.pending.clone(),
                    state.deleted.clone(),
                )
            };
            if pending.is_empty() {
                return Ok(());
            }
            let mut owned = Vec::new();
            owned
                .try_reserve_exact(
                    sealed
                        .as_ref()
                        .map_or(0, |index| index.len())
                        .saturating_add(pending.len()),
                )
                .map_err(|_| SearchError::AllocationFailed)?;
            if let Some(index) = sealed {
                for key in index.keys() {
                    if deleted.contains(&key) || pending.contains_key(&key) {
                        continue;
                    }
                    owned.push((
                        key,
                        index
                            .vector(key)
                            .ok_or(SearchError::MissingKey(key))?
                            .to_vec(),
                    ));
                }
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
            state.sealed = Some(rebuilt);
            state.pending.clear();
            state.generation = state.generation.wrapping_add(1);
            return Ok(());
        }
        Err(SearchError::MutationConflict)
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
            let (generation, base, sealed, pending, deleted) = {
                let state = self
                    .state
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                (
                    state.generation,
                    Arc::clone(&state.base),
                    state.sealed.clone(),
                    state.pending.clone(),
                    state.deleted.clone(),
                )
            };
            let mut owned = Vec::new();
            owned
                .try_reserve_exact(
                    base.len()
                        .saturating_sub(deleted.len())
                        .saturating_add(sealed.as_ref().map_or(0, |index| index.len()))
                        .saturating_add(pending.len()),
                )
                .map_err(|_| SearchError::AllocationFailed)?;
            for key in base.keys() {
                if deleted.contains(&key)
                    || pending.contains_key(&key)
                    || sealed
                        .as_ref()
                        .is_some_and(|index| index.vector(key).is_some())
                {
                    continue;
                }
                let vector = base.vector(key).ok_or(SearchError::MissingKey(key))?;
                owned.push((key, vector.to_vec()));
            }
            if let Some(index) = sealed {
                for key in index.keys() {
                    if deleted.contains(&key) || pending.contains_key(&key) {
                        continue;
                    }
                    let vector = index.vector(key).ok_or(SearchError::MissingKey(key))?;
                    owned.push((key, vector.to_vec()));
                }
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
            state.sealed = None;
            state.pending.clear();
            state.deleted.clear();
            return Ok(());
        }
        Err(SearchError::MutationConflict)
    }

    /// Atomically saves base and sealed graphs, staged vectors, tombstones,
    /// and metadata without forcing compaction.
    ///
    /// # Errors
    ///
    /// Returns a compaction or storage error.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), SearchError> {
        crate::bundle::save_mutable(self, path.as_ref())
    }

    pub(crate) fn snapshot(&self) -> MutableSnapshot {
        let state = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        MutableSnapshot {
            config: self.config.clone(),
            base: Arc::clone(&state.base),
            sealed: state.sealed.clone(),
            pending: state.pending.clone(),
            deleted: state.deleted.clone(),
            metadata: state.metadata.clone(),
        }
    }

    pub(crate) fn from_snapshot(snapshot: MutableSnapshot) -> Self {
        Self {
            config: snapshot.config,
            state: RwLock::new(MutableState {
                base: snapshot.base,
                sealed: snapshot.sealed,
                pending: snapshot.pending,
                deleted: snapshot.deleted,
                metadata: snapshot.metadata,
                generation: 0,
            }),
            distance_kernel: DistanceKernel::detect(),
        }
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
            !state.deleted.contains(&key)
                && !state.pending.contains_key(&key)
                && state
                    .sealed
                    .as_ref()
                    .is_none_or(|index| index.vector(key).is_none())
                && accepts(key)
        })?;
        if let Some(sealed) = &state.sealed {
            let mut sealed_hits = sealed.search_filtered(query, limit, |key| {
                !state.deleted.contains(&key) && !state.pending.contains_key(&key) && accepts(key)
            })?;
            hits.try_reserve(sealed_hits.len())
                .map_err(|_| SearchError::AllocationFailed)?;
            hits.append(&mut sealed_hits);
        }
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

fn prepare_records(
    config: &IndexConfig,
    records: &[VectorRecord],
) -> Result<Vec<(u64, Vec<f32>, Metadata)>, SearchError> {
    let mut keys = BTreeSet::new();
    let mut prepared = Vec::new();
    prepared
        .try_reserve_exact(records.len())
        .map_err(|_| SearchError::AllocationFailed)?;
    for record in records {
        if !keys.insert(record.key) {
            return Err(SearchError::DuplicateKey(record.key));
        }
        prepared.push((
            record.key,
            prepare_vector(config.dimensions, config.metric, &record.vector)?,
            record.metadata.clone(),
        ));
    }
    Ok(prepared)
}

fn replace_metadata(metadata: &mut MetadataIndex, key: u64, value: Metadata) {
    if value.is_empty() {
        metadata.remove(key);
    } else {
        metadata.insert(key, value);
    }
}

fn current_vector(state: &MutableState, key: u64) -> Option<&[f32]> {
    if state.deleted.contains(&key) {
        return None;
    }
    state
        .pending
        .get(&key)
        .map(Vec::as_slice)
        .or_else(|| state.sealed.as_ref().and_then(|index| index.vector(key)))
        .or_else(|| state.base.vector(key))
}

fn key_exists(state: &MutableState, key: u64) -> bool {
    state.pending.contains_key(&key)
        || (!state.deleted.contains(&key)
            && (state
                .sealed
                .as_ref()
                .is_some_and(|index| index.vector(key).is_some())
                || state.base.vector(key).is_some()))
}

fn current_len(state: &MutableState) -> usize {
    let mut keys = BTreeSet::new();
    keys.extend(state.base.keys().filter(|key| !state.deleted.contains(key)));
    if let Some(sealed) = &state.sealed {
        keys.extend(sealed.keys().filter(|key| !state.deleted.contains(key)));
    }
    keys.extend(state.pending.keys().copied());
    keys.len()
}
