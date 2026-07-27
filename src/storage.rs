use crate::config::{DistanceMetric, IndexConfig};
use crate::hnsw::{FilterSearchPolicy, Graph, NodeLinks, RoutingIndex, SearchPolicy, VectorIndex};
use crate::mmap::Mapping;
use crate::parallel;
use crate::simd::DistanceKernel;
use crate::vector::{
    Candidate, RoutingCandidate, VectorStore, distance, routing_probes_from_signs, squared_norm,
};
use crate::{SearchError, SearchHit};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ffi::OsString;
use std::fs::OpenOptions;
use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const MAGIC: &[u8; 8] = b"WVSVEC02";
const FORMAT_VERSION: u32 = 1;
const HEADER_LEN: usize = 192;
const GRAPH_HEADER_LEN: usize = 40;
const NONE_ENTRY: u64 = u64::MAX;
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Integrity policy used while opening a memory-mapped snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SnapshotValidation {
    /// Validate structure, finite vectors, and the full payload checksum.
    #[default]
    Full,
    /// Validate all ranges and graph references without scanning the checksum.
    StructureOnly,
}

/// Read-only HNSW index backed directly by a versioned memory-mapped snapshot.
#[derive(Debug)]
pub struct MappedVectorIndex {
    mapping: Mapping,
    header: Header,
    graphs: Vec<MappedGraph>,
    distance_kernel: DistanceKernel,
}

/// Header-only snapshot description.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotMetadata {
    pub format_version: u32,
    pub vector_count: usize,
    pub serialized_bytes: usize,
    pub config: IndexConfig,
}

impl VectorIndex {
    /// Persists normalized vectors, routing data, and every HNSW replica.
    ///
    /// The snapshot is written through a temporary sibling and flushed before
    /// replacement.
    ///
    /// # Errors
    ///
    /// Returns a typed storage, allocation, or capacity error.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), SearchError> {
        write_snapshot(self, path.as_ref())
    }

    /// Loads a persisted index into owned memory without rebuilding HNSW.
    ///
    /// # Errors
    ///
    /// Returns a typed storage, version, integrity, allocation, or config
    /// error.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, SearchError> {
        MappedVectorIndex::open(path)?.to_owned()
    }

    /// Serializes the canonical snapshot into an owned byte buffer.
    ///
    /// # Errors
    ///
    /// Returns a typed storage, allocation, or capacity error.
    pub fn to_bytes(&self) -> Result<Vec<u8>, SearchError> {
        let mut cursor = Cursor::new(Vec::new());
        write_snapshot_stream(self, &mut cursor)?;
        Ok(cursor.into_inner())
    }

    /// Restores an owned index directly from a canonical snapshot buffer.
    ///
    /// # Errors
    ///
    /// Returns a typed version, integrity, allocation, or config error.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SearchError> {
        decode_snapshot(bytes)
    }

    /// Writes a canonical snapshot to a seekable stream.
    ///
    /// The caller should provide an empty or truncated stream.
    ///
    /// # Errors
    ///
    /// Returns a typed stream, allocation, or capacity error.
    pub fn write_to<W: Write + Seek>(&self, writer: &mut W) -> Result<(), SearchError> {
        write_snapshot_stream(self, writer)
    }

    /// Reads a complete canonical snapshot from a stream.
    ///
    /// # Errors
    ///
    /// Returns a typed stream, version, integrity, allocation, or config
    /// error.
    pub fn read_from<R: Read>(reader: &mut R) -> Result<Self, SearchError> {
        let mut bytes = Vec::new();
        reader
            .read_to_end(&mut bytes)
            .map_err(|error| SearchError::storage("read snapshot stream", &error))?;
        Self::from_bytes(&bytes)
    }

    /// Reads snapshot metadata without decoding vectors or graphs.
    ///
    /// # Errors
    ///
    /// Returns a typed storage, version, or header error.
    pub fn read_metadata(path: impl AsRef<Path>) -> Result<SnapshotMetadata, SearchError> {
        let mut file = std::fs::File::open(path)
            .map_err(|error| SearchError::storage("open snapshot metadata", &error))?;
        let mut header = [0_u8; HEADER_LEN];
        file.read_exact(&mut header)
            .map_err(|error| SearchError::storage("read snapshot metadata", &error))?;
        SnapshotMetadata::from_bytes(&header)
    }
}

impl SnapshotMetadata {
    /// Parses the fixed snapshot header from a full or header-only buffer.
    ///
    /// # Errors
    ///
    /// Returns a typed version or structural error.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SearchError> {
        let header = Header::parse(bytes)?;
        Ok(Self {
            format_version: FORMAT_VERSION,
            vector_count: header.count,
            serialized_bytes: header.file_len,
            config: header.config,
        })
    }
}

impl MappedVectorIndex {
    /// Opens and fully validates a read-only memory-mapped snapshot.
    ///
    /// # Errors
    ///
    /// Returns a typed storage, version, integrity, or config error.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, SearchError> {
        Self::open_with_validation(path, SnapshotValidation::Full)
    }

    /// Opens a read-only snapshot with an explicit validation policy.
    ///
    /// # Errors
    ///
    /// Returns a typed storage, version, integrity, or config error.
    pub fn open_with_validation(
        path: impl AsRef<Path>,
        validation: SnapshotValidation,
    ) -> Result<Self, SearchError> {
        let mapping =
            Mapping::open(path.as_ref()).map_err(|error| SearchError::storage("map", &error))?;
        let header = Header::parse(mapping.bytes())?;
        if header.file_len != mapping.len() {
            return Err(SearchError::CorruptSnapshot(
                "header file length does not match mapped file",
            ));
        }
        if validation == SnapshotValidation::Full {
            let actual = checksum(&mapping.bytes()[HEADER_LEN..]);
            if actual != header.checksum {
                return Err(SearchError::CorruptSnapshot(
                    "snapshot payload checksum does not match",
                ));
            }
        }
        let graphs = validate_sections(&mapping, &header, validation)?;
        Ok(Self {
            mapping,
            header,
            graphs,
            distance_kernel: DistanceKernel::detect(),
        })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.header.count
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.header.count == 0
    }

    #[must_use]
    pub fn dimensions(&self) -> usize {
        self.header.config.dimensions
    }

    #[must_use]
    pub fn config(&self) -> &IndexConfig {
        &self.header.config
    }

    /// Returns the mapped file length. Query scratch and the small graph-layout
    /// table are excluded.
    #[must_use]
    pub fn mapped_bytes(&self) -> usize {
        self.mapping.len()
    }

    /// Iterates stable keys in ascending order.
    #[must_use]
    pub fn keys(&self) -> impl ExactSizeIterator<Item = u64> + '_ {
        self.key_slice().iter().copied()
    }

    /// Returns the normalized mapped vector for `key`.
    #[must_use]
    pub fn vector(&self, key: u64) -> Option<&[f32]> {
        let index = self.key_slice().binary_search(&key).ok()?;
        Some(self.vector_at(index))
    }

    /// Returns approximate top-K hits ordered by exact cosine distance and key.
    ///
    /// # Errors
    ///
    /// Returns a typed error for an invalid query or scratch allocation.
    pub fn search(&self, query: &[f32], count: usize) -> Result<Vec<SearchHit>, SearchError> {
        self.search_with_policy(
            query,
            count,
            SearchPolicy::new(self.header.config.expansion_query),
        )
    }

    /// Returns approximate top-K hits with a per-query recall policy.
    ///
    /// # Errors
    ///
    /// Returns a typed error for an invalid policy, query, or scratch
    /// allocation.
    pub fn search_with_policy(
        &self,
        query: &[f32],
        count: usize,
        policy: SearchPolicy,
    ) -> Result<Vec<SearchHit>, SearchError> {
        self.search_where(query, count, policy.validate()?, &|_| true)
    }

    fn search_where<F>(
        &self,
        query: &[f32],
        count: usize,
        policy: SearchPolicy,
        accepts: &F,
    ) -> Result<Vec<SearchHit>, SearchError>
    where
        F: Fn(u64) -> bool,
    {
        let inverse_norm = self.query_inverse_norm(query)?;
        let limit = count.min(self.len());
        if limit == 0 {
            return Ok(Vec::new());
        }
        let expansion = policy.expansion.max(limit);
        let mut scratch = MappedScratch::new(self.len())?;
        let mut merged = Vec::new();
        merged
            .try_reserve(self.graphs.len().saturating_mul(expansion))
            .map_err(|_| SearchError::AllocationFailed)?;
        for graph in &self.graphs {
            graph.search_into(
                self,
                query,
                inverse_norm,
                expansion,
                &mut scratch,
                &mut merged,
                accepts,
            );
        }
        routing_probes_from_signs(
            query,
            self.routing_signs(),
            policy.routing_probes,
            &mut scratch.routing_probes,
            &mut scratch.routing_probe_heap,
        )?;
        let codes = self.routing_codes();
        let nodes = self.routing_nodes();
        for code in scratch.routing_probes.iter().copied() {
            let start = codes.partition_point(|entry| *entry < code);
            let end = codes.partition_point(|entry| *entry <= code);
            merged
                .try_reserve(end.saturating_sub(start))
                .map_err(|_| SearchError::AllocationFailed)?;
            merged.extend(
                nodes[start..end]
                    .iter()
                    .copied()
                    .map(|node| node as usize)
                    .filter(|index| accepts(self.key_slice()[*index]))
                    .map(|index| {
                        Candidate::new(self.distance_query(index, query, inverse_norm), index)
                    }),
            );
        }
        merged.sort_unstable();
        let mut hits = Vec::new();
        hits.try_reserve_exact(limit)
            .map_err(|_| SearchError::AllocationFailed)?;
        for candidate in merged {
            let key = self.key_slice()[candidate.index()];
            if hits.iter().any(|hit: &SearchHit| hit.key == key) {
                continue;
            }
            hits.push(SearchHit {
                key,
                distance: candidate.distance,
            });
            if hits.len() == limit {
                break;
            }
        }
        Ok(hits)
    }

    /// Returns exact top-K hits directly from mapped vectors.
    ///
    /// # Errors
    ///
    /// Returns a typed error for an invalid query.
    pub fn search_exact(&self, query: &[f32], count: usize) -> Result<Vec<SearchHit>, SearchError> {
        self.search_exact_filtered(query, count, |_| true)
    }

    /// Returns exact top-K mapped hits accepted by `filter`.
    ///
    /// # Errors
    ///
    /// Returns a typed error for an invalid query.
    pub fn search_exact_filtered<F>(
        &self,
        query: &[f32],
        count: usize,
        mut filter: F,
    ) -> Result<Vec<SearchHit>, SearchError>
    where
        F: FnMut(u64) -> bool,
    {
        let inverse_norm = self.query_inverse_norm(query)?;
        let limit = count.min(self.len());
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut best = BinaryHeap::with_capacity(limit);
        for index in 0..self.len() {
            let key = self.key_slice()[index];
            if !filter(key) {
                continue;
            }
            let candidate = Candidate::new(self.distance_query(index, query, inverse_norm), index);
            if best.len() < limit {
                best.push(candidate);
            } else if best
                .peek()
                .is_some_and(|worst| candidate.cmp(worst).is_lt())
            {
                best.pop();
                best.push(candidate);
            }
        }
        let mut candidates = best.into_vec();
        candidates.sort_unstable();
        Ok(candidates
            .into_iter()
            .map(|candidate| SearchHit {
                key: self.key_slice()[candidate.index()],
                distance: candidate.distance,
            })
            .collect())
    }

    /// Searches mapped HNSW candidates accepted by `filter`, with an exact
    /// fallback for selective filters.
    ///
    /// # Errors
    ///
    /// Returns a typed query or allocation error.
    pub fn search_filtered<F>(
        &self,
        query: &[f32],
        count: usize,
        filter: F,
    ) -> Result<Vec<SearchHit>, SearchError>
    where
        F: Fn(u64) -> bool,
    {
        self.search_filtered_with_policy(query, count, filter, FilterSearchPolicy::ExactFallback)
    }

    /// Searches a mapped graph with the predicate applied during traversal.
    ///
    /// # Errors
    ///
    /// Returns a typed query or allocation error.
    pub fn search_filtered_with_policy<F>(
        &self,
        query: &[f32],
        count: usize,
        filter: F,
        policy: FilterSearchPolicy,
    ) -> Result<Vec<SearchHit>, SearchError>
    where
        F: Fn(u64) -> bool,
    {
        let requested = count.min(self.len());
        if requested == 0 {
            self.query_inverse_norm(query)?;
            return Ok(Vec::new());
        }
        let hits = self.search_where(
            query,
            requested,
            SearchPolicy::new(self.header.config.expansion_query),
            &filter,
        )?;
        if hits.len() == requested || policy == FilterSearchPolicy::Traversal {
            return Ok(hits);
        }
        self.search_exact_filtered(query, requested, filter)
    }

    /// Searches mapped queries using bounded standard-library workers.
    ///
    /// # Errors
    ///
    /// Returns the first query error in input order or a worker-panic error.
    pub fn search_batch(
        &self,
        queries: &[&[f32]],
        count: usize,
    ) -> Result<Vec<Vec<SearchHit>>, SearchError> {
        self.search_batch_with_policy(
            queries,
            count,
            SearchPolicy::new(self.header.config.expansion_query),
        )
    }

    /// Searches mapped queries with a shared per-query recall policy.
    ///
    /// # Errors
    ///
    /// Returns the first query error in input order or a worker-panic error.
    pub fn search_batch_with_policy(
        &self,
        queries: &[&[f32]],
        count: usize,
        policy: SearchPolicy,
    ) -> Result<Vec<Vec<SearchHit>>, SearchError> {
        let policy = policy.validate()?;
        parallel::search_batch(queries, self.header.config.query_threads, |query| {
            self.search_with_policy(query, count, policy)
        })
    }

    /// Materializes the mapped index without rebuilding its graph.
    ///
    /// # Errors
    ///
    /// Returns an allocation, integrity, or config error.
    pub fn to_owned(&self) -> Result<VectorIndex, SearchError> {
        let keys = self.key_slice().to_vec();
        let values = self.vector_slice().to_vec();
        let vectors = VectorStore::from_values(
            self.header.config.dimensions,
            self.header.config.metric,
            keys,
            values,
        )?;
        let mut graphs = Vec::new();
        graphs
            .try_reserve_exact(self.graphs.len())
            .map_err(|_| SearchError::AllocationFailed)?;
        for graph in &self.graphs {
            let node_layers = graph.node_layers(&self.mapping);
            let layer_neighbors = graph.layer_neighbors(&self.mapping);
            let neighbors = graph.neighbors(&self.mapping);
            let mut nodes = Vec::new();
            nodes
                .try_reserve_exact(self.len())
                .map_err(|_| SearchError::AllocationFailed)?;
            for node in 0..self.len() {
                let layer_start = to_usize(node_layers[node])?;
                let layer_end = to_usize(node_layers[node + 1])?;
                let mut layers = Vec::new();
                layers
                    .try_reserve_exact(layer_end.saturating_sub(layer_start))
                    .map_err(|_| SearchError::AllocationFailed)?;
                for layer in layer_start..layer_end {
                    let start = to_usize(layer_neighbors[layer])?;
                    let end = to_usize(layer_neighbors[layer + 1])?;
                    layers.push(neighbors[start..end].to_vec());
                }
                nodes.push(NodeLinks { layers });
            }
            graphs.push(Graph {
                entry: graph.entry,
                max_level: graph.max_level,
                nodes,
            });
        }
        let routing = RoutingIndex {
            entries: self
                .routing_codes()
                .iter()
                .copied()
                .zip(self.routing_nodes().iter().copied())
                .collect(),
        };
        VectorIndex::from_parts(self.header.config.clone(), vectors, graphs, routing)
    }

    fn key_slice(&self) -> &[u64] {
        self.mapping
            .u64_slice(self.header.keys_offset, self.len())
            .expect("validated key section")
    }

    fn vector_slice(&self) -> &[f32] {
        self.mapping
            .f32_slice(self.header.vectors_offset, self.len() * self.dimensions())
            .expect("validated vector section")
    }

    fn routing_codes(&self) -> &[u16] {
        self.mapping
            .u16_slice(self.header.routing_codes_offset, self.len())
            .expect("validated routing-code section")
    }

    fn routing_nodes(&self) -> &[u32] {
        self.mapping
            .u32_slice(self.header.routing_nodes_offset, self.len())
            .expect("validated routing-node section")
    }

    fn vector_at(&self, index: usize) -> &[f32] {
        let start = index * self.dimensions();
        &self.vector_slice()[start..start + self.dimensions()]
    }

    fn query_inverse_norm(&self, query: &[f32]) -> Result<f32, SearchError> {
        if query.len() != self.dimensions() {
            return Err(SearchError::DimensionMismatch {
                expected: self.dimensions(),
                actual: query.len(),
                vector: None,
            });
        }
        let norm = squared_norm(query, None)?;
        if self.header.config.metric == DistanceMetric::Cosine && norm == 0.0 {
            return Err(SearchError::ZeroVector { vector: None });
        }
        Ok(norm)
    }

    fn distance_query(&self, index: usize, query: &[f32], query_squared_norm: f32) -> f32 {
        let vector = self.vector_at(index);
        let vector_squared_norm = if self.header.config.metric == DistanceMetric::Cosine {
            1.0
        } else {
            // Snapshot v1 has no norm section, so non-cosine norms are
            // reconstructed while querying a mapped index.
            squared_norm(vector, Some(index)).expect("validated mapped vector")
        };
        distance(
            self.distance_kernel,
            self.header.config.metric,
            vector,
            vector_squared_norm,
            query,
            query_squared_norm,
        )
    }

    fn routing_signs(&self) -> impl Iterator<Item = u16> + '_ {
        (0..self.dimensions()).map(|dimension| {
            let mixed =
                splitmix64(u64::try_from(dimension).unwrap_or(u64::MAX) ^ 0xa076_1d64_78bd_642f);
            u16::try_from(mixed & u64::from(u16::MAX)).expect("masked routing signs fit u16")
        })
    }
}

#[derive(Debug)]
struct MappedGraph {
    entry: Option<usize>,
    max_level: usize,
    node_count: usize,
    node_layers_offset: usize,
    total_layers: usize,
    layer_neighbors_offset: usize,
    neighbors_offset: usize,
    neighbor_count: usize,
}

impl MappedGraph {
    fn node_layers<'a>(&self, mapping: &'a Mapping) -> &'a [u64] {
        mapping
            .u64_slice(self.node_layers_offset, self.node_count + 1)
            .expect("validated graph node-layer section")
    }

    fn layer_neighbors<'a>(&self, mapping: &'a Mapping) -> &'a [u64] {
        mapping
            .u64_slice(self.layer_neighbors_offset, self.total_layers + 1)
            .expect("validated graph layer-neighbor section")
    }

    fn neighbors<'a>(&self, mapping: &'a Mapping) -> &'a [u32] {
        mapping
            .u32_slice(self.neighbors_offset, self.neighbor_count)
            .expect("validated graph neighbor section")
    }

    fn node_neighbors<'a>(&self, mapping: &'a Mapping, node: usize, level: usize) -> &'a [u32] {
        let node_layers = self.node_layers(mapping);
        let layer = usize::try_from(node_layers[node]).expect("validated layer offset") + level;
        let layer_neighbors = self.layer_neighbors(mapping);
        let start = usize::try_from(layer_neighbors[layer]).expect("validated neighbor offset");
        let end = usize::try_from(layer_neighbors[layer + 1]).expect("validated neighbor offset");
        &self.neighbors(mapping)[start..end]
    }

    #[allow(clippy::too_many_arguments)]
    fn search_into<F>(
        &self,
        index: &MappedVectorIndex,
        query: &[f32],
        inverse_norm: f32,
        expansion: usize,
        scratch: &mut MappedScratch,
        output: &mut Vec<Candidate>,
        accepts: &F,
    ) where
        F: Fn(u64) -> bool,
    {
        let Some(mut entry) = self.entry else {
            return;
        };
        for level in (1..=self.max_level).rev() {
            entry = self.greedy(index, query, inverse_norm, entry, level);
        }
        self.explore_layer(
            index,
            query,
            inverse_norm,
            entry,
            expansion,
            0,
            scratch,
            accepts,
        );
        output.extend(scratch.results.iter().copied());
    }

    fn greedy(
        &self,
        index: &MappedVectorIndex,
        query: &[f32],
        inverse_norm: f32,
        mut best: usize,
        level: usize,
    ) -> usize {
        let mut best_candidate =
            Candidate::new(index.distance_query(best, query, inverse_norm), best);
        loop {
            let mut improved = false;
            for neighbor in self.node_neighbors(&index.mapping, best, level) {
                let neighbor = *neighbor as usize;
                let candidate = Candidate::new(
                    index.distance_query(neighbor, query, inverse_norm),
                    neighbor,
                );
                if candidate < best_candidate {
                    best = neighbor;
                    best_candidate = candidate;
                    improved = true;
                }
            }
            if !improved {
                return best;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn explore_layer<F>(
        &self,
        index: &MappedVectorIndex,
        query: &[f32],
        inverse_norm: f32,
        entry: usize,
        expansion: usize,
        level: usize,
        scratch: &mut MappedScratch,
        accepts: &F,
    ) where
        F: Fn(u64) -> bool,
    {
        scratch.begin();
        let first = Candidate::new(index.distance_query(entry, query, inverse_norm), entry);
        scratch.mark(entry);
        scratch.candidates.push(Reverse(first));
        if accepts(index.key_slice()[entry]) {
            scratch.results.push(first);
        }
        while let Some(Reverse(current)) = scratch.candidates.pop() {
            if scratch.results.len() >= expansion
                && scratch.results.peek().is_some_and(|worst| current > *worst)
            {
                break;
            }
            for neighbor in self.node_neighbors(&index.mapping, current.index(), level) {
                let neighbor = *neighbor as usize;
                if !scratch.mark(neighbor) {
                    continue;
                }
                let candidate = Candidate::new(
                    index.distance_query(neighbor, query, inverse_norm),
                    neighbor,
                );
                if scratch.results.len() < expansion
                    || scratch
                        .results
                        .peek()
                        .is_some_and(|worst| candidate < *worst)
                {
                    scratch.candidates.push(Reverse(candidate));
                    if accepts(index.key_slice()[neighbor]) {
                        scratch.results.push(candidate);
                        if scratch.results.len() > expansion {
                            scratch.results.pop();
                        }
                    }
                }
            }
        }
    }
}

#[derive(Debug)]
struct MappedScratch {
    marks: Vec<u32>,
    generation: u32,
    candidates: BinaryHeap<Reverse<Candidate>>,
    results: BinaryHeap<Candidate>,
    routing_probes: Vec<u16>,
    routing_probe_heap: BinaryHeap<Reverse<RoutingCandidate>>,
}

impl MappedScratch {
    fn new(len: usize) -> Result<Self, SearchError> {
        let mut marks = Vec::new();
        marks
            .try_reserve_exact(len)
            .map_err(|_| SearchError::AllocationFailed)?;
        marks.resize(len, 0);
        Ok(Self {
            marks,
            generation: 0,
            candidates: BinaryHeap::new(),
            results: BinaryHeap::new(),
            routing_probes: Vec::new(),
            routing_probe_heap: BinaryHeap::new(),
        })
    }

    fn begin(&mut self) {
        self.candidates.clear();
        self.results.clear();
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.marks.fill(0);
            self.generation = 1;
        }
    }

    fn mark(&mut self, index: usize) -> bool {
        if self.marks[index] == self.generation {
            return false;
        }
        self.marks[index] = self.generation;
        true
    }
}

#[derive(Debug, Clone)]
struct Header {
    checksum: u64,
    file_len: usize,
    count: usize,
    config: IndexConfig,
    keys_offset: usize,
    vectors_offset: usize,
    routing_codes_offset: usize,
    routing_nodes_offset: usize,
    graphs_offset: usize,
}

impl Header {
    fn parse(bytes: &[u8]) -> Result<Self, SearchError> {
        if bytes.len() < HEADER_LEN {
            return Err(SearchError::CorruptSnapshot("header is truncated"));
        }
        if &bytes[..8] != MAGIC {
            return Err(SearchError::CorruptSnapshot("magic does not match"));
        }
        let version = read_u32(bytes, 8)?;
        if version != FORMAT_VERSION {
            return Err(SearchError::UnsupportedSnapshotVersion(version));
        }
        if read_u32(bytes, 12)? as usize != HEADER_LEN {
            return Err(SearchError::CorruptSnapshot("header length does not match"));
        }
        let metric = match read_u64(bytes, 48)? {
            0 => DistanceMetric::Cosine,
            1 => DistanceMetric::Dot,
            2 => DistanceMetric::SquaredEuclidean,
            _ => return Err(SearchError::CorruptSnapshot("unknown distance metric")),
        };
        let config = IndexConfig {
            dimensions: to_usize(read_u64(bytes, 32)?)?,
            metric,
            connectivity: to_usize(read_u64(bytes, 56)?)?,
            expansion_build: to_usize(read_u64(bytes, 64)?)?,
            expansion_query: to_usize(read_u64(bytes, 72)?)?,
            replicas: to_usize(read_u64(bytes, 80)?)?,
            build_threads: to_usize(read_u64(bytes, 88)?)?,
            query_threads: to_usize(read_u64(bytes, 96)?)?,
            seed: read_u64(bytes, 104)?,
        };
        config.validate()?;
        Ok(Self {
            checksum: read_u64(bytes, 16)?,
            file_len: to_usize(read_u64(bytes, 24)?)?,
            count: to_usize(read_u64(bytes, 40)?)?,
            config,
            keys_offset: to_usize(read_u64(bytes, 112)?)?,
            vectors_offset: to_usize(read_u64(bytes, 120)?)?,
            routing_codes_offset: to_usize(read_u64(bytes, 128)?)?,
            routing_nodes_offset: to_usize(read_u64(bytes, 136)?)?,
            graphs_offset: to_usize(read_u64(bytes, 144)?)?,
        })
    }

    fn encode(&self) -> Result<[u8; HEADER_LEN], SearchError> {
        let mut bytes = [0_u8; HEADER_LEN];
        bytes[..8].copy_from_slice(MAGIC);
        put_u32(&mut bytes, 8, FORMAT_VERSION);
        put_u32(
            &mut bytes,
            12,
            u32::try_from(HEADER_LEN).expect("fixed header length fits u32"),
        );
        put_u64(&mut bytes, 16, self.checksum);
        put_u64(&mut bytes, 24, to_u64(self.file_len)?);
        put_u64(&mut bytes, 32, to_u64(self.config.dimensions)?);
        put_u64(&mut bytes, 40, to_u64(self.count)?);
        put_u64(
            &mut bytes,
            48,
            match self.config.metric {
                DistanceMetric::Cosine => 0,
                DistanceMetric::Dot => 1,
                DistanceMetric::SquaredEuclidean => 2,
            },
        );
        put_u64(&mut bytes, 56, to_u64(self.config.connectivity)?);
        put_u64(&mut bytes, 64, to_u64(self.config.expansion_build)?);
        put_u64(&mut bytes, 72, to_u64(self.config.expansion_query)?);
        put_u64(&mut bytes, 80, to_u64(self.config.replicas)?);
        put_u64(&mut bytes, 88, to_u64(self.config.build_threads)?);
        put_u64(&mut bytes, 96, to_u64(self.config.query_threads)?);
        put_u64(&mut bytes, 104, self.config.seed);
        put_u64(&mut bytes, 112, to_u64(self.keys_offset)?);
        put_u64(&mut bytes, 120, to_u64(self.vectors_offset)?);
        put_u64(&mut bytes, 128, to_u64(self.routing_codes_offset)?);
        put_u64(&mut bytes, 136, to_u64(self.routing_nodes_offset)?);
        put_u64(&mut bytes, 144, to_u64(self.graphs_offset)?);
        Ok(bytes)
    }
}

#[allow(clippy::similar_names)]
fn write_snapshot(index: &VectorIndex, target: &Path) -> Result<(), SearchError> {
    let temporary = temporary_path(target, "tmp")?;
    let result = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .map_err(|error| SearchError::storage("create snapshot", &error))?;
        write_snapshot_stream(index, &mut file)?;
        file.sync_all()
            .map_err(|error| SearchError::storage("flush snapshot", &error))?;
        drop(file);
        replace_snapshot(&temporary, target)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

#[allow(clippy::similar_names, clippy::too_many_lines)]
fn write_snapshot_stream<W: Write + Seek>(
    index: &VectorIndex,
    stream: &mut W,
) -> Result<(), SearchError> {
    let mut header = layout(index)?;
    stream
        .seek(SeekFrom::Start(0))
        .map_err(|error| SearchError::storage("seek snapshot stream", &error))?;
    stream
        .write_all(&header.encode()?)
        .map_err(|error| SearchError::storage("write header", &error))?;
    let checksum = {
        let mut writer = PayloadWriter::new(stream);
        writer.pad_to(header.keys_offset)?;
        writer.write_u64s(index.vectors().keys())?;
        writer.pad_to(header.vectors_offset)?;
        writer.write_f32s(index.vectors().values())?;
        writer.pad_to(header.routing_codes_offset)?;
        let routing_codes = index
            .routing()
            .entries
            .iter()
            .map(|entry| entry.0)
            .collect::<Vec<_>>();
        writer.write_u16s(&routing_codes)?;
        writer.pad_to(header.routing_nodes_offset)?;
        let routing_nodes = index
            .routing()
            .entries
            .iter()
            .map(|entry| entry.1)
            .collect::<Vec<_>>();
        writer.write_u32s(&routing_nodes)?;
        writer.pad_to(header.graphs_offset)?;
        for graph in index.graphs() {
            let total_layers = graph
                .nodes
                .iter()
                .try_fold(0_usize, |total, node| total.checked_add(node.layers.len()))
                .ok_or(SearchError::CapacityOverflow)?;
            let neighbor_count = graph
                .nodes
                .iter()
                .try_fold(0_usize, |total, node| {
                    node.layers
                        .iter()
                        .try_fold(total, |sum, layer| sum.checked_add(layer.len()))
                })
                .ok_or(SearchError::CapacityOverflow)?;
            writer.write_u64s(&[
                graph.entry.map_or(NONE_ENTRY, |entry| entry as u64),
                graph.max_level as u64,
                index.len() as u64,
                total_layers as u64,
                neighbor_count as u64,
            ])?;
            let mut layer_total = 0_u64;
            writer.write_u64s(&[0])?;
            for node in &graph.nodes {
                layer_total = layer_total
                    .checked_add(node.layers.len() as u64)
                    .ok_or(SearchError::CapacityOverflow)?;
                writer.write_u64s(&[layer_total])?;
            }
            let mut neighbor_total = 0_u64;
            writer.write_u64s(&[0])?;
            for node in &graph.nodes {
                for layer in &node.layers {
                    neighbor_total = neighbor_total
                        .checked_add(layer.len() as u64)
                        .ok_or(SearchError::CapacityOverflow)?;
                    writer.write_u64s(&[neighbor_total])?;
                }
            }
            for node in &graph.nodes {
                for layer in &node.layers {
                    writer.write_u32s(layer)?;
                }
            }
            writer.pad_to(align8(writer.position)?)?;
        }
        if writer.position != header.file_len {
            return Err(SearchError::CorruptSnapshot(
                "calculated and written snapshot lengths differ",
            ));
        }
        writer.hash
    };
    header.checksum = checksum;
    stream
        .seek(SeekFrom::Start(16))
        .map_err(|error| SearchError::storage("seek checksum", &error))?;
    stream
        .write_all(&checksum.to_le_bytes())
        .map_err(|error| SearchError::storage("write checksum", &error))?;
    stream
        .seek(SeekFrom::Start(to_u64(header.file_len)?))
        .map_err(|error| SearchError::storage("finish snapshot stream", &error))?;
    stream
        .flush()
        .map_err(|error| SearchError::storage("flush snapshot stream", &error))
}

fn layout(index: &VectorIndex) -> Result<Header, SearchError> {
    let count = index.len();
    let vector_count = count
        .checked_mul(index.dimensions())
        .ok_or(SearchError::CapacityOverflow)?;
    let keys_offset = HEADER_LEN;
    let vectors_offset = align8(
        keys_offset
            .checked_add(bytes_for::<u64>(count)?)
            .ok_or(SearchError::CapacityOverflow)?,
    )?;
    let routing_codes_offset = align8(
        vectors_offset
            .checked_add(bytes_for::<f32>(vector_count)?)
            .ok_or(SearchError::CapacityOverflow)?,
    )?;
    let routing_nodes_offset = align8(
        routing_codes_offset
            .checked_add(bytes_for::<u16>(count)?)
            .ok_or(SearchError::CapacityOverflow)?,
    )?;
    let graphs_offset = align8(
        routing_nodes_offset
            .checked_add(bytes_for::<u32>(count)?)
            .ok_or(SearchError::CapacityOverflow)?,
    )?;
    let mut cursor = graphs_offset;
    for graph in index.graphs() {
        let total_layers = graph
            .nodes
            .iter()
            .try_fold(0_usize, |total, node| total.checked_add(node.layers.len()))
            .ok_or(SearchError::CapacityOverflow)?;
        let neighbor_count = graph
            .nodes
            .iter()
            .flat_map(|node| &node.layers)
            .try_fold(0_usize, |total, layer| total.checked_add(layer.len()))
            .ok_or(SearchError::CapacityOverflow)?;
        cursor = cursor
            .checked_add(GRAPH_HEADER_LEN)
            .and_then(|value| value.checked_add(bytes_for::<u64>(count + 1).ok()?))
            .and_then(|value| value.checked_add(bytes_for::<u64>(total_layers + 1).ok()?))
            .and_then(|value| value.checked_add(bytes_for::<u32>(neighbor_count).ok()?))
            .ok_or(SearchError::CapacityOverflow)?;
        cursor = align8(cursor)?;
    }
    Ok(Header {
        checksum: 0,
        file_len: cursor,
        count,
        config: index.config().clone(),
        keys_offset,
        vectors_offset,
        routing_codes_offset,
        routing_nodes_offset,
        graphs_offset,
    })
}

#[allow(clippy::similar_names, clippy::too_many_lines)]
fn decode_snapshot(bytes: &[u8]) -> Result<VectorIndex, SearchError> {
    let header = Header::parse(bytes)?;
    if header.file_len != bytes.len() {
        return Err(SearchError::CorruptSnapshot(
            "snapshot file length does not match",
        ));
    }
    if checksum(&bytes[HEADER_LEN..]) != header.checksum {
        return Err(SearchError::CorruptSnapshot(
            "snapshot payload checksum does not match",
        ));
    }
    let count = header.count;
    let value_count = count
        .checked_mul(header.config.dimensions)
        .ok_or(SearchError::CapacityOverflow)?;
    let expected_vectors = align8(
        HEADER_LEN
            .checked_add(bytes_for::<u64>(count)?)
            .ok_or(SearchError::CapacityOverflow)?,
    )?;
    let expected_codes = align8(
        expected_vectors
            .checked_add(bytes_for::<f32>(value_count)?)
            .ok_or(SearchError::CapacityOverflow)?,
    )?;
    let expected_nodes = align8(
        expected_codes
            .checked_add(bytes_for::<u16>(count)?)
            .ok_or(SearchError::CapacityOverflow)?,
    )?;
    let expected_graphs = align8(
        expected_nodes
            .checked_add(bytes_for::<u32>(count)?)
            .ok_or(SearchError::CapacityOverflow)?,
    )?;
    if (
        header.keys_offset,
        header.vectors_offset,
        header.routing_codes_offset,
        header.routing_nodes_offset,
        header.graphs_offset,
    ) != (
        HEADER_LEN,
        expected_vectors,
        expected_codes,
        expected_nodes,
        expected_graphs,
    ) {
        return Err(SearchError::CorruptSnapshot(
            "snapshot section offsets do not match canonical layout",
        ));
    }
    let keys = decode_u64s(bytes, header.keys_offset, count)?;
    let values = decode_f32s(bytes, header.vectors_offset, value_count)?;
    let vectors =
        VectorStore::from_values(header.config.dimensions, header.config.metric, keys, values)?;
    let codes = decode_u16s(bytes, header.routing_codes_offset, count)?;
    if codes.windows(2).any(|pair| pair[0] > pair[1]) {
        return Err(SearchError::CorruptSnapshot("routing codes are not sorted"));
    }
    let routing_nodes = decode_u32s(bytes, header.routing_nodes_offset, count)?;
    if routing_nodes.iter().any(|node| *node as usize >= count) {
        return Err(SearchError::CorruptSnapshot(
            "routing node is outside the vector range",
        ));
    }
    let routing = RoutingIndex {
        entries: codes.into_iter().zip(routing_nodes).collect(),
    };
    let mut cursor = header.graphs_offset;
    let mut graphs = Vec::new();
    graphs
        .try_reserve_exact(header.config.replicas)
        .map_err(|_| SearchError::AllocationFailed)?;
    for _ in 0..header.config.replicas {
        let entry_raw = read_u64(bytes, cursor)?;
        let max_level = to_usize(read_u64(bytes, cursor + 8)?)?;
        let node_count = to_usize(read_u64(bytes, cursor + 16)?)?;
        let total_layers = to_usize(read_u64(bytes, cursor + 24)?)?;
        let neighbor_count = to_usize(read_u64(bytes, cursor + 32)?)?;
        if node_count != count {
            return Err(SearchError::CorruptSnapshot(
                "graph node count does not match vector count",
            ));
        }
        cursor = cursor
            .checked_add(GRAPH_HEADER_LEN)
            .ok_or(SearchError::CapacityOverflow)?;
        let node_layers = decode_u64s(bytes, cursor, count + 1)?;
        cursor = cursor
            .checked_add(bytes_for::<u64>(count + 1)?)
            .ok_or(SearchError::CapacityOverflow)?;
        let layer_neighbors = decode_u64s(bytes, cursor, total_layers + 1)?;
        cursor = cursor
            .checked_add(bytes_for::<u64>(total_layers + 1)?)
            .ok_or(SearchError::CapacityOverflow)?;
        let neighbors = decode_u32s(bytes, cursor, neighbor_count)?;
        cursor = align8(
            cursor
                .checked_add(bytes_for::<u32>(neighbor_count)?)
                .ok_or(SearchError::CapacityOverflow)?,
        )?;
        validate_offsets(&node_layers, total_layers, "graph node-layer")?;
        validate_offsets(&layer_neighbors, neighbor_count, "graph layer-neighbor")?;
        let mut nodes = Vec::new();
        nodes
            .try_reserve_exact(count)
            .map_err(|_| SearchError::AllocationFailed)?;
        for node in 0..count {
            let layer_start = to_usize(node_layers[node])?;
            let layer_end = to_usize(node_layers[node + 1])?;
            let mut layers = Vec::new();
            layers
                .try_reserve_exact(layer_end.saturating_sub(layer_start))
                .map_err(|_| SearchError::AllocationFailed)?;
            for layer in layer_start..layer_end {
                let start = to_usize(layer_neighbors[layer])?;
                let end = to_usize(layer_neighbors[layer + 1])?;
                layers.push(neighbors[start..end].to_vec());
            }
            nodes.push(NodeLinks { layers });
        }
        validate_owned_graph(&nodes, entry_raw, max_level, count)?;
        graphs.push(Graph {
            entry: if entry_raw == NONE_ENTRY {
                None
            } else {
                Some(to_usize(entry_raw)?)
            },
            max_level,
            nodes,
        });
    }
    if cursor != bytes.len() {
        return Err(SearchError::CorruptSnapshot(
            "snapshot graph length does not match file",
        ));
    }
    VectorIndex::from_parts(header.config, vectors, graphs, routing)
}

fn validate_offsets(
    offsets: &[u64],
    expected_last: usize,
    label: &'static str,
) -> Result<(), SearchError> {
    if offsets.first() != Some(&0)
        || offsets.windows(2).any(|pair| pair[0] > pair[1])
        || offsets.last().copied() != Some(to_u64(expected_last)?)
    {
        return Err(SearchError::CorruptSnapshot(label));
    }
    Ok(())
}

fn validate_owned_graph(
    nodes: &[NodeLinks],
    entry_raw: u64,
    max_level: usize,
    count: usize,
) -> Result<(), SearchError> {
    if count == 0 {
        if entry_raw != NONE_ENTRY {
            return Err(SearchError::CorruptSnapshot(
                "empty graph has an entry node",
            ));
        }
        return Ok(());
    }
    let entry = to_usize(entry_raw)?;
    if entry >= count || nodes[entry].layers.len() <= max_level {
        return Err(SearchError::CorruptSnapshot(
            "graph entry or max level is invalid",
        ));
    }
    for node in nodes {
        if node.layers.is_empty() {
            return Err(SearchError::CorruptSnapshot("graph node has no layer zero"));
        }
        for (level, layer) in node.layers.iter().enumerate() {
            for neighbor in layer {
                let neighbor = *neighbor as usize;
                if neighbor >= count || nodes[neighbor].layers.len() <= level {
                    return Err(SearchError::CorruptSnapshot(
                        "graph neighbor or layer reference is invalid",
                    ));
                }
            }
        }
    }
    Ok(())
}

fn decode_u16s(bytes: &[u8], offset: usize, count: usize) -> Result<Vec<u16>, SearchError> {
    decode_fixed(bytes, offset, count, 2, |chunk| {
        u16::from_le_bytes(chunk.try_into().expect("two-byte chunk"))
    })
}

fn decode_u32s(bytes: &[u8], offset: usize, count: usize) -> Result<Vec<u32>, SearchError> {
    decode_fixed(bytes, offset, count, 4, |chunk| {
        u32::from_le_bytes(chunk.try_into().expect("four-byte chunk"))
    })
}

fn decode_u64s(bytes: &[u8], offset: usize, count: usize) -> Result<Vec<u64>, SearchError> {
    decode_fixed(bytes, offset, count, 8, |chunk| {
        u64::from_le_bytes(chunk.try_into().expect("eight-byte chunk"))
    })
}

fn decode_f32s(bytes: &[u8], offset: usize, count: usize) -> Result<Vec<f32>, SearchError> {
    decode_fixed(bytes, offset, count, 4, |chunk| {
        f32::from_bits(u32::from_le_bytes(
            chunk.try_into().expect("four-byte f32 chunk"),
        ))
    })
}

fn decode_fixed<T>(
    bytes: &[u8],
    offset: usize,
    count: usize,
    width: usize,
    decode: impl Fn(&[u8]) -> T,
) -> Result<Vec<T>, SearchError> {
    let length = count
        .checked_mul(width)
        .ok_or(SearchError::CapacityOverflow)?;
    let end = offset
        .checked_add(length)
        .ok_or(SearchError::CapacityOverflow)?;
    let source = bytes.get(offset..end).ok_or(SearchError::CorruptSnapshot(
        "snapshot section is truncated",
    ))?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| SearchError::AllocationFailed)?;
    values.extend(source.chunks_exact(width).map(decode));
    Ok(values)
}

#[allow(clippy::too_many_lines)]
fn validate_sections(
    mapping: &Mapping,
    header: &Header,
    validation: SnapshotValidation,
) -> Result<Vec<MappedGraph>, SearchError> {
    let count = header.count;
    let vector_count = count
        .checked_mul(header.config.dimensions)
        .ok_or(SearchError::CapacityOverflow)?;
    let expected_keys_offset = HEADER_LEN;
    let expected_vectors_offset = align8(
        expected_keys_offset
            .checked_add(bytes_for::<u64>(count)?)
            .ok_or(SearchError::CapacityOverflow)?,
    )?;
    let expected_routing_codes_offset = align8(
        expected_vectors_offset
            .checked_add(bytes_for::<f32>(vector_count)?)
            .ok_or(SearchError::CapacityOverflow)?,
    )?;
    let expected_routing_nodes_offset = align8(
        expected_routing_codes_offset
            .checked_add(bytes_for::<u16>(count)?)
            .ok_or(SearchError::CapacityOverflow)?,
    )?;
    let expected_graphs_offset = align8(
        expected_routing_nodes_offset
            .checked_add(bytes_for::<u32>(count)?)
            .ok_or(SearchError::CapacityOverflow)?,
    )?;
    if (
        header.keys_offset,
        header.vectors_offset,
        header.routing_codes_offset,
        header.routing_nodes_offset,
        header.graphs_offset,
    ) != (
        expected_keys_offset,
        expected_vectors_offset,
        expected_routing_codes_offset,
        expected_routing_nodes_offset,
        expected_graphs_offset,
    ) {
        return Err(SearchError::CorruptSnapshot(
            "snapshot section offsets do not match canonical layout",
        ));
    }
    let keys = mapping
        .u64_slice(header.keys_offset, count)
        .map_err(SearchError::CorruptSnapshot)?;
    if keys.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(SearchError::CorruptSnapshot(
            "mapped keys are not strictly increasing",
        ));
    }
    let vectors = mapping
        .f32_slice(header.vectors_offset, vector_count)
        .map_err(SearchError::CorruptSnapshot)?;
    if validation == SnapshotValidation::Full && vectors.iter().any(|value| !value.is_finite()) {
        return Err(SearchError::CorruptSnapshot(
            "mapped vectors contain a non-finite value",
        ));
    }
    let codes = mapping
        .u16_slice(header.routing_codes_offset, count)
        .map_err(SearchError::CorruptSnapshot)?;
    let nodes = mapping
        .u32_slice(header.routing_nodes_offset, count)
        .map_err(SearchError::CorruptSnapshot)?;
    if codes.windows(2).any(|pair| pair[0] > pair[1]) {
        return Err(SearchError::CorruptSnapshot("routing codes are not sorted"));
    }
    if nodes.iter().any(|node| *node as usize >= count) {
        return Err(SearchError::CorruptSnapshot(
            "routing node is outside the vector range",
        ));
    }
    let mut cursor = header.graphs_offset;
    let mut graphs = Vec::new();
    graphs
        .try_reserve_exact(header.config.replicas)
        .map_err(|_| SearchError::AllocationFailed)?;
    for _ in 0..header.config.replicas {
        let graph_end = cursor
            .checked_add(GRAPH_HEADER_LEN)
            .ok_or(SearchError::CapacityOverflow)?;
        if graph_end > mapping.len() {
            return Err(SearchError::CorruptSnapshot("graph header is truncated"));
        }
        let entry_raw = read_u64(mapping.bytes(), cursor)?;
        let max_level = to_usize(read_u64(mapping.bytes(), cursor + 8)?)?;
        let node_count = to_usize(read_u64(mapping.bytes(), cursor + 16)?)?;
        let total_layers = to_usize(read_u64(mapping.bytes(), cursor + 24)?)?;
        let neighbor_count = to_usize(read_u64(mapping.bytes(), cursor + 32)?)?;
        if node_count != count {
            return Err(SearchError::CorruptSnapshot(
                "graph node count does not match vector count",
            ));
        }
        let entry = if entry_raw == NONE_ENTRY {
            None
        } else {
            let entry = to_usize(entry_raw)?;
            if entry >= count {
                return Err(SearchError::CorruptSnapshot(
                    "graph entry is outside the vector range",
                ));
            }
            Some(entry)
        };
        cursor = graph_end;
        let node_layers_offset = cursor;
        cursor = cursor
            .checked_add(bytes_for::<u64>(count + 1)?)
            .ok_or(SearchError::CapacityOverflow)?;
        let layer_neighbors_offset = cursor;
        cursor = cursor
            .checked_add(bytes_for::<u64>(total_layers + 1)?)
            .ok_or(SearchError::CapacityOverflow)?;
        let neighbors_offset = cursor;
        cursor = cursor
            .checked_add(bytes_for::<u32>(neighbor_count)?)
            .ok_or(SearchError::CapacityOverflow)?;
        cursor = align8(cursor)?;
        if cursor > mapping.len() {
            return Err(SearchError::CorruptSnapshot("graph sections are truncated"));
        }
        let graph = MappedGraph {
            entry,
            max_level,
            node_count,
            node_layers_offset,
            total_layers,
            layer_neighbors_offset,
            neighbors_offset,
            neighbor_count,
        };
        validate_graph(mapping, &graph, count)?;
        graphs.push(graph);
    }
    if cursor != header.file_len {
        return Err(SearchError::CorruptSnapshot(
            "snapshot has trailing or missing graph bytes",
        ));
    }
    Ok(graphs)
}

fn validate_graph(mapping: &Mapping, graph: &MappedGraph, count: usize) -> Result<(), SearchError> {
    let node_layers = mapping
        .u64_slice(graph.node_layers_offset, count + 1)
        .map_err(SearchError::CorruptSnapshot)?;
    if node_layers.first() != Some(&0)
        || node_layers.last().copied() != Some(graph.total_layers as u64)
        || node_layers.windows(2).any(|pair| pair[0] > pair[1])
    {
        return Err(SearchError::CorruptSnapshot(
            "graph node-layer offsets are invalid",
        ));
    }
    if count > 0 && node_layers.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(SearchError::CorruptSnapshot("graph node has no layer zero"));
    }
    let layer_neighbors = mapping
        .u64_slice(graph.layer_neighbors_offset, graph.total_layers + 1)
        .map_err(SearchError::CorruptSnapshot)?;
    if layer_neighbors.first() != Some(&0)
        || layer_neighbors.last().copied() != Some(graph.neighbor_count as u64)
        || layer_neighbors.windows(2).any(|pair| pair[0] > pair[1])
    {
        return Err(SearchError::CorruptSnapshot(
            "graph neighbor offsets are invalid",
        ));
    }
    let neighbors = mapping
        .u32_slice(graph.neighbors_offset, graph.neighbor_count)
        .map_err(SearchError::CorruptSnapshot)?;
    if neighbors.iter().any(|node| *node as usize >= count) {
        return Err(SearchError::CorruptSnapshot(
            "graph neighbor is outside the vector range",
        ));
    }
    for node in 0..count {
        let first_layer = to_usize(node_layers[node])?;
        let layer_end = to_usize(node_layers[node + 1])?;
        for (level, layer) in (first_layer..layer_end).enumerate() {
            let first_neighbor = to_usize(layer_neighbors[layer])?;
            let neighbor_end = to_usize(layer_neighbors[layer + 1])?;
            for neighbor in &neighbors[first_neighbor..neighbor_end] {
                let neighbor = *neighbor as usize;
                let neighbor_levels = node_layers[neighbor + 1] - node_layers[neighbor];
                if neighbor_levels <= level as u64 {
                    return Err(SearchError::CorruptSnapshot(
                        "graph layer points to a node without that layer",
                    ));
                }
            }
        }
    }
    match graph.entry {
        Some(entry) => {
            let levels = node_layers[entry + 1] - node_layers[entry];
            let levels = usize::try_from(levels).expect("validated level count");
            if levels == 0 || graph.max_level >= levels {
                return Err(SearchError::CorruptSnapshot(
                    "graph entry does not contain max_level",
                ));
            }
        }
        None if count != 0 => {
            return Err(SearchError::CorruptSnapshot("non-empty graph has no entry"));
        }
        None => {}
    }
    Ok(())
}

struct PayloadWriter<'a, W> {
    stream: &'a mut W,
    position: usize,
    hash: u64,
    buffer: Vec<u8>,
}

impl<'a, W: Write> PayloadWriter<'a, W> {
    fn new(stream: &'a mut W) -> Self {
        Self {
            stream,
            position: HEADER_LEN,
            hash: FNV_OFFSET,
            buffer: Vec::with_capacity(64 * 1024),
        }
    }

    fn pad_to(&mut self, offset: usize) -> Result<(), SearchError> {
        if offset < self.position {
            return Err(SearchError::CorruptSnapshot(
                "snapshot writer moved backwards",
            ));
        }
        let mut remaining = offset - self.position;
        let zeroes = [0_u8; 64];
        while remaining != 0 {
            let count = remaining.min(zeroes.len());
            self.write_bytes(&zeroes[..count])?;
            remaining -= count;
        }
        Ok(())
    }

    fn write_u16s(&mut self, values: &[u16]) -> Result<(), SearchError> {
        self.write_encoded(values, |value| value.to_le_bytes())
    }

    fn write_u32s(&mut self, values: &[u32]) -> Result<(), SearchError> {
        self.write_encoded(values, |value| value.to_le_bytes())
    }

    fn write_u64s(&mut self, values: &[u64]) -> Result<(), SearchError> {
        self.write_encoded(values, |value| value.to_le_bytes())
    }

    fn write_f32s(&mut self, values: &[f32]) -> Result<(), SearchError> {
        self.write_encoded(values, |value| value.to_le_bytes())
    }

    fn write_encoded<T, const N: usize>(
        &mut self,
        values: &[T],
        encode: impl Fn(&T) -> [u8; N],
    ) -> Result<(), SearchError> {
        let chunk_len = (64 * 1024 / N).max(1);
        for chunk in values.chunks(chunk_len) {
            self.buffer.clear();
            for value in chunk {
                self.buffer.extend_from_slice(&encode(value));
            }
            let bytes = std::mem::take(&mut self.buffer);
            self.write_bytes(&bytes)?;
            self.buffer = bytes;
        }
        Ok(())
    }

    fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), SearchError> {
        self.stream
            .write_all(bytes)
            .map_err(|error| SearchError::storage("write payload", &error))?;
        self.hash = update_checksum(self.hash, bytes);
        self.position = self
            .position
            .checked_add(bytes.len())
            .ok_or(SearchError::CapacityOverflow)?;
        Ok(())
    }
}

fn temporary_path(target: &Path, label: &str) -> Result<PathBuf, SearchError> {
    let file_name = target
        .file_name()
        .ok_or(SearchError::InvalidConfig("snapshot path has no file name"))?;
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let mut temporary_name = OsString::from(file_name);
    temporary_name.push(format!(".{label}-{}-{nonce}", std::process::id()));
    Ok(target.with_file_name(temporary_name))
}

fn replace_snapshot(temporary: &Path, target: &Path) -> Result<(), SearchError> {
    match std::fs::rename(temporary, target) {
        Ok(()) => Ok(()),
        Err(_first_error) if target.exists() => {
            let backup = temporary_path(target, "backup")?;
            std::fs::rename(target, &backup)
                .map_err(|error| SearchError::storage("backup old snapshot", &error))?;
            match std::fs::rename(temporary, target) {
                Ok(()) => {
                    let _ = std::fs::remove_file(backup);
                    Ok(())
                }
                Err(error) => {
                    let _ = std::fs::rename(&backup, target);
                    Err(SearchError::storage("replace snapshot", &error))
                }
            }
        }
        Err(error) => Err(SearchError::storage("replace snapshot", &error)),
    }
}

fn checksum(bytes: &[u8]) -> u64 {
    update_checksum(FNV_OFFSET, bytes)
}

fn update_checksum(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn bytes_for<T>(len: usize) -> Result<usize, SearchError> {
    len.checked_mul(std::mem::size_of::<T>())
        .ok_or(SearchError::CapacityOverflow)
}

fn align8(value: usize) -> Result<usize, SearchError> {
    value
        .checked_add(7)
        .map(|value| value & !7)
        .ok_or(SearchError::CapacityOverflow)
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, SearchError> {
    let end = offset.checked_add(4).ok_or(SearchError::CapacityOverflow)?;
    let slice = bytes
        .get(offset..end)
        .ok_or(SearchError::CorruptSnapshot("integer field is truncated"))?;
    Ok(u32::from_le_bytes(
        slice
            .try_into()
            .expect("four-byte range converts to u32 bytes"),
    ))
}

fn read_u64(bytes: &[u8], offset: usize) -> Result<u64, SearchError> {
    let end = offset.checked_add(8).ok_or(SearchError::CapacityOverflow)?;
    let slice = bytes
        .get(offset..end)
        .ok_or(SearchError::CorruptSnapshot("integer field is truncated"))?;
    Ok(u64::from_le_bytes(
        slice
            .try_into()
            .expect("eight-byte range converts to u64 bytes"),
    ))
}

fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn to_usize(value: u64) -> Result<usize, SearchError> {
    usize::try_from(value).map_err(|_| SearchError::CapacityOverflow)
}

fn to_u64(value: usize) -> Result<u64, SearchError> {
    u64::try_from(value).map_err(|_| SearchError::CapacityOverflow)
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}
