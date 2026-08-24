# Changelog

All notable changes to this project are documented here.

## [Unreleased]

- Publish one self-contained `weavatrix-search-vector` npm package for
  Node.js 18+ and Bun 1.4+, carrying all six native bindings (Windows, macOS,
  and glibc Linux on x64 and arm64) in a single tarball with no install
  script, no download, and no public platform-package names.
- Expose `VectorIndex` and `MutableVectorIndex` with TypeScript types: record
  and columnar `Float32Array` input, exact and approximate search, per-query
  recall policy, the parallel batch API, metadata filters, mutations, sealing
  and compaction, atomic save and load, and snapshot header reads.
- Validate vector keys as safe integers at the boundary instead of truncating
  `u64`, and carry the HNSW seed as a decimal string.
- Add the `Node and Bun native bindings` and `Publish npm package` workflows
  and a recall-reporting benchmark against exact brute-force JavaScript search
  on both a clustered and a uniform-random corpus.

## [0.3.1] - 2026-07-30

- Reorganized the implementation into explicit domain, vector-kernel, index,
  persistence-adapter, application-service, and public-facade modules without
  changing the public API or snapshot formats.
- Added a strict Weavatrix architecture contract: zero runtime cycles, at most
  300 lines per source/test/benchmark file, and at most 100 lines per function,
  with no exceptions.
- Split integration and competitor benchmark coverage by behavior while
  retaining the same deterministic correctness and quality gates.

## [0.3.0] - 2026-07-27

- Added cosine, dot-product, and squared-Euclidean exact and approximate
  indexes.
- Added traversal-time predicates and explicit traversal/exact-fallback
  policies for owned and mapped indexes.
- Added per-query `SearchPolicy` with independent graph expansion and
  deterministic routing recovery; the 50k recall ceiling is removed without
  rebuilding an index.
- Added batch insert/upsert/delete, rename, sealed HNSW mutation deltas, and
  explicit base compaction.
- Added BF16, F16, F8-E4M3, I8, and packed binary compact indexes with exact
  f32 reranking.
- Added `MultiVectorIndex` with stable `(key, vector_id)` identity and
  best-per-key search.
- Added checksummed file, buffer, and stream serialization for f32, compact,
  and multi-vector indexes.
- Added `IndexBundle`, which atomically persists base and sealed graphs,
  staged vectors, tombstones, metadata, and optional quantized state.
- Added runtime AVX2+FMA dispatch while retaining AVX2, SSE2, NEON, and scalar
  fallbacks under Rust 1.88.
- Added a quality-gated 50,000 x 384 competitive benchmark against
  `usearch 2.26.0` and `hnsw_rs 0.3.4`.

## [0.2.0] - 2026-07-27

- Added versioned, checksummed persistence of normalized vectors, routing
  buckets, and complete HNSW replicas.
- Added validated zero-copy read-only memory mapping on Windows, Linux, and
  macOS plus owned loading without graph reconstruction.
- Added incremental insert, upsert, deletion tombstones, metadata updates, and
  optimistic deterministic compaction.
- Added composable metadata equality, range, prefix, Boolean, and existence
  filters with exact fallback for selective predicates.
- Added scalar-int8 cosine search, bounded batch queries, retained-memory
  evidence, and optional exact f32 reranking.
- Added model-neutral single and batch embedding provider integration.
- Added directed KNN candidate graph construction with approximate and exact
  modes.
- Added transport-neutral heterogeneous shard coordination, bounded fan-out,
  duplicate-key resolution, and order-preserving batches.
- Added stable key/vector accessors and filtered exact/approximate search.

## [0.1.0] - 2026-07-27

- Added a dependency-free deterministic hybrid HNSW and multi-probe SimHash
  candidate index with a safe public API.
- Added exact cosine top-K search as a recall oracle.
- Added bounded, order-preserving batch search.
- Added deterministic parallel bulk construction.
- Removed generic-target fused multiply-add overhead and per-result batch
  locking; widened deterministic build waves without lowering full recall.
- Added runtime-dispatched AVX2, SSE2, and NEON cosine kernels behind a
  portable scalar fallback.
- Compacted heap candidates from 24 to 8 bytes and replaced per-query atomic
  scheduling with bounded contiguous work partitions.
- Added uncertainty-driven SimHash recovery to preserve recall as index size
  grows without a second graph.
- Added stable `u64` keys, typed validation errors, and allocation estimates.
- Added Windows, Linux, macOS, and Rust 1.88 CI gates.
- Added a reproducible 10,000 x 384 reference benchmark.
- Added an isolated, reproducible competitive benchmark against `hnsw_rs` and
  `usearch`, including quality-gated timing and memory evidence.
