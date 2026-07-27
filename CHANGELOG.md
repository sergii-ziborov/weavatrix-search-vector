# Changelog

All notable changes to this project are documented here.

## [Unreleased]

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
