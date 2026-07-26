# Changelog

All notable changes to this project are documented here.

## [Unreleased]

## [0.1.0] - 2026-07-27

- Added a safe, dependency-free deterministic HNSW candidate index.
- Added exact cosine top-K search as a recall oracle.
- Added bounded, order-preserving batch search.
- Added deterministic parallel bulk construction.
- Removed generic-target fused multiply-add overhead and per-result batch
  locking; widened deterministic build waves without lowering full recall.
- Added stable `u64` keys, typed validation errors, and allocation estimates.
- Added Windows, Linux, macOS, and Rust 1.88 CI gates.
- Added a reproducible 10,000 x 384 reference benchmark.
- Added an isolated, reproducible competitive benchmark against `hnsw_rs` and
  `usearch`, including quality-gated timing and memory evidence.
