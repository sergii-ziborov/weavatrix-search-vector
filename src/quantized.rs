use crate::parallel;
use crate::vector::{Candidate, inverse_norm, squared_norm};
use crate::{DistanceMetric, IndexConfig, SearchError, SearchHit, VectorIndex};
use std::collections::BinaryHeap;

const SCALE: f32 = 127.0;

/// Compact scalar-int8 cosine index.
///
/// Stored vectors use one byte per component plus one norm scalar. Search
/// distances are quantized approximations unless [`Self::search_rerank`] is
/// used with an owned f32 index.
#[derive(Debug)]
pub struct ScalarQuantizedIndex {
    config: IndexConfig,
    keys: Vec<u64>,
    values: Vec<i8>,
    inverse_norms: Vec<f32>,
}

impl ScalarQuantizedIndex {
    /// Validates, normalizes, and quantizes dense vectors.
    ///
    /// # Errors
    ///
    /// Returns typed config, vector, duplicate-key, capacity, or allocation
    /// errors.
    pub fn build(config: IndexConfig, vectors: &[(u64, &[f32])]) -> Result<Self, SearchError> {
        config.validate()?;
        if config.metric != DistanceMetric::Cosine {
            return Err(SearchError::InvalidConfig(
                "scalar-int8 quantization currently requires cosine distance",
            ));
        }
        let elements = config
            .dimensions
            .checked_mul(vectors.len())
            .ok_or(SearchError::CapacityOverflow)?;
        let mut order = (0..vectors.len()).collect::<Vec<_>>();
        order.sort_unstable_by_key(|index| vectors[*index].0);
        for pair in order.windows(2) {
            if vectors[pair[0]].0 == vectors[pair[1]].0 {
                return Err(SearchError::DuplicateKey(vectors[pair[0]].0));
            }
        }
        let mut keys = Vec::new();
        keys.try_reserve_exact(vectors.len())
            .map_err(|_| SearchError::AllocationFailed)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(elements)
            .map_err(|_| SearchError::AllocationFailed)?;
        let mut inverse_norms = Vec::new();
        inverse_norms
            .try_reserve_exact(vectors.len())
            .map_err(|_| SearchError::AllocationFailed)?;
        for source in order {
            let (key, vector) = vectors[source];
            if vector.len() != config.dimensions {
                return Err(SearchError::DimensionMismatch {
                    expected: config.dimensions,
                    actual: vector.len(),
                    vector: Some(source),
                });
            }
            let inverse = inverse_norm(vector, Some(source))?;
            let start = values.len();
            values.extend(
                vector
                    .iter()
                    .map(|value| quantize_component(value * inverse)),
            );
            let integer_norm = values[start..]
                .iter()
                .map(|value| {
                    let value = f32::from(*value);
                    value * value
                })
                .sum::<f32>()
                .sqrt();
            if integer_norm == 0.0 {
                return Err(SearchError::ZeroVector {
                    vector: Some(source),
                });
            }
            keys.push(key);
            inverse_norms.push(integer_norm.recip());
        }
        Ok(Self {
            config,
            keys,
            values,
            inverse_norms,
        })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    #[must_use]
    pub const fn dimensions(&self) -> usize {
        self.config.dimensions
    }

    #[must_use]
    pub const fn config(&self) -> &IndexConfig {
        &self.config
    }

    /// Allocation-based retained size estimate.
    #[must_use]
    pub fn estimated_memory_bytes(&self) -> usize {
        self.keys
            .capacity()
            .saturating_mul(std::mem::size_of::<u64>())
            .saturating_add(
                self.values
                    .capacity()
                    .saturating_mul(std::mem::size_of::<i8>()),
            )
            .saturating_add(
                self.inverse_norms
                    .capacity()
                    .saturating_mul(std::mem::size_of::<f32>()),
            )
    }

    /// Returns scalar-int8 approximate cosine hits.
    ///
    /// # Errors
    ///
    /// Returns a typed query validation or allocation error.
    #[allow(clippy::cast_precision_loss)]
    pub fn search(&self, query: &[f32], count: usize) -> Result<Vec<SearchHit>, SearchError> {
        let (quantized_query, query_inverse_norm) = self.quantize_query(query)?;
        let limit = count.min(self.len());
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut best = BinaryHeap::with_capacity(limit);
        for index in 0..self.len() {
            let dot = self
                .vector(index)
                .iter()
                .zip(&quantized_query)
                .map(|(left, right)| i64::from(*left) * i64::from(*right))
                .sum::<i64>();
            let similarity = dot as f32 * self.inverse_norms[index] * query_inverse_norm;
            let candidate = Candidate::new((1.0 - similarity).clamp(0.0, 2.0), index);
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
                key: self.keys[candidate.index()],
                distance: candidate.distance,
            })
            .collect())
    }

    /// Retrieves a wider quantized candidate set and re-scores it with exact
    /// normalized f32 vectors from `oracle`.
    ///
    /// # Errors
    ///
    /// Returns a typed query, missing-key, or allocation error.
    pub fn search_rerank(
        &self,
        oracle: &VectorIndex,
        query: &[f32],
        count: usize,
        candidates: usize,
    ) -> Result<Vec<SearchHit>, SearchError> {
        if oracle.dimensions() != self.dimensions() {
            return Err(SearchError::DimensionMismatch {
                expected: self.dimensions(),
                actual: oracle.dimensions(),
                vector: None,
            });
        }
        let query_inverse = inverse_norm(query, None)?;
        let candidate_count = candidates.max(count).min(self.len());
        let mut hits = self.search(query, candidate_count)?;
        for hit in &mut hits {
            let vector = oracle
                .vector(hit.key)
                .ok_or(SearchError::MissingKey(hit.key))?;
            let dot = vector
                .iter()
                .zip(query)
                .map(|(left, right)| left * right)
                .sum::<f32>();
            hit.distance = (1.0 - dot * query_inverse).clamp(0.0, 2.0);
        }
        hits.sort_unstable_by(|left, right| {
            left.distance
                .total_cmp(&right.distance)
                .then_with(|| left.key.cmp(&right.key))
        });
        hits.truncate(count.min(hits.len()));
        Ok(hits)
    }

    /// Searches independent queries with bounded workers.
    ///
    /// # Errors
    ///
    /// Returns the first query error in input order or a worker-panic error.
    pub fn search_batch(
        &self,
        queries: &[&[f32]],
        count: usize,
    ) -> Result<Vec<Vec<SearchHit>>, SearchError> {
        parallel::search_batch(queries, self.config.query_threads, |query| {
            self.search(query, count)
        })
    }

    fn vector(&self, index: usize) -> &[i8] {
        let start = index * self.dimensions();
        &self.values[start..start + self.dimensions()]
    }

    fn quantize_query(&self, query: &[f32]) -> Result<(Vec<i8>, f32), SearchError> {
        if query.len() != self.dimensions() {
            return Err(SearchError::DimensionMismatch {
                expected: self.dimensions(),
                actual: query.len(),
                vector: None,
            });
        }
        let inverse = inverse_norm(query, None)?;
        let mut quantized = Vec::new();
        quantized
            .try_reserve_exact(query.len())
            .map_err(|_| SearchError::AllocationFailed)?;
        quantized.extend(
            query
                .iter()
                .map(|value| quantize_component(value * inverse)),
        );
        let norm = quantized
            .iter()
            .map(|value| {
                let value = f32::from(*value);
                value * value
            })
            .sum::<f32>()
            .sqrt();
        if norm == 0.0 {
            return Err(SearchError::ZeroVector { vector: None });
        }
        Ok((quantized, norm.recip()))
    }
}

#[allow(clippy::cast_possible_truncation)]
fn quantize_component(value: f32) -> i8 {
    (value * SCALE).round().clamp(-SCALE, SCALE) as i8
}

/// Compact vector representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum QuantizationKind {
    BFloat16,
    Float16,
    Float8E4M3,
    Int8,
    Binary,
}

#[derive(Debug)]
pub(crate) enum QuantizedStorage {
    BFloat16(Vec<u16>),
    Float16(Vec<u16>),
    Float8E4M3(Vec<u8>),
    Int8(Vec<i8>),
    Binary(Vec<u64>),
}

/// Exact scan over a selected compact representation.
///
/// `Int8` and `Binary` require cosine distance. Floating-point formats support
/// every [`DistanceMetric`]. Returned compact distances can be re-scored with
/// [`Self::search_rerank`].
#[derive(Debug)]
pub struct QuantizedIndex {
    pub(crate) config: IndexConfig,
    pub(crate) kind: QuantizationKind,
    pub(crate) keys: Vec<u64>,
    pub(crate) storage: QuantizedStorage,
    pub(crate) squared_norms: Vec<f32>,
    pub(crate) words_per_vector: usize,
}

impl QuantizedIndex {
    /// Builds a compact exact-scan index.
    ///
    /// # Errors
    ///
    /// Returns typed config, vector, key, capacity, or allocation errors.
    pub fn build(
        config: IndexConfig,
        kind: QuantizationKind,
        vectors: &[(u64, &[f32])],
    ) -> Result<Self, SearchError> {
        config.validate()?;
        if matches!(kind, QuantizationKind::Int8 | QuantizationKind::Binary)
            && config.metric != DistanceMetric::Cosine
        {
            return Err(SearchError::InvalidConfig(
                "int8 and binary quantization require cosine distance",
            ));
        }
        let mut order = (0..vectors.len()).collect::<Vec<_>>();
        order.sort_unstable_by_key(|index| vectors[*index].0);
        for pair in order.windows(2) {
            if vectors[pair[0]].0 == vectors[pair[1]].0 {
                return Err(SearchError::DuplicateKey(vectors[pair[0]].0));
            }
        }
        let elements = config
            .dimensions
            .checked_mul(vectors.len())
            .ok_or(SearchError::CapacityOverflow)?;
        let words_per_vector = config.dimensions.div_ceil(64);
        let mut keys = Vec::new();
        keys.try_reserve_exact(vectors.len())
            .map_err(|_| SearchError::AllocationFailed)?;
        let mut squared_norms = Vec::new();
        squared_norms
            .try_reserve_exact(vectors.len())
            .map_err(|_| SearchError::AllocationFailed)?;
        let mut storage = QuantizedStorage::with_capacity(
            kind,
            elements,
            words_per_vector
                .checked_mul(vectors.len())
                .ok_or(SearchError::CapacityOverflow)?,
        )?;
        for source in order {
            let (key, vector) = vectors[source];
            if vector.len() != config.dimensions {
                return Err(SearchError::DimensionMismatch {
                    expected: config.dimensions,
                    actual: vector.len(),
                    vector: Some(source),
                });
            }
            let norm_squared = squared_norm(vector, Some(source))?;
            if config.metric == DistanceMetric::Cosine && norm_squared == 0.0 {
                return Err(SearchError::ZeroVector {
                    vector: Some(source),
                });
            }
            let inverse = if config.metric == DistanceMetric::Cosine {
                norm_squared.sqrt().recip()
            } else {
                1.0
            };
            keys.push(key);
            let quantized_norm = storage.push_vector(vector, inverse, words_per_vector)?;
            squared_norms.push(quantized_norm);
        }
        Ok(Self {
            config,
            kind,
            keys,
            storage,
            squared_norms,
            words_per_vector,
        })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    #[must_use]
    pub const fn dimensions(&self) -> usize {
        self.config.dimensions
    }

    #[must_use]
    pub const fn kind(&self) -> QuantizationKind {
        self.kind
    }

    #[must_use]
    pub const fn config(&self) -> &IndexConfig {
        &self.config
    }

    #[must_use]
    pub fn estimated_memory_bytes(&self) -> usize {
        self.keys
            .capacity()
            .saturating_mul(std::mem::size_of::<u64>())
            .saturating_add(
                self.squared_norms
                    .capacity()
                    .saturating_mul(std::mem::size_of::<f32>()),
            )
            .saturating_add(self.storage.estimated_bytes())
    }

    /// Searches all compact vectors.
    ///
    /// # Errors
    ///
    /// Returns a typed query validation or allocation error.
    pub fn search(&self, query: &[f32], count: usize) -> Result<Vec<SearchHit>, SearchError> {
        if query.len() != self.dimensions() {
            return Err(SearchError::DimensionMismatch {
                expected: self.dimensions(),
                actual: query.len(),
                vector: None,
            });
        }
        let query_squared_norm = squared_norm(query, None)?;
        if self.config.metric == DistanceMetric::Cosine && query_squared_norm == 0.0 {
            return Err(SearchError::ZeroVector { vector: None });
        }
        let limit = count.min(self.len());
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut best = BinaryHeap::with_capacity(limit);
        for index in 0..self.len() {
            let distance = self.compact_distance(index, query, query_squared_norm);
            let candidate = Candidate::new(distance, index);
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
                key: self.keys[candidate.index()],
                distance: candidate.distance,
            })
            .collect())
    }

    /// Searches independent queries with bounded workers.
    ///
    /// # Errors
    ///
    /// Returns the first input or worker error.
    pub fn search_batch(
        &self,
        queries: &[&[f32]],
        count: usize,
    ) -> Result<Vec<Vec<SearchHit>>, SearchError> {
        parallel::search_batch(queries, self.config.query_threads, |query| {
            self.search(query, count)
        })
    }

    /// Retrieves compact candidates and re-scores them against an f32 index.
    ///
    /// # Errors
    ///
    /// Returns a typed dimension, query, key, or allocation error.
    pub fn search_rerank(
        &self,
        oracle: &VectorIndex,
        query: &[f32],
        count: usize,
        candidates: usize,
    ) -> Result<Vec<SearchHit>, SearchError> {
        if oracle.dimensions() != self.dimensions() || oracle.config().metric != self.config.metric
        {
            return Err(SearchError::InvalidConfig(
                "rerank oracle config differs from quantized index",
            ));
        }
        let candidate_count = candidates.max(count).min(self.len());
        let compact = self.search(query, candidate_count)?;
        oracle.search_exact_filtered(query, count, |key| compact.iter().any(|hit| hit.key == key))
    }

    #[allow(clippy::cast_precision_loss)]
    fn compact_distance(&self, index: usize, query: &[f32], query_squared_norm: f32) -> f32 {
        match &self.storage {
            QuantizedStorage::Binary(words) => {
                let start = index * self.words_per_vector;
                let mut different = 0_u32;
                for word_index in 0..self.words_per_vector {
                    let query_word = binary_word(query, word_index);
                    different = different
                        .saturating_add((words[start + word_index] ^ query_word).count_ones());
                }
                2.0 * different as f32 / self.dimensions() as f32
            }
            storage => {
                let start = index * self.dimensions();
                let mut dot = 0.0_f32;
                for (dimension, query_value) in query.iter().copied().enumerate() {
                    dot += storage.value(start + dimension) * query_value;
                }
                match self.config.metric {
                    DistanceMetric::Cosine => {
                        let denominator = (self.squared_norms[index] * query_squared_norm).sqrt();
                        (1.0 - dot / denominator).clamp(0.0, 2.0)
                    }
                    DistanceMetric::Dot => -dot,
                    DistanceMetric::SquaredEuclidean => self.squared_norms[index]
                        .mul_add(1.0, query_squared_norm - 2.0 * dot)
                        .max(0.0),
                }
            }
        }
    }
}

impl QuantizedStorage {
    fn with_capacity(
        kind: QuantizationKind,
        elements: usize,
        words: usize,
    ) -> Result<Self, SearchError> {
        match kind {
            QuantizationKind::BFloat16 => {
                let mut values = Vec::new();
                values
                    .try_reserve_exact(elements)
                    .map_err(|_| SearchError::AllocationFailed)?;
                Ok(Self::BFloat16(values))
            }
            QuantizationKind::Float16 => {
                let mut values = Vec::new();
                values
                    .try_reserve_exact(elements)
                    .map_err(|_| SearchError::AllocationFailed)?;
                Ok(Self::Float16(values))
            }
            QuantizationKind::Float8E4M3 => {
                let mut values = Vec::new();
                values
                    .try_reserve_exact(elements)
                    .map_err(|_| SearchError::AllocationFailed)?;
                Ok(Self::Float8E4M3(values))
            }
            QuantizationKind::Int8 => {
                let mut values = Vec::new();
                values
                    .try_reserve_exact(elements)
                    .map_err(|_| SearchError::AllocationFailed)?;
                Ok(Self::Int8(values))
            }
            QuantizationKind::Binary => {
                let mut values = Vec::new();
                values
                    .try_reserve_exact(words)
                    .map_err(|_| SearchError::AllocationFailed)?;
                Ok(Self::Binary(values))
            }
        }
    }

    fn push_vector(
        &mut self,
        vector: &[f32],
        scale: f32,
        words_per_vector: usize,
    ) -> Result<f32, SearchError> {
        match self {
            Self::BFloat16(values) => {
                values.extend(vector.iter().map(|value| to_bf16(*value * scale)));
            }
            Self::Float16(values) => {
                values.extend(vector.iter().map(|value| to_f16(*value * scale)));
            }
            Self::Float8E4M3(values) => {
                values.extend(vector.iter().map(|value| to_f8_e4m3(*value * scale)));
            }
            Self::Int8(values) => {
                values.extend(
                    vector
                        .iter()
                        .map(|value| quantize_component(*value * scale)),
                );
            }
            Self::Binary(values) => {
                for word in 0..words_per_vector {
                    values.push(binary_word(vector, word));
                }
                return Ok(1.0);
            }
        }
        let start = self
            .len()
            .checked_sub(vector.len())
            .ok_or(SearchError::CapacityOverflow)?;
        Ok((start..self.len())
            .map(|index| {
                let value = self.value(index);
                value * value
            })
            .sum())
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Self::BFloat16(values) | Self::Float16(values) => values.len(),
            Self::Float8E4M3(values) => values.len(),
            Self::Int8(values) => values.len(),
            Self::Binary(values) => values.len(),
        }
    }

    fn value(&self, index: usize) -> f32 {
        match self {
            Self::BFloat16(values) => from_bf16(values[index]),
            Self::Float16(values) => from_f16(values[index]),
            Self::Float8E4M3(values) => from_f8_e4m3(values[index]),
            Self::Int8(values) => f32::from(values[index]),
            Self::Binary(_) => unreachable!("binary values use packed distance"),
        }
    }

    fn estimated_bytes(&self) -> usize {
        match self {
            Self::BFloat16(values) | Self::Float16(values) => {
                values.capacity().saturating_mul(std::mem::size_of::<u16>())
            }
            Self::Float8E4M3(values) => values.capacity(),
            Self::Int8(values) => values.capacity(),
            Self::Binary(values) => values.capacity().saturating_mul(std::mem::size_of::<u64>()),
        }
    }
}

fn binary_word(vector: &[f32], word_index: usize) -> u64 {
    let start = word_index * 64;
    vector
        .iter()
        .skip(start)
        .take(64)
        .enumerate()
        .fold(0_u64, |word, (bit, value)| {
            if *value >= 0.0 {
                word | (1_u64 << bit)
            } else {
                word
            }
        })
}

fn to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    let rounding = 0x7fff_u32 + ((bits >> 16) & 1);
    u16::try_from(bits.wrapping_add(rounding) >> 16).expect("upper f32 bits fit u16")
}

fn from_bf16(value: u16) -> f32 {
    f32::from_bits(u32::from(value) << 16)
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
fn to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if exponent == 0xff {
        return sign | if mantissa == 0 { 0x7c00 } else { 0x7e00 };
    }
    let half_exponent = exponent - 127 + 15;
    if half_exponent >= 0x1f {
        return sign | 0x7c00;
    }
    if half_exponent <= 0 {
        if half_exponent < -10 {
            return sign;
        }
        let mantissa = mantissa | 0x80_0000;
        let shift = 14 - half_exponent;
        let rounded = (mantissa + (1_u32 << (shift - 1))) >> shift;
        return sign | rounded as u16;
    }
    let rounded = mantissa + 0x1000;
    if rounded & 0x80_0000 != 0 {
        let next = half_exponent + 1;
        return sign
            | if next >= 0x1f {
                0x7c00
            } else {
                (next as u16) << 10
            };
    }
    sign | ((half_exponent as u16) << 10) | ((rounded >> 13) as u16)
}

fn from_f16(value: u16) -> f32 {
    let sign = u32::from(value & 0x8000) << 16;
    let exponent = u32::from((value >> 10) & 0x1f);
    let mantissa = u32::from(value & 0x03ff);
    let bits = match exponent {
        0 if mantissa == 0 => sign,
        0 => {
            let mut mantissa = mantissa;
            let mut exponent = 113_u32;
            while mantissa & 0x0400 == 0 {
                mantissa <<= 1;
                exponent -= 1;
            }
            sign | (exponent << 23) | ((mantissa & 0x03ff) << 13)
        }
        0x1f => sign | 0x7f80_0000 | (mantissa << 13),
        _ => sign | ((exponent + 112) << 23) | (mantissa << 13),
    };
    f32::from_bits(bits)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn to_f8_e4m3(value: f32) -> u8 {
    if value.is_nan() {
        return 0x7f;
    }
    let sign = if value.is_sign_negative() { 0x80 } else { 0 };
    let absolute = value.abs().min(240.0);
    if absolute < 2_f32.powi(-9) {
        return sign;
    }
    let exponent = absolute.log2().floor() as i32;
    if exponent < -6 {
        let mantissa = (absolute / 2_f32.powi(-9)).round().clamp(0.0, 7.0) as u8;
        return sign | mantissa;
    }
    let mut biased = exponent + 7;
    let base = 2_f32.powi(exponent);
    let mut mantissa = ((absolute / base - 1.0) * 8.0).round() as i32;
    if mantissa == 8 {
        biased += 1;
        mantissa = 0;
    }
    if biased >= 15 {
        return sign | 0x77;
    }
    sign | ((biased as u8) << 3) | mantissa.clamp(0, 7) as u8
}

fn from_f8_e4m3(value: u8) -> f32 {
    let sign = if value & 0x80 == 0 { 1.0 } else { -1.0 };
    let exponent = (value >> 3) & 0x0f;
    let mantissa = value & 0x07;
    if exponent == 0 {
        return sign * f32::from(mantissa) * 2_f32.powi(-9);
    }
    if exponent == 0x0f {
        return f32::NAN;
    }
    sign * (1.0 + f32::from(mantissa) / 8.0) * 2_f32.powi(i32::from(exponent) - 7)
}
