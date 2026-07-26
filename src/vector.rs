use crate::{SearchError, SearchHit};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Debug)]
pub(crate) struct VectorStore {
    dimensions: usize,
    keys: Vec<u64>,
    normalized: Vec<f32>,
}

impl VectorStore {
    pub(crate) fn build(dimensions: usize, vectors: &[(u64, &[f32])]) -> Result<Self, SearchError> {
        if vectors.len() > u32::MAX as usize {
            return Err(SearchError::CapacityOverflow);
        }
        let elements = dimensions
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
        let mut normalized = Vec::new();
        normalized
            .try_reserve_exact(elements)
            .map_err(|_| SearchError::AllocationFailed)?;
        for (sorted_index, source_index) in order.into_iter().enumerate() {
            let (key, vector) = vectors[source_index];
            if vector.len() != dimensions {
                return Err(SearchError::DimensionMismatch {
                    expected: dimensions,
                    actual: vector.len(),
                    vector: Some(source_index),
                });
            }
            let inverse_norm = inverse_norm(vector, Some(source_index))?;
            keys.push(key);
            normalized.extend(vector.iter().map(|value| value * inverse_norm));
            debug_assert_eq!(keys.len(), sorted_index + 1);
        }
        Ok(Self {
            dimensions,
            keys,
            normalized,
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.keys.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    pub(crate) fn estimated_bytes(&self) -> usize {
        self.keys
            .capacity()
            .saturating_mul(std::mem::size_of::<u64>())
            .saturating_add(
                self.normalized
                    .capacity()
                    .saturating_mul(std::mem::size_of::<f32>()),
            )
    }

    pub(crate) fn key(&self, index: usize) -> u64 {
        self.keys[index]
    }

    fn vector(&self, index: usize) -> &[f32] {
        let start = index * self.dimensions;
        &self.normalized[start..start + self.dimensions]
    }

    pub(crate) fn distance_indices(&self, left: usize, right: usize) -> f32 {
        cosine_distance(self.vector(left), self.vector(right), 1.0)
    }

    pub(crate) fn query_inverse_norm(&self, query: &[f32]) -> Result<f32, SearchError> {
        if query.len() != self.dimensions {
            return Err(SearchError::DimensionMismatch {
                expected: self.dimensions,
                actual: query.len(),
                vector: None,
            });
        }
        inverse_norm(query, None)
    }

    pub(crate) fn distance_query(&self, index: usize, query: &[f32], inverse_norm: f32) -> f32 {
        cosine_distance(self.vector(index), query, inverse_norm)
    }

    pub(crate) fn exact(&self, query: &[f32], count: usize) -> Result<Vec<SearchHit>, SearchError> {
        let inverse_norm = self.query_inverse_norm(query)?;
        let limit = count.min(self.len());
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut best = BinaryHeap::with_capacity(limit);
        for index in 0..self.len() {
            let candidate = Candidate {
                distance: self.distance_query(index, query, inverse_norm),
                key: self.key(index),
                index,
            };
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
                key: candidate.key,
                distance: candidate.distance,
            })
            .collect())
    }
}

#[allow(clippy::cast_possible_truncation)]
fn inverse_norm(vector: &[f32], position: Option<usize>) -> Result<f32, SearchError> {
    let mut squared = 0.0_f64;
    for (dimension, value) in vector.iter().copied().enumerate() {
        if !value.is_finite() {
            return Err(SearchError::NonFiniteValue {
                vector: position,
                dimension,
            });
        }
        squared += f64::from(value) * f64::from(value);
    }
    if squared == 0.0 {
        return Err(SearchError::ZeroVector { vector: position });
    }
    Ok((1.0 / squared.sqrt()) as f32)
}

#[inline]
fn cosine_distance(normalized: &[f32], other: &[f32], other_inverse_norm: f32) -> f32 {
    debug_assert_eq!(normalized.len(), other.len());
    let mut sums = [0.0_f32; 4];
    let mut index = 0;
    while index + 4 <= normalized.len() {
        sums[0] += normalized[index] * other[index];
        sums[1] += normalized[index + 1] * other[index + 1];
        sums[2] += normalized[index + 2] * other[index + 2];
        sums[3] += normalized[index + 3] * other[index + 3];
        index += 4;
    }
    let mut dot = sums.into_iter().sum::<f32>();
    while index < normalized.len() {
        dot += normalized[index] * other[index];
        index += 1;
    }
    (1.0 - dot * other_inverse_norm).clamp(0.0, 2.0)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Candidate {
    pub(crate) distance: f32,
    pub(crate) key: u64,
    pub(crate) index: usize,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| self.key.cmp(&other.key))
            .then_with(|| self.index.cmp(&other.index))
    }
}

pub(crate) fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}
