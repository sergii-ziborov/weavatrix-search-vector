//! Conversions between JavaScript values and the vector engine's types.
//!
//! Vector keys are `u64` in Rust and JavaScript numbers here, so every key is
//! validated as a non-negative safe integer instead of being silently
//! truncated. The HNSW seed does not fit that range, so it crosses the
//! boundary as a decimal string.

use napi::{Error, Result, Status};
use serde::{Deserialize, Serialize};
use weavatrix_search_vector::{
    DistanceMetric, IndexConfig, Metadata, MetadataFilter, MetadataValue, MutationOutcome,
    SearchHit, SearchPolicy, SnapshotMetadata,
};

const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;

#[derive(Debug, Default, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct NodeIndexConfig {
    dimensions: Option<usize>,
    metric: Option<String>,
    connectivity: Option<usize>,
    expansion_build: Option<usize>,
    expansion_query: Option<usize>,
    replicas: Option<usize>,
    build_threads: Option<usize>,
    query_threads: Option<usize>,
    seed: Option<serde_json::Value>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct NodeSearchPolicy {
    expansion: Option<usize>,
    routing_probes: Option<usize>,
    /// Compares every stored vector instead of traversing the graph.
    exact: Option<bool>,
}

impl NodeSearchPolicy {
    pub(crate) const fn is_exact(&self) -> bool {
        matches!(self.exact, Some(true))
    }

    pub(crate) fn policy(&self, config: &IndexConfig) -> SearchPolicy {
        let mut policy = SearchPolicy::new(self.expansion.unwrap_or(config.expansion_query));
        if let Some(probes) = self.routing_probes {
            policy = policy.with_routing_probes(probes);
        }
        policy
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ConfigView {
    dimensions: usize,
    metric: &'static str,
    connectivity: usize,
    expansion_build: usize,
    expansion_query: usize,
    replicas: usize,
    build_threads: usize,
    query_threads: usize,
    seed: String,
}

impl From<&IndexConfig> for ConfigView {
    fn from(config: &IndexConfig) -> Self {
        Self {
            dimensions: config.dimensions,
            metric: metric_name(config.metric),
            connectivity: config.connectivity,
            expansion_build: config.expansion_build,
            expansion_query: config.expansion_query,
            replicas: config.replicas,
            build_threads: config.build_threads,
            query_threads: config.query_threads,
            seed: config.seed.to_string(),
        }
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct SnapshotView {
    format_version: u32,
    vector_count: usize,
    serialized_bytes: usize,
    config: ConfigView,
}

impl From<&SnapshotMetadata> for SnapshotView {
    fn from(metadata: &SnapshotMetadata) -> Self {
        Self {
            format_version: metadata.format_version,
            vector_count: metadata.vector_count,
            serialized_bytes: metadata.serialized_bytes,
            config: ConfigView::from(&metadata.config),
        }
    }
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) enum NodeMetadataValue {
    Bool(bool),
    I64(i64),
    U64(u64),
    Text(String),
    Bytes(Vec<u8>),
}

impl From<NodeMetadataValue> for MetadataValue {
    fn from(value: NodeMetadataValue) -> Self {
        match value {
            NodeMetadataValue::Bool(inner) => Self::Bool(inner),
            NodeMetadataValue::I64(inner) => Self::I64(inner),
            NodeMetadataValue::U64(inner) => Self::U64(inner),
            NodeMetadataValue::Text(inner) => Self::Text(inner),
            NodeMetadataValue::Bytes(inner) => Self::Bytes(inner),
        }
    }
}

impl NodeMetadataValue {
    fn from_engine(value: &MetadataValue) -> Self {
        match value {
            MetadataValue::Bool(inner) => Self::Bool(*inner),
            MetadataValue::I64(inner) => Self::I64(*inner),
            MetadataValue::U64(inner) => Self::U64(*inner),
            MetadataValue::Text(inner) => Self::Text(inner.clone()),
            MetadataValue::Bytes(inner) => Self::Bytes(inner.clone()),
            _ => Self::Text(String::new()),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) enum NodeMetadataFilter {
    All,
    Exists(String),
    Equal {
        field: String,
        value: NodeMetadataValue,
    },
    I64Range {
        field: String,
        minimum: Option<i64>,
        maximum: Option<i64>,
    },
    U64Range {
        field: String,
        minimum: Option<u64>,
        maximum: Option<u64>,
    },
    TextPrefix {
        field: String,
        prefix: String,
    },
    And(Vec<NodeMetadataFilter>),
    Or(Vec<NodeMetadataFilter>),
    Not(Box<NodeMetadataFilter>),
}

impl From<NodeMetadataFilter> for MetadataFilter {
    fn from(value: NodeMetadataFilter) -> Self {
        match value {
            NodeMetadataFilter::All => Self::All,
            NodeMetadataFilter::Exists(field) => Self::Exists(field),
            NodeMetadataFilter::Equal { field, value } => Self::Equal {
                field,
                value: value.into(),
            },
            NodeMetadataFilter::I64Range {
                field,
                minimum,
                maximum,
            } => Self::I64Range {
                field,
                minimum,
                maximum,
            },
            NodeMetadataFilter::U64Range {
                field,
                minimum,
                maximum,
            } => Self::U64Range {
                field,
                minimum,
                maximum,
            },
            NodeMetadataFilter::TextPrefix { field, prefix } => Self::TextPrefix { field, prefix },
            NodeMetadataFilter::And(filters) => {
                Self::And(filters.into_iter().map(Self::from).collect())
            }
            NodeMetadataFilter::Or(filters) => {
                Self::Or(filters.into_iter().map(Self::from).collect())
            }
            NodeMetadataFilter::Not(filter) => Self::Not(Box::new(Self::from(*filter))),
        }
    }
}

pub(crate) fn decode_config(config_json: &str) -> Result<IndexConfig> {
    let input: NodeIndexConfig = serde_json::from_str(config_json).map_err(invalid)?;
    let dimensions = input
        .dimensions
        .ok_or_else(|| argument("config.dimensions is required"))?;
    let mut config = IndexConfig::new(dimensions);
    if let Some(value) = &input.metric {
        config.metric = decode_metric(value)?;
    }
    if let Some(value) = input.connectivity {
        config.connectivity = value;
    }
    if let Some(value) = input.expansion_build {
        config.expansion_build = value;
    }
    if let Some(value) = input.expansion_query {
        config.expansion_query = value;
    }
    if let Some(value) = input.replicas {
        config.replicas = value;
    }
    if let Some(value) = input.build_threads {
        config.build_threads = value;
    }
    if let Some(value) = input.query_threads {
        config.query_threads = value;
    }
    if let Some(value) = &input.seed {
        config.seed = decode_seed(value)?;
    }
    config.validate().map_err(engine)?;
    Ok(config)
}

pub(crate) fn decode_policy(policy_json: Option<&str>) -> Result<NodeSearchPolicy> {
    match policy_json {
        None => Ok(NodeSearchPolicy::default()),
        Some(raw) => serde_json::from_str(raw).map_err(invalid),
    }
}

pub(crate) fn decode_metadata(metadata_json: Option<&str>) -> Result<Metadata> {
    let Some(raw) = metadata_json else {
        return Ok(Metadata::new());
    };
    let fields: std::collections::BTreeMap<String, NodeMetadataValue> =
        serde_json::from_str(raw).map_err(invalid)?;
    let mut metadata = Metadata::new();
    for (field, value) in fields {
        metadata.insert(field, value.into());
    }
    Ok(metadata)
}

pub(crate) fn decode_metadata_list(
    metadata_json: Option<&str>,
    expected: usize,
) -> Result<Vec<Metadata>> {
    let Some(raw) = metadata_json else {
        return Ok(vec![Metadata::new(); expected]);
    };
    let entries: Vec<Option<std::collections::BTreeMap<String, NodeMetadataValue>>> =
        serde_json::from_str(raw).map_err(invalid)?;
    if entries.len() != expected {
        return Err(argument(&format!(
            "metadata list carries {} entries for {expected} records",
            entries.len()
        )));
    }
    Ok(entries
        .into_iter()
        .map(|entry| {
            let mut metadata = Metadata::new();
            for (field, value) in entry.unwrap_or_default() {
                metadata.insert(field, value.into());
            }
            metadata
        })
        .collect())
}

pub(crate) fn encode_metadata(metadata: &Metadata) -> Result<String> {
    let fields = metadata
        .iter()
        .map(|(field, value)| (field.to_owned(), NodeMetadataValue::from_engine(value)))
        .collect::<std::collections::BTreeMap<_, _>>();
    serde_json::to_string(&fields).map_err(serialization)
}

pub(crate) fn decode_filter(filter_json: &str) -> Result<MetadataFilter> {
    serde_json::from_str::<NodeMetadataFilter>(filter_json)
        .map(MetadataFilter::from)
        .map_err(invalid)
}

pub(crate) fn decode_keys(keys: &[f64]) -> Result<Vec<u64>> {
    keys.iter().copied().map(decode_key).collect()
}

pub(crate) fn decode_key(value: f64) -> Result<u64> {
    if !value.is_finite() || value.fract() != 0.0 || !(0.0..=MAX_SAFE_INTEGER).contains(&value) {
        return Err(argument(
            "a vector key must be an integer between 0 and 9007199254740991",
        ));
    }
    Ok(value as u64)
}

/// Flattens hits into `[key, distance, key, distance, ...]`.
pub(crate) fn encode_hits(hits: &[SearchHit]) -> Vec<f64> {
    let mut flat = Vec::with_capacity(hits.len() * 2);
    for hit in hits {
        flat.push(hit.key as f64);
        flat.push(f64::from(hit.distance));
    }
    flat
}

pub(crate) const fn outcome_name(outcome: MutationOutcome) -> &'static str {
    match outcome {
        MutationOutcome::Inserted => "inserted",
        MutationOutcome::Updated => "updated",
    }
}

pub(crate) fn split_vectors<'a>(
    vectors: &'a [f32],
    keys: &[u64],
    dimensions: usize,
) -> Result<Vec<(u64, &'a [f32])>> {
    if dimensions == 0 {
        return Err(argument("config.dimensions must be greater than zero"));
    }
    if vectors.len() != keys.len() * dimensions {
        return Err(argument(&format!(
            "expected {} scalars for {} vectors of {dimensions} dimensions, received {}",
            keys.len() * dimensions,
            keys.len(),
            vectors.len()
        )));
    }
    Ok(keys
        .iter()
        .enumerate()
        .map(|(index, key)| (*key, &vectors[index * dimensions..(index + 1) * dimensions]))
        .collect())
}

const fn metric_name(metric: DistanceMetric) -> &'static str {
    match metric {
        DistanceMetric::Cosine => "cosine",
        DistanceMetric::Dot => "dot",
        DistanceMetric::SquaredEuclidean => "squaredEuclidean",
        _ => "cosine",
    }
}

fn decode_metric(value: &str) -> Result<DistanceMetric> {
    match value {
        "cosine" => Ok(DistanceMetric::Cosine),
        "dot" => Ok(DistanceMetric::Dot),
        "squaredEuclidean" => Ok(DistanceMetric::SquaredEuclidean),
        _ => Err(argument(&format!("unsupported distance metric: {value}"))),
    }
}

fn decode_seed(value: &serde_json::Value) -> Result<u64> {
    match value {
        serde_json::Value::Number(number) => number
            .as_u64()
            .ok_or_else(|| argument("config.seed must be a non-negative integer")),
        serde_json::Value::String(text) => text
            .parse::<u64>()
            .map_err(|_| argument("config.seed string must be a decimal u64")),
        _ => Err(argument("config.seed must be a number or a decimal string")),
    }
}

pub(crate) fn argument(message: &str) -> Error {
    Error::new(Status::InvalidArg, message.to_owned())
}

pub(crate) fn engine(error: impl core::fmt::Display) -> Error {
    Error::new(Status::GenericFailure, error.to_string())
}

pub(crate) fn serialization(error: serde_json::Error) -> Error {
    Error::new(Status::GenericFailure, error.to_string())
}

fn invalid(error: serde_json::Error) -> Error {
    Error::new(Status::InvalidArg, error.to_string())
}
