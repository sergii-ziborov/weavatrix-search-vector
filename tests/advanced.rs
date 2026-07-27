use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use weavatrix_search_vector::{
    DistributedConfig, DistributedIndex, EmbeddingIndex, EmbeddingProvider, IndexBundle,
    IndexConfig, KnnGraph, Metadata, MetadataFilter, MetadataValue, MultiVectorIndex,
    MultiVectorKey, MultiVectorRef, MutableVectorIndex, MutationOutcome, QuantizationKind,
    QuantizedIndex, ScalarQuantizedIndex, SearchShard, VectorIndex, VectorRecord,
};

fn config(dimensions: usize) -> IndexConfig {
    let mut config = IndexConfig::new(dimensions);
    config.connectivity = 2;
    config.expansion_build = 8;
    config.expansion_query = 8;
    config
}

fn metadata(group: &str, rank: u64) -> Metadata {
    let mut metadata = Metadata::new();
    metadata.insert("group", MetadataValue::Text(group.to_owned()));
    metadata.insert("rank", MetadataValue::U64(rank));
    metadata
}

fn bundle_path() -> std::path::PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock should follow Unix epoch")
        .as_nanos();
    std::env::temp_dir().join(format!(
        "weavatrix-vector-bundle-test-{}-{nonce}.wvxb",
        std::process::id()
    ))
}

#[test]
fn mutable_overlay_supports_upsert_delete_filters_and_compaction() {
    let records = vec![
        VectorRecord {
            key: 10,
            vector: vec![1.0, 0.0],
            metadata: metadata("red", 1),
        },
        VectorRecord {
            key: 20,
            vector: vec![0.0, 1.0],
            metadata: metadata("blue", 2),
        },
    ];
    let index = MutableVectorIndex::build(config(2), &records).expect("mutable index should build");
    index
        .insert(30, &[0.9, 0.1], metadata("red", 3))
        .expect("new vector should insert");
    assert_eq!(
        index
            .upsert(20, &[0.8, 0.2], metadata("blue", 4))
            .expect("existing vector should update"),
        MutationOutcome::Updated
    );
    assert!(index.delete(10));
    assert!(!index.delete(10));
    assert_eq!(index.len(), 2);
    assert_eq!(
        index
            .search(&[1.0, 0.0], 2)
            .expect("delta query should succeed")
            .iter()
            .map(|hit| hit.key)
            .collect::<Vec<_>>(),
        vec![30, 20]
    );

    let blue = MetadataFilter::Equal {
        field: "group".to_owned(),
        value: MetadataValue::Text("blue".to_owned()),
    };
    assert_eq!(
        index
            .search_filtered(&[1.0, 0.0], 2, &blue)
            .expect("filtered query should succeed")
            .iter()
            .map(|hit| hit.key)
            .collect::<Vec<_>>(),
        vec![20]
    );
    let ranked = MetadataFilter::U64Range {
        field: "rank".to_owned(),
        minimum: Some(3),
        maximum: Some(4),
    };
    assert_eq!(
        index
            .search_filtered(&[1.0, 0.0], 2, &ranked)
            .expect("range query should succeed")
            .len(),
        2
    );

    index.compact().expect("delta should compact");
    assert_eq!(index.delta_len(), 0);
    assert_eq!(
        index
            .search(&[1.0, 0.0], 2)
            .expect("compacted query should succeed")
            .iter()
            .map(|hit| hit.key)
            .collect::<Vec<_>>(),
        vec![30, 20]
    );
}

#[test]
fn mutable_batches_rename_and_sealed_delta_avoid_base_compaction() {
    let records = vec![
        VectorRecord {
            key: 10,
            vector: vec![1.0, 0.0],
            metadata: metadata("base", 1),
        },
        VectorRecord {
            key: 20,
            vector: vec![0.0, 1.0],
            metadata: metadata("base", 2),
        },
    ];
    let index = MutableVectorIndex::build(config(2), &records).expect("mutable index should build");
    let batch = vec![
        VectorRecord {
            key: 30,
            vector: vec![0.9, 0.1],
            metadata: metadata("delta", 3),
        },
        VectorRecord {
            key: 40,
            vector: vec![0.8, 0.2],
            metadata: metadata("delta", 4),
        },
    ];
    index
        .insert_batch(&batch)
        .expect("batch should insert atomically");
    assert_eq!(index.staged_len(), 2);
    index.seal_delta().expect("delta should seal");
    assert_eq!(index.staged_len(), 0);
    assert_eq!(index.sealed_len(), 2);

    assert!(index.rename(30, 300).expect("rename should succeed"));
    assert_eq!(
        index
            .metadata(300)
            .and_then(|value| value.get("group").cloned()),
        Some(MetadataValue::Text("delta".to_owned()))
    );
    let outcomes = index
        .upsert_batch(&[
            VectorRecord::new(20, vec![0.7, 0.3]),
            VectorRecord::new(50, vec![0.6, 0.4]),
        ])
        .expect("upsert batch should apply");
    assert_eq!(
        outcomes,
        vec![MutationOutcome::Updated, MutationOutcome::Inserted]
    );
    assert_eq!(index.delete_batch(&[10, 40, 999]), 2);
    assert_eq!(index.len(), 3);
    assert_eq!(
        index
            .search(&[1.0, 0.0], 3)
            .expect("sealed query should succeed")
            .iter()
            .map(|hit| hit.key)
            .collect::<Vec<_>>(),
        vec![300, 20, 50]
    );

    index.seal_delta().expect("new writes should reseal");
    assert_eq!(index.staged_len(), 0);
    assert_eq!(index.len(), 3);
    index
        .compact()
        .expect("explicit base compaction should work");
    assert_eq!(index.sealed_len(), 0);
    assert_eq!(index.delta_len(), 0);
}

#[test]
fn mutable_bundle_roundtrip_preserves_metadata_tombstones_and_both_deltas() {
    let path = bundle_path();
    let records = vec![
        VectorRecord {
            key: 10,
            vector: vec![1.0, 0.0],
            metadata: metadata("base", 1),
        },
        VectorRecord {
            key: 20,
            vector: vec![0.0, 1.0],
            metadata: metadata("base", 2),
        },
    ];
    let index = MutableVectorIndex::build(config(2), &records).expect("mutable index should build");
    index
        .insert(30, &[0.9, 0.1], metadata("sealed", 3))
        .expect("sealed record should insert");
    index.seal_delta().expect("delta should seal");
    index
        .insert(40, &[0.8, 0.2], metadata("staged", 4))
        .expect("staged record should insert");
    assert!(index.delete(20));
    let active = [(10, [1.0, 0.0]), (30, [0.9, 0.1]), (40, [0.8, 0.2])];
    let active = active
        .iter()
        .map(|(key, vector)| (*key, vector.as_slice()))
        .collect::<Vec<_>>();
    let quantized = QuantizedIndex::build(config(2), QuantizationKind::Float16, &active)
        .expect("bundle quantized index should build");
    let bundle = IndexBundle::new(index, Some(quantized)).expect("complete bundle should validate");
    bundle.save(&path).expect("complete bundle should save");

    let loaded = IndexBundle::load(&path).expect("complete bundle should load");
    let mutable = loaded.mutable();
    assert_eq!(mutable.len(), 3);
    assert_eq!(mutable.sealed_len(), 1);
    assert_eq!(mutable.staged_len(), 1);
    assert_eq!(
        mutable
            .search(&[1.0, 0.0], 4)
            .expect("loaded bundle should search")
            .iter()
            .map(|hit| hit.key)
            .collect::<Vec<_>>(),
        vec![10, 30, 40]
    );
    assert_eq!(
        mutable
            .metadata(40)
            .and_then(|value| value.get("group").cloned()),
        Some(MetadataValue::Text("staged".to_owned()))
    );
    assert!(mutable.metadata(20).is_none());
    assert_eq!(
        loaded
            .quantized()
            .expect("quantized state should load")
            .search(&[1.0, 0.0], 3)
            .expect("loaded quantized state should search")
            .iter()
            .map(|hit| hit.key)
            .collect::<Vec<_>>(),
        vec![10, 30, 40]
    );
    std::fs::remove_file(path).expect("bundle should be removable");
}

#[test]
fn scalar_quantization_reduces_storage_and_supports_exact_reranking() {
    let vectors = [(1, [1.0, 0.0]), (2, [0.9, 0.1]), (3, [0.0, 1.0])];
    let borrowed = vectors
        .iter()
        .map(|(key, vector)| (*key, vector.as_slice()))
        .collect::<Vec<_>>();
    let owned = VectorIndex::build(config(2), &borrowed).expect("f32 index should build");
    let quantized =
        ScalarQuantizedIndex::build(config(2), &borrowed).expect("int8 index should build");
    assert!(quantized.estimated_memory_bytes() < owned.estimated_memory_bytes());
    assert_eq!(
        quantized
            .search(&[1.0, 0.0], 2)
            .expect("quantized query should succeed")
            .iter()
            .map(|hit| hit.key)
            .collect::<Vec<_>>(),
        vec![1, 2]
    );
    assert_eq!(
        quantized
            .search_rerank(&owned, &[1.0, 0.0], 2, 3)
            .expect("reranked query should succeed"),
        owned
            .search_exact(&[1.0, 0.0], 2)
            .expect("exact query should succeed")
    );
}

#[test]
fn compact_quantization_formats_search_and_rerank_without_runtime_dependencies() {
    let vectors = [
        (1, [1.0, 0.0, 0.0]),
        (2, [0.9, 0.1, 0.0]),
        (3, [0.0, 1.0, 0.0]),
        (4, [-1.0, 0.0, 0.0]),
    ];
    let borrowed = vectors
        .iter()
        .map(|(key, vector)| (*key, vector.as_slice()))
        .collect::<Vec<_>>();
    let oracle = VectorIndex::build(config(3), &borrowed).expect("f32 oracle should build");
    for kind in [
        QuantizationKind::BFloat16,
        QuantizationKind::Float16,
        QuantizationKind::Float8E4M3,
        QuantizationKind::Int8,
        QuantizationKind::Binary,
    ] {
        let compact =
            QuantizedIndex::build(config(3), kind, &borrowed).expect("compact index should build");
        assert_eq!(compact.kind(), kind);
        assert_eq!(
            compact
                .search(&[1.0, 0.0, 0.0], 2)
                .expect("compact query should succeed")
                .iter()
                .map(|hit| hit.key)
                .collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(
            compact
                .search_rerank(&oracle, &[1.0, 0.0, 0.0], 2, 4)
                .expect("f32 rerank should succeed"),
            oracle
                .search_exact(&[1.0, 0.0, 0.0], 2)
                .expect("oracle query should succeed")
        );
        let bytes = compact
            .to_bytes()
            .expect("compact buffer serialization should succeed");
        let restored = QuantizedIndex::from_bytes(&bytes).expect("compact buffer should roundtrip");
        assert_eq!(restored.kind(), kind);
        assert_eq!(
            restored
                .search(&[1.0, 0.0, 0.0], 2)
                .expect("restored compact query should succeed"),
            compact
                .search(&[1.0, 0.0, 0.0], 2)
                .expect("original compact query should succeed")
        );
    }

    let mut l2_config = config(3);
    l2_config.metric = weavatrix_search_vector::DistanceMetric::SquaredEuclidean;
    let compact = QuantizedIndex::build(l2_config, QuantizationKind::Float16, &borrowed)
        .expect("floating compact L2 index should build");
    assert_eq!(compact.search(&[0.8, 0.2, 0.0], 2).unwrap()[0].key, 2);
}

#[test]
fn multi_vector_index_preserves_vector_ids_and_can_collapse_by_key() {
    let first = [1.0, 0.0];
    let alternate = [0.95, 0.05];
    let second = [0.0, 1.0];
    let vectors = [
        MultiVectorRef {
            key: 10,
            vector_id: 1,
            vector: &first,
        },
        MultiVectorRef {
            key: 10,
            vector_id: 2,
            vector: &alternate,
        },
        MultiVectorRef {
            key: 20,
            vector_id: 1,
            vector: &second,
        },
    ];
    let index = MultiVectorIndex::build(config(2), &vectors).expect("multi index should build");
    let hits = index.search(&first, 3).expect("multi query should succeed");
    assert_eq!(
        hits.iter()
            .map(|hit| (hit.key, hit.vector_id))
            .collect::<Vec<_>>(),
        vec![(10, 1), (10, 2), (20, 1)]
    );
    assert_eq!(
        index
            .search_unique_keys(&first, 2)
            .expect("unique-key query should succeed")
            .iter()
            .map(|hit| hit.key)
            .collect::<Vec<_>>(),
        vec![10, 20]
    );
    let bytes = index
        .to_bytes()
        .expect("multi-vector buffer serialization should succeed");
    let restored =
        MultiVectorIndex::from_bytes(&bytes).expect("multi-vector buffer should roundtrip");
    assert_eq!(
        restored
            .search(&first, 3)
            .expect("restored multi-vector query should succeed"),
        hits
    );
    assert_eq!(
        index
            .search_filtered(&first, 2, |identity| {
                identity
                    == (MultiVectorKey {
                        key: 10,
                        vector_id: 2,
                    })
            })
            .expect("identity filter should succeed")
            .first()
            .map(|hit| hit.vector_id),
        Some(2)
    );
}

struct TwoDimensionalProvider;

impl EmbeddingProvider for TwoDimensionalProvider {
    type Error = String;

    fn dimensions(&self) -> usize {
        2
    }

    fn embed(&self, input: &str) -> Result<Vec<f32>, Self::Error> {
        Ok(if input.contains("left") {
            vec![1.0, 0.0]
        } else {
            vec![0.0, 1.0]
        })
    }
}

#[test]
fn embedding_graph_and_distributed_adapters_preserve_stable_keys() {
    let provider = TwoDimensionalProvider;
    let embedding = EmbeddingIndex::build(
        config(2),
        &provider,
        &[(100, "left document"), (200, "right document")],
    )
    .expect("embedding index should build");
    assert_eq!(
        embedding
            .search(&provider, "left query", 1)
            .expect("embedded query should succeed")[0]
            .key,
        100
    );

    let graph =
        KnnGraph::build_exact(embedding.as_vector_index(), 1).expect("KNN graph should build");
    assert_eq!(graph.len(), 2);
    assert_eq!(graph.edge_count(), 2);
    assert!(graph.edges().all(|edge| edge.source != edge.target));

    let first_vector = [1.0, 0.0];
    let duplicate_vector = [0.8, 0.2];
    let second_vector = [0.0, 1.0];
    let first = VectorIndex::build(config(2), &[(1, first_vector.as_slice())])
        .expect("first shard should build");
    let second = VectorIndex::build(
        config(2),
        &[
            (1, duplicate_vector.as_slice()),
            (2, second_vector.as_slice()),
        ],
    )
    .expect("second shard should build");
    let mut distributed =
        DistributedIndex::new(2, DistributedConfig::new(4)).expect("coordinator should build");
    let first: Arc<dyn SearchShard> = Arc::new(first);
    let second: Arc<dyn SearchShard> = Arc::new(second);
    distributed.push(first).expect("first shard should attach");
    distributed
        .push(second)
        .expect("second shard should attach");
    let hits = distributed
        .search(&[1.0, 0.0], 2)
        .expect("distributed query should succeed");
    assert_eq!(
        hits.iter().map(|hit| hit.key).collect::<Vec<_>>(),
        vec![1, 2]
    );
    assert_eq!(
        distributed
            .search_batch(&[&[1.0, 0.0], &[0.0, 1.0]], 1)
            .expect("distributed batch should succeed")
            .len(),
        2
    );
}
