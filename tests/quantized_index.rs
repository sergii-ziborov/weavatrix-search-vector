use weavatrix_search_vector::{
    IndexConfig, MultiVectorIndex, MultiVectorKey, MultiVectorRef, QuantizationKind,
    QuantizedIndex, ScalarQuantizedIndex, VectorIndex,
};

fn config(dimensions: usize) -> IndexConfig {
    let mut config = IndexConfig::new(dimensions);
    config.connectivity = 2;
    config.expansion_build = 8;
    config.expansion_query = 8;
    config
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
