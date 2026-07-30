#![allow(clippy::cast_precision_loss)]

use std::sync::Arc;
use weavatrix_search_vector::{
    DistanceMetric, ExactIndex, FilterSearchPolicy, IndexConfig, SearchError, VectorIndex,
};

fn borrowed<'a>(owned: &'a [Vec<f32>], keys: &[u64]) -> Vec<(u64, &'a [f32])> {
    keys.iter()
        .copied()
        .zip(owned.iter().map(Vec::as_slice))
        .collect()
}

#[test]
fn exact_oracle_orders_equal_distances_by_key() {
    let owned = vec![vec![1.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0]];
    let borrowed = borrowed(&owned, &[9, 2, 7]);
    let exact = ExactIndex::build(IndexConfig::new(2), &borrowed).unwrap();
    let hits = exact.search(&[1.0, 0.0], 10).unwrap();

    assert_eq!(
        hits.iter().map(|hit| hit.key).collect::<Vec<_>>(),
        [2, 9, 7]
    );
    assert!(hits[0].distance.abs() < f32::EPSILON);
    assert!((hits[2].distance - 1.0).abs() < f32::EPSILON);
}

#[test]
fn exact_and_hnsw_support_dot_and_squared_euclidean_metrics() {
    let vectors = [
        (10, [1.0, 0.0]),
        (20, [2.0, 0.0]),
        (30, [1.0, 1.0]),
        (40, [0.0, 0.0]),
    ];
    let borrowed = vectors
        .iter()
        .map(|(key, vector)| (*key, vector.as_slice()))
        .collect::<Vec<_>>();

    let mut dot_config = IndexConfig::new(2);
    dot_config.metric = DistanceMetric::Dot;
    dot_config.expansion_query = 16;
    let dot = VectorIndex::build(dot_config.clone(), &borrowed).unwrap();
    let dot_exact = ExactIndex::build(dot_config, &borrowed).unwrap();
    assert_eq!(
        dot.search_exact(&[1.0, 0.0], 4).unwrap(),
        dot_exact.search(&[1.0, 0.0], 4).unwrap()
    );
    assert_eq!(
        dot.search(&[1.0, 0.0], 4)
            .unwrap()
            .iter()
            .map(|hit| hit.key)
            .collect::<Vec<_>>(),
        vec![20, 10, 30, 40]
    );

    let mut l2_config = IndexConfig::new(2);
    l2_config.metric = DistanceMetric::SquaredEuclidean;
    l2_config.expansion_query = 16;
    let l2 = VectorIndex::build(l2_config.clone(), &borrowed).unwrap();
    let l2_exact = ExactIndex::build(l2_config, &borrowed).unwrap();
    assert_eq!(
        l2.search_exact(&[0.9, 0.1], 4).unwrap(),
        l2_exact.search(&[0.9, 0.1], 4).unwrap()
    );
    assert_eq!(
        l2.search(&[0.9, 0.1], 4)
            .unwrap()
            .iter()
            .map(|hit| hit.key)
            .collect::<Vec<_>>(),
        vec![10, 30, 40, 20]
    );
}

#[test]
fn traversal_filter_never_returns_rejected_keys() {
    let owned = (0..512)
        .map(|index| vec![index as f32 + 1.0, (index % 13) as f32 + 0.5])
        .collect::<Vec<_>>();
    let keys = (1..=512).collect::<Vec<_>>();
    let borrowed = borrowed(&owned, &keys);
    let index = VectorIndex::build(IndexConfig::new(2), &borrowed).unwrap();
    let accepts = |key: u64| key.is_multiple_of(17);

    let traversal = index
        .search_filtered_with_policy(&owned[0], 8, accepts, FilterSearchPolicy::Traversal)
        .unwrap();
    assert!(!traversal.is_empty());
    assert!(traversal.iter().all(|hit| accepts(hit.key)));

    let complete = index.search_filtered(&owned[0], 8, accepts).unwrap();
    let exact = index.search_exact_filtered(&owned[0], 8, accepts).unwrap();
    assert_eq!(complete, exact);
}

#[test]
fn hnsw_is_input_order_independent_and_batch_is_ordered() {
    let owned = (0..256)
        .map(|index| {
            vec![
                index as f32 + 1.0,
                (index % 7) as f32 - 3.0,
                (index % 11) as f32 + 0.25,
            ]
        })
        .collect::<Vec<_>>();
    let keys = (100..356).collect::<Vec<_>>();
    let first = borrowed(&owned, &keys);
    let mut reverse_owned = owned.clone();
    reverse_owned.reverse();
    let mut reverse_keys = keys.clone();
    reverse_keys.reverse();
    let second = borrowed(&reverse_owned, &reverse_keys);
    let mut config = IndexConfig::new(3);
    config.connectivity = 12;
    config.expansion_build = 48;
    config.expansion_query = 48;
    let first = VectorIndex::build(config.clone(), &first).unwrap();
    let second = VectorIndex::build(config, &second).unwrap();

    let queries = [&owned[3][..], &owned[247][..], &owned[119][..]];
    let first_hits = first.search_batch(&queries, 8).unwrap();
    let second_hits = second.search_batch(&queries, 8).unwrap();
    assert_eq!(first_hits, second_hits);
    assert_eq!(first_hits[0][0].key, keys[3]);
    assert_eq!(first_hits[1][0].key, keys[247]);
    assert_eq!(first_hits[2][0].key, keys[119]);
}

#[test]
fn validates_vectors_queries_keys_and_workers() {
    let zero = [0.0, 0.0];
    assert!(matches!(
        VectorIndex::build(IndexConfig::new(2), &[(1, zero.as_slice())]),
        Err(SearchError::ZeroVector { vector: Some(0) })
    ));
    let finite = [1.0, 0.0];
    assert!(matches!(
        VectorIndex::build(
            IndexConfig::new(2),
            &[(1, finite.as_slice()), (1, finite.as_slice())]
        ),
        Err(SearchError::DuplicateKey(1))
    ));
    let index = VectorIndex::build(IndexConfig::new(2), &[(1, finite.as_slice())]).unwrap();
    assert!(matches!(
        index.search(&[1.0], 1),
        Err(SearchError::DimensionMismatch { vector: None, .. })
    ));
    assert!(matches!(
        index.search(&[f32::NAN, 0.0], 1),
        Err(SearchError::NonFiniteValue { vector: None, .. })
    ));
    let mut config = IndexConfig::new(2);
    config.query_threads = 0;
    assert!(matches!(
        VectorIndex::build(config, &[(1, finite.as_slice())]),
        Err(SearchError::InvalidConfig(_))
    ));
}

#[test]
fn handles_empty_single_sparse_and_concurrent_queries() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<VectorIndex>();

    let empty = VectorIndex::build(IndexConfig::new(2), &[]).unwrap();
    assert!(empty.search(&[1.0, 0.0], 10).unwrap().is_empty());

    let vector = [1.0, 2.0];
    let index = Arc::new(
        VectorIndex::build(IndexConfig::new(2), &[(u64::MAX, vector.as_slice())]).unwrap(),
    );
    assert_eq!(index.search(&vector, 10).unwrap()[0].key, u64::MAX);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            let index = Arc::clone(&index);
            scope.spawn(move || {
                for _ in 0..100 {
                    assert_eq!(index.search(&[1.0, 2.0], 1).unwrap()[0].key, u64::MAX);
                }
            });
        }
    });
}
