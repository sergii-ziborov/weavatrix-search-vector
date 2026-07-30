#![allow(clippy::cast_precision_loss)]

use weavatrix_search_vector::{IndexConfig, SearchError, SearchPolicy, VectorIndex};

fn borrowed<'a>(owned: &'a [Vec<f32>], keys: &[u64]) -> Vec<(u64, &'a [f32])> {
    keys.iter()
        .copied()
        .zip(owned.iter().map(Vec::as_slice))
        .collect()
}

#[test]
fn approximate_recall_matches_exact_on_small_clustered_corpus() {
    let dimensions = 24;
    let owned = (0..512)
        .map(|index| {
            (0..dimensions)
                .map(|dimension| {
                    let cluster = (index % 32) as f32;
                    let center = ((cluster + dimension as f32 * 0.17).sin() + 1.0) * 0.5;
                    let noise = ((index * 31 + dimension * 17) as f32).cos() * 0.01;
                    center + noise
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let keys = (0..owned.len())
        .map(|index| index as u64)
        .collect::<Vec<_>>();
    let borrowed = borrowed(&owned, &keys);
    let index = VectorIndex::build(IndexConfig::new(dimensions), &borrowed).unwrap();
    let mut retained = 0;
    let top_k = 8;
    for query in &owned {
        let approximate = index.search(query, top_k).unwrap();
        let exact = index.search_exact(query, top_k).unwrap();
        retained += approximate
            .iter()
            .filter(|hit| exact.iter().any(|expected| expected.key == hit.key))
            .count();
    }
    let recall = retained as f64 / (owned.len() * top_k) as f64;
    assert!(recall >= 0.999, "recall@{top_k}={recall:.6}");
    assert!(index.estimated_memory_bytes() < 32 * 1024 * 1024);
}

#[test]
fn approximate_recall_covers_queries_not_present_in_the_index() {
    let dimensions = 64;
    let owned = (0..2_048)
        .map(|index| {
            (0..dimensions)
                .map(|dimension| {
                    let cluster = (index % 128) as f32;
                    let center = (cluster.mul_add(0.31, dimension as f32 * 0.17)).sin();
                    let noise = ((index * 31 + dimension * 17) as f32).cos() * 0.03;
                    center + noise
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let keys = (0..owned.len())
        .map(|index| index as u64)
        .collect::<Vec<_>>();
    let borrowed = borrowed(&owned, &keys);
    let index = VectorIndex::build(IndexConfig::new(dimensions), &borrowed).unwrap();
    let queries = (0..256)
        .map(|query| {
            (0..dimensions)
                .map(|dimension| {
                    let cluster = (query % 128) as f32;
                    let center = (cluster.mul_add(0.31, dimension as f32 * 0.17)).sin();
                    let noise = ((query * 43 + dimension * 23) as f32).sin() * 0.025;
                    center + noise
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let query_refs = queries.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let top_k = 8;
    let approximate = index.search_batch(&query_refs, top_k).unwrap();
    let exact = query_refs
        .iter()
        .map(|query| index.search_exact(query, top_k).unwrap())
        .collect::<Vec<_>>();
    let retained = approximate
        .iter()
        .zip(&exact)
        .map(|(approximate, exact)| {
            approximate
                .iter()
                .filter(|hit| exact.iter().any(|expected| expected.key == hit.key))
                .count()
        })
        .sum::<usize>();
    let recall = retained as f64 / (queries.len() * top_k) as f64;
    assert!(recall >= 0.99, "held-out recall@{top_k}={recall:.6}");
}

#[test]
fn default_hybrid_policy_recovers_cluster_boundaries() {
    let dimensions = 96;
    let count = 4_096;
    let owned = (0..count)
        .map(|index| {
            (0..dimensions)
                .map(|dimension| {
                    let cluster = (index % 256) as f32;
                    let center = (cluster.mul_add(0.19, dimension as f32 * 0.13)).sin();
                    let noise = ((index * 37 + dimension * 29) as f32).cos() * 0.05;
                    center + noise
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let keys = (0..count)
        .map(|index| u64::try_from(index).unwrap())
        .collect::<Vec<_>>();
    let borrowed = borrowed(&owned, &keys);
    let index = VectorIndex::build(IndexConfig::new(dimensions), &borrowed).unwrap();
    let queries = owned
        .iter()
        .take(512)
        .map(Vec::as_slice)
        .collect::<Vec<_>>();
    let approximate = index.search_batch(&queries, 8).unwrap();
    let exact = queries
        .iter()
        .map(|query| index.search_exact(query, 8).unwrap())
        .collect::<Vec<_>>();
    let retained = approximate
        .iter()
        .zip(&exact)
        .map(|(approximate, exact)| {
            approximate
                .iter()
                .filter(|hit| exact.iter().any(|expected| expected.key == hit.key))
                .count()
        })
        .sum::<usize>();
    let recall = retained as f64 / (queries.len() * 8) as f64;
    assert!(recall >= 0.999, "hybrid recall@8={recall:.6}");
}

#[test]
fn per_query_policy_controls_graph_and_routing_recovery() {
    let owned = (0..512)
        .map(|index| {
            (0..32)
                .map(|dimension| ((index * 17 + dimension * 31) as f32).sin())
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let keys = (0..owned.len()).map(|key| key as u64).collect::<Vec<_>>();
    let borrowed = borrowed(&owned, &keys);
    let index = VectorIndex::build(IndexConfig::new(32), &borrowed).unwrap();
    let queries = owned.iter().take(32).map(Vec::as_slice).collect::<Vec<_>>();
    let default = index.search_batch(&queries, 8).unwrap();
    let explicit = index
        .search_batch_with_policy(
            &queries,
            8,
            SearchPolicy::new(index.config().expansion_query),
        )
        .unwrap();
    assert_eq!(default, explicit);

    let high_recall = index
        .search_with_policy(queries[0], 8, SearchPolicy::high_recall(32))
        .unwrap();
    assert_eq!(high_recall.len(), 8);
    assert_eq!(
        index
            .search_with_policy(queries[0], 8, SearchPolicy::new(0))
            .unwrap_err(),
        SearchError::InvalidConfig("search policy expansion must be greater than zero")
    );
    assert_eq!(
        index
            .search_with_policy(
                queries[0],
                8,
                SearchPolicy::new(32).with_routing_probes(SearchPolicy::MAX_ROUTING_PROBES + 1),
            )
            .unwrap_err(),
        SearchError::InvalidConfig("search policy routing_probes must be between 1 and 470")
    );
}
