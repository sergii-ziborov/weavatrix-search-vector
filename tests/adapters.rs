use std::sync::Arc;
use weavatrix_search_vector::{
    DistributedConfig, DistributedIndex, EmbeddingIndex, EmbeddingProvider, IndexConfig, KnnGraph,
    SearchShard, VectorIndex,
};

fn config(dimensions: usize) -> IndexConfig {
    let mut config = IndexConfig::new(dimensions);
    config.connectivity = 2;
    config.expansion_build = 8;
    config.expansion_query = 8;
    config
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
