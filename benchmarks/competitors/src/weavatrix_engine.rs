use crate::corpus::borrowed;
use crate::result::BenchResult;
use crate::settings::Settings;
use std::hint::black_box;
use std::time::Instant;
use weavatrix_search_vector::{IndexConfig, SearchPolicy, VectorIndex};

pub(crate) fn bench(settings: &Settings, corpus: &[Vec<f32>]) -> BenchResult {
    let borrowed = borrowed(corpus);
    let queries = corpus.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let config = config(settings);
    let policy = SearchPolicy::new(settings.expansion_query)
        .with_routing_probes(settings.routing_probes);
    let warm = VectorIndex::build(config.clone(), &borrowed).expect("warm Weavatrix build");
    black_box(
        warm.search_batch_with_policy(&queries, settings.top_k, policy)
            .expect("warm Weavatrix query"),
    );
    drop(warm);

    let mut build_times = Vec::with_capacity(settings.runs);
    let mut query_times = Vec::with_capacity(settings.runs);
    let mut total_times = Vec::with_capacity(settings.runs);
    let mut last_index = None;
    let mut quality_hits = Vec::with_capacity(settings.runs);
    for _ in 0..settings.runs {
        drop(last_index.take());
        let total_started = Instant::now();
        let build_started = Instant::now();
        let index = VectorIndex::build(config.clone(), &borrowed).expect("Weavatrix build");
        build_times.push(build_started.elapsed());
        let query_started = Instant::now();
        let hits = index
            .search_batch_with_policy(&queries, settings.top_k, policy)
            .expect("Weavatrix query");
        query_times.push(query_started.elapsed());
        total_times.push(total_started.elapsed());
        quality_hits.push(
            hits.iter()
                .take(settings.exact_queries)
                .map(|hits| hits.iter().map(|hit| hit.key).collect())
                .collect(),
        );
        last_index = Some(index);
    }
    let index = last_index.expect("at least one run");
    BenchResult {
        engine: concat!("weavatrix-search-vector-", env!("CARGO_PKG_VERSION")),
        policy: format!(
            "deterministic-waves,m={},ef_build={},ef_search={},routing_probes={},replicas={}",
            settings.connectivity,
            settings.expansion_build,
            settings.expansion_query,
            settings.routing_probes,
            settings.replicas
        ),
        build_times,
        query_times,
        total_times,
        quality_hits,
        retained_bytes: Some(index.estimated_memory_bytes()),
    }
}

fn config(settings: &Settings) -> IndexConfig {
    let mut config = IndexConfig::new(settings.dimensions);
    config.connectivity = settings.connectivity;
    config.expansion_build = settings.expansion_build;
    config.expansion_query = settings.expansion_query;
    config.replicas = settings.replicas;
    config.build_threads = settings.build_workers;
    config.query_threads = settings.query_workers;
    config
}
