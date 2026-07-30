use crate::parallel::{parallel_for, parallel_map};
use crate::result::BenchResult;
use crate::settings::Settings;
use std::hint::black_box;
use std::time::Instant;
use usearch::{Index, IndexOptions, MetricKind, ScalarKind};

const VERSION: &str = "2.26.0";

pub(crate) fn bench(settings: &Settings, corpus: &[Vec<f32>]) -> BenchResult {
    black_box(run_once(settings, corpus));

    let mut build_times = Vec::with_capacity(settings.runs);
    let mut query_times = Vec::with_capacity(settings.runs);
    let mut total_times = Vec::with_capacity(settings.runs);
    let mut last_index = None;
    let mut quality_hits = Vec::with_capacity(settings.runs);
    for _ in 0..settings.runs {
        drop(last_index.take());
        let total_started = Instant::now();
        let build_started = Instant::now();
        let index = create_index(settings);
        parallel_for(corpus.len(), settings.build_workers, |position| {
            index
                .add(
                    u64::try_from(position).expect("key fits u64"),
                    &corpus[position],
                )
                .expect("USearch add");
        });
        build_times.push(build_started.elapsed());
        let query_started = Instant::now();
        let hits = parallel_map(corpus.len(), settings.query_workers, |position| {
            index
                .search(&corpus[position], settings.top_k)
                .expect("USearch query")
                .keys
        });
        query_times.push(query_started.elapsed());
        total_times.push(total_started.elapsed());
        quality_hits.push(hits.into_iter().take(settings.exact_queries).collect());
        last_index = Some(index);
    }
    let index = last_index.expect("at least one run");
    BenchResult {
        engine: "usearch",
        policy: format!(
            "version={VERSION},native-f32,m={},ef_build={},ef_search={}",
            index.connectivity(),
            index.expansion_add(),
            index.expansion_search()
        ),
        build_times,
        query_times,
        total_times,
        quality_hits,
        retained_bytes: Some(index.memory_usage()),
    }
}

fn run_once(settings: &Settings, corpus: &[Vec<f32>]) -> Vec<Vec<u64>> {
    let index = create_index(settings);
    parallel_for(corpus.len(), settings.build_workers, |position| {
        index
            .add(
                u64::try_from(position).expect("key fits u64"),
                &corpus[position],
            )
            .expect("USearch add");
    });
    parallel_map(corpus.len(), settings.query_workers, |position| {
        index
            .search(&corpus[position], settings.top_k)
            .expect("USearch query")
            .keys
    })
}

fn create_index(settings: &Settings) -> Index {
    let index = Index::new(&IndexOptions {
        dimensions: settings.dimensions,
        metric: MetricKind::Cos,
        quantization: ScalarKind::F32,
        connectivity: settings.connectivity,
        expansion_add: settings.expansion_build,
        expansion_search: settings.expansion_query,
        multi: false,
    })
    .expect("USearch index");
    index
        .reserve_capacity_and_threads(
            settings.count,
            settings.build_workers.max(settings.query_workers),
        )
        .expect("USearch reserve");
    index
}
