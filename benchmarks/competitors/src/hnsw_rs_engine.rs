use crate::result::BenchResult;
use crate::settings::Settings;
use hnsw_rs::prelude::{DistCosine, Hnsw};
use rayon::ThreadPool;
use std::hint::black_box;
use std::time::Instant;

const VERSION: &str = "0.3.4";

pub(crate) fn bench(settings: &Settings, corpus: &[Vec<f32>]) -> BenchResult {
    let build_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(settings.build_workers)
        .build()
        .expect("Rayon build pool");
    let query_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(settings.query_workers)
        .build()
        .expect("Rayon query pool");
    black_box(run_once(settings, corpus, &build_pool, &query_pool));

    let mut build_times = Vec::with_capacity(settings.runs);
    let mut query_times = Vec::with_capacity(settings.runs);
    let mut total_times = Vec::with_capacity(settings.runs);
    let mut quality_hits = Vec::with_capacity(settings.runs);
    for _ in 0..settings.runs {
        let total_started = Instant::now();
        let build_started = Instant::now();
        let mut index = create_index(settings);
        let inputs = corpus
            .iter()
            .enumerate()
            .map(|(key, vector)| (vector.as_slice(), key))
            .collect::<Vec<_>>();
        build_pool.install(|| index.parallel_insert_slice(&inputs));
        index.set_searching_mode(true);
        build_times.push(build_started.elapsed());
        let query_started = Instant::now();
        let hits = query_pool
            .install(|| index.parallel_search(corpus, settings.top_k, settings.expansion_query));
        query_times.push(query_started.elapsed());
        total_times.push(total_started.elapsed());
        quality_hits.push(
            hits.into_iter()
                .take(settings.exact_queries)
                .map(|hits| {
                    hits.into_iter()
                        .map(|hit| u64::try_from(hit.d_id).expect("key fits u64"))
                        .collect()
                })
                .collect(),
        );
    }
    BenchResult {
        engine: "hnsw_rs",
        policy: format!(
            "version={VERSION},simdeez_f,extend_candidates,level_scale=0.5,m={},ef_build={},ef_search={}",
            settings.connectivity, settings.expansion_build, settings.expansion_query
        ),
        build_times,
        query_times,
        total_times,
        quality_hits,
        retained_bytes: None,
    }
}

fn create_index(settings: &Settings) -> Hnsw<'static, f32, DistCosine> {
    let mut index = Hnsw::<f32, DistCosine>::new(
        settings.connectivity,
        settings.count,
        16,
        settings.expansion_build,
        DistCosine {},
    );
    index.set_extend_candidates(true);
    index.modify_level_scale(0.5);
    index
}

fn run_once(
    settings: &Settings,
    corpus: &[Vec<f32>],
    build_pool: &ThreadPool,
    query_pool: &ThreadPool,
) -> Vec<Vec<usize>> {
    let mut index = create_index(settings);
    let inputs = corpus
        .iter()
        .enumerate()
        .map(|(key, vector)| (vector.as_slice(), key))
        .collect::<Vec<_>>();
    build_pool.install(|| index.parallel_insert_slice(&inputs));
    index.set_searching_mode(true);
    query_pool.install(|| {
        index
            .parallel_search(corpus, settings.top_k, settings.expansion_query)
            .into_iter()
            .map(|hits| hits.into_iter().map(|hit| hit.d_id).collect())
            .collect()
    })
}
