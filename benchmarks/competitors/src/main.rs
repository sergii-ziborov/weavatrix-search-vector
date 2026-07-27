#![allow(clippy::cast_precision_loss)]

use hnsw_rs::prelude::{DistCosine, Hnsw};
use rayon::ThreadPool;
use std::collections::BTreeSet;
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use usearch::{Index, IndexOptions, MetricKind, ScalarKind};
use weavatrix_search_vector::{
    ExactIndex, IndexConfig, SearchHit, SearchPolicy, VectorIndex,
};

const HNSW_RS_VERSION: &str = "0.3.4";
const USEARCH_VERSION: &str = "2.26.0";

fn main() {
    let engine = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "weavatrix".to_owned());
    let settings = Settings::from_env();
    let corpus = corpus(settings.count, settings.dimensions);
    let borrowed = borrowed(&corpus);
    let exact = ExactIndex::build(IndexConfig::new(settings.dimensions), &borrowed)
        .expect("exact oracle build");
    let exact_queries = corpus
        .iter()
        .take(settings.exact_queries)
        .map(Vec::as_slice)
        .collect::<Vec<_>>();
    let expected = exact
        .search_batch(&exact_queries, settings.top_k)
        .expect("exact oracle query");

    println!("{}", settings.header());
    let result = match engine.as_str() {
        "weavatrix" => bench_weavatrix(&settings, &corpus),
        "hnsw-rs" => bench_hnsw_rs(&settings, &corpus),
        "usearch" => bench_usearch(&settings, &corpus),
        _ => panic!("engine must be one of: weavatrix, hnsw-rs, usearch"),
    };
    let recalls = result
        .quality_hits
        .iter()
        .map(|hits| recall_at_k(hits, &expected, settings.top_k))
        .collect::<Vec<_>>();
    if std::env::var_os("WV_COMP_DIAGNOSTICS").is_some() {
        for (query, (actual, expected)) in result.quality_hits[0].iter().zip(&expected).enumerate()
        {
            let expected_keys = expected.iter().map(|hit| hit.key).collect::<BTreeSet<_>>();
            let retained = actual
                .iter()
                .filter(|key| expected_keys.contains(key))
                .count();
            if retained != settings.top_k {
                println!(
                    "query={query} retained={retained} actual={actual:?} expected={:?}",
                    expected.iter().map(|hit| hit.key).collect::<Vec<_>>()
                );
            }
        }
    }
    result.print(&recalls);
}

#[derive(Clone, Copy)]
struct Settings {
    count: usize,
    dimensions: usize,
    top_k: usize,
    runs: usize,
    exact_queries: usize,
    build_workers: usize,
    query_workers: usize,
    connectivity: usize,
    expansion_build: usize,
    expansion_query: usize,
    routing_probes: usize,
    replicas: usize,
}

impl Settings {
    fn from_env() -> Self {
        let count = env_usize("WV_COMP_COUNT", 10_000);
        let workers = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(16);
        let workers = env_usize("WV_COMP_WORKERS", workers).max(1);
        Self {
            count,
            dimensions: env_usize("WV_COMP_DIMENSIONS", 384),
            top_k: env_usize("WV_COMP_TOP_K", 8),
            runs: env_usize("WV_COMP_RUNS", 3),
            exact_queries: env_usize("WV_COMP_EXACT_QUERIES", count.min(1_000)).min(count),
            build_workers: env_usize("WV_COMP_BUILD_WORKERS", workers).max(1),
            query_workers: env_usize("WV_COMP_QUERY_WORKERS", workers).max(1),
            connectivity: env_usize("WV_COMP_CONNECTIVITY", 12),
            expansion_build: env_usize("WV_COMP_EXPANSION_BUILD", 48),
            expansion_query: env_usize("WV_COMP_EXPANSION_QUERY", 24),
            routing_probes: env_usize("WV_COMP_ROUTING_PROBES", 5),
            replicas: env_usize("WV_COMP_REPLICAS", 1),
        }
    }

    fn header(self) -> String {
        format!(
            "vectors={} dimensions={} top_k={} runs={} exact_queries={} build_workers={} query_workers={} connectivity={} expansion_build={} expansion_query={} routing_probes={} replicas={}",
            self.count,
            self.dimensions,
            self.top_k,
            self.runs,
            self.exact_queries,
            self.build_workers,
            self.query_workers,
            self.connectivity,
            self.expansion_build,
            self.expansion_query,
            self.routing_probes,
            self.replicas
        )
    }
}

struct BenchResult {
    engine: &'static str,
    policy: String,
    build_times: Vec<Duration>,
    query_times: Vec<Duration>,
    total_times: Vec<Duration>,
    quality_hits: Vec<Vec<Vec<u64>>>,
    retained_bytes: Option<usize>,
}

impl BenchResult {
    fn print(mut self, recalls: &[f64]) {
        println!("engine={} policy={}", self.engine, self.policy);
        println!(
            "median_build_ms={:.3} median_query_ms={:.3} median_total_ms={:.3}",
            millis(median(&mut self.build_times)),
            millis(median(&mut self.query_times)),
            millis(median(&mut self.total_times))
        );
        let mut sorted_recalls = recalls.to_vec();
        sorted_recalls.sort_by(f64::total_cmp);
        let recall_min = sorted_recalls[0];
        let recall_median = sorted_recalls[sorted_recalls.len() / 2];
        match self.retained_bytes {
            Some(bytes) => println!(
                "recall_at_k_min={recall_min:.6} recall_at_k_median={recall_median:.6} retained_memory_mib={:.3}",
                bytes as f64 / (1024.0 * 1024.0)
            ),
            None => println!(
                "recall_at_k_min={recall_min:.6} recall_at_k_median={recall_median:.6} retained_memory_mib=unavailable"
            ),
        }
    }
}

fn bench_weavatrix(settings: &Settings, corpus: &[Vec<f32>]) -> BenchResult {
    let borrowed = borrowed(corpus);
    let queries = corpus.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let config = weavatrix_config(settings);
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
        engine: "weavatrix-search-vector-0.1.0",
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

fn bench_hnsw_rs(settings: &Settings, corpus: &[Vec<f32>]) -> BenchResult {
    let build_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(settings.build_workers)
        .build()
        .expect("Rayon build pool");
    let query_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(settings.query_workers)
        .build()
        .expect("Rayon query pool");
    black_box(hnsw_rs_once(settings, corpus, &build_pool, &query_pool));

    let mut build_times = Vec::with_capacity(settings.runs);
    let mut query_times = Vec::with_capacity(settings.runs);
    let mut total_times = Vec::with_capacity(settings.runs);
    let mut quality_hits = Vec::with_capacity(settings.runs);
    for _ in 0..settings.runs {
        let total_started = Instant::now();
        let build_started = Instant::now();
        let mut index = Hnsw::<f32, DistCosine>::new(
            settings.connectivity,
            settings.count,
            16,
            settings.expansion_build,
            DistCosine {},
        );
        index.set_extend_candidates(true);
        index.modify_level_scale(0.5);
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
            "version={HNSW_RS_VERSION},simdeez_f,extend_candidates,level_scale=0.5,m={},ef_build={},ef_search={}",
            settings.connectivity, settings.expansion_build, settings.expansion_query
        ),
        build_times,
        query_times,
        total_times,
        quality_hits,
        retained_bytes: None,
    }
}

fn hnsw_rs_once(
    settings: &Settings,
    corpus: &[Vec<f32>],
    build_pool: &ThreadPool,
    query_pool: &ThreadPool,
) -> Vec<Vec<usize>> {
    let mut index = Hnsw::<f32, DistCosine>::new(
        settings.connectivity,
        settings.count,
        16,
        settings.expansion_build,
        DistCosine {},
    );
    index.set_extend_candidates(true);
    index.modify_level_scale(0.5);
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

fn bench_usearch(settings: &Settings, corpus: &[Vec<f32>]) -> BenchResult {
    black_box(usearch_once(settings, corpus));

    let mut build_times = Vec::with_capacity(settings.runs);
    let mut query_times = Vec::with_capacity(settings.runs);
    let mut total_times = Vec::with_capacity(settings.runs);
    let mut last_index = None;
    let mut quality_hits = Vec::with_capacity(settings.runs);
    for _ in 0..settings.runs {
        drop(last_index.take());
        let total_started = Instant::now();
        let build_started = Instant::now();
        let index = usearch_index(settings);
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
            "version={USEARCH_VERSION},native-f32,m={},ef_build={},ef_search={}",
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

fn usearch_once(settings: &Settings, corpus: &[Vec<f32>]) -> Vec<Vec<u64>> {
    let index = usearch_index(settings);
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

fn usearch_index(settings: &Settings) -> Index {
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

fn weavatrix_config(settings: &Settings) -> IndexConfig {
    let mut config = IndexConfig::new(settings.dimensions);
    config.connectivity = settings.connectivity;
    config.expansion_build = settings.expansion_build;
    config.expansion_query = settings.expansion_query;
    config.replicas = settings.replicas;
    config.build_threads = settings.build_workers;
    config.query_threads = settings.query_workers;
    config
}

fn parallel_for<F>(count: usize, workers: usize, action: F)
where
    F: Fn(usize) + Sync,
{
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..workers.min(count).max(1) {
            let action = &action;
            let next = &next;
            scope.spawn(move || {
                loop {
                    let position = next.fetch_add(1, Ordering::Relaxed);
                    if position >= count {
                        break;
                    }
                    action(position);
                }
            });
        }
    });
}

fn parallel_map<T, F>(count: usize, workers: usize, action: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    let next = AtomicUsize::new(0);
    let mut slots = Vec::with_capacity(count);
    slots.extend(std::iter::repeat_with(|| None).take(count));
    let slots = std::sync::Mutex::new(slots);
    std::thread::scope(|scope| {
        for _ in 0..workers.min(count).max(1) {
            let action = &action;
            let next = &next;
            let slots = &slots;
            scope.spawn(move || {
                loop {
                    let position = next.fetch_add(1, Ordering::Relaxed);
                    if position >= count {
                        break;
                    }
                    slots.lock().expect("output lock")[position] = Some(action(position));
                }
            });
        }
    });
    slots
        .into_inner()
        .expect("output lock")
        .into_iter()
        .map(|slot| slot.expect("worker filled output"))
        .collect()
}

fn borrowed(owned: &[Vec<f32>]) -> Vec<(u64, &[f32])> {
    owned
        .iter()
        .enumerate()
        .map(|(index, vector)| {
            (
                u64::try_from(index).expect("key fits u64"),
                vector.as_slice(),
            )
        })
        .collect()
}

fn corpus(count: usize, dimensions: usize) -> Vec<Vec<f32>> {
    let clusters = count.clamp(1, 256);
    (0..count)
        .map(|index| {
            let cluster = index % clusters;
            (0..dimensions)
                .map(|dimension| {
                    let center = sample(
                        u64::try_from(cluster)
                            .expect("cluster fits u64")
                            .rotate_left(17)
                            ^ u64::try_from(dimension).expect("dimension fits u64"),
                    );
                    let noise = sample(
                        u64::try_from(index)
                            .expect("index fits u64")
                            .rotate_left(29)
                            ^ u64::try_from(dimension)
                                .expect("dimension fits u64")
                                .rotate_left(7),
                    );
                    center.mul_add(0.92, noise * 0.08)
                })
                .collect()
        })
        .collect()
}

fn sample(seed: u64) -> f32 {
    let bits = splitmix64(seed) >> 40;
    let unit = bits as f32 / ((1_u32 << 24) - 1) as f32;
    unit.mul_add(2.0, -1.0)
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn recall_at_k(approximate: &[Vec<u64>], exact: &[Vec<SearchHit>], top_k: usize) -> f64 {
    let retained = approximate
        .iter()
        .zip(exact)
        .map(|(approximate, exact)| {
            let exact = exact.iter().map(|hit| hit.key).collect::<BTreeSet<_>>();
            approximate
                .iter()
                .take(top_k)
                .filter(|key| exact.contains(key))
                .count()
        })
        .sum::<usize>();
    let possible = approximate.len().saturating_mul(top_k);
    if possible == 0 {
        1.0
    } else {
        retained as f64 / possible as f64
    }
}

fn median(values: &mut [Duration]) -> Duration {
    values.sort_unstable();
    values[values.len() / 2]
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}
