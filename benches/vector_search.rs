#![allow(clippy::cast_precision_loss)]

use std::collections::BTreeSet;
use std::hint::black_box;
use std::time::{Duration, Instant};
use weavatrix_search_vector::{ExactIndex, IndexConfig, VectorIndex};

fn main() {
    if std::env::args().nth(1).as_deref() != Some("run") {
        println!("pass `run` after `--` to execute the vector benchmark");
        return;
    }
    let count = env_usize("WV_VECTOR_COUNT", 10_000);
    let dimensions = env_usize("WV_VECTOR_DIMENSIONS", 384);
    let top_k = env_usize("WV_VECTOR_TOP_K", 8);
    let runs = env_usize("WV_VECTOR_RUNS", 3);
    let exact_queries = env_usize("WV_VECTOR_EXACT_QUERIES", count.min(1_000)).min(count);
    let owned = corpus(count, dimensions);
    let borrowed = borrowed(&owned);
    let mut config = IndexConfig::new(dimensions);
    config.connectivity = env_usize("WV_VECTOR_CONNECTIVITY", config.connectivity);
    config.expansion_build = env_usize("WV_VECTOR_EXPANSION_BUILD", config.expansion_build);
    config.expansion_query = env_usize("WV_VECTOR_EXPANSION_QUERY", config.expansion_query);
    config.replicas = env_usize("WV_VECTOR_REPLICAS", config.replicas);

    let queries = owned.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let warm = VectorIndex::build(config.clone(), &borrowed).expect("warm HNSW build");
    black_box(
        warm.search_batch(&queries, top_k)
            .expect("warm HNSW batch query"),
    );
    drop(warm);
    let mut build_times = Vec::with_capacity(runs);
    let mut query_times = Vec::with_capacity(runs);
    let mut total_times = Vec::with_capacity(runs);
    let mut last = None;
    for _ in 0..runs {
        drop(last.take());
        let total_started = Instant::now();
        let build_started = Instant::now();
        let index = VectorIndex::build(config.clone(), &borrowed).expect("HNSW build");
        build_times.push(build_started.elapsed());
        let query_started = Instant::now();
        let hits = index
            .search_batch(&queries, top_k)
            .expect("HNSW batch query");
        query_times.push(query_started.elapsed());
        total_times.push(total_started.elapsed());
        black_box(&hits);
        last = Some((index, hits));
    }
    let (index, approximate) = last.expect("at least one measured run");

    let exact = ExactIndex::build(config.clone(), &borrowed).expect("exact index");
    let exact_inputs = owned
        .iter()
        .take(exact_queries)
        .map(Vec::as_slice)
        .collect::<Vec<_>>();
    let exact_started = Instant::now();
    let expected = exact
        .search_batch(&exact_inputs, top_k)
        .expect("exact batch query");
    let exact_elapsed = exact_started.elapsed();
    let recall = recall_at_k(&approximate[..exact_queries], &expected, top_k);

    println!(
        "vectors={count} dimensions={dimensions} top_k={top_k} runs={runs} exact_queries={exact_queries}"
    );
    println!(
        "connectivity={} expansion_build={} expansion_query={} replicas={} build_threads={} query_threads={} seed={}",
        config.connectivity,
        config.expansion_build,
        config.expansion_query,
        config.replicas,
        config.build_threads,
        config.query_threads,
        config.seed
    );
    println!(
        "median_build_ms={:.3} median_query_ms={:.3} median_total_ms={:.3}",
        millis(median(&mut build_times)),
        millis(median(&mut query_times)),
        millis(median(&mut total_times))
    );
    println!(
        "recall_at_{top_k}={:.6} exact_oracle_ms={:.3} estimated_memory_mib={:.3}",
        recall,
        millis(exact_elapsed),
        index.estimated_memory_bytes() as f64 / (1024.0 * 1024.0)
    );
}

fn borrowed(owned: &[Vec<f32>]) -> Vec<(u64, &[f32])> {
    owned
        .iter()
        .enumerate()
        .map(|(index, vector)| (u64::try_from(index).unwrap(), vector.as_slice()))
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
                        u64::try_from(cluster).unwrap().rotate_left(17)
                            ^ u64::try_from(dimension).unwrap(),
                    );
                    let noise = sample(
                        u64::try_from(index).unwrap().rotate_left(29)
                            ^ u64::try_from(dimension).unwrap().rotate_left(7),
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

fn recall_at_k(
    approximate: &[Vec<weavatrix_search_vector::SearchHit>],
    exact: &[Vec<weavatrix_search_vector::SearchHit>],
    top_k: usize,
) -> f64 {
    let retained = approximate
        .iter()
        .zip(exact)
        .map(|(approximate, exact)| {
            let exact = exact.iter().map(|hit| hit.key).collect::<BTreeSet<_>>();
            approximate
                .iter()
                .take(top_k)
                .filter(|hit| exact.contains(&hit.key))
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
