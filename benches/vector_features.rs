#![allow(clippy::cast_precision_loss, clippy::too_many_lines)]

use std::hint::black_box;
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use weavatrix_search_vector::{
    IndexConfig, MappedVectorIndex, Metadata, MutableVectorIndex, ScalarQuantizedIndex,
    SnapshotValidation, VectorIndex,
};

fn main() {
    if std::env::args().nth(1).as_deref() != Some("run") {
        println!("pass `run` after `--` to execute the feature benchmark");
        return;
    }
    let count = env_usize("WV_VECTOR_COUNT", 10_000);
    let dimensions = env_usize("WV_VECTOR_DIMENSIONS", 384);
    let top_k = env_usize("WV_VECTOR_TOP_K", 8);
    let query_count = env_usize("WV_VECTOR_FEATURE_QUERIES", 1_000).min(count);
    let quantized_queries = env_usize("WV_VECTOR_QUANTIZED_QUERIES", 100).min(query_count);
    let delta_count = env_usize("WV_VECTOR_DELTA_COUNT", 100);
    let owned = corpus(count, dimensions);
    let borrowed = borrowed(&owned);
    let config = IndexConfig::new(dimensions);

    let build_started = Instant::now();
    let index = VectorIndex::build(config.clone(), &borrowed).expect("HNSW build");
    let build_elapsed = build_started.elapsed();
    let path = temporary_snapshot();
    let save_started = Instant::now();
    index.save(&path).expect("snapshot save");
    let save_elapsed = save_started.elapsed();
    let snapshot_bytes = std::fs::metadata(&path).expect("snapshot metadata").len();

    let full_open_started = Instant::now();
    let mapped = MappedVectorIndex::open(&path).expect("full mapped open");
    let full_open_elapsed = full_open_started.elapsed();
    let queries = owned
        .iter()
        .take(query_count)
        .map(Vec::as_slice)
        .collect::<Vec<_>>();
    let owned_query_started = Instant::now();
    let owned_hits = index
        .search_batch(&queries, top_k)
        .expect("owned HNSW query");
    let owned_query_elapsed = owned_query_started.elapsed();
    let mapped_query_started = Instant::now();
    let mapped_hits = mapped
        .search_batch(&queries, top_k)
        .expect("mapped HNSW query");
    let mapped_query_elapsed = mapped_query_started.elapsed();
    assert_eq!(mapped_hits, owned_hits);
    black_box(&mapped_hits);
    drop(mapped);

    let structure_open_started = Instant::now();
    let mapped = MappedVectorIndex::open_with_validation(&path, SnapshotValidation::StructureOnly)
        .expect("structure-only mapped open");
    let structure_open_elapsed = structure_open_started.elapsed();
    drop(mapped);

    let quantized_build_started = Instant::now();
    let quantized =
        ScalarQuantizedIndex::build(config.clone(), &borrowed).expect("quantized build");
    let quantized_build_elapsed = quantized_build_started.elapsed();
    let quantized_query_started = Instant::now();
    for query in queries.iter().take(quantized_queries) {
        black_box(quantized.search(query, top_k).expect("quantized query"));
    }
    let quantized_query_elapsed = quantized_query_started.elapsed();

    let (delta_elapsed, compact_elapsed) =
        measure_mutations(&path, &owned, queries[0], count, delta_count, top_k);

    println!(
        "vectors={count} dimensions={dimensions} queries={query_count} top_k={top_k} \
         quantized_queries={quantized_queries} delta={delta_count}"
    );
    println!(
        "build_ms={:.3} save_ms={:.3} snapshot_mib={:.3}",
        millis(build_elapsed),
        millis(save_elapsed),
        snapshot_bytes as f64 / (1024.0 * 1024.0)
    );
    println!(
        "mapped_full_open_ms={:.3} mapped_structure_open_ms={:.3} \
         owned_query_ms={:.3} mapped_query_ms={:.3}",
        millis(full_open_elapsed),
        millis(structure_open_elapsed),
        millis(owned_query_elapsed),
        millis(mapped_query_elapsed)
    );
    println!(
        "quantized_build_ms={:.3} quantized_query_ms={:.3} quantized_mib={:.3}",
        millis(quantized_build_elapsed),
        millis(quantized_query_elapsed),
        quantized.estimated_memory_bytes() as f64 / (1024.0 * 1024.0)
    );
    println!(
        "delta_upsert_ms={:.3} compact_ms={:.3}",
        millis(delta_elapsed),
        millis(compact_elapsed)
    );
    std::fs::remove_file(path).expect("benchmark snapshot cleanup");
}

fn measure_mutations(
    path: &std::path::Path,
    owned: &[Vec<f32>],
    query: &[f32],
    count: usize,
    delta_count: usize,
    top_k: usize,
) -> (Duration, Duration) {
    let mutable_base = VectorIndex::load(path).expect("owned snapshot load");
    let mutable = MutableVectorIndex::from_index(mutable_base);
    let delta_started = Instant::now();
    for offset in 0..delta_count {
        let key = u64::try_from(count.saturating_add(offset)).expect("benchmark key fits u64");
        let vector = &owned[offset % owned.len()];
        mutable
            .upsert(key, vector, Metadata::new())
            .expect("delta upsert");
    }
    let delta_elapsed = delta_started.elapsed();
    black_box(mutable.search(query, top_k).expect("mutable overlay query"));
    let compact_started = Instant::now();
    mutable.compact().expect("mutable compaction");
    (delta_elapsed, compact_started.elapsed())
}

fn corpus(count: usize, dimensions: usize) -> Vec<Vec<f32>> {
    (0..count)
        .map(|index| {
            let cluster = (index % 512) as f32;
            (0..dimensions)
                .map(|dimension| {
                    let center = (cluster.mul_add(0.31, dimension as f32 * 0.17)).sin();
                    let noise = sample(
                        u64::try_from(index).unwrap_or(u64::MAX),
                        u64::try_from(dimension).unwrap_or(u64::MAX),
                    ) * 0.04;
                    center + noise
                })
                .collect()
        })
        .collect()
}

fn borrowed(vectors: &[Vec<f32>]) -> Vec<(u64, &[f32])> {
    vectors
        .iter()
        .enumerate()
        .map(|(index, vector)| {
            (
                u64::try_from(index).expect("benchmark key fits u64"),
                vector.as_slice(),
            )
        })
        .collect()
}

fn sample(index: u64, dimension: u64) -> f32 {
    let bits = splitmix64(
        index
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(dimension),
    );
    let unit = (bits >> 40) as f32 / ((1_u64 << 24) - 1) as f32;
    unit.mul_add(2.0, -1.0)
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn temporary_snapshot() -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    std::env::temp_dir().join(format!(
        "weavatrix-vector-feature-bench-{}-{nonce}.wvx",
        std::process::id()
    ))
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
