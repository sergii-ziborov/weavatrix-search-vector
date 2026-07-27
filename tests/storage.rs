use std::fs::OpenOptions;
use std::io::{Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};
use weavatrix_search_vector::{
    DistanceMetric, FilterSearchPolicy, IndexConfig, MappedVectorIndex, SearchError, SearchPolicy,
    SnapshotValidation, VectorIndex,
};

fn temporary_snapshot(label: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock should follow the Unix epoch")
        .as_nanos();
    std::env::temp_dir().join(format!(
        "weavatrix-vector-{label}-{}-{nonce}.wvx",
        std::process::id()
    ))
}

#[test]
fn persisted_owned_and_mapped_indexes_preserve_results() {
    let path = temporary_snapshot("roundtrip");
    let vectors = [
        (40, [0.0, 1.0, 0.0]),
        (10, [1.0, 0.0, 0.0]),
        (30, [0.1, 0.9, 0.0]),
        (20, [0.9, 0.1, 0.0]),
    ];
    let borrowed = vectors
        .iter()
        .map(|(key, vector)| (*key, vector.as_slice()))
        .collect::<Vec<_>>();
    let mut config = IndexConfig::new(3);
    config.connectivity = 2;
    config.expansion_build = 4;
    config.expansion_query = 4;
    let index = VectorIndex::build(config, &borrowed).expect("index should build");
    index.save(&path).expect("snapshot should save");

    let expected = index
        .search(&[1.0, 0.0, 0.0], 3)
        .expect("query should succeed");
    let mapped = MappedVectorIndex::open(&path).expect("snapshot should map");
    assert_eq!(
        mapped
            .search(&[1.0, 0.0, 0.0], 3)
            .expect("mapped query should succeed"),
        expected
    );
    assert_eq!(
        mapped
            .search_exact(&[1.0, 0.0, 0.0], 3)
            .expect("mapped exact query should succeed"),
        index
            .search_exact(&[1.0, 0.0, 0.0], 3)
            .expect("owned exact query should succeed")
    );
    assert_eq!(mapped.keys().collect::<Vec<_>>(), vec![10, 20, 30, 40]);
    assert_eq!(mapped.vector(10), index.vector(10));

    let loaded = mapped.to_owned().expect("mapped index should materialize");
    assert_eq!(
        loaded
            .search(&[1.0, 0.0, 0.0], 3)
            .expect("loaded query should succeed"),
        expected
    );
    drop(mapped);

    index.save(&path).expect("existing snapshot should replace");
    let loaded = VectorIndex::load(&path).expect("snapshot should load");
    assert_eq!(
        loaded
            .search(&[1.0, 0.0, 0.0], 3)
            .expect("loaded query should succeed"),
        expected
    );
    std::fs::remove_file(path).expect("snapshot should be removable");
}

#[test]
fn full_validation_rejects_payload_corruption() {
    let path = temporary_snapshot("checksum");
    let vector = [1.0, 0.0];
    let mut config = IndexConfig::new(2);
    config.connectivity = 2;
    config.expansion_build = 2;
    let index = VectorIndex::build(config, &[(7, vector.as_slice())]).expect("index should build");
    index.save(&path).expect("snapshot should save");

    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .expect("snapshot should open for corruption");
    let end = file
        .seek(SeekFrom::End(-1))
        .expect("snapshot should have payload bytes");
    assert!(end > 0);
    file.write_all(&[0x7f]).expect("last byte should change");
    file.sync_all().expect("corruption should flush");
    drop(file);

    assert!(matches!(
        MappedVectorIndex::open_with_validation(&path, SnapshotValidation::Full),
        Err(SearchError::CorruptSnapshot(_))
    ));
    std::fs::remove_file(path).expect("snapshot should be removable");
}

#[test]
fn empty_snapshot_maps_and_materializes_without_special_cases() {
    let path = temporary_snapshot("empty");
    let index = VectorIndex::build(IndexConfig::new(3), &[]).expect("empty index should build");
    index.save(&path).expect("empty snapshot should save");

    let mapped = MappedVectorIndex::open(&path).expect("empty snapshot should map");
    assert!(mapped.is_empty());
    assert_eq!(mapped.dimensions(), 3);
    assert!(mapped.keys().next().is_none());
    assert!(
        mapped
            .search(&[1.0, 0.0, 0.0], 10)
            .expect("empty mapped query should succeed")
            .is_empty()
    );

    let owned = mapped
        .to_owned()
        .expect("empty mapped index should materialize");
    assert!(owned.is_empty());
    std::fs::remove_file(path).expect("snapshot should be removable");
}

#[test]
fn mapped_snapshot_preserves_metric_and_traversal_filtering() {
    let path = temporary_snapshot("metric-filter");
    let vectors = [
        (10, [0.0, 0.0]),
        (20, [1.0, 0.0]),
        (30, [2.0, 0.0]),
        (40, [3.0, 0.0]),
    ];
    let borrowed = vectors
        .iter()
        .map(|(key, vector)| (*key, vector.as_slice()))
        .collect::<Vec<_>>();
    let mut config = IndexConfig::new(2);
    config.metric = DistanceMetric::SquaredEuclidean;
    config.expansion_query = 8;
    let index = VectorIndex::build(config, &borrowed).expect("L2 index should build");
    index.save(&path).expect("L2 snapshot should save");

    let mapped = MappedVectorIndex::open(&path).expect("L2 snapshot should map");
    assert_eq!(mapped.config().metric, DistanceMetric::SquaredEuclidean);
    assert_eq!(
        mapped
            .search(&[1.1, 0.0], 4)
            .expect("mapped L2 query should succeed"),
        index
            .search(&[1.1, 0.0], 4)
            .expect("owned L2 query should succeed")
    );
    let policy = SearchPolicy::high_recall(8);
    assert_eq!(
        mapped
            .search_with_policy(&[1.1, 0.0], 4, policy)
            .expect("mapped policy query should succeed"),
        index
            .search_with_policy(&[1.1, 0.0], 4, policy)
            .expect("owned policy query should succeed")
    );
    let filtered = mapped
        .search_filtered_with_policy(
            &[1.1, 0.0],
            2,
            |key| key >= 30,
            FilterSearchPolicy::Traversal,
        )
        .expect("mapped traversal filter should succeed");
    assert!(filtered.iter().all(|hit| hit.key >= 30));
    std::fs::remove_file(path).expect("snapshot should be removable");
}

#[test]
fn buffer_and_stream_serialization_preserve_complete_graphs() {
    let vectors = [
        (10, [1.0, 0.0, 0.0]),
        (20, [0.9, 0.1, 0.0]),
        (30, [0.0, 1.0, 0.0]),
    ];
    let borrowed = vectors
        .iter()
        .map(|(key, vector)| (*key, vector.as_slice()))
        .collect::<Vec<_>>();
    let index = VectorIndex::build(IndexConfig::new(3), &borrowed).expect("index should build");
    let bytes = index.to_bytes().expect("buffer should serialize");
    let restored = VectorIndex::from_bytes(&bytes).expect("buffer should restore");
    let expected = index.search(&[1.0, 0.0, 0.0], 3).unwrap();
    assert_eq!(restored.search(&[1.0, 0.0, 0.0], 3).unwrap(), expected);

    let mut stream = std::io::Cursor::new(Vec::new());
    index
        .write_to(&mut stream)
        .expect("stream should serialize");
    stream.set_position(0);
    let streamed = VectorIndex::read_from(&mut stream).expect("stream should restore");
    assert_eq!(streamed.search(&[1.0, 0.0, 0.0], 3).unwrap(), expected);
}
