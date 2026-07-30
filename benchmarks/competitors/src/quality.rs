use std::collections::BTreeSet;
use weavatrix_search_vector::SearchHit;

pub(crate) fn recalls(
    runs: &[Vec<Vec<u64>>],
    exact: &[Vec<SearchHit>],
    top_k: usize,
) -> Vec<f64> {
    runs.iter()
        .map(|hits| recall_at_k(hits, exact, top_k))
        .collect()
}

pub(crate) fn print_diagnostics(
    actual: &[Vec<u64>],
    expected: &[Vec<SearchHit>],
    top_k: usize,
) {
    for (query, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let expected_keys = expected.iter().map(|hit| hit.key).collect::<BTreeSet<_>>();
        let retained = actual
            .iter()
            .filter(|key| expected_keys.contains(key))
            .count();
        if retained != top_k {
            println!(
                "query={query} retained={retained} actual={actual:?} expected={:?}",
                expected.iter().map(|hit| hit.key).collect::<Vec<_>>()
            );
        }
    }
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
