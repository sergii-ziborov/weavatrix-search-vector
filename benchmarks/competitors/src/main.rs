#![allow(clippy::cast_precision_loss)]

mod corpus;
mod hnsw_rs_engine;
mod parallel;
mod quality;
mod result;
mod settings;
mod usearch_engine;
mod weavatrix_engine;

use corpus::{borrowed, corpus};
use quality::{print_diagnostics, recalls};
use settings::Settings;
use weavatrix_search_vector::{ExactIndex, IndexConfig};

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
        "weavatrix" => weavatrix_engine::bench(&settings, &corpus),
        "hnsw-rs" => hnsw_rs_engine::bench(&settings, &corpus),
        "usearch" => usearch_engine::bench(&settings, &corpus),
        _ => panic!("engine must be one of: weavatrix, hnsw-rs, usearch"),
    };
    let recalls = recalls(&result.quality_hits, &expected, settings.top_k);
    if std::env::var_os("WV_COMP_DIAGNOSTICS").is_some() {
        print_diagnostics(&result.quality_hits[0], &expected, settings.top_k);
    }
    result.print(&recalls);
}
