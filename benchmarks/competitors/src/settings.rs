#[derive(Clone, Copy)]
pub(crate) struct Settings {
    pub(crate) count: usize,
    pub(crate) dimensions: usize,
    pub(crate) top_k: usize,
    pub(crate) runs: usize,
    pub(crate) exact_queries: usize,
    pub(crate) build_workers: usize,
    pub(crate) query_workers: usize,
    pub(crate) connectivity: usize,
    pub(crate) expansion_build: usize,
    pub(crate) expansion_query: usize,
    pub(crate) routing_probes: usize,
    pub(crate) replicas: usize,
}

impl Settings {
    pub(crate) fn from_env() -> Self {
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

    pub(crate) fn header(self) -> String {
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

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}
