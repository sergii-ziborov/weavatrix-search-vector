use std::time::Duration;

pub(crate) struct BenchResult {
    pub(crate) engine: &'static str,
    pub(crate) policy: String,
    pub(crate) build_times: Vec<Duration>,
    pub(crate) query_times: Vec<Duration>,
    pub(crate) total_times: Vec<Duration>,
    pub(crate) quality_hits: Vec<Vec<Vec<u64>>>,
    pub(crate) retained_bytes: Option<usize>,
}

impl BenchResult {
    pub(crate) fn print(mut self, recalls: &[f64]) {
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

fn median(values: &mut [Duration]) -> Duration {
    values.sort_unstable();
    values[values.len() / 2]
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}
