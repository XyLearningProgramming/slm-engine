//! The periodic summary line, as vLLM v1's `LoggingStatLogger`.

use std::time::Duration;
use std::time::Instant;

use log::debug;

use super::IterationStats;
use super::SchedulerStats;
use super::StatLogger;
use crate::kernels::Isa;
use crate::kernels::isa;

/// How often the summary line falls due, vLLM's default `log_interval`.
const INTERVAL: Duration = Duration::from_secs(10);

/// Writes one debug line per interval, as vLLM v1's `LoggingStatLogger`: `record`
/// accumulates, `log` emits the averages since the last line — nothing while the engine is
/// idle — and the startup line names the engine. Attached only at debug level, so a default
/// engine stays silent.
pub struct LoggingStatLogger {
    model_name: String,
    max_model_len: u32,
    block_size: usize,
    num_blocks: usize,
    prefix_caching: bool,
    /// What the steps since the last line produced.
    prompt_tokens: u64,
    generation_tokens: u64,
    queries: u64,
    hits: u64,
    /// The last recorded scheduler state, which the line reports.
    scheduler: SchedulerStats,
    /// When the last line was written.
    since: Instant,
}

impl LoggingStatLogger {
    pub fn new(
        model_name: impl Into<String>,
        max_model_len: u32,
        block_size: usize,
        num_blocks: usize,
        prefix_caching: bool,
    ) -> Self {
        Self {
            model_name: model_name.into(),
            max_model_len,
            block_size,
            num_blocks,
            prefix_caching,
            prompt_tokens: 0,
            generation_tokens: 0,
            queries: 0,
            hits: 0,
            scheduler: SchedulerStats::default(),
            since: Instant::now(),
        }
    }

    /// Whether the interval since the last line has passed.
    fn due(&self, now: Instant) -> bool {
        now.duration_since(self.since) >= INTERVAL
    }
}

impl StatLogger for LoggingStatLogger {
    fn record(&mut self, scheduler: &SchedulerStats, iteration: &IterationStats) {
        self.prompt_tokens += iteration.num_prompt_tokens;
        self.generation_tokens += iteration.num_generation_tokens;
        self.queries += scheduler.prefix_cache_stats.queries;
        self.hits += scheduler.prefix_cache_stats.hits;
        self.scheduler = *scheduler;
    }

    fn log(&mut self) {
        let now = Instant::now();
        // Nothing was computed since the last line: the engine stayed idle.
        if !self.due(now) || (self.prompt_tokens == 0 && self.generation_tokens == 0) {
            return;
        }
        debug!(
            "{}",
            summary_line(
                self.prompt_tokens,
                self.generation_tokens,
                now.duration_since(self.since),
                self.queries,
                self.hits,
                &self.scheduler,
            )
        );
        self.prompt_tokens = 0;
        self.generation_tokens = 0;
        self.queries = 0;
        self.hits = 0;
        self.since = now;
    }

    fn log_engine_initialized(&mut self) {
        debug!(
            "{}",
            startup_line(
                &self.model_name,
                self.max_model_len,
                self.block_size,
                self.num_blocks,
                self.prefix_caching,
                isa(),
            )
        );
    }
}

/// The summary line, vLLM's `LoggingStatLogger` wording without the GPU word.
fn summary_line(
    prompt_tokens: u64,
    generation_tokens: u64,
    elapsed: Duration,
    queries: u64,
    hits: u64,
    scheduler: &SchedulerStats,
) -> String {
    let seconds = elapsed.as_secs_f64();
    let rate = |tokens: u64| {
        if seconds > 0.0 {
            tokens as f64 / seconds
        } else {
            0.0
        }
    };
    let hit_rate = if queries > 0 {
        hits as f64 / queries as f64
    } else {
        0.0
    };
    format!(
        "Avg prompt throughput: {:.1} tokens/s, Avg generation throughput: {:.1} tokens/s, \
         Running: {} reqs, Waiting: {} reqs, KV cache usage: {:.1}%, \
         Prefix cache hit rate: {:.1}%",
        rate(prompt_tokens),
        rate(generation_tokens),
        scheduler.num_running_reqs,
        scheduler.num_waiting_reqs,
        scheduler.kv_cache_usage * 100.0,
        hit_rate * 100.0,
    )
}

/// The startup line, which names the engine the way vLLM's startup line names its config, and
/// the kernels it runs.
fn startup_line(
    model_name: &str,
    max_model_len: u32,
    block_size: usize,
    num_blocks: usize,
    prefix_caching: bool,
    isa: Isa,
) -> String {
    let caching = if prefix_caching { "on" } else { "off" };
    let kernels = match isa {
        Isa::Scalar => "scalar",
        Isa::Avx2 => "avx2",
    };
    format!(
        "engine started: model {model_name}, max_model_len {max_model_len}, \
         block_size {block_size}, {num_blocks} cache blocks, prefix caching {caching}, \
         kernels {kernels}"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_summary_line_matches_vllms_wording() {
        let scheduler = SchedulerStats {
            num_running_reqs: 1,
            num_waiting_reqs: 0,
            kv_cache_usage: 0.021,
            ..SchedulerStats::default()
        };
        let line = summary_line(123, 112, Duration::from_secs(10), 1000, 34, &scheduler);
        assert_eq!(
            line,
            "Avg prompt throughput: 12.3 tokens/s, \
             Avg generation throughput: 11.2 tokens/s, \
             Running: 1 reqs, Waiting: 0 reqs, KV cache usage: 2.1%, \
             Prefix cache hit rate: 3.4%"
        );
    }

    #[test]
    fn the_startup_line_names_the_engine() {
        assert_eq!(
            startup_line("echo", 1024, 16, 100, true, Isa::Scalar),
            "engine started: model echo, max_model_len 1024, block_size 16, \
             100 cache blocks, prefix caching on, kernels scalar"
        );
        assert_eq!(
            startup_line("echo", 8, 4, 10, false, Isa::Avx2),
            "engine started: model echo, max_model_len 8, block_size 4, \
             10 cache blocks, prefix caching off, kernels avx2"
        );
    }

    #[test]
    fn the_line_falls_due_only_after_the_interval_and_only_with_something_to_report() {
        let mut logger = LoggingStatLogger::new("echo", 8, 4, 10, true);
        let now = Instant::now();
        // Within the interval: no line, and the counters keep accumulating.
        logger.record(&SchedulerStats::default(), &IterationStats::default());
        assert!(!logger.due(Instant::now()));

        // Past the interval with nothing computed: still no line, the interval holds.
        let past = now
            .checked_sub(INTERVAL + Duration::from_secs(1))
            .expect("the clock is older than the interval");
        logger.since = past;
        assert!(logger.due(Instant::now()));
        logger.log();
        assert_eq!(logger.since, past);

        // Past the interval with something to report: one line, and the interval restarts.
        logger.record(
            &SchedulerStats::default(),
            &IterationStats {
                num_generation_tokens: 2,
                ..IterationStats::default()
            },
        );
        assert!(logger.due(Instant::now()));
        logger.log();
        assert!(logger.since > past);
        assert_eq!((logger.prompt_tokens, logger.generation_tokens), (0, 0));
    }
}
