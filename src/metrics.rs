//! The metrics one engine records, with vLLM v1's names, labels, types and meanings. The
//! engine defines and records them only; the application that uses it serves them.

use std::fmt::Display;
use std::fmt::Write as _;
use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::time::Duration;

use crate::engine::FinishReason;

mod logging;

pub use logging::LoggingStatLogger;

// The bucket lists are sized to what this engine measures, not copied from vLLM, whose defaults
// cover GPU timings (a deployment sets its own there through `custom_histogram_buckets`). The
// node's fast path is seconds: a new 1,000-token prompt's first token after 30 to 40 s, 0.13 to
// 0.22 s per token. A request that waits behind others or reads its cache from a remote store
// takes minutes, so the lists are dense from one second to a minute and thin out to an hour.

/// The queue, prefill, decode, inference and end-to-end intervals of a request.
const REQUEST_LATENCY_BUCKETS: &[f64] = &[
    1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1800.0, 3600.0,
];

/// The wait for a request's first token, which includes its time in the queue.
const TIME_TO_FIRST_TOKEN_BUCKETS: &[f64] = &[
    1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0, 1800.0, 3600.0,
];

/// The time per generated token of a request, which vLLM also draws from its inter-token list;
/// the steps are finest where the node's 0.13 to 0.22 s fall, and the tail is a throttled node.
const INTER_TOKEN_LATENCY_BUCKETS: &[f64] =
    &[0.1, 0.15, 0.2, 0.25, 0.3, 0.5, 0.75, 1.0, 2.0, 5.0, 10.0];

/// The finished reasons of `vllm:request_success`, vLLM's own strings.
const FINISHED_REASONS: [&str; 3] = ["stop", "length", "abort"];

/// One cumulative histogram, as the text exposition format reports it.
struct Histogram {
    /// The bucket upper bounds, one of vLLM's bucket lists.
    buckets: &'static [f64],
    /// Cumulative counts, one per bucket.
    counts: Vec<u64>,
    sum: f64,
    count: u64,
}

impl Histogram {
    fn new(buckets: &'static [f64]) -> Self {
        Self {
            buckets,
            counts: vec![0; buckets.len()],
            sum: 0.0,
            count: 0,
        }
    }

    fn observe(&mut self, value: f64) {
        for (le, count) in self.buckets.iter().zip(&mut self.counts) {
            if value <= *le {
                *count += 1;
            }
        }
        self.sum += value;
        self.count += 1;
    }
}

/// A request's timings so far, as vLLM's `RequestOutput.metrics` carries them. An interval
/// is `None` when the request never reached its start, as one aborted before its first token.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RequestTimings {
    /// Since the request reached the engine.
    pub e2e: Duration,
    /// Arrival to the first token.
    pub time_to_first_token: Option<Duration>,
    /// First scheduled minus queued.
    pub queue_time: Option<Duration>,
    /// First token minus first scheduled.
    pub prefill_time: Option<Duration>,
    /// Latest token minus first token.
    pub decode_time: Option<Duration>,
    /// Decode time over generated tokens less one; `None` under two generated tokens.
    pub time_per_output_token: Option<Duration>,
}

/// One prefix-cache lookup's reach, in tokens, as vLLM v1's `PrefixCacheStats`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixCacheStats {
    pub queries: u64,
    pub hits: u64,
}

/// The scheduler's state after one step, as vLLM v1's `SchedulerStats`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SchedulerStats {
    pub num_running_reqs: usize,
    pub num_waiting_reqs: usize,
    pub kv_cache_usage: f64,
    pub prefix_cache_stats: PrefixCacheStats,
}

/// What one step computed, as vLLM v1's `IterationStats`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct IterationStats {
    pub num_prompt_tokens: u64,
    pub num_cached_tokens: u64,
    pub num_generation_tokens: u64,
    pub time_to_first_tokens: Vec<Duration>,
    pub finished_requests: Vec<FinishedRequestStats>,
}

/// One finished request, as vLLM v1's `FinishedRequestStats`.
#[derive(Debug, Clone, PartialEq)]
pub struct FinishedRequestStats {
    pub finish_reason: FinishReason,
    pub num_prompt_tokens: usize,
    pub num_cached_tokens: usize,
    pub num_generation_tokens: usize,
    pub timings: RequestTimings,
}

/// A consumer of the engine's stats, as vLLM v1's `StatLoggerBase` behind its
/// `StatLoggerManager`. `record` runs once per booked step with that step's scheduler
/// state and outputs (and once for the `IterationStats` an abort path builds), `log`
/// runs right after every `record` — a logger with a period emits there, so an idle
/// engine emits nothing — and `log_engine_initialized` runs once, right after the core
/// builds its loggers.
pub trait StatLogger: Send {
    fn record(&mut self, scheduler: &SchedulerStats, iteration: &IterationStats);

    fn log(&mut self) {}

    fn log_engine_initialized(&mut self) {}
}

/// Every value one engine keeps, behind one lock.
struct Values {
    num_requests_running: usize,
    num_requests_waiting: usize,
    kv_cache_usage_perc: f64,
    prompt_tokens: u64,
    prompt_tokens_cached: u64,
    generation_tokens: u64,
    prefix_cache_queries: u64,
    prefix_cache_hits: u64,
    /// `vllm:request_success`, one count per finished reason.
    request_success: [u64; 3],
    time_to_first_token_seconds: Histogram,
    request_queue_time_seconds: Histogram,
    request_prefill_time_seconds: Histogram,
    request_decode_time_seconds: Histogram,
    request_inference_time_seconds: Histogram,
    e2e_request_latency_seconds: Histogram,
    request_time_per_output_token_seconds: Histogram,
}

impl Values {
    fn new() -> Self {
        Self {
            num_requests_running: 0,
            num_requests_waiting: 0,
            kv_cache_usage_perc: 0.0,
            prompt_tokens: 0,
            prompt_tokens_cached: 0,
            generation_tokens: 0,
            prefix_cache_queries: 0,
            prefix_cache_hits: 0,
            request_success: [0; 3],
            time_to_first_token_seconds: Histogram::new(TIME_TO_FIRST_TOKEN_BUCKETS),
            request_queue_time_seconds: Histogram::new(REQUEST_LATENCY_BUCKETS),
            request_prefill_time_seconds: Histogram::new(REQUEST_LATENCY_BUCKETS),
            request_decode_time_seconds: Histogram::new(REQUEST_LATENCY_BUCKETS),
            request_inference_time_seconds: Histogram::new(REQUEST_LATENCY_BUCKETS),
            e2e_request_latency_seconds: Histogram::new(REQUEST_LATENCY_BUCKETS),
            request_time_per_output_token_seconds: Histogram::new(INTER_TOKEN_LATENCY_BUCKETS),
        }
    }
}

/// The metrics of one engine, as vLLM v1's `PrometheusStatLogger` defines them. Every name
/// is the prefix followed by vLLM v1's name. The core records on its own thread; any thread
/// may render.
pub struct Metrics {
    model_name: String,
    /// The prefix before every metric name; `slm:` by default, so this engine and a real
    /// vLLM scraped into one Prometheus do not collide.
    prefix: String,
    /// The engine's ordinal in the process, as vLLM's engine index.
    engine: usize,
    values: Mutex<Values>,
}

impl Metrics {
    /// Builds the metrics of one engine and takes its ordinal in the process.
    pub fn new(model_name: impl Into<String>, prefix: impl Into<String>) -> Self {
        static ENGINES: AtomicUsize = AtomicUsize::new(0);
        Self {
            model_name: model_name.into(),
            prefix: prefix.into(),
            engine: ENGINES.fetch_add(1, Ordering::Relaxed),
            values: Mutex::new(Values::new()),
        }
    }

    /// One metric's full name: the prefix followed by vLLM v1's name without `vllm:`.
    fn name(&self, vllm_name: &str) -> String {
        format!("{}{}", self.prefix, &vllm_name["vllm:".len()..])
    }

    /// Folds one step's stats into the values, as the `StatLogger` implementation does.
    pub(crate) fn record_stats(&self, scheduler: &SchedulerStats, iteration: &IterationStats) {
        let mut values = self.values.lock().unwrap();
        values.num_requests_running = scheduler.num_running_reqs;
        values.num_requests_waiting = scheduler.num_waiting_reqs;
        values.kv_cache_usage_perc = scheduler.kv_cache_usage;
        values.prefix_cache_queries += scheduler.prefix_cache_stats.queries;
        values.prefix_cache_hits += scheduler.prefix_cache_stats.hits;
        values.prompt_tokens += iteration.num_prompt_tokens;
        values.prompt_tokens_cached += iteration.num_cached_tokens;
        values.generation_tokens += iteration.num_generation_tokens;
        for seconds in &iteration.time_to_first_tokens {
            values
                .time_to_first_token_seconds
                .observe(seconds.as_secs_f64());
        }
        for finished in &iteration.finished_requests {
            let timings = &finished.timings;
            values.request_success[reason_index(finished.finish_reason)] += 1;
            if let Some(seconds) = timings.queue_time {
                values
                    .request_queue_time_seconds
                    .observe(seconds.as_secs_f64());
            }
            if let Some(seconds) = timings.prefill_time {
                values
                    .request_prefill_time_seconds
                    .observe(seconds.as_secs_f64());
            }
            if let Some(seconds) = timings.decode_time {
                values
                    .request_decode_time_seconds
                    .observe(seconds.as_secs_f64());
                values.request_inference_time_seconds.observe(
                    timings.prefill_time.unwrap_or_default().as_secs_f64() + seconds.as_secs_f64(),
                );
            }
            values
                .e2e_request_latency_seconds
                .observe(timings.e2e.as_secs_f64());
            values.request_time_per_output_token_seconds.observe(
                timings
                    .time_per_output_token
                    .unwrap_or_default()
                    .as_secs_f64(),
            );
        }
    }

    /// The text exposition format, version 0.0.4, as a Prometheus server scrapes it.
    pub fn render(&self) -> String {
        let values = self.values.lock().unwrap();
        let labels = format!(
            "model_name=\"{}\",engine=\"{}\"",
            escape(&self.model_name),
            self.engine
        );
        let mut text = String::new();
        metric(
            &mut text,
            &labels,
            &self.name("vllm:num_requests_running"),
            "Number of requests in model execution batches.",
            "gauge",
            values.num_requests_running,
        );
        metric(
            &mut text,
            &labels,
            &self.name("vllm:num_requests_waiting"),
            "Number of requests waiting to be processed.",
            "gauge",
            values.num_requests_waiting,
        );
        metric(
            &mut text,
            &labels,
            &self.name("vllm:kv_cache_usage_perc"),
            "KV-cache usage. 1 means 100 percent usage.",
            "gauge",
            values.kv_cache_usage_perc,
        );
        metric(
            &mut text,
            &labels,
            &self.name("vllm:prompt_tokens"),
            "Number of prefill tokens processed.",
            "counter",
            values.prompt_tokens,
        );
        metric(
            &mut text,
            &labels,
            &self.name("vllm:prompt_tokens_cached"),
            "Number of cached prompt tokens (local + external).",
            "counter",
            values.prompt_tokens_cached,
        );
        metric(
            &mut text,
            &labels,
            &self.name("vllm:generation_tokens"),
            "Number of generation tokens processed.",
            "counter",
            values.generation_tokens,
        );
        metric(
            &mut text,
            &labels,
            &self.name("vllm:prefix_cache_queries"),
            "Prefix cache queries, in terms of number of queried tokens.",
            "counter",
            values.prefix_cache_queries,
        );
        metric(
            &mut text,
            &labels,
            &self.name("vllm:prefix_cache_hits"),
            "Prefix cache hits, in terms of number of cached tokens.",
            "counter",
            values.prefix_cache_hits,
        );
        family(
            &mut text,
            &self.name("vllm:request_success"),
            "Count of successfully processed requests.",
            "counter",
        );
        let request_success = self.name("vllm:request_success");
        for (index, reason) in FINISHED_REASONS.iter().enumerate() {
            let _ = writeln!(
                text,
                "{request_success}{{{labels},finished_reason=\"{reason}\"}} {}",
                values.request_success[index]
            );
        }
        histogram(
            &mut text,
            &labels,
            &self.name("vllm:time_to_first_token_seconds"),
            "Histogram of time to first token in seconds.",
            &values.time_to_first_token_seconds,
        );
        histogram(
            &mut text,
            &labels,
            &self.name("vllm:request_queue_time_seconds"),
            "Histogram of time spent in WAITING phase for request.",
            &values.request_queue_time_seconds,
        );
        histogram(
            &mut text,
            &labels,
            &self.name("vllm:request_prefill_time_seconds"),
            "Histogram of time spent in PREFILL phase for request.",
            &values.request_prefill_time_seconds,
        );
        histogram(
            &mut text,
            &labels,
            &self.name("vllm:request_decode_time_seconds"),
            "Histogram of time spent in DECODE phase for request.",
            &values.request_decode_time_seconds,
        );
        histogram(
            &mut text,
            &labels,
            &self.name("vllm:request_inference_time_seconds"),
            "Histogram of time spent in RUNNING phase for request.",
            &values.request_inference_time_seconds,
        );
        histogram(
            &mut text,
            &labels,
            &self.name("vllm:e2e_request_latency_seconds"),
            "Histogram of e2e request latency in seconds.",
            &values.e2e_request_latency_seconds,
        );
        histogram(
            &mut text,
            &labels,
            &self.name("vllm:request_time_per_output_token_seconds"),
            "Histogram of time_per_output_token_seconds per request.",
            &values.request_time_per_output_token_seconds,
        );
        text
    }
}

impl StatLogger for Metrics {
    fn record(&mut self, scheduler: &SchedulerStats, iteration: &IterationStats) {
        self.record_stats(scheduler, iteration);
    }
}

/// `request_success`'s count per finished reason, in `FINISHED_REASONS`'s order.
fn reason_index(reason: FinishReason) -> usize {
    match reason {
        FinishReason::Stop => 0,
        FinishReason::Length => 1,
        FinishReason::Aborted => 2,
    }
}

/// Escapes a label value, as the text exposition format requires.
fn escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for c in value.chars() {
        match c {
            '\\' | '"' => {
                out.push('\\');
                out.push(c);
            }
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out
}

fn family(text: &mut String, name: &str, help: &str, kind: &str) {
    let _ = writeln!(text, "# HELP {name} {help}\n# TYPE {name} {kind}");
}

fn sample(text: &mut String, name: &str, labels: &str, value: impl Display) {
    let _ = writeln!(text, "{name}{{{labels}}} {value}");
}

fn metric(
    text: &mut String,
    labels: &str,
    name: &str,
    help: &str,
    kind: &str,
    value: impl Display,
) {
    family(text, name, help, kind);
    sample(text, name, labels, value);
}

/// Writes one histogram's cumulative buckets, their sum and their count.
fn histogram(text: &mut String, labels: &str, name: &str, help: &str, histogram: &Histogram) {
    family(text, name, help, "histogram");
    for (le, count) in histogram.buckets.iter().zip(&histogram.counts) {
        let _ = writeln!(text, "{name}_bucket{{{labels},le=\"{le}\"}} {count}");
    }
    let _ = writeln!(
        text,
        "{name}_bucket{{{labels},le=\"+Inf\"}} {}",
        histogram.count
    );
    sample(text, &format!("{name}_sum"), labels, histogram.sum);
    sample(text, &format!("{name}_count"), labels, histogram.count);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 16 metrics, vLLM v1's names and types.
    const TYPES: [(&str, &str); 16] = [
        ("vllm:num_requests_running", "gauge"),
        ("vllm:num_requests_waiting", "gauge"),
        ("vllm:kv_cache_usage_perc", "gauge"),
        ("vllm:prompt_tokens", "counter"),
        ("vllm:prompt_tokens_cached", "counter"),
        ("vllm:generation_tokens", "counter"),
        ("vllm:prefix_cache_queries", "counter"),
        ("vllm:prefix_cache_hits", "counter"),
        ("vllm:request_success", "counter"),
        ("vllm:time_to_first_token_seconds", "histogram"),
        ("vllm:request_queue_time_seconds", "histogram"),
        ("vllm:request_prefill_time_seconds", "histogram"),
        ("vllm:request_decode_time_seconds", "histogram"),
        ("vllm:request_inference_time_seconds", "histogram"),
        ("vllm:e2e_request_latency_seconds", "histogram"),
        ("vllm:request_time_per_output_token_seconds", "histogram"),
    ];

    #[test]
    fn renders_vllm_v1s_names_types_and_labels() {
        let text = Metrics::new("test model", "vllm:").render();
        for (name, kind) in TYPES {
            assert!(text.contains(&format!("# TYPE {name} {kind}\n")), "{text}");
            assert!(text.contains(&format!("# HELP {name} ")), "{text}");
        }
        assert_eq!(
            text.lines()
                .filter(|line| line.starts_with("# TYPE"))
                .count(),
            16
        );
        for line in text.lines().filter(|line| !line.starts_with('#')) {
            assert!(
                line.contains("{model_name=\"test model\",engine=\""),
                "{line}"
            );
        }
        for reason in FINISHED_REASONS {
            assert!(
                text.lines()
                    .any(|line| line.starts_with("vllm:request_success{")
                        && line.contains(&format!(",finished_reason=\"{reason}\""))),
                "{text}"
            );
        }
    }

    #[test]
    fn the_default_prefix_is_slm() {
        let text = Metrics::new("m", "slm:").render();
        for (name, _) in TYPES {
            assert!(
                text.contains(&format!("# TYPE slm:{} ", &name["vllm:".len()..])),
                "{text}"
            );
        }
        assert!(!text.contains("vllm:"), "{text}");
    }

    #[test]
    fn an_empty_prefix_renders_bare_names() {
        let text = Metrics::new("m", "").render();
        assert!(text.contains("# TYPE num_requests_running gauge"), "{text}");
        assert!(
            text.lines()
                .any(|line| line.starts_with("num_requests_running{")),
            "{text}"
        );
    }

    #[test]
    fn histograms_are_cumulative_and_end_with_inf() {
        let metrics = Metrics::new("test", "vllm:");
        metrics.record_stats(
            &SchedulerStats::default(),
            &IterationStats {
                time_to_first_tokens: vec![Duration::from_millis(1), Duration::from_secs(100)],
                ..IterationStats::default()
            },
        );
        let text = metrics.render();
        let buckets: Vec<&str> = text
            .lines()
            .filter(|line| line.starts_with("vllm:time_to_first_token_seconds_bucket{"))
            .collect();
        assert_eq!(buckets.len(), TIME_TO_FIRST_TOKEN_BUCKETS.len() + 1);
        assert!(buckets.last().unwrap().contains("le=\"+Inf\"} 2"));
        let mut previous = 0;
        for line in &buckets {
            let count: u64 = line.rsplit(' ').next().unwrap().parse().unwrap();
            assert!(count >= previous, "{line}");
            previous = count;
        }
        assert!(
            text.contains("vllm:time_to_first_token_seconds_sum{model_name=\"test\"")
                && text.contains("100.001"),
            "{text}"
        );
        assert!(
            text.contains("vllm:time_to_first_token_seconds_count{"),
            "{text}"
        );
        assert!(
            text.lines()
                .any(|l| l.starts_with("vllm:time_to_first_token_seconds_count{")
                    && l.ends_with(" 2")),
            "{text}"
        );
    }

    #[test]
    fn records_a_finished_request_through_the_stats() {
        let metrics = Metrics::new("test", "vllm:");
        metrics.record_stats(
            &SchedulerStats::default(),
            &IterationStats {
                finished_requests: vec![FinishedRequestStats {
                    finish_reason: FinishReason::Length,
                    num_prompt_tokens: 10,
                    num_cached_tokens: 2,
                    num_generation_tokens: 3,
                    timings: RequestTimings {
                        e2e: Duration::from_secs(9),
                        time_to_first_token: Some(Duration::from_secs(2)),
                        queue_time: Some(Duration::from_millis(1)),
                        prefill_time: Some(Duration::from_secs(2)),
                        decode_time: Some(Duration::from_secs(7)),
                        time_per_output_token: Some(Duration::from_secs(3)),
                    },
                }],
                ..IterationStats::default()
            },
        );
        let text = metrics.render();
        assert!(
            text.lines()
                .any(|line| line.starts_with("vllm:request_success{")
                    && line.contains("finished_reason=\"length\"")
                    && line.ends_with(" 1")),
            "{text}"
        );
        // Inference is prefill plus decode; every other interval is its own.
        for (name, value) in [
            ("vllm:request_queue_time_seconds", "0.001"),
            ("vllm:request_prefill_time_seconds", "2"),
            ("vllm:request_decode_time_seconds", "7"),
            ("vllm:request_inference_time_seconds", "9"),
            ("vllm:e2e_request_latency_seconds", "9"),
            ("vllm:request_time_per_output_token_seconds", "3"),
        ] {
            assert!(
                text.lines()
                    .any(|line| line.starts_with(&format!("{name}_sum{{"))
                        && line.ends_with(&format!(" {value}"))),
                "{name} not {value} in:\n{text}"
            );
        }
    }

    #[test]
    fn escapes_label_values() {
        let text = Metrics::new("a \"b\" \\ c\nd", "slm:").render();
        assert!(
            text.contains("model_name=\"a \\\"b\\\" \\\\ c\\nd\""),
            "{text}"
        );
    }

    #[test]
    fn engine_ordinals_increase() {
        let engine = |metrics: &Metrics| {
            metrics
                .render()
                .lines()
                .find(|line| line.starts_with("slm:num_requests_running{"))
                .unwrap()
                .split("engine=\"")
                .nth(1)
                .unwrap()
                .split('"')
                .next()
                .unwrap()
                .parse::<usize>()
                .unwrap()
        };
        let first = Metrics::new("a", "slm:");
        let second = Metrics::new("b", "slm:");
        assert!(engine(&second) > engine(&first));
    }
}
