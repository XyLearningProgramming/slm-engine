//! The metrics one engine records, with vLLM v1's names, labels, types and meanings. The
//! engine defines and records them only; the application that uses it serves them.

use std::fmt::Display;
use std::fmt::Write as _;
use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use crate::engine::FinishReason;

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

/// A finished request's intervals, in seconds, as vLLM's `FinishedRequestStats`. An interval
/// is `None` when the request never reached its start, as one aborted before its first token.
pub struct RequestIntervals {
    /// Finish minus arrival.
    pub e2e: f64,
    /// First scheduled minus queued.
    pub queue: Option<f64>,
    /// First token minus first scheduled.
    pub prefill: Option<f64>,
    /// Last token minus first token.
    pub decode: Option<f64>,
    /// Decode over generated tokens less one, as vLLM's `mean_time_per_output_token`.
    pub time_per_output_token: f64,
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

/// The metrics of one engine, as vLLM v1's `PrometheusStatLogger` defines them. The core
/// records on its own thread; any thread may render.
pub struct Metrics {
    model_name: String,
    /// The engine's ordinal in the process, as vLLM's engine index.
    engine: usize,
    values: Mutex<Values>,
}

impl Metrics {
    /// Builds the metrics of one engine and takes its ordinal in the process.
    pub fn new(model_name: impl Into<String>) -> Self {
        static ENGINES: AtomicUsize = AtomicUsize::new(0);
        Self {
            model_name: model_name.into(),
            engine: ENGINES.fetch_add(1, Ordering::Relaxed),
            values: Mutex::new(Values::new()),
        }
    }

    /// The scheduler's state after a step, as vLLM's `SchedulerStats`.
    pub fn record_scheduler(&self, running: usize, waiting: usize, kv_cache_usage: f64) {
        let mut values = self.values.lock().unwrap();
        values.num_requests_running = running;
        values.num_requests_waiting = waiting;
        values.kv_cache_usage_perc = kv_cache_usage;
    }

    /// Prompt tokens a request computed and skipped, and the tokens a step sampled, as vLLM's
    /// `IterationStats`.
    pub fn record_tokens(&self, prompt: u64, cached: u64, generated: u64) {
        let mut values = self.values.lock().unwrap();
        values.prompt_tokens += prompt;
        values.prompt_tokens_cached += cached;
        values.generation_tokens += generated;
    }

    /// One prefix-cache lookup at admission, in tokens, as vLLM's `PrefixCacheStats`.
    pub fn record_prefix_cache(&self, queries: u64, hits: u64) {
        let mut values = self.values.lock().unwrap();
        values.prefix_cache_queries += queries;
        values.prefix_cache_hits += hits;
    }

    /// Time to the first token, observed when the first token is produced.
    pub fn record_time_to_first_token(&self, seconds: f64) {
        self.values
            .lock()
            .unwrap()
            .time_to_first_token_seconds
            .observe(seconds);
    }

    /// One finished request's reason and intervals.
    pub fn record_finish(&self, reason: FinishReason, intervals: &RequestIntervals) {
        let mut values = self.values.lock().unwrap();
        values.request_success[reason_index(reason)] += 1;
        if let Some(seconds) = intervals.queue {
            values.request_queue_time_seconds.observe(seconds);
        }
        if let Some(seconds) = intervals.prefill {
            values.request_prefill_time_seconds.observe(seconds);
        }
        if let Some(seconds) = intervals.decode {
            values.request_decode_time_seconds.observe(seconds);
            values
                .request_inference_time_seconds
                .observe(intervals.prefill.unwrap_or(0.0) + seconds);
        }
        values.e2e_request_latency_seconds.observe(intervals.e2e);
        values
            .request_time_per_output_token_seconds
            .observe(intervals.time_per_output_token);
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
            "vllm:num_requests_running",
            "Number of requests in model execution batches.",
            "gauge",
            values.num_requests_running,
        );
        metric(
            &mut text,
            &labels,
            "vllm:num_requests_waiting",
            "Number of requests waiting to be processed.",
            "gauge",
            values.num_requests_waiting,
        );
        metric(
            &mut text,
            &labels,
            "vllm:kv_cache_usage_perc",
            "KV-cache usage. 1 means 100 percent usage.",
            "gauge",
            values.kv_cache_usage_perc,
        );
        metric(
            &mut text,
            &labels,
            "vllm:prompt_tokens",
            "Number of prefill tokens processed.",
            "counter",
            values.prompt_tokens,
        );
        metric(
            &mut text,
            &labels,
            "vllm:prompt_tokens_cached",
            "Number of cached prompt tokens (local + external).",
            "counter",
            values.prompt_tokens_cached,
        );
        metric(
            &mut text,
            &labels,
            "vllm:generation_tokens",
            "Number of generation tokens processed.",
            "counter",
            values.generation_tokens,
        );
        metric(
            &mut text,
            &labels,
            "vllm:prefix_cache_queries",
            "Prefix cache queries, in terms of number of queried tokens.",
            "counter",
            values.prefix_cache_queries,
        );
        metric(
            &mut text,
            &labels,
            "vllm:prefix_cache_hits",
            "Prefix cache hits, in terms of number of cached tokens.",
            "counter",
            values.prefix_cache_hits,
        );
        family(
            &mut text,
            "vllm:request_success",
            "Count of successfully processed requests.",
            "counter",
        );
        for (index, reason) in FINISHED_REASONS.iter().enumerate() {
            let _ = writeln!(
                text,
                "vllm:request_success{{{labels},finished_reason=\"{reason}\"}} {}",
                values.request_success[index]
            );
        }
        histogram(
            &mut text,
            &labels,
            "vllm:time_to_first_token_seconds",
            "Histogram of time to first token in seconds.",
            &values.time_to_first_token_seconds,
        );
        histogram(
            &mut text,
            &labels,
            "vllm:request_queue_time_seconds",
            "Histogram of time spent in WAITING phase for request.",
            &values.request_queue_time_seconds,
        );
        histogram(
            &mut text,
            &labels,
            "vllm:request_prefill_time_seconds",
            "Histogram of time spent in PREFILL phase for request.",
            &values.request_prefill_time_seconds,
        );
        histogram(
            &mut text,
            &labels,
            "vllm:request_decode_time_seconds",
            "Histogram of time spent in DECODE phase for request.",
            &values.request_decode_time_seconds,
        );
        histogram(
            &mut text,
            &labels,
            "vllm:request_inference_time_seconds",
            "Histogram of time spent in RUNNING phase for request.",
            &values.request_inference_time_seconds,
        );
        histogram(
            &mut text,
            &labels,
            "vllm:e2e_request_latency_seconds",
            "Histogram of e2e request latency in seconds.",
            &values.e2e_request_latency_seconds,
        );
        histogram(
            &mut text,
            &labels,
            "vllm:request_time_per_output_token_seconds",
            "Histogram of time_per_output_token_seconds per request.",
            &values.request_time_per_output_token_seconds,
        );
        text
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
        let text = Metrics::new("test model").render();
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
    fn histograms_are_cumulative_and_end_with_inf() {
        let metrics = Metrics::new("test");
        metrics.record_time_to_first_token(0.001);
        metrics.record_time_to_first_token(100.0);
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
    fn escapes_label_values() {
        let text = Metrics::new("a \"b\" \\ c\nd").render();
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
                .find(|line| line.starts_with("vllm:num_requests_running{"))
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
        let first = Metrics::new("a");
        let second = Metrics::new("b");
        assert!(engine(&second) > engine(&first));
    }
}
