use std::collections::HashMap;
use std::sync::Arc;
use std::sync::Mutex;

use crate::engine::sequence::FinishReason;
use crate::engine::sequence::StopReason;
use crate::error::Error;
use crate::error::Result;
use crate::metrics::RequestTimings;
use crate::sampling::RequestOutputKind;
use crate::sampling::SamplingParams;
use crate::tokenizer::Tokenizer;

use super::core::EngineCoreOutputs;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletionOutput {
    pub index: usize,
    pub text: String,
    /// With string stops, only whole tokens ending within the visible text are returned.
    /// An excluded stop inside one token can leave a visible partial token without an ID.
    pub token_ids: Vec<u32>,
    /// Set in the output in which the request stops.
    pub finish_reason: Option<FinishReason>,
    pub stop_reason: Option<StopReason>,
}

/// What one step produced for one request, as vLLM's `RequestOutput`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestOutput {
    pub request_id: u64,
    pub prompt_token_ids: Vec<u32>,
    pub outputs: Vec<CompletionOutput>,
    pub finished: bool,
    /// Prompt tokens a prefix cache hit spared the request.
    pub num_cached_tokens: usize,
    /// The request's timings so far, as vLLM's `RequestOutput.metrics` carries them.
    pub metrics: RequestTimings,
}

impl RequestOutput {
    /// Merges a later output of the same request into this one, for a reader that has not
    /// taken the earlier one yet: a cumulative or final output replaces it, a delta extends it.
    fn add(&mut self, later: RequestOutput, aggregate: bool) {
        if aggregate {
            let mine = &mut self.outputs[0];
            let mut theirs = later.outputs;
            let completion = theirs.swap_remove(0);
            mine.token_ids.extend(completion.token_ids);
            mine.text.push_str(&completion.text);
            mine.finish_reason = completion.finish_reason;
            mine.stop_reason = completion.stop_reason;
        } else {
            self.outputs = later.outputs;
        }
        self.finished |= later.finished;
        self.metrics = later.metrics;
    }
}

/// Like vLLM's IncrementalDetokenizer, only decode new bytes and withhold a suffix
/// that could still become an excluded stop string.
#[derive(Default)]
struct IncrementalDetokenizer {
    token_ids: Vec<u32>,
    token_ends: Vec<usize>,
    pending: Vec<u8>,
    text: String,
    text_offset: usize,
    token_offset: usize,
}

impl IncrementalDetokenizer {
    fn append(&mut self, text: &str) {
        if let Some(first) = text.chars().next() {
            // Several tokens can end in the same code point.
            for end in self.token_ends.iter_mut().rev() {
                if *end != usize::MAX {
                    break;
                }
                *end = self.text.len() + first.len_utf8();
            }
            self.text.push_str(text);
        }
    }

    fn push(&mut self, id: u32, bytes: &[u8]) {
        self.pending.extend_from_slice(bytes);
        let mut pending = std::mem::take(&mut self.pending);
        let mut rest = pending.as_slice();
        while !rest.is_empty() {
            match std::str::from_utf8(rest) {
                Ok(text) => {
                    self.append(text);
                    rest = &[];
                }
                Err(error) => {
                    let (valid, invalid) = rest.split_at(error.valid_up_to());
                    self.append(std::str::from_utf8(valid).unwrap());
                    rest = invalid;
                    let Some(len) = error.error_len() else {
                        break;
                    };
                    self.append("\u{fffd}");
                    rest = &invalid[len..];
                }
            }
        }
        let consumed = pending.len() - rest.len();
        pending.drain(..consumed);
        self.pending = pending;
        self.token_ids.push(id);
        self.token_ends.push(if self.pending.is_empty() {
            self.text.len()
        } else {
            usize::MAX
        });
    }

    fn flush(&mut self) {
        if !self.pending.is_empty() {
            self.append("\u{fffd}");
            self.pending.clear();
        }
    }

    /// Search only matches that could finish in this update.
    fn check_stop_strings<'a>(
        &self,
        stop: &'a [String],
        before: usize,
    ) -> Option<(usize, &'a str)> {
        stop.iter()
            .filter(|s| !s.is_empty())
            .filter_map(|s| {
                let from = self
                    .text
                    .ceil_char_boundary(before.saturating_sub(s.len() - 1));
                let at = self.text[from..].find(s.as_str())?;
                Some((from + at, s.as_str()))
            })
            .min_by_key(|(at, stop)| *at + stop.len())
    }

    fn committed_end(&self, stops: &[String]) -> usize {
        let len = self.text.len();
        let mut end = len;
        for stop in stops {
            let from = self
                .text
                .ceil_char_boundary(len.saturating_sub(stop.len().saturating_sub(1)));
            for (offset, _) in self.text[from..].char_indices() {
                let start = from + offset;
                if start >= end {
                    break;
                }
                if stop.starts_with(&self.text[start..]) {
                    end = start;
                    break;
                }
            }
        }
        end
    }

    fn output(&mut self, end: usize, delta: bool, hold_ids: bool) -> (String, Vec<u32>) {
        let tokens = if hold_ids {
            self.token_ends.partition_point(|&pos| pos <= end)
        } else {
            self.token_ids.len()
        };
        let text = self.text[self.text_offset..end].to_owned();
        let ids = self.token_ids[self.token_offset..tokens].to_vec();
        if delta {
            self.text_offset = end;
            self.token_offset = tokens;
        }
        (text, ids)
    }
}

struct RequestState {
    prompt_token_ids: Vec<u32>,
    detokenizer: IncrementalDetokenizer,
    num_cached_tokens: usize,
    output_kind: RequestOutputKind,
    stop: Vec<String>,
    include_stop_str: bool,
    queue: Option<RequestOutputCollector>,
}

/// Collects one request's streamed outputs for the code that reads them, as vLLM's
/// `RequestOutputCollector`, merging outputs produced before the reader took the last.
#[derive(Clone, Default)]
pub struct RequestOutputCollector {
    request_id: u64,
    output: Arc<Mutex<Option<Result<RequestOutput>>>>,
}

impl RequestOutputCollector {
    pub fn new(request_id: u64) -> Self {
        Self {
            request_id,
            output: Arc::new(Mutex::new(None)),
        }
    }

    pub fn request_id(&self) -> u64 {
        self.request_id
    }

    /// Offers an output without waiting. The reader keeps the collector after the request
    /// finished, so the processor and the reader share it.
    pub fn put(&self, output: RequestOutput, aggregate: bool) {
        let mut slot = self.output.lock().unwrap();
        match slot.as_mut() {
            None => *slot = Some(Ok(output)),
            Some(Ok(earlier)) => earlier.add(output, aggregate),
            Some(Err(_)) => {}
        }
    }

    /// Polls for a request output. Use try_get_nowait to also observe engine failures.
    pub fn get_nowait(&self) -> Option<RequestOutput> {
        let mut slot = self.output.lock().unwrap();
        if matches!(*slot, Some(Err(_))) {
            return None;
        }
        slot.take().and_then(Result::ok)
    }

    pub fn try_get_nowait(&self) -> Result<Option<RequestOutput>> {
        self.output.lock().unwrap().take().transpose()
    }
}

/// Turns the engine core's step outputs into request outputs, as vLLM's `OutputProcessor`.
#[derive(Default)]
pub struct OutputProcessor {
    request_states: HashMap<u64, RequestState>,
}

#[derive(Debug, Default)]
pub struct OutputProcessorOutput {
    pub request_outputs: Vec<RequestOutput>,
    pub reqs_to_abort: Vec<u64>,
}

impl OutputProcessor {
    pub fn add_request(
        &mut self,
        request_id: u64,
        prompt_token_ids: Vec<u32>,
        params: &SamplingParams,
        queue: Option<RequestOutputCollector>,
    ) {
        self.request_states.insert(
            request_id,
            RequestState {
                prompt_token_ids,
                detokenizer: IncrementalDetokenizer::default(),
                num_cached_tokens: 0,
                output_kind: params.output_kind,
                stop: params.stop.clone(),
                include_stop_str: params.include_stop_str_in_output,
                queue,
            },
        );
    }

    pub fn has_request(&self, request_id: u64) -> bool {
        self.request_states.contains_key(&request_id)
    }

    pub fn get_num_unfinished_requests(&self) -> usize {
        self.request_states.len()
    }

    pub(super) fn get_num_queued_tokens(&self) -> usize {
        self.request_states
            .values()
            .filter(|state| state.detokenizer.token_ids.is_empty())
            .map(|state| state.prompt_token_ids.len())
            .sum()
    }

    pub(crate) fn propagate_error(&mut self, cause: &str) {
        for (_, state) in self.request_states.drain() {
            if let Some(queue) = state.queue {
                *queue.output.lock().unwrap() = Some(Err(Error::Engine(cause.to_owned())));
            }
        }
    }

    pub fn get_nowait(&mut self, request_id: u64) -> Option<RequestOutput> {
        self.request_states
            .get(&request_id)?
            .queue
            .as_ref()?
            .get_nowait()
    }

    /// Gives each request's reader a final output that says it was aborted; returns the ids for
    /// the engine core to drop.
    pub fn abort_requests(&mut self, request_ids: &[u64]) -> Vec<u64> {
        request_ids
            .iter()
            .filter_map(|&request_id| {
                let mut state = self.request_states.remove(&request_id)?;
                if let Some(queue) = &state.queue {
                    let delta = state.output_kind == RequestOutputKind::Delta;
                    state.detokenizer.flush();
                    let end = state.detokenizer.text.len();
                    let (text, token_ids) = state.detokenizer.output(end, delta, false);
                    queue.put(
                        RequestOutput {
                            request_id,
                            prompt_token_ids: state.prompt_token_ids,
                            outputs: vec![CompletionOutput {
                                index: 0,
                                text,
                                token_ids,
                                finish_reason: Some(FinishReason::Aborted),
                                stop_reason: None,
                            }],
                            finished: true,
                            num_cached_tokens: state.num_cached_tokens,
                            metrics: RequestTimings::default(),
                        },
                        delta,
                    );
                }
                Some(request_id)
            })
            .collect()
    }

    /// Decodes each request's new tokens, builds its request output and offers it to the request's
    /// reader, or returns it when the request has none. The only loop over a step's outputs.
    pub fn process_outputs(
        &mut self,
        engine_core_outputs: &EngineCoreOutputs,
        tokenizer: &Tokenizer,
    ) -> Result<OutputProcessorOutput> {
        let mut result = OutputProcessorOutput::default();
        for output in &engine_core_outputs.outputs {
            let Some(state) = self.request_states.get_mut(&output.request_id) else {
                // The output of a request that was aborted.
                continue;
            };
            let mut finish_reason = output.finish_reason;
            let mut stop_reason = output.stop_reason.clone();
            if output.num_cached_tokens > 0 || state.detokenizer.token_ids.is_empty() {
                state.num_cached_tokens = output.num_cached_tokens;
            }
            let detokenizer = &mut state.detokenizer;
            let before = detokenizer.text.len();
            for &id in &output.new_token_ids {
                detokenizer.push(id, &tokenizer.decode_token(id)?);
            }
            if output.finished() {
                detokenizer.flush();
            }
            let mut end = detokenizer.text.len();
            if let Some((at, stop)) = detokenizer.check_stop_strings(&state.stop, before) {
                end = at
                    + if state.include_stop_str {
                        stop.len()
                    } else {
                        0
                    };
                finish_reason = Some(FinishReason::Stop);
                stop_reason = Some(StopReason::String(stop.to_owned()));
                if !output.finished() {
                    result.reqs_to_abort.push(output.request_id);
                }
            } else if !output.finished() && !state.include_stop_str {
                end = detokenizer.committed_end(&state.stop);
            }
            let finished = finish_reason.is_some();
            if !finished && state.output_kind == RequestOutputKind::FinalOnly {
                continue;
            }
            let delta = state.output_kind == RequestOutputKind::Delta;
            let (text, token_ids) = detokenizer.output(end, delta, !state.stop.is_empty());
            let request_output = RequestOutput {
                request_id: output.request_id,
                prompt_token_ids: state.prompt_token_ids.clone(),
                outputs: vec![CompletionOutput {
                    index: 0,
                    text,
                    token_ids,
                    finish_reason,
                    stop_reason,
                }],
                finished,
                num_cached_tokens: state.num_cached_tokens,
                metrics: output.timings,
            };
            if let Some(queue) = &state.queue {
                queue.put(request_output, delta);
            } else {
                result.request_outputs.push(request_output);
            }
            if finished {
                self.request_states.remove(&output.request_id);
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::EngineCoreOutput;
    use crate::metrics::RequestTimings;

    #[test]
    fn a_slow_reader_never_sees_an_excluded_stop_or_loses_its_reason() {
        let tokenizer = Tokenizer::test_vocab();
        for output_kind in [
            RequestOutputKind::Delta,
            RequestOutputKind::Cumulative,
            RequestOutputKind::FinalOnly,
        ] {
            for include in [false, true] {
                for slow in [false, true] {
                    let mut processor = OutputProcessor::default();
                    let queue = RequestOutputCollector::new(7);
                    let params = SamplingParams {
                        output_kind,
                        include_stop_str_in_output: include,
                        stop: vec!["abc".into(), "ab".into(), "b".into()],
                        ..SamplingParams::default()
                    };
                    processor.add_request(7, vec![0], &params, Some(queue.clone()));
                    for (i, token) in [2, 0, 1].into_iter().enumerate() {
                        let outputs = EngineCoreOutputs {
                            outputs: vec![EngineCoreOutput {
                                request_id: 7,
                                new_token_ids: vec![token],
                                finish_reason: None,
                                stop_reason: None,
                                num_cached_tokens: if i == 0 { 4 } else { 0 },
                                timings: RequestTimings::default(),
                            }],
                        };
                        let result = processor.process_outputs(&outputs, &tokenizer).unwrap();
                        if i < 2 {
                            assert!(result.reqs_to_abort.is_empty());
                            if !slow {
                                let output = queue.get_nowait();
                                if output_kind == RequestOutputKind::FinalOnly {
                                    assert!(output.is_none());
                                } else if !include {
                                    let visible = &output.unwrap().outputs[0];
                                    assert!(!visible.text.contains('a'));
                                    assert!(!visible.token_ids.contains(&0));
                                }
                            }
                        } else {
                            assert_eq!(result.reqs_to_abort, [7]);
                        }
                    }
                    let result = queue.get_nowait().unwrap();
                    assert!(result.finished);
                    assert_eq!(result.num_cached_tokens, 4);
                    let out = &result.outputs[0];
                    assert_eq!(out.stop_reason, Some(StopReason::String("ab".into())));
                    if slow || output_kind != RequestOutputKind::Delta {
                        assert_eq!(out.text, if include { "cab" } else { "c" });
                        assert_eq!(out.token_ids, if include { vec![2, 0, 1] } else { vec![2] });
                    } else {
                        assert_eq!(out.text, if include { "b" } else { "" });
                    }
                    assert!(!processor.has_request(7));
                }
            }
        }
    }

    #[test]
    fn byte_offsets_span_tokens_and_truncate_inside_a_token() {
        let mut decoder = IncrementalDetokenizer::default();
        decoder.push(0, &[0xe2]);
        assert_eq!(decoder.output(0, true, true), (String::new(), vec![]));
        decoder.push(1, &[0x82, 0xac]);
        assert_eq!(
            decoder.output(3, true, true),
            ("\u{20ac}".into(), vec![0, 1])
        );
        decoder.push(2, "x\u{fffd}STOP!".as_bytes());
        let stops = vec!["STOP".into()];
        let (at, _) = decoder.check_stop_strings(&stops, 3).unwrap();
        assert_eq!(decoder.output(at, true, true), ("x\u{fffd}".into(), vec![]));
    }
}
