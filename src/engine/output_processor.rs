use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::engine::sequence::FinishReason;
use crate::error::Result;
use crate::sampling::RequestOutputKind;
use crate::tokenizer::Tokenizer;

use super::core::{EngineCoreOutput, EngineCoreOutputs};

/// The output of one completion. A request has one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletionOutput {
    pub index: usize,
    pub text: String,
    /// Every token generated so far, or the ones since the output before for `Delta`.
    pub token_ids: Vec<u32>,
    /// Set in the output in which the request stops.
    pub finish_reason: Option<FinishReason>,
}

/// What one step produced for one request, as vLLM's `RequestOutput`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestOutput {
    pub request_id: u64,
    pub prompt_token_ids: Vec<u32>,
    pub outputs: Vec<CompletionOutput>,
    /// Whether the request stopped in this output.
    pub finished: bool,
    /// Prompt tokens a prefix cache hit spared the request.
    pub num_cached_tokens: usize,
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
        } else {
            self.outputs = later.outputs;
        }
        self.finished |= later.finished;
    }
}

/// Turns tokens into text as they arrive, as vLLM's `IncrementalDetokenizer`: it keeps the text
/// of the tokens before `prefix_offset`, and holds back a trailing token whose characters are
/// not complete yet.
struct IncrementalDetokenizer {
    token_ids: Vec<u32>,
    prefix_offset: usize,
    read_offset: usize,
}

impl IncrementalDetokenizer {
    fn update(&mut self, new_token_ids: &[u32]) {
        self.token_ids.extend_from_slice(new_token_ids);
    }

    /// The text of the tokens decoded since the call before, or all of it when `delta` is
    /// false. Nothing is returned while the last tokens do not decode to whole characters,
    /// unless the request finished.
    fn get_next_output_text(
        &mut self,
        tokenizer: &Tokenizer,
        finished: bool,
        delta: bool,
    ) -> Result<String> {
        self.read_offset = self.token_ids.len();
        let mut valid_end = self.read_offset;
        while valid_end > self.prefix_offset
            && !decodes_whole(&self.token_ids[self.prefix_offset..valid_end], tokenizer)
        {
            valid_end -= 1;
        }
        if valid_end == self.prefix_offset && !finished {
            return Ok(String::new());
        }
        let end = if valid_end > self.prefix_offset {
            valid_end
        } else {
            self.read_offset
        };
        let text = if delta {
            tokenizer.decode(&self.token_ids[self.prefix_offset..end])?
        } else {
            tokenizer.decode(&self.token_ids[..end])?
        };
        self.prefix_offset = end;
        self.read_offset = end;
        Ok(text)
    }
}

/// Whether a run of tokens decodes to whole characters.
fn decodes_whole(tokens: &[u32], tokenizer: &Tokenizer) -> bool {
    tokenizer
        .decode(tokens)
        .is_ok_and(|text| !text.contains('\u{FFFD}'))
}

/// What the output processor keeps for one request between its outputs.
struct RequestState {
    prompt_token_ids: Vec<u32>,
    detokenizer: IncrementalDetokenizer,
    num_cached_tokens: usize,
    output_kind: RequestOutputKind,
    queue: Option<RequestOutputCollector>,
}

/// Collects one request's streamed outputs for the code that reads them, as vLLM's
/// `RequestOutputCollector`: one output at a time, merged when the engine produces the next
/// one before the reader took the last.
#[derive(Clone, Default)]
pub struct RequestOutputCollector {
    output: Rc<RefCell<Option<RequestOutput>>>,
}

impl RequestOutputCollector {
    /// Offers an output without waiting. The reader keeps the collector after the request
    /// finished, so the processor and the reader share it.
    pub fn put(&self, output: RequestOutput, aggregate: bool) {
        let mut slot = self.output.borrow_mut();
        match slot.as_mut() {
            None => *slot = Some(output),
            Some(earlier) => earlier.add(output, aggregate),
        }
    }

    /// Takes the output offered, without waiting.
    pub fn get_nowait(&self) -> Option<RequestOutput> {
        self.output.borrow_mut().take()
    }
}

/// Turns the engine core's step outputs into request outputs, as vLLM's `OutputProcessor`.
#[derive(Default)]
pub struct OutputProcessor {
    request_states: HashMap<u64, RequestState>,
}

impl OutputProcessor {
    pub fn add_request(
        &mut self,
        request_id: u64,
        prompt_token_ids: Vec<u32>,
        output_kind: RequestOutputKind,
        queue: Option<RequestOutputCollector>,
    ) {
        self.request_states.insert(
            request_id,
            RequestState {
                prompt_token_ids,
                detokenizer: IncrementalDetokenizer {
                    token_ids: Vec::new(),
                    prefix_offset: 0,
                    read_offset: 0,
                },
                num_cached_tokens: 0,
                output_kind,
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

    /// Takes the output waiting for a request, if any.
    pub fn get_nowait(&mut self, request_id: u64) -> Option<RequestOutput> {
        self.request_states
            .get(&request_id)?
            .queue
            .as_ref()?
            .get_nowait()
    }

    /// Takes requests out of the processor, giving each one's reader a final output that
    /// says it was aborted; returns the ids for the engine core to drop.
    pub fn abort_requests(&mut self, request_ids: &[u64]) -> Vec<u64> {
        request_ids
            .iter()
            .filter_map(|&request_id| {
                let state = self.request_states.remove(&request_id)?;
                if let Some(queue) = &state.queue {
                    queue.put(
                        RequestOutput {
                            request_id,
                            prompt_token_ids: state.prompt_token_ids,
                            outputs: vec![CompletionOutput {
                                index: 0,
                                text: String::new(),
                                token_ids: state.detokenizer.token_ids,
                                finish_reason: Some(FinishReason::Aborted),
                            }],
                            finished: true,
                            num_cached_tokens: state.num_cached_tokens,
                        },
                        false,
                    );
                }
                Some(request_id)
            })
            .collect()
    }

    /// Processes one step's outputs: decodes each request's new tokens, builds its request
    /// output and offers it to the request's reader, or returns it when the request has none.
    /// This is the only loop over a step's outputs.
    pub fn process_outputs(
        &mut self,
        outputs: &EngineCoreOutputs,
        tokenizer: &Tokenizer,
    ) -> Result<Vec<RequestOutput>> {
        let mut request_outputs = Vec::new();
        for output in &outputs.outputs {
            let Some(state) = self.request_states.get_mut(&output.request_id) else {
                // The output of a request that was aborted.
                continue;
            };
            let finished = output.finish_reason.is_some();
            if output.num_cached_tokens > 0 || state.detokenizer.token_ids.is_empty() {
                state.num_cached_tokens = output.num_cached_tokens;
            }
            state.detokenizer.update(&output.new_token_ids);
            if !finished && state.output_kind == RequestOutputKind::FinalOnly {
                continue;
            }
            let delta = state.output_kind == RequestOutputKind::Delta;
            let text = state
                .detokenizer
                .get_next_output_text(tokenizer, finished, delta)?;
            let token_ids = if delta {
                output.new_token_ids.clone()
            } else {
                state.detokenizer.token_ids.clone()
            };
            let request_output = RequestOutput {
                request_id: output.request_id,
                prompt_token_ids: state.prompt_token_ids.clone(),
                outputs: vec![CompletionOutput {
                    index: 0,
                    text,
                    token_ids,
                    finish_reason: output.finish_reason,
                }],
                finished,
                num_cached_tokens: state.num_cached_tokens,
            };
            if let Some(queue) = &state.queue {
                queue.put(request_output, delta);
            } else {
                request_outputs.push(request_output);
            }
            if finished {
                self.request_states.remove(&output.request_id);
            }
        }
        Ok(request_outputs)
    }
}

impl EngineCoreOutput {
    /// Whether the request stopped in this output.
    pub fn finished(&self) -> bool {
        self.finish_reason.is_some()
    }
}
