#[cfg(target_arch = "x86_64")]
mod avx2;

#[cfg(test)]
mod scenarios;

mod scalar;

use crate::kernels::KvLayout;
use crate::kernels::KvView;
use crate::kernels::timing::timed;

/// Writes the keys and values of a step's tokens into their cache slots, packing each row into
/// the cache format. `k_rows` and `v_rows` hold one row of `n_kv_heads * head_dim` values per
/// token; `slot_mapping[t]` is token `t`'s slot, a cache row numbered `block_id * block_tokens
/// + offset` within the pool block's pages. The same write as vLLM's `reshape_and_cache`.
pub fn kv_store(
    k: &mut [u8],
    v: &mut [u8],
    layout: &KvLayout,
    slot_mapping: &[usize],
    k_rows: &[f32],
    v_rows: &[f32],
) {
    timed(
        |times, spent| times.kv_store += spent,
        || scalar::kv_store(k, v, layout, slot_mapping, k_rows, v_rows),
    )
}

/// Attention of every sequence in a step over the paged key/value cache, in one packed call.
/// `q` holds, per query token and head, the query followed by its gate: `[tokens][n_heads][2 *
/// head_dim]`; `out` receives `[tokens][n_heads][head_dim]`, each head scaled by `sigmoid(gate)`.
/// Sequence `b`'s query tokens are `query_start_loc[b]..query_start_loc[b + 1]`, its cache holds
/// `seq_lens[b]` tokens behind its table in `block_tables` (one table of equal length per
/// sequence), and query token `i` of a sequence attends to positions `0..=seq_len - q_len + i`,
/// so a decoding sequence passes one query token and a prefilling one passes its chunk. Work
/// spans the packed batch: one worker owns a complete (token, head) reduction. The packed form
/// of vLLM's `cpu_attention_with_kv_cache`.
pub fn attention(
    out: &mut [f32],
    q: &[f32],
    cache: &KvView,
    n_heads: usize,
    query_start_loc: &[u32],
    seq_lens: &[u32],
    block_tables: &[u32],
) {
    timed(
        |times, spent| times.attention += spent,
        || {
            scalar::attention(
                out,
                q,
                cache,
                n_heads,
                query_start_loc,
                seq_lens,
                block_tables,
            )
        },
    )
}
