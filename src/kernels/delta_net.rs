#[cfg(target_arch = "x86_64")]
mod avx2;
mod preamble;
mod scalar;
mod state;

#[cfg(test)]
mod fixtures;

use crate::kernels::Isa;
use crate::kernels::isa;
use crate::kernels::timing::timed;

pub(crate) use state::DeltaNetLayer;
pub use state::DeltaNetState;
pub use state::StepPages;

/// The recurrent step of a gated delta net over the whole step, one sequence at a time and in
/// token order: the short causal convolution, the L2-normalized q and k, the decay of the
/// recurrent state by the token's gate with the token written into it, then the output read from
/// the state. `mixed_qkv`, `b` and `a` hold one row per token and `core_attn_out` receives one
/// row of `n_heads * head_dim` per token. `queries` is the per-sequence offset table `[B+1]`;
/// `pages` holds, per sequence, the pieces of the state page it reads before the step and the
/// page it writes. The shape of vLLM's `cpu_gdn_attention_core`.
pub(crate) fn delta_net(
    mixed_qkv: &[f32],
    b: &[f32],
    a: &[f32],
    core_attn_out: &mut [f32],
    layer: DeltaNetLayer<'_>,
    queries: &[u32],
    pages: StepPages<'_>,
) {
    timed(
        |times, spent| times.delta_net += spent,
        || match isa() {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => {
                // SAFETY: `isa()` returns `Avx2` only when the CPU reports avx2, fma and f16c.
                unsafe { avx2::delta_net(mixed_qkv, b, a, core_attn_out, layer, queries, pages) }
            }
            Isa::Scalar => scalar::delta_net(mixed_qkv, b, a, core_attn_out, layer, queries, pages),
            #[cfg(not(target_arch = "x86_64"))]
            Isa::Avx2 => scalar::delta_net(mixed_qkv, b, a, core_attn_out, layer, queries, pages),
        },
    )
}
