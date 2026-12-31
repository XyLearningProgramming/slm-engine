use super::state::DeltaNetLayer;
use super::state::DeltaNetRead;
use super::state::DeltaNetState;
#[cfg(target_arch = "x86_64")]
use super::state::PageView;
use crate::kernels;

/// One head's gates for a token: how much the state decays before the token writes into it,
/// and how strongly it writes.
#[derive(Clone)]
pub(super) struct Gates {
    pub beta: f32,
    pub decay: f32,
}

/// The state page's history as the token's shared step reads and writes it; the offsets are
/// into the whole page.
pub(super) trait History {
    fn read(&self, offset: usize) -> f32;
    fn write(&mut self, offset: usize, value: f32);
}

impl History for DeltaNetState<'_, '_> {
    fn read(&self, offset: usize) -> f32 {
        self.at(offset)
    }

    fn write(&mut self, offset: usize, value: f32) {
        self.set(offset, value)
    }
}

#[cfg(target_arch = "x86_64")]
impl History for PageView<'_> {
    fn read(&self, offset: usize) -> f32 {
        self.at(offset)
    }

    fn write(&mut self, offset: usize, value: f32) {
        self.set(offset, value)
    }
}

/// The part of a token's step that both variants share: the short causal convolution over
/// the history rows and the token's row, the history shift, the L2-normalized q and k heads,
/// and the per-head gates. Fills the layer's working row — q, then k, then v, each head
/// `head_dim` wide — and `gates`.
#[allow(clippy::too_many_arguments)]
pub(super) fn preamble<H: History>(
    layer: &mut DeltaNetLayer<'_>,
    history: &mut H,
    previous: &DeltaNetRead<'_>,
    starts_the_step: bool,
    qkv: &[f32],
    betas: &[f32],
    alphas: &[f32],
    gates: &mut [Gates],
) {
    let hd = layer.head_dim;
    let key_dim = layer.n_k_heads * hd;
    let width = layer.conv.len();
    let kernel = layer.conv_kernel;
    let matrix = layer.n_heads * hd * hd;
    let conv_len = (kernel - 1) * width;
    let conv = &mut layer.conv[..];
    for (c, ((out, x), weights)) in conv
        .iter_mut()
        .zip(qkv)
        .zip(layer.conv_weight.chunks_exact(kernel))
        .enumerate()
    {
        let mut acc = 0.0f32;
        for (j, &weight) in weights.iter().enumerate() {
            let input = if j + 1 < kernel {
                let at = matrix + j * width + c;
                if starts_the_step {
                    previous.at(at)
                } else {
                    history.read(at)
                }
            } else {
                *x
            };
            acc += weight * input;
        }
        *out = kernels::silu(acc);
    }
    for at in matrix..matrix + conv_len - width {
        let value = if starts_the_step {
            previous.at(at + width)
        } else {
            history.read(at + width)
        };
        history.write(at, value);
    }
    for (c, &x) in qkv.iter().enumerate() {
        history.write(matrix + conv_len - width + c, x);
    }

    for h in 0..layer.n_k_heads {
        kernels::l2_norm(&mut conv[h * hd..][..hd], layer.eps);
    }
    for h in 0..layer.n_k_heads {
        kernels::l2_norm(&mut conv[key_dim + h * hd..][..hd], layer.eps);
    }
    for h in 0..layer.n_heads {
        gates[h] = Gates {
            beta: kernels::sigmoid(betas[h]),
            decay: (layer.a[h] * kernels::softplus(alphas[h] + layer.dt_bias[h])).exp(),
        };
    }
}
