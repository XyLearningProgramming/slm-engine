use crate::engine::CacheStore;
use crate::engine::ForwardContext;
use crate::kernels;

/// One sequence's recurrent state in one layer: the layer's floats, split into the pieces that
/// fit the pool blocks of the state page. The convolution window can span many pieces.
pub struct DeltaNetState<'a> {
    chunks: &'a mut [&'a mut [f32]],
    chunk: usize,
    n_heads: usize,
    head_dim: usize,
    conv_width: usize,
    conv_kernel: usize,
}

impl<'a> DeltaNetState<'a> {
    pub fn floats(n_heads: usize, head_dim: usize, conv_width: usize, conv_kernel: usize) -> usize {
        n_heads * head_dim * head_dim + (conv_kernel - 1) * conv_width
    }

    fn new(
        chunks: &'a mut [&'a mut [f32]],
        n_heads: usize,
        head_dim: usize,
        conv_width: usize,
        conv_kernel: usize,
    ) -> Self {
        let chunk = chunks.first().map_or(0, |c| c.len());
        assert!(
            chunks.iter().all(|c| c.len() <= chunk),
            "a state page's blocks hold equally many floats"
        );
        Self {
            chunks,
            chunk,
            n_heads,
            head_dim,
            conv_width,
            conv_kernel,
        }
    }

    fn conv_offset(&self) -> usize {
        self.n_heads * self.head_dim * self.head_dim
    }

    fn conv_len(&self) -> usize {
        (self.conv_kernel - 1) * self.conv_width
    }

    fn set(&mut self, offset: usize, value: f32) {
        self.chunks[offset / self.chunk][offset % self.chunk] = value;
    }

    fn row_mut(&mut self, offset: usize) -> (&mut [f32], &mut [f32]) {
        let (block, at) = (offset / self.chunk, offset % self.chunk);
        let first_len = (self.chunk - at).min(self.head_dim);
        let (before, after) = self.chunks.split_at_mut(block + 1);
        let first = &mut before[block][at..at + first_len];
        let rest = if first_len < self.head_dim {
            &mut after[0][..self.head_dim - first_len]
        } else {
            &mut []
        };
        (first, rest)
    }

    fn at(&self, offset: usize) -> f32 {
        self.chunks[offset / self.chunk][offset % self.chunk]
    }

    fn row(&self, offset: usize) -> (&[f32], &[f32]) {
        let (block, at) = (offset / self.chunk, offset % self.chunk);
        let first = &self.chunks[block][at..];
        if at + self.head_dim <= self.chunk {
            (&first[..self.head_dim], &[])
        } else {
            (
                first,
                &self.chunks[block + 1][..self.head_dim - first.len()],
            )
        }
    }
}

/// One delta-net layer's weights, shape and working buffers, as the kernel reads them; vLLM's
/// op takes a layer name instead and looks the layer up in the forward context.
pub(crate) struct DeltaNetLayer<'a> {
    pub dt_bias: &'a [f32],
    pub a: &'a [f32],
    pub conv_weight: &'a [f32],
    pub n_heads: usize,
    pub n_k_heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub conv: &'a mut [f32],
    pub eps: f32,
    pub state: (usize, usize),
}

/// The recurrent step of a gated delta net over the whole step, one sequence at a time and in
/// token order: the short causal convolution, the L2-normalized q and k, the decay of the
/// recurrent state by the token's gate with the token written into it, then the output read from
/// the state. `mixed_qkv`, `b` and `a` hold one row per token and `core_attn_out` receives one
/// row of `n_heads * head_dim` per token. A sequence's state before the step is read from its
/// read page and the new state written to its other page, so a prefix shared by several
/// sequences is read through one borrowed pair of pages at a time. The shape of vLLM's
/// `cpu_gdn_attention_core`.
pub(crate) fn delta_net(
    mixed_qkv: &[f32],
    b: &[f32],
    a: &[f32],
    core_attn_out: &mut [f32],
    mut layer: DeltaNetLayer<'_>,
    ctx: &ForwardContext,
    caches: &mut CacheStore<'_>,
) {
    let width = layer.conv.len();
    let heads = layer.n_heads;
    let value_dim = heads * layer.head_dim;
    for seq in 0..ctx.sequences() {
        let first = ctx.queries[seq] as usize;
        let last = ctx.queries[seq + 1] as usize;
        if first == last {
            continue;
        }
        let (read, write) = ctx.state_blocks_of(seq, layer.state.0);
        let (mut previous_chunks, mut block_chunks) =
            caches.state_pair(layer.state.0, layer.state.1, read, write);
        let mut state = DeltaNetState::new(
            &mut block_chunks,
            layer.n_heads,
            layer.head_dim,
            width,
            layer.conv_kernel,
        );
        let previous = DeltaNetState::new(
            &mut previous_chunks,
            layer.n_heads,
            layer.head_dim,
            width,
            layer.conv_kernel,
        );
        for i in first..last {
            layer.token(
                &mut state,
                (&previous, i == first),
                &mixed_qkv[i * width..][..width],
                &b[i * heads..][..heads],
                &a[i * heads..][..heads],
                &mut core_attn_out[i * value_dim..][..value_dim],
            );
        }
    }
}

impl DeltaNetLayer<'_> {
    fn token(
        &mut self,
        state: &mut DeltaNetState<'_>,
        previous: (&DeltaNetState<'_>, bool),
        qkv: &[f32],
        betas: &[f32],
        alphas: &[f32],
        o: &mut [f32],
    ) {
        let hd = self.head_dim;
        let key_dim = self.n_k_heads * hd;
        let width = self.conv.len();
        let kernel = self.conv_kernel;
        let (previous, starts_the_step) = previous;
        let conv_len = state.conv_len();
        let conv_offset = state.conv_offset();
        let conv = &mut self.conv[..];
        for (c, ((out, x), weights)) in conv
            .iter_mut()
            .zip(qkv)
            .zip(self.conv_weight.chunks_exact(kernel))
            .enumerate()
        {
            let mut acc = 0.0f32;
            for (j, &weight) in weights.iter().enumerate() {
                let input = if j + 1 < kernel {
                    let at = conv_offset + j * width + c;
                    if starts_the_step {
                        previous.at(at)
                    } else {
                        state.at(at)
                    }
                } else {
                    *x
                };
                acc += weight * input;
            }
            *out = kernels::silu(acc);
        }
        for at in conv_offset..conv_offset + conv_len - width {
            let value = if starts_the_step {
                previous.at(at + width)
            } else {
                state.at(at + width)
            };
            state.set(at, value);
        }
        for (c, &x) in qkv.iter().enumerate() {
            state.set(conv_offset + conv_len - width + c, x);
        }

        for h in 0..self.n_k_heads {
            kernels::l2_norm(&mut conv[h * hd..][..hd], self.eps);
        }
        for h in 0..self.n_k_heads {
            kernels::l2_norm(&mut conv[key_dim + h * hd..][..hd], self.eps);
        }

        let scale = 1.0 / (hd as f32).sqrt();
        for h in 0..self.n_heads {
            let q = &conv[h * hd..][..hd];
            let k = &conv[key_dim + h * hd..][..hd];
            let v = &conv[2 * key_dim + h * hd..][..hd];
            let beta = kernels::sigmoid(betas[h]);
            let decay = (self.a[h] * kernels::softplus(alphas[h] + self.dt_bias[h])).exp();
            let offset = h * hd * hd;
            for (j, &v_j) in v.iter().enumerate() {
                let (first, rest) = state.row_mut(offset + j * hd);
                if starts_the_step {
                    let (old_first, old_rest) = previous.row(offset + j * hd);
                    for (value, &old) in first.iter_mut().zip(old_first) {
                        *value = decay * old;
                    }
                    for (value, &old) in rest.iter_mut().zip(old_rest) {
                        *value = decay * old;
                    }
                } else {
                    for value in first.iter_mut() {
                        *value *= decay;
                    }
                    for value in rest.iter_mut() {
                        *value *= decay;
                    }
                }
                let mut sum = 0.0f64;
                for (i, &m) in first.iter().enumerate() {
                    sum += f64::from(m * k[i]);
                }
                for (i, &m) in rest.iter().enumerate() {
                    sum += f64::from(m * k[first.len() + i]);
                }
                let d = (v_j - sum as f32) * beta;
                for (value, &ki) in first.iter_mut().zip(k) {
                    *value += ki * d;
                }
                for (value, &ki) in rest.iter_mut().zip(&k[first.len()..]) {
                    *value += ki * d;
                }
            }
            for j in 0..hd {
                let row = state.row(offset + j * hd);
                let mut sum = 0.0f64;
                for (i, &m) in row.0.iter().enumerate() {
                    sum += f64::from(m * q[i]);
                }
                for (i, &m) in row.1.iter().enumerate() {
                    sum += f64::from(m * q[row.0.len() + i]);
                }
                o[h * hd + j] = sum as f32 * scale;
            }
        }
    }
}
