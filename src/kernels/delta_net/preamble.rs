use super::state::DeltaNetLayer;
use super::state::DeltaNetRead;
use crate::kernels;

/// One head's gates for a token: how much the state decays before the token writes into it,
/// and how strongly it writes.
#[derive(Clone)]
pub(super) struct Gates {
    pub beta: f32,
    pub decay: f32,
}

/// Save just the last kernel - 1 input rows. A short step also needs the end
/// of the previous history. The write page can span several pool blocks.
pub(super) fn save_history(
    layer: &DeltaNetLayer<'_>,
    previous: &DeltaNetRead<'_>,
    write: &mut [&mut [f32]],
    rows: &[f32],
) {
    let matrix = layer.n_heads * layer.head_dim * layer.head_dim;
    let len = (layer.conv_kernel - 1) * layer.conv.len();
    let old = len.saturating_sub(rows.len());
    let tail = &rows[rows.len().saturating_sub(len)..];
    let mut skip = matrix;
    let mut copied = 0;
    for piece in write {
        if skip >= piece.len() {
            skip -= piece.len();
            continue;
        }
        let dst = &mut piece[skip..];
        skip = 0;
        let n = dst.len().min(len - copied);
        let retained = old.saturating_sub(copied).min(n);
        for value in &mut dst[..retained] {
            *value = previous.at(matrix + rows.len() + copied);
            copied += 1;
        }
        if n > retained {
            dst[retained..n].copy_from_slice(&tail[copied - old..][..n - retained]);
            copied += n - retained;
        }
    }
    assert_eq!(copied, len);
}

/// The part of a token's step that both variants share: the short causal convolution over
/// the history rows and the token's row, the L2-normalized q and k heads,
/// and the per-head gates. Fills the layer's working row — q, then k, then v, each head
/// `head_dim` wide — and `gates`.
pub(super) fn preamble(
    layer: &mut DeltaNetLayer<'_>,
    previous: &DeltaNetRead<'_>,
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
    let conv = &mut layer.conv[..];
    // qkv ends at the current token. Once the window fits, all inputs are adjacent.
    let window = &qkv[qkv.len().saturating_sub(kernel * width)..];
    let missing = kernel * width - window.len();
    if kernel == 4 && missing == 0 {
        let (a, rest) = window.split_at(width);
        let (b, rest) = rest.split_at(width);
        let (c, d) = rest.split_at(width);
        for (i, (out, w)) in conv
            .iter_mut()
            .zip(layer.conv_weight.as_chunks::<4>().0)
            .enumerate()
        {
            let mut sum = 0.0;
            sum += w[0] * a[i];
            sum += w[1] * b[i];
            sum += w[2] * c[i];
            sum += w[3] * d[i];
            *out = kernels::silu(sum);
        }
    } else {
        for (c, (out, weights)) in conv
            .iter_mut()
            .zip(layer.conv_weight.chunks_exact(kernel))
            .enumerate()
        {
            let mut acc = 0.0;
            for (j, &weight) in weights.iter().enumerate() {
                let at = j * width + c;
                let input = if at < missing {
                    previous.at(matrix + qkv.len() - width + at)
                } else {
                    window[at - missing]
                };
                acc += weight * input;
            }
            *out = kernels::silu(acc);
        }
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
