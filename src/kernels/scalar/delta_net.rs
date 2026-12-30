use crate::kernels;

/// One sequence's recurrent state in one layer: the layer's floats, split into the pieces
/// that fit the pool blocks of the state page. The convolution window can span many pieces.
pub struct DeltaNetState<'a, 'b> {
    chunks: &'b mut [&'a mut [f32]],
    chunk: usize,
    n_heads: usize,
    head_dim: usize,
    conv_width: usize,
    conv_kernel: usize,
}

impl<'a, 'b> DeltaNetState<'a, 'b> {
    pub fn floats(n_heads: usize, head_dim: usize, conv_width: usize, conv_kernel: usize) -> usize {
        n_heads * head_dim * head_dim + (conv_kernel - 1) * conv_width
    }

    fn new(
        chunks: &'b mut [&'a mut [f32]],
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

/// One sequence's state page before the step, read only: the same floats in the same pieces
/// as `DeltaNetState` writes, so a page several sequences read is shared between them.
struct DeltaNetRead<'a> {
    chunks: &'a [&'a [f32]],
    chunk: usize,
    head_dim: usize,
}

impl<'a> DeltaNetRead<'a> {
    fn new(chunks: &'a [&'a [f32]], head_dim: usize) -> Self {
        let chunk = chunks.first().map_or(0, |c| c.len());
        assert!(
            chunks.iter().all(|c| c.len() <= chunk),
            "a state page's blocks hold equally many floats"
        );
        Self {
            chunks,
            chunk,
            head_dim,
        }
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

/// One step's state pages of the layer's state group: per sequence, the pieces of the page it
/// reads before the step and the pieces of the page it writes, `pieces` each, in the order of
/// the layer's state. Sequences that resume one prefix read one page, so read pieces are
/// shared; each write page is one sequence's.
pub struct StepPages<'a> {
    reads: Vec<&'a [f32]>,
    writes: Vec<&'a mut [f32]>,
    pieces: usize,
}

impl<'a> StepPages<'a> {
    /// One step's pages from every sequence's pieces: `reads` and `writes` sequence by
    /// sequence, `pieces` pieces per page.
    pub fn new(reads: Vec<&'a [f32]>, writes: Vec<&'a mut [f32]>, pieces: usize) -> Self {
        assert_eq!(
            reads.len(),
            writes.len(),
            "one read page and one write page per sequence"
        );
        assert!(
            pieces > 0 && reads.len().is_multiple_of(pieces),
            "whole pages of {pieces} pieces"
        );
        Self {
            reads,
            writes,
            pieces,
        }
    }

    /// `sequence`'s pages for this step: the pieces it reads and the pieces it writes.
    pub fn sequence(&mut self, sequence: usize) -> (&[&'a [f32]], &mut [&'a mut [f32]]) {
        let at = sequence * self.pieces;
        let end = at + self.pieces;
        (&self.reads[at..end], &mut self.writes[at..end])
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
}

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
    mut layer: DeltaNetLayer<'_>,
    queries: &[u32],
    mut pages: StepPages<'_>,
) {
    let width = layer.conv.len();
    let heads = layer.n_heads;
    let value_dim = heads * layer.head_dim;
    for seq in 0..queries.len() - 1 {
        let first = queries[seq] as usize;
        let last = queries[seq + 1] as usize;
        if first == last {
            continue;
        }
        let (read, write) = pages.sequence(seq);
        let previous = DeltaNetRead::new(read, layer.head_dim);
        let mut state = DeltaNetState::new(
            write,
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
        state: &mut DeltaNetState<'_, '_>,
        previous: (&DeltaNetRead<'_>, bool),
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

#[cfg(test)]
mod tests {
    use super::*;

    const HEADS: usize = 2;
    const K_HEADS: usize = 2;
    const HD: usize = 8;
    const KERNEL: usize = 4;
    const WIDTH: usize = (2 * K_HEADS + HEADS) * HD;
    const VALUE_DIM: usize = HEADS * HD;
    const STATE_FLOATS: usize = HEADS * HD * HD + (KERNEL - 1) * WIDTH;
    /// Piece lengths of a page: three pieces, the first longest, with a matrix row and the
    /// convolution history both crossing a boundary.
    const PIECE_LEN: usize = 100;
    const EPS: f32 = 1e-6;

    /// Pseudo-random floats in [-1, 1), the same values on every run.
    fn random_vec(seed: &mut u64, len: usize) -> Vec<f32> {
        (0..len)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((*seed >> 33) as f32) / (1u64 << 31) as f32 - 1.0
            })
            .collect()
    }

    fn weights(seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut seed = seed;
        (
            random_vec(&mut seed, HEADS),
            random_vec(&mut seed, HEADS),
            random_vec(&mut seed, WIDTH * KERNEL),
        )
    }

    fn rows(seed: &mut u64, tokens: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        (
            random_vec(seed, tokens * WIDTH),
            random_vec(seed, tokens * HEADS),
            random_vec(seed, tokens * HEADS),
        )
    }

    fn softplus(x: f64) -> f64 {
        if x > 20.0 { x } else { x.exp().ln_1p() }
    }

    /// The plainly written per-token reference: the short causal convolution over the history
    /// rows and the token's row, the L2-normalized q and k heads, the recurrent state decayed
    /// by the token's gate with the token written into it, and the output read from the state.
    /// The state is one head_dim by head_dim matrix per head, row j a value row and column i a
    /// key column; the history holds the kernel-1 rows before the token, oldest first.
    #[allow(clippy::too_many_arguments)]
    fn reference_token(
        state: &mut [f64],
        history: &mut [f64],
        qkv: &[f32],
        b: &[f32],
        a: &[f32],
        dt_bias: &[f32],
        ssm_a: &[f32],
        conv_weight: &[f32],
        out: &mut [f32],
    ) {
        let key_dim = K_HEADS * HD;
        let mut conv = vec![0.0f64; WIDTH];
        for c in 0..WIDTH {
            let mut acc = 0.0f64;
            for j in 0..KERNEL {
                let input = if j + 1 == KERNEL {
                    f64::from(qkv[c])
                } else {
                    history[j * WIDTH + c]
                };
                acc += f64::from(conv_weight[c * KERNEL + j]) * input;
            }
            conv[c] = acc / (1.0 + (-acc).exp());
        }
        let norm = |conv: &mut [f64], at: usize| {
            let sum: f64 = (0..HD).map(|i| conv[at + i] * conv[at + i]).sum();
            let scale = 1.0 / (sum + f64::from(EPS)).sqrt();
            for i in 0..HD {
                conv[at + i] *= scale;
            }
        };
        for h in 0..K_HEADS {
            norm(&mut conv, h * HD);
            norm(&mut conv, key_dim + h * HD);
        }
        for h in 0..HEADS {
            let beta = 1.0 / (1.0 + (-f64::from(b[h])).exp());
            let decay = (f64::from(ssm_a[h]) * softplus(f64::from(a[h] + dt_bias[h]))).exp();
            let offset = h * HD * HD;
            let k = |i: usize| conv[key_dim + h * HD + i];
            let v = |j: usize| conv[2 * key_dim + h * HD + j];
            for j in 0..HD {
                for i in 0..HD {
                    state[offset + j * HD + i] *= decay;
                }
                let sum: f64 = (0..HD).map(|i| state[offset + j * HD + i] * k(i)).sum();
                let d = (v(j) - sum) * beta;
                for i in 0..HD {
                    state[offset + j * HD + i] += k(i) * d;
                }
            }
            for j in 0..HD {
                let sum: f64 = (0..HD)
                    .map(|i| state[offset + j * HD + i] * conv[h * HD + i])
                    .sum();
                out[h * HD + j] = (sum / (HD as f64).sqrt()) as f32;
            }
        }
        history.copy_within(WIDTH.., 0);
        for c in 0..WIDTH {
            history[(KERNEL - 2) * WIDTH + c] = f64::from(qkv[c]);
        }
    }

    /// The reference's answer for one sequence: its output rows and the page it leaves behind.
    fn reference(
        read: &[f32],
        qkv: &[f32],
        b: &[f32],
        a: &[f32],
        dt_bias: &[f32],
        ssm_a: &[f32],
        conv_weight: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let tokens = qkv.len() / WIDTH;
        let mut page: Vec<f64> = read.iter().map(|v| f64::from(*v)).collect();
        let mut out = vec![0.0f32; tokens * VALUE_DIM];
        for t in 0..tokens {
            let (state, history) = page.split_at_mut(HEADS * HD * HD);
            reference_token(
                state,
                history,
                &qkv[t * WIDTH..][..WIDTH],
                &b[t * HEADS..][..HEADS],
                &a[t * HEADS..][..HEADS],
                dt_bias,
                ssm_a,
                conv_weight,
                &mut out[t * VALUE_DIM..][..VALUE_DIM],
            );
        }
        (out, page.into_iter().map(|v| v as f32).collect())
    }

    /// One sequence as `run` takes it: its read page and its token rows.
    type Sequence<'a> = (&'a [f32], &'a [f32], &'a [f32], &'a [f32]);

    /// Calls the kernel over the given sequences, each reading its own page and writing a fresh
    /// one split the way the pool splits it, and returns the output rows of all sequences in
    /// order and the pages written.
    fn run(
        sequences: &[Sequence<'_>],
        dt_bias: &[f32],
        ssm_a: &[f32],
        conv_weight: &[f32],
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        let tokens: usize = sequences
            .iter()
            .map(|(_, qkv, _, _)| qkv.len() / WIDTH)
            .sum();
        let mut qkv = Vec::with_capacity(tokens * WIDTH);
        let mut b = Vec::with_capacity(tokens * HEADS);
        let mut a = Vec::with_capacity(tokens * HEADS);
        let mut reads = Vec::with_capacity(3 * sequences.len());
        let mut writes: Vec<&mut [f32]> = Vec::with_capacity(3 * sequences.len());
        let mut pages = Vec::with_capacity(sequences.len());
        let mut queries = vec![0u32];
        let mut total = 0;
        for (read, rows, betas, alphas) in sequences {
            let count = rows.len() / WIDTH;
            total += count;
            queries.push(total as u32);
            qkv.extend_from_slice(rows);
            b.extend_from_slice(betas);
            a.extend_from_slice(alphas);
            reads.push(&read[..PIECE_LEN]);
            reads.push(&read[PIECE_LEN..2 * PIECE_LEN]);
            reads.push(&read[2 * PIECE_LEN..]);
            pages.push(vec![0.0f32; STATE_FLOATS]);
        }
        for page in pages.iter_mut() {
            let (first, rest) = page.split_at_mut(PIECE_LEN);
            let (second, third) = rest.split_at_mut(PIECE_LEN);
            writes.push(first);
            writes.push(second);
            writes.push(third);
        }
        let mut out = vec![0.0f32; tokens * VALUE_DIM];
        let mut conv = vec![0.0f32; WIDTH];
        delta_net(
            &qkv,
            &b,
            &a,
            &mut out,
            DeltaNetLayer {
                dt_bias,
                a: ssm_a,
                conv_weight,
                n_heads: HEADS,
                n_k_heads: K_HEADS,
                head_dim: HD,
                conv_kernel: KERNEL,
                conv: &mut conv,
                eps: EPS,
            },
            &queries,
            StepPages::new(reads, writes, 3),
        );
        (out, pages)
    }

    fn close(got: &[f32], want: &[f32]) {
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-4, "{g} vs {w}");
        }
    }

    #[test]
    fn one_token_matches_the_reference() {
        let mut seed = 1;
        let read = random_vec(&mut seed, STATE_FLOATS);
        let (qkv, b, a) = rows(&mut seed, 1);
        let (dt_bias, ssm_a, conv_weight) = weights(7);
        let (out, pages) = run(&[(&read, &qkv, &b, &a)], &dt_bias, &ssm_a, &conv_weight);
        let (want_out, want_page) = reference(&read, &qkv, &b, &a, &dt_bias, &ssm_a, &conv_weight);
        close(&out, &want_out);
        close(&pages[0], &want_page);
    }

    #[test]
    fn several_tokens_match_the_reference() {
        let mut seed = 2;
        let read = random_vec(&mut seed, STATE_FLOATS);
        let (qkv, b, a) = rows(&mut seed, 5);
        let (dt_bias, ssm_a, conv_weight) = weights(7);
        let (out, pages) = run(&[(&read, &qkv, &b, &a)], &dt_bias, &ssm_a, &conv_weight);
        let (want_out, want_page) = reference(&read, &qkv, &b, &a, &dt_bias, &ssm_a, &conv_weight);
        close(&out, &want_out);
        close(&pages[0], &want_page);
    }

    #[test]
    fn three_sequences_of_different_lengths_match_the_reference() {
        let mut seed = 3;
        let (dt_bias, ssm_a, conv_weight) = weights(7);
        let mut sequences = Vec::new();
        let mut expected = Vec::new();
        for tokens in [1, 3, 2] {
            let read = random_vec(&mut seed, STATE_FLOATS);
            let (qkv, b, a) = rows(&mut seed, tokens);
            expected.push(reference(
                &read,
                &qkv,
                &b,
                &a,
                &dt_bias,
                &ssm_a,
                &conv_weight,
            ));
            sequences.push((read, qkv, b, a));
        }
        let borrowed: Vec<_> = sequences
            .iter()
            .map(|(read, qkv, b, a)| (read.as_slice(), qkv.as_slice(), b.as_slice(), a.as_slice()))
            .collect();
        let (out, pages) = run(&borrowed, &dt_bias, &ssm_a, &conv_weight);
        let mut at = 0;
        for (i, (want_out, want_page)) in expected.iter().enumerate() {
            let count = borrowed[i].1.len() / WIDTH;
            close(&out[at..at + count * VALUE_DIM], want_out);
            close(&pages[i], want_page);
            at += count * VALUE_DIM;
        }
    }

    #[test]
    fn two_sequences_share_one_read_page() {
        let mut seed = 4;
        let read = random_vec(&mut seed, STATE_FLOATS);
        let before = read.clone();
        let (qkv0, b0, a0) = rows(&mut seed, 2);
        let (qkv1, b1, a1) = rows(&mut seed, 3);
        let (dt_bias, ssm_a, conv_weight) = weights(7);
        let tokens: usize = [qkv0.len(), qkv1.len()].iter().map(|n| n / WIDTH).sum();
        let qkv = [qkv0.clone(), qkv1.clone()].concat();
        let b = [b0.clone(), b1.clone()].concat();
        let a = [a0.clone(), a1.clone()].concat();
        let mut out = vec![0.0f32; tokens * VALUE_DIM];
        let mut conv = vec![0.0f32; WIDTH];
        let mut write0 = vec![0.0f32; STATE_FLOATS];
        let mut write1 = vec![0.0f32; STATE_FLOATS];
        let reads = vec![
            &read[..PIECE_LEN],
            &read[PIECE_LEN..2 * PIECE_LEN],
            &read[2 * PIECE_LEN..],
            &read[..PIECE_LEN],
            &read[PIECE_LEN..2 * PIECE_LEN],
            &read[2 * PIECE_LEN..],
        ];
        let (first0, second0, third0);
        let (first1, second1, third1);
        {
            let (a, rest) = write0.split_at_mut(PIECE_LEN);
            let (b, c) = rest.split_at_mut(PIECE_LEN);
            (first0, second0, third0) = (a, b, c);
            let (a, rest) = write1.split_at_mut(PIECE_LEN);
            let (b, c) = rest.split_at_mut(PIECE_LEN);
            (first1, second1, third1) = (a, b, c);
        }
        delta_net(
            &qkv,
            &b,
            &a,
            &mut out,
            DeltaNetLayer {
                dt_bias: &dt_bias,
                a: &ssm_a,
                conv_weight: &conv_weight,
                n_heads: HEADS,
                n_k_heads: K_HEADS,
                head_dim: HD,
                conv_kernel: KERNEL,
                conv: &mut conv,
                eps: EPS,
            },
            &[0, 2, 5],
            StepPages::new(
                reads,
                vec![first0, second0, third0, first1, second1, third1],
                3,
            ),
        );
        // Each sequence's answer is what running it alone from the shared page gives, and the
        // shared page is left as it was.
        let (want0, want_page0) = reference(&read, &qkv0, &b0, &a0, &dt_bias, &ssm_a, &conv_weight);
        let (want1, want_page1) = reference(&read, &qkv1, &b1, &a1, &dt_bias, &ssm_a, &conv_weight);
        close(&out[..2 * VALUE_DIM], &want0);
        close(&write0, &want_page0);
        close(&out[2 * VALUE_DIM..], &want1);
        close(&write1, &want_page1);
        assert_eq!(read, before);
    }
}
