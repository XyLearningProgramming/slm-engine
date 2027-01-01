use super::preamble::Gates;
use super::preamble::preamble;
use super::preamble::save_history;
use super::state::DeltaNetLayer;
use super::state::DeltaNetRead;
use super::state::DeltaNetState;
use super::state::StepPages;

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
    let mut gates = vec![
        Gates {
            beta: 0.0,
            decay: 0.0
        };
        heads
    ];
    for seq in 0..queries.len() - 1 {
        let first = queries[seq] as usize;
        let last = queries[seq + 1] as usize;
        if first == last {
            continue;
        }
        let (read, write) = pages.sequence(seq);
        let previous = DeltaNetRead::new(read, layer.head_dim);
        save_history(
            &layer,
            &previous,
            write,
            &mixed_qkv[first * width..last * width],
        );
        let mut state = DeltaNetState::new(write, layer.head_dim);
        for i in first..last {
            layer.token(
                &mut state,
                (&previous, i == first),
                &mixed_qkv[first * width..(i + 1) * width],
                &b[i * heads..][..heads],
                &a[i * heads..][..heads],
                &mut core_attn_out[i * value_dim..][..value_dim],
                &mut gates,
            );
        }
    }
}

impl DeltaNetLayer<'_> {
    #[allow(clippy::too_many_arguments)]
    fn token(
        &mut self,
        state: &mut DeltaNetState<'_, '_>,
        previous: (&DeltaNetRead<'_>, bool),
        qkv: &[f32],
        betas: &[f32],
        alphas: &[f32],
        o: &mut [f32],
        gates: &mut [Gates],
    ) {
        let hd = self.head_dim;
        let key_dim = self.n_k_heads * hd;
        let (previous, starts_the_step) = previous;
        preamble(self, previous, qkv, betas, alphas, gates);
        let scale = 1.0 / (hd as f32).sqrt();
        let conv = &self.conv[..];
        for h in 0..self.n_heads {
            let q = &conv[h * hd..][..hd];
            let k = &conv[key_dim + h * hd..][..hd];
            let v = &conv[2 * key_dim + h * hd..][..hd];
            let beta = gates[h].beta;
            let decay = gates[h].decay;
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
    use super::super::fixtures;
    use super::*;

    #[test]
    fn one_token_matches_the_reference() {
        let shape = fixtures::small();
        let mut seed = 1;
        let read = fixtures::random_vec(&mut seed, shape.state_floats());
        let (qkv, b, a) = fixtures::rows(&shape, &mut seed, 1);
        let (dt_bias, ssm_a, conv_weight) = fixtures::weights(&shape, 7);
        let sequences = [(&read[..], &qkv[..], &b[..], &a[..])];
        let (out, pages) = fixtures::run(
            delta_net,
            &shape,
            &sequences,
            &dt_bias,
            &ssm_a,
            &conv_weight,
        );
        let (want_out, want_page) =
            fixtures::reference(&shape, &read, &qkv, &b, &a, &dt_bias, &ssm_a, &conv_weight);
        fixtures::close(&out, &want_out);
        fixtures::close(&pages[0], &want_page);
    }

    #[test]
    fn several_tokens_match_the_reference() {
        let shape = fixtures::small();
        let mut seed = 2;
        let read = fixtures::random_vec(&mut seed, shape.state_floats());
        let (qkv, b, a) = fixtures::rows(&shape, &mut seed, 5);
        let (dt_bias, ssm_a, conv_weight) = fixtures::weights(&shape, 7);
        let sequences = [(&read[..], &qkv[..], &b[..], &a[..])];
        let (out, pages) = fixtures::run(
            delta_net,
            &shape,
            &sequences,
            &dt_bias,
            &ssm_a,
            &conv_weight,
        );
        let (want_out, want_page) =
            fixtures::reference(&shape, &read, &qkv, &b, &a, &dt_bias, &ssm_a, &conv_weight);
        fixtures::close(&out, &want_out);
        fixtures::close(&pages[0], &want_page);
    }

    #[test]
    fn prefill_and_repeated_decode_leave_identical_fragmented_history() {
        for kernel in [2, 3, 4, 5] {
            let mut shape = fixtures::small();
            shape.kernel = kernel;
            let len = shape.state_floats();
            shape.pieces = (0..len).step_by(65).map(|at| (len - at).min(65)).collect();
            let mut seed = 53;
            let steps = kernel + 3;
            let read = fixtures::random_vec(&mut seed, len);
            let (qkv, b, a) = fixtures::rows(&shape, &mut seed, steps);
            let (bias, decay, weights) = fixtures::weights(&shape, 9);
            let run = |page: &[f32], start: usize, end: usize| {
                let rows = &qkv[start * shape.width()..end * shape.width()];
                let heads = start * shape.heads..end * shape.heads;
                fixtures::run(
                    delta_net,
                    &shape,
                    &[(page, rows, &b[heads.clone()], &a[heads])],
                    &bias,
                    &decay,
                    &weights,
                )
            };
            let (expected, pages) = run(&read, 0, steps);
            for cut in 1..steps {
                let (mut out, prefix) = run(&read, 0, cut);
                let (suffix, final_pages) = run(&prefix[0], cut, steps);
                out.extend(suffix);
                assert_eq!(out, expected, "kernel {kernel}, cut {cut}");
                assert_eq!(final_pages, pages, "kernel {kernel}, cut {cut}");
            }
        }
    }

    #[test]
    fn three_sequences_of_different_lengths_match_the_reference() {
        let shape = fixtures::small();
        let mut seed = 3;
        let (dt_bias, ssm_a, conv_weight) = fixtures::weights(&shape, 7);
        let mut sequences = Vec::new();
        for tokens in [1, 3, 2] {
            let read = fixtures::random_vec(&mut seed, shape.state_floats());
            let (qkv, b, a) = fixtures::rows(&shape, &mut seed, tokens);
            sequences.push((read, qkv, b, a));
        }
        let borrowed: Vec<_> = sequences
            .iter()
            .map(|(read, qkv, b, a)| (read.as_slice(), qkv.as_slice(), b.as_slice(), a.as_slice()))
            .collect();
        let (out, pages) =
            fixtures::run(delta_net, &shape, &borrowed, &dt_bias, &ssm_a, &conv_weight);
        let mut at = 0;
        for (i, (read, qkv, b, a)) in sequences.iter().enumerate() {
            let count = qkv.len() / shape.width();
            let (want_out, want_page) =
                fixtures::reference(&shape, read, qkv, b, a, &dt_bias, &ssm_a, &conv_weight);
            fixtures::close(&out[at..at + count * shape.value_dim()], &want_out);
            fixtures::close(&pages[i], &want_page);
            at += count * shape.value_dim();
        }
    }

    #[test]
    fn two_sequences_share_one_read_page() {
        let shape = fixtures::small();
        let (dt_bias, ssm_a, conv_weight) = fixtures::weights(&shape, 7);
        let scenario = fixtures::shared_page(&shape, 4);
        let (out, write0, write1, before) =
            fixtures::run_shared(delta_net, &shape, &scenario, &dt_bias, &ssm_a, &conv_weight);
        // Each sequence's answer is what running it alone from the shared page gives, and the
        // shared page is left as it was.
        let (want0, want_page0) = fixtures::reference(
            &shape,
            &scenario.read,
            &scenario.qkv0,
            &scenario.b0,
            &scenario.a0,
            &dt_bias,
            &ssm_a,
            &conv_weight,
        );
        let (want1, want_page1) = fixtures::reference(
            &shape,
            &scenario.read,
            &scenario.qkv1,
            &scenario.b1,
            &scenario.a1,
            &dt_bias,
            &ssm_a,
            &conv_weight,
        );
        fixtures::close(&out[..2 * shape.value_dim()], &want0);
        fixtures::close(&write0, &want_page0);
        fixtures::close(&out[2 * shape.value_dim()..], &want1);
        fixtures::close(&write1, &want_page1);
        assert_eq!(scenario.read, before);
    }

    #[test]
    fn the_real_model_shape_matches_the_reference() {
        let shape = fixtures::real();
        let mut seed = 5;
        let read = fixtures::random_vec(&mut seed, shape.state_floats());
        let (qkv, b, a) = fixtures::rows(&shape, &mut seed, 2);
        let (dt_bias, ssm_a, conv_weight) = fixtures::weights(&shape, 7);
        let sequences = [(&read[..], &qkv[..], &b[..], &a[..])];
        let (out, pages) = fixtures::run(
            delta_net,
            &shape,
            &sequences,
            &dt_bias,
            &ssm_a,
            &conv_weight,
        );
        let (want_out, want_page) =
            fixtures::reference(&shape, &read, &qkv, &b, &a, &dt_bias, &ssm_a, &conv_weight);
        fixtures::close(&out, &want_out);
        fixtures::close(&pages[0], &want_page);
    }
}
