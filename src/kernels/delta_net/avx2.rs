use super::state::DeltaNetLayer;
use super::state::DeltaNetRead;
use super::state::DeltaNetState;
use super::state::StepPages;
use crate::kernels;
use std::arch::x86_64::*;

/// The AVX2 variant of `scalar::delta_net`: the same loop over sequences and tokens and the
/// same per-token step, with each state row's decay, key dot product, update and query dot
/// product as AVX2 code. Every value the scalar path rounds to `f32` is rounded the same way
/// here, except the two dot products, whose `f64` partial sums are added in a different order.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn delta_net(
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
            // SAFETY: this runs only with avx2, fma and f16c, as the root's `Isa::Avx2` arm checked.
            unsafe {
                token(
                    &mut layer,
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
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn token(
    layer: &mut DeltaNetLayer<'_>,
    state: &mut DeltaNetState<'_, '_>,
    previous: (&DeltaNetRead<'_>, bool),
    qkv: &[f32],
    betas: &[f32],
    alphas: &[f32],
    o: &mut [f32],
) {
    let hd = layer.head_dim;
    let key_dim = layer.n_k_heads * hd;
    let width = layer.conv.len();
    let kernel = layer.conv_kernel;
    let (previous, starts_the_step) = previous;
    let conv_len = state.conv_len();
    let conv_offset = state.conv_offset();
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

    for h in 0..layer.n_k_heads {
        kernels::l2_norm(&mut conv[h * hd..][..hd], layer.eps);
    }
    for h in 0..layer.n_k_heads {
        kernels::l2_norm(&mut conv[key_dim + h * hd..][..hd], layer.eps);
    }

    let scale = 1.0 / (hd as f32).sqrt();
    for h in 0..layer.n_heads {
        let q = &conv[h * hd..][..hd];
        let k = &conv[key_dim + h * hd..][..hd];
        let v = &conv[2 * key_dim + h * hd..][..hd];
        let beta = kernels::sigmoid(betas[h]);
        let decay = (layer.a[h] * kernels::softplus(alphas[h] + layer.dt_bias[h])).exp();
        let offset = h * hd * hd;
        for (j, &v_j) in v.iter().enumerate() {
            let (first, rest) = state.row_mut(offset + j * hd);
            if starts_the_step {
                let (old_first, old_rest) = previous.row(offset + j * hd);
                // SAFETY: this runs only with avx2, fma and f16c, as the root checked.
                unsafe {
                    decay_from(first, old_first, decay);
                    decay_from(rest, old_rest, decay);
                }
            } else {
                // SAFETY: this runs only with avx2, fma and f16c, as the root checked.
                unsafe {
                    decay_in_place(first, decay);
                    decay_in_place(rest, decay);
                }
            }
            let mut sum = 0.0f64;
            // SAFETY: this runs only with avx2, fma and f16c, as the root checked.
            unsafe {
                dot(first, &k[..first.len()], &mut sum);
                dot(rest, &k[first.len()..], &mut sum);
            }
            let d = (v_j - sum as f32) * beta;
            // SAFETY: this runs only with avx2, fma and f16c, as the root checked.
            unsafe {
                update(first, &k[..first.len()], d);
                update(rest, &k[first.len()..], d);
            }
        }
        for j in 0..hd {
            let row = state.row(offset + j * hd);
            let mut sum = 0.0f64;
            // SAFETY: this runs only with avx2, fma and f16c, as the root checked.
            unsafe {
                dot(row.0, &q[..row.0.len()], &mut sum);
                dot(row.1, &q[row.0.len()..], &mut sum);
            }
            o[h * hd + j] = sum as f32 * scale;
        }
    }
}

/// `row`'s values become `decay * old`: one multiplication per value, as the scalar path
/// rounds it, with no fused operation.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn decay_from(row: &mut [f32], old: &[f32], decay: f32) {
    let end = row.len() & !7;
    unsafe {
        let d = _mm256_set1_ps(decay);
        for at in (0..end).step_by(8) {
            let v = _mm256_loadu_ps(old.as_ptr().add(at));
            _mm256_storeu_ps(row.as_mut_ptr().add(at), _mm256_mul_ps(v, d));
        }
    }
    for (value, &o) in row[end..].iter_mut().zip(&old[end..]) {
        *value = decay * o;
    }
}

/// `row`'s values each become `value * decay`: one multiplication per value, as the scalar
/// path rounds it, with no fused operation.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn decay_in_place(row: &mut [f32], decay: f32) {
    let end = row.len() & !7;
    unsafe {
        let d = _mm256_set1_ps(decay);
        for at in (0..end).step_by(8) {
            let v = _mm256_loadu_ps(row.as_ptr().add(at));
            _mm256_storeu_ps(row.as_mut_ptr().add(at), _mm256_mul_ps(v, d));
        }
    }
    for value in &mut row[end..] {
        *value *= decay;
    }
}

/// Adds to `sum` the dot product of `row` with the matching key or query values: each
/// product is an `f32` multiplication as the scalar path rounds it, widened to `f64` and
/// accumulated in four `f64` lanes folded in a fixed order, so only the order of the `f64`
/// additions can differ from the scalar path.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot(row: &[f32], k: &[f32], sum: &mut f64) {
    let end = row.len() & !7;
    unsafe {
        let mut acc = _mm256_setzero_pd();
        for at in (0..end).step_by(8) {
            let m = _mm256_loadu_ps(row.as_ptr().add(at));
            let kk = _mm256_loadu_ps(k.as_ptr().add(at));
            let p = _mm256_mul_ps(m, kk);
            acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_castps256_ps128(p)));
            acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_extractf128_ps(p, 1)));
        }
        if end > 0 {
            let mut lanes = [0.0f64; 4];
            _mm256_storeu_pd(lanes.as_mut_ptr(), acc);
            *sum += (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        }
    }
    for (i, &m) in row[end..].iter().enumerate() {
        *sum += f64::from(m * k[end + i]);
    }
}

/// `row`'s values each become `value + k[i] * d`: a multiplication and an addition per
/// value, as the scalar path rounds them.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn update(row: &mut [f32], k: &[f32], d: f32) {
    let end = row.len() & !7;
    unsafe {
        let dd = _mm256_set1_ps(d);
        for at in (0..end).step_by(8) {
            let v = _mm256_loadu_ps(row.as_ptr().add(at));
            let kk = _mm256_loadu_ps(k.as_ptr().add(at));
            // No fma: the scalar path rounds the product and the sum separately.
            _mm256_storeu_ps(
                row.as_mut_ptr().add(at),
                _mm256_add_ps(v, _mm256_mul_ps(kk, dd)),
            );
        }
    }
    for (value, &ki) in row[end..].iter_mut().zip(&k[end..]) {
        *value += ki * d;
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::super::fixtures;
    use super::super::scalar;
    use super::*;
    use crate::kernels::Isa;
    use crate::kernels::isa;
    use crate::kernels::set_count;

    /// Whether this CPU runs the AVX2 variant, with a printed message when it does not.
    fn avx2() -> bool {
        let has = isa() == Isa::Avx2;
        if !has {
            println!("skipped: the CPU lacks avx2, fma or f16c");
        }
        has
    }

    /// Every value the same `f32`, down to its bits.
    fn bits_equal(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert_eq!(g.to_bits(), w.to_bits(), "{g} vs {w}");
        }
    }

    /// The largest absolute difference between two runs.
    fn deviation(got: &[f32], want: &[f32]) -> f32 {
        got.iter()
            .zip(want)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn one_token_matches_scalar_and_the_reference() {
        if !avx2() {
            return;
        }
        let shape = fixtures::small();
        let mut seed = 1;
        let read = fixtures::random_vec(&mut seed, shape.state_floats());
        let (qkv, b, a) = fixtures::rows(&shape, &mut seed, 1);
        let (dt_bias, ssm_a, conv_weight) = fixtures::weights(&shape, 7);
        let sequences = [(&read[..], &qkv[..], &b[..], &a[..])];
        let (want_out, want_pages) = fixtures::run(
            scalar::delta_net,
            &shape,
            &sequences,
            &dt_bias,
            &ssm_a,
            &conv_weight,
        );
        let (out, pages) = fixtures::run(
            delta_net,
            &shape,
            &sequences,
            &dt_bias,
            &ssm_a,
            &conv_weight,
        );
        bits_equal(&out, &want_out);
        bits_equal(&pages[0], &want_pages[0]);
        let (ref_out, ref_page) =
            fixtures::reference(&shape, &read, &qkv, &b, &a, &dt_bias, &ssm_a, &conv_weight);
        fixtures::close(&out, &ref_out);
        fixtures::close(&pages[0], &ref_page);
    }

    #[test]
    fn several_tokens_match_scalar_and_the_reference() {
        if !avx2() {
            return;
        }
        let shape = fixtures::small();
        let mut seed = 2;
        let read = fixtures::random_vec(&mut seed, shape.state_floats());
        let (qkv, b, a) = fixtures::rows(&shape, &mut seed, 5);
        let (dt_bias, ssm_a, conv_weight) = fixtures::weights(&shape, 7);
        let sequences = [(&read[..], &qkv[..], &b[..], &a[..])];
        let (want_out, want_pages) = fixtures::run(
            scalar::delta_net,
            &shape,
            &sequences,
            &dt_bias,
            &ssm_a,
            &conv_weight,
        );
        let (out, pages) = fixtures::run(
            delta_net,
            &shape,
            &sequences,
            &dt_bias,
            &ssm_a,
            &conv_weight,
        );
        bits_equal(&out, &want_out);
        bits_equal(&pages[0], &want_pages[0]);
        let (ref_out, ref_page) =
            fixtures::reference(&shape, &read, &qkv, &b, &a, &dt_bias, &ssm_a, &conv_weight);
        fixtures::close(&out, &ref_out);
        fixtures::close(&pages[0], &ref_page);
    }

    #[test]
    fn three_sequences_of_different_lengths_match_scalar_and_the_reference() {
        if !avx2() {
            return;
        }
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
        let (want_out, want_pages) = fixtures::run(
            scalar::delta_net,
            &shape,
            &borrowed,
            &dt_bias,
            &ssm_a,
            &conv_weight,
        );
        let (out, pages) =
            fixtures::run(delta_net, &shape, &borrowed, &dt_bias, &ssm_a, &conv_weight);
        bits_equal(&out, &want_out);
        let mut at = 0;
        for (i, (read, qkv, b, a)) in sequences.iter().enumerate() {
            let count = qkv.len() / shape.width();
            bits_equal(&pages[i], &want_pages[i]);
            let (ref_out, ref_page) =
                fixtures::reference(&shape, read, qkv, b, a, &dt_bias, &ssm_a, &conv_weight);
            fixtures::close(&out[at..at + count * shape.value_dim()], &ref_out);
            fixtures::close(&pages[i], &ref_page);
            at += count * shape.value_dim();
        }
    }

    #[test]
    fn two_sequences_share_one_read_page() {
        if !avx2() {
            return;
        }
        let shape = fixtures::small();
        let (dt_bias, ssm_a, conv_weight) = fixtures::weights(&shape, 7);
        let scenario = fixtures::shared_page(&shape, 4);
        let (want_out, want0, want1, before) = fixtures::run_shared(
            scalar::delta_net,
            &shape,
            &scenario,
            &dt_bias,
            &ssm_a,
            &conv_weight,
        );
        let (out, write0, write1, unchanged) =
            fixtures::run_shared(delta_net, &shape, &scenario, &dt_bias, &ssm_a, &conv_weight);
        bits_equal(&out, &want_out);
        bits_equal(&write0, &want0);
        bits_equal(&write1, &want1);
        // Each sequence's answer is what running it alone from the shared page gives, and the
        // shared page is left as it was.
        let (ref0, ref_page0) = fixtures::reference(
            &shape,
            &scenario.read,
            &scenario.qkv0,
            &scenario.b0,
            &scenario.a0,
            &dt_bias,
            &ssm_a,
            &conv_weight,
        );
        let (ref1, ref_page1) = fixtures::reference(
            &shape,
            &scenario.read,
            &scenario.qkv1,
            &scenario.b1,
            &scenario.a1,
            &dt_bias,
            &ssm_a,
            &conv_weight,
        );
        fixtures::close(&out[..2 * shape.value_dim()], &ref0);
        fixtures::close(&write0, &ref_page0);
        fixtures::close(&out[2 * shape.value_dim()..], &ref1);
        fixtures::close(&write1, &ref_page1);
        assert_eq!(scenario.read, before);
        assert_eq!(scenario.read, unchanged);
    }

    #[test]
    fn the_real_model_shape_matches_scalar_and_the_reference() {
        if !avx2() {
            return;
        }
        let shape = fixtures::real();
        let mut seed = 5;
        let read = fixtures::random_vec(&mut seed, shape.state_floats());
        let (qkv, b, a) = fixtures::rows(&shape, &mut seed, 2);
        let (dt_bias, ssm_a, conv_weight) = fixtures::weights(&shape, 7);
        let sequences = [(&read[..], &qkv[..], &b[..], &a[..])];
        let (want_out, want_pages) = fixtures::run(
            scalar::delta_net,
            &shape,
            &sequences,
            &dt_bias,
            &ssm_a,
            &conv_weight,
        );
        let (out, pages) = fixtures::run(
            delta_net,
            &shape,
            &sequences,
            &dt_bias,
            &ssm_a,
            &conv_weight,
        );
        bits_equal(&out, &want_out);
        for (page, want_page) in pages.iter().zip(&want_pages) {
            bits_equal(page, want_page);
        }
        let (ref_out, ref_page) =
            fixtures::reference(&shape, &read, &qkv, &b, &a, &dt_bias, &ssm_a, &conv_weight);
        fixtures::close(&out, &ref_out);
        fixtures::close(&pages[0], &ref_page);
        println!(
            "the real shape's largest deviation from the reference: {}",
            deviation(&out, &ref_out).max(deviation(&pages[0], &ref_page))
        );
    }

    #[test]
    fn the_thread_count_does_not_change_the_result() {
        if !avx2() {
            return;
        }
        let shape = fixtures::small();
        let mut seed = 6;
        let read = fixtures::random_vec(&mut seed, shape.state_floats());
        let (qkv, b, a) = fixtures::rows(&shape, &mut seed, 3);
        let (dt_bias, ssm_a, conv_weight) = fixtures::weights(&shape, 7);
        let sequences = [(&read[..], &qkv[..], &b[..], &a[..])];
        set_count(1);
        let (want_out, want_pages) = fixtures::run(
            delta_net,
            &shape,
            &sequences,
            &dt_bias,
            &ssm_a,
            &conv_weight,
        );
        for count in [2, 4] {
            set_count(count);
            let (out, pages) = fixtures::run(
                delta_net,
                &shape,
                &sequences,
                &dt_bias,
                &ssm_a,
                &conv_weight,
            );
            bits_equal(&out, &want_out);
            bits_equal(&pages[0], &want_pages[0]);
        }
        set_count(1);
    }
}
