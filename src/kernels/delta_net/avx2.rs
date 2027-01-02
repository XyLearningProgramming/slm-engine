use super::preamble::Gates;
use super::preamble::preamble;
use super::preamble::save_history;
use super::state::DeltaNetLayer;
use super::state::DeltaNetRead;
use super::state::PageView;
use super::state::StepPages;
use super::state::split_views;
use crate::kernels::for_pieces;
use crate::kernels::pieces;
use std::arch::x86_64::*;
use std::sync::Mutex;

/// The AVX2 variant of `scalar::delta_net`: the same loop over sequences and tokens, with the
/// shared token step and each state row processed in one pass — the row's values are read
/// once and written once per token — and the token's rows split over the kernel's threads.
/// Every value the scalar path rounds to `f32` is rounded the same way here, except the two
/// dot products, whose `f64` partial sums are added in a different order.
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
    let hd = layer.head_dim;
    let value_dim = heads * hd;
    let scale = 1.0 / (hd as f32).sqrt();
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
        let previous = DeltaNetRead::new(read, hd);
        save_history(
            &layer,
            &previous,
            write,
            &mixed_qkv[first * width..last * width],
        );
        let mut views = worker_views(write, heads, hd);
        for i in first..last {
            // SAFETY: this runs only with avx2, fma and f16c, as the root's `Isa::Avx2` arm checked.
            unsafe {
                token(
                    &mut layer,
                    &mut views,
                    &previous,
                    i == first,
                    &mixed_qkv[first * width..(i + 1) * width],
                    &b[i * heads..][..heads],
                    &a[i * heads..][..heads],
                    &mut core_attn_out[i * value_dim..][..value_dim],
                    &mut gates,
                    scale,
                );
            }
        }
    }
}

/// Split matrix rows once per sequence just as `for_pieces` splits the work.
/// The last worker leaves the saved history after its rows untouched.
fn worker_views<'a>(
    write: &mut [&'a mut [f32]],
    n_heads: usize,
    head_dim: usize,
) -> Vec<PageView<'a>> {
    let rows = n_heads * head_dim;
    let chunk = rows.div_ceil(pieces(rows, 1).max(1));
    let cuts: Vec<usize> = (1..rows.div_ceil(chunk))
        .map(|c| c * chunk * head_dim)
        .collect();
    split_views(write, &cuts, head_dim)
}

/// One token: the shared step, then every (head, row) as one unit of work over the threads.
/// Each thread piece takes its worker's view of the page once, with its span of the output.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn token(
    layer: &mut DeltaNetLayer<'_>,
    views: &mut [PageView<'_>],
    previous: &DeltaNetRead<'_>,
    starts_the_step: bool,
    qkv: &[f32],
    betas: &[f32],
    alphas: &[f32],
    o: &mut [f32],
    gates: &mut [Gates],
    scale: f32,
) {
    preamble(layer, previous, qkv, betas, alphas, gates);
    let hd = layer.head_dim;
    let key_dim = layer.n_k_heads * hd;
    let rows = layer.n_heads * hd;
    let conv = &*layer.conv;
    let gates = &*gates;
    let jobs: Vec<Option<&mut PageView<'_>>> = views.iter_mut().map(Some).collect();
    let jobs = Mutex::new(jobs);
    for_pieces(pieces(rows, 1), rows, 1, o, |c, start, end, out| {
        let worker = jobs.lock().unwrap()[c].take().expect("one job per piece");
        for u in start..end {
            let h = u / hd;
            let j = u % hd;
            let q = &conv[h * hd..][..hd];
            let k = &conv[key_dim + h * hd..][..hd];
            let v_j = conv[2 * key_dim + h * hd + j];
            let previous_row = if starts_the_step {
                Some(previous.row(u * hd))
            } else {
                None
            };
            let (first, rest) = worker.row_mut(u * hd);
            // SAFETY: this runs only with avx2, fma and f16c, as the root checked.
            unsafe {
                row_step(
                    first,
                    rest,
                    previous_row,
                    k,
                    q,
                    v_j,
                    gates[h].beta,
                    gates[h].decay,
                    scale,
                    &mut out[u - start],
                );
            }
        }
    });
}

/// One head's one row of one token, in two passes over the row's values: the first computes
/// `decay * value` in registers and accumulates the key dot product from it; with the row's
/// update factor known, the second computes `decayed + k[i] * d` — the multiplication and the
/// addition rounded separately, as the scalar path rounds them — stores it once and
/// accumulates the query dot product from the stored value, giving the row's output.
/// `previous_row` is the read page's row when this token starts the step; the row itself is
/// the source otherwise.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn row_step(
    first: &mut [f32],
    rest: &mut [f32],
    previous_row: Option<(&[f32], &[f32])>,
    k: &[f32],
    q: &[f32],
    v_j: f32,
    beta: f32,
    decay: f32,
    scale: f32,
    out: &mut f32,
) {
    let mut sum = 0.0f64;
    match previous_row {
        Some((old_first, old_rest)) => {
            // SAFETY: this runs only with avx2, fma and f16c, as the root checked.
            unsafe {
                decay_key_dot(old_first, &k[..old_first.len()], decay, &mut sum);
                decay_key_dot(old_rest, &k[old_first.len()..], decay, &mut sum);
            }
        }
        None => {
            // SAFETY: this runs only with avx2, fma and f16c, as the root checked.
            unsafe {
                decay_key_dot(&*first, &k[..first.len()], decay, &mut sum);
                decay_key_dot(&*rest, &k[first.len()..], decay, &mut sum);
            }
        }
    }
    let d = (v_j - sum as f32) * beta;
    let mut sum = 0.0f64;
    let (old_first, old_rest) = match previous_row {
        Some((old_first, old_rest)) => (old_first.as_ptr(), old_rest.as_ptr()),
        None => (first.as_ptr(), rest.as_ptr()),
    };
    // SAFETY: this runs only with avx2, fma and f16c, as the root checked.
    unsafe {
        update_query_dot(first, old_first, &k[..first.len()], q, decay, d, &mut sum);
        update_query_dot(
            rest,
            old_rest,
            &k[first.len()..],
            &q[first.len()..],
            decay,
            d,
            &mut sum,
        );
    }
    *out = sum as f32 * scale;
}

/// Pass one over a row piece: `decay * old` is computed in registers, and the key dot product
/// accumulates from it — the decayed value and the product are rounded as the scalar path
/// rounds them, and the `f64` lanes fold in a fixed order.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn decay_key_dot(old: &[f32], k: &[f32], decay: f32, sum: &mut f64) {
    let end = old.len() & !7;
    unsafe {
        let d = _mm256_set1_ps(decay);
        let mut acc = _mm256_setzero_pd();
        for at in (0..end).step_by(8) {
            let v = _mm256_loadu_ps(old.as_ptr().add(at));
            let kk = _mm256_loadu_ps(k.as_ptr().add(at));
            let p = _mm256_mul_ps(_mm256_mul_ps(v, d), kk);
            acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_castps256_ps128(p)));
            acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_extractf128_ps(p, 1)));
        }
        if end > 0 {
            let mut lanes = [0.0f64; 4];
            _mm256_storeu_pd(lanes.as_mut_ptr(), acc);
            *sum += (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        }
    }
    for (i, &o) in old[end..].iter().enumerate() {
        *sum += f64::from((decay * o) * k[end + i]);
    }
}

/// Pass two over a row piece: `decayed + k[i] * d` is stored once and the query dot product
/// accumulates from the stored value. `old` is where the piece's values are read from, the
/// row itself included.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn update_query_dot(
    row: &mut [f32],
    old: *const f32,
    k: &[f32],
    q: &[f32],
    decay: f32,
    d: f32,
    sum: &mut f64,
) {
    let end = row.len() & !7;
    unsafe {
        let dd = _mm256_set1_ps(decay);
        let dv = _mm256_set1_ps(d);
        let mut acc = _mm256_setzero_pd();
        for at in (0..end).step_by(8) {
            let v = _mm256_loadu_ps(old.add(at));
            let kk = _mm256_loadu_ps(k.as_ptr().add(at));
            let qq = _mm256_loadu_ps(q.as_ptr().add(at));
            let decayed = _mm256_mul_ps(v, dd);
            // No fma: the scalar path rounds the product and the sum separately.
            let updated = _mm256_add_ps(decayed, _mm256_mul_ps(kk, dv));
            _mm256_storeu_ps(row.as_mut_ptr().add(at), updated);
            let p = _mm256_mul_ps(updated, qq);
            acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_castps256_ps128(p)));
            acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_extractf128_ps(p, 1)));
        }
        if end > 0 {
            let mut lanes = [0.0f64; 4];
            _mm256_storeu_pd(lanes.as_mut_ptr(), acc);
            *sum += (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        }
    }
    for (i, value) in row[end..].iter_mut().enumerate() {
        let at = end + i;
        // No fma: the scalar path rounds the product and the sum separately.
        // SAFETY: this runs only with avx2, fma and f16c, as the root checked, and `old`
        // covers the same range as `row`, where this token reads its own values.
        let updated = unsafe { (decay * *old.add(at)) + k[at] * d };
        *value = updated;
        *sum += f64::from(updated * q[at]);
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
        check_model_shape(fixtures::real(), 2);
        let mut shape = fixtures::real();
        // Q4 splits the convolution history across the final two blocks.
        let len = shape.state_floats();
        shape.pieces = (0..len)
            .step_by(15_360)
            .map(|at| (len - at).min(15_360))
            .collect();
        check_model_shape(shape, 5);
    }

    fn check_model_shape(shape: fixtures::Shape, tokens: usize) {
        let mut seed = 5;
        let read = fixtures::random_vec(&mut seed, shape.state_floats());
        let (qkv, b, a) = fixtures::rows(&shape, &mut seed, tokens);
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
        for threads in [1, 2, 10] {
            set_count(threads);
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
        }
        set_count(1);
        let (ref_out, ref_page) =
            fixtures::reference(&shape, &read, &qkv, &b, &a, &dt_bias, &ssm_a, &conv_weight);
        fixtures::close(&want_out, &ref_out);
        fixtures::close(&want_pages[0], &ref_page);
        println!(
            "the real shape's largest deviation from the reference: {}",
            deviation(&want_out, &ref_out).max(deviation(&want_pages[0], &ref_page))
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
        let (want_out, want_pages) = fixtures::run(
            scalar::delta_net,
            &shape,
            &sequences,
            &dt_bias,
            &ssm_a,
            &conv_weight,
        );
        for threads in [1, 2, 3, 4, 10] {
            set_count(threads);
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
