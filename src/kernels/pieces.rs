use crate::kernels::count;

/// The pieces each thread aims for, instead of the one it finishes before taking another: with
/// four or more threads, a thread that runs slowly, or is preempted, then holds a fraction of
/// its share while the others take the rest, instead of every thread waiting for it at the end
/// of the step. With two threads there is nobody to take the rest, and finer pieces only cost
/// a decode step 4 to 6% (measured in the x86_64 container at two CPUs).
fn pieces_per_thread(threads: usize) -> usize {
    if threads >= 4 { 4 } else { 1 }
}

/// The number of pieces to split `units` of work into, for the pool to hand out one at a time:
/// a few per thread, each still at least `minimum` units so claiming costs nothing against the
/// work, and never more pieces than units. The thread count is the floor: fewer pieces than
/// threads would leave threads idle, which costs more than small pieces cost.
pub fn pieces(units: usize, minimum: usize) -> usize {
    if units == 0 {
        return 0;
    }
    let threads = count();
    if threads == 1 {
        return 1;
    }
    let most = (units / minimum.max(1)).max(threads).min(units);
    (threads * pieces_per_thread(threads)).min(most)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::for_chunks_by;
    use crate::kernels::for_pieces;
    use crate::kernels::set_count;
    use std::sync::Mutex;

    #[test]
    fn one_thread_takes_one_piece() {
        set_count(1);
        assert_eq!(pieces(0, 1), 0);
        for units in [1, 31, 32, 257, 4096] {
            assert_eq!(pieces(units, 1), 1, "{units} units");
        }
        set_count(1);
    }

    #[test]
    fn several_threads_take_whole_pieces_within_the_minimum() {
        for threads in [2, 3, 4, 10] {
            set_count(threads);
            assert_eq!(pieces(0, 1), 0);
            for (units, minimum) in [(1, 1), (7, 1), (257, 1), (31, 32), (32, 32), (100, 32)] {
                let got = pieces(units, minimum);
                let most = (units / minimum.max(1)).max(threads).min(units).max(1);
                assert_eq!(
                    got,
                    got.clamp(1, most),
                    "{threads} threads, {units} units, {minimum} minimum"
                );
                assert!(
                    got >= threads.min(units),
                    "{threads} threads, {units} units, {minimum} minimum"
                );
            }
            assert_eq!(pieces(4096, 1), threads * pieces_per_thread(threads));
            assert_eq!(pieces(4096, 32), threads * pieces_per_thread(threads));
        }
        set_count(1);
    }

    #[test]
    fn the_pieces_cover_every_unit_exactly_once() {
        for threads in [1, 2, 3, 4, 10] {
            set_count(threads);
            for (units, minimum) in [(1, 1), (257, 1), (4096, 32)] {
                let seen = Mutex::new(vec![0usize; units]);
                for_chunks_by(pieces(units, minimum), units, &|_, start, end| {
                    for i in start..end {
                        seen.lock().unwrap()[i] += 1;
                    }
                });
                assert!(
                    seen.into_inner().unwrap().iter().all(|&n| n == 1),
                    "{threads} threads, {units} units"
                );
                let mut out = vec![0.0f32; units];
                for_pieces(
                    pieces(units, minimum),
                    units,
                    1,
                    &mut out,
                    |_, start, end, span| {
                        assert_eq!(span.len(), end - start);
                        for value in span.iter_mut() {
                            *value = 1.0;
                        }
                    },
                );
                assert!(
                    out.iter().all(|&value| value == 1.0),
                    "{threads} threads, {units} units"
                );
            }
        }
        set_count(1);
    }
}
