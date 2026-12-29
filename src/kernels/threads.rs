use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

static COUNT: AtomicUsize = AtomicUsize::new(1);

/// How many threads the kernels split an operation over. One runs everything on the calling
/// thread, and every count gives the same result, since each piece is computed whole on one
/// thread.
pub fn count() -> usize {
    COUNT.load(Ordering::Relaxed)
}

/// Sets how many threads the kernels split an operation over, to at least one.
pub fn set_count(mut threads: usize) {
    if threads == 0 {
        threads = 1;
    }
    COUNT.store(threads, Ordering::Relaxed);
}

/// The threads a process with `available` CPUs may use: the CPU quota of its cgroup when one
/// is set, as on a pod, else the CPUs available.
pub fn default_count(available: usize) -> usize {
    cgroup_cpu_quota().unwrap_or(available).max(1)
}

/// The CPU quota of the process's cgroup in v2, in whole CPUs.
fn cgroup_cpu_quota() -> Option<usize> {
    let text = std::fs::read_to_string("/sys/fs/cgroup/cpu.max").ok()?;
    let mut parts = text.split_whitespace();
    let quota = parts.next()?.trim();
    if quota == "max" {
        return None;
    }
    let quota: u64 = quota.parse().ok()?;
    let period: u64 = parts.next()?.trim().parse().ok()?;
    (period > 0).then(|| quota.div_ceil(period) as usize)
}

/// Splits `[0, len)` into at most `count()` contiguous pieces and runs `piece` on each: the
/// first on the calling thread and one thread each for the others, all finished before it
/// returns. Pieces are numbered from the first and are never empty, so a piece's number tells
/// it which scratch it may use.
pub fn for_chunks(len: usize, piece: &(dyn Fn(usize, usize, usize) + Sync)) {
    for_chunks_by(count(), len, piece);
}

/// `for_chunks` over at most `by` pieces, for a caller whose scratch limits how many threads
/// can run a piece at once.
pub fn for_chunks_by(by: usize, len: usize, piece: &(dyn Fn(usize, usize, usize) + Sync)) {
    let count = by.min(len).max(1);
    let chunk = len.div_ceil(count);
    if count == 1 {
        piece(0, 0, len);
        return;
    }
    std::thread::scope(|scope| {
        for c in 1..count {
            let start = c * chunk;
            if start >= len {
                break;
            }
            let end = (start + chunk).min(len);
            scope.spawn(move || piece(c, start, end));
        }
        piece(0, 0, chunk.min(len));
    });
}

/// Runs pieces of `[0, len)` over at most `by` threads, where index `i` owns `each` values
/// of `out`: piece `c` covers indices `start..end` and gets its own contiguous span of `out`,
/// so pieces never share one. The first piece runs on the calling thread.
pub fn for_pieces<F>(by: usize, len: usize, each: usize, out: &mut [f32], f: F)
where
    F: Fn(usize, usize, usize, &mut [f32]) + Send + Sync,
{
    let count = by.min(len).max(1);
    let chunk = len.div_ceil(count);
    let mut spans = Vec::with_capacity(count);
    let mut rest = out;
    for c in 0..count {
        let start = c * chunk;
        if start >= len {
            break;
        }
        let end = (start + chunk).min(len);
        let (span, tail) = rest.split_at_mut((end - start) * each);
        spans.push((c, start, end, span));
        rest = tail;
    }
    let mut spans = spans.into_iter();
    let first = spans.next();
    let f = &f;
    std::thread::scope(|scope| {
        for (c, start, end, span) in spans {
            scope.spawn(move || f(c, start, end, span));
        }
        if let Some((c, start, end, span)) = first {
            f(c, start, end, span);
        }
    });
}

/// Runs `f` on every index of `[0, len)`, spread over the threads as `for_chunks` splits them.
pub fn for_range<F: Fn(usize) + Sync>(len: usize, f: F) {
    for_chunks(len, &|_, start, end| {
        for i in start..end {
            f(i);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn every_index_runs_once_for_any_count() {
        for count in [1, 2, 3, 8] {
            set_count(count);
            for len in [0, 1, 5, 17, 64] {
                let seen = Mutex::new(vec![0usize; len]);
                for_range(len, |i| {
                    seen.lock().unwrap()[i] += 1;
                });
                assert!(
                    seen.into_inner().unwrap().iter().all(|&n| n == 1),
                    "{count} threads, {len} items"
                );
            }
        }
        set_count(1);
    }

    #[test]
    fn pieces_are_numbered_and_cover_the_range() {
        set_count(4);
        let pieces = Mutex::new(Vec::new());
        for_chunks(10, &|c, start, end| {
            pieces.lock().unwrap().push((c, start, end))
        });
        let pieces = pieces.into_inner().unwrap();
        assert_eq!(pieces.len(), 4);
        let mut covered = vec![false; 10];
        for (c, start, end) in pieces {
            assert!(start < end && end <= 10);
            for c in &mut covered[start..end] {
                assert!(!*c, "an index in two pieces");
                *c = true;
            }
            let _ = c;
        }
        assert!(covered.into_iter().all(|c| c));
        set_count(1);
    }
}
