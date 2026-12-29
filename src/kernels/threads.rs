use std::cell::{Cell, RefCell};

use rayon::prelude::*;

use crate::error::{Error, Result};

thread_local! {
    static ACTIVE: Cell<usize> = const { Cell::new(0) };
    static STANDALONE: RefCell<Option<ThreadPool>> = const { RefCell::new(None) };
}

/// The model runner keeps its workers across steps. A single-thread runner executes inline.
pub struct ThreadPool(Option<rayon::ThreadPool>);

impl ThreadPool {
    pub fn new(num_threads: usize) -> Result<Self> {
        if num_threads <= 1 {
            return Ok(Self(None));
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .thread_name(|index| format!("slm-kernel-{index}"))
            .start_handler(move |_| ACTIVE.set(num_threads))
            .build()
            .map_err(|e| Error::Engine(format!("creating kernel workers: {e}")))?;
        Ok(Self(Some(pool)))
    }

    pub fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        if let Some(pool) = &self.0 {
            return pool.install(f);
        }
        struct Restore(usize);
        impl Drop for Restore {
            fn drop(&mut self) {
                ACTIVE.set(self.0);
            }
        }
        let _restore = Restore(ACTIVE.replace(1));
        f()
    }
}

pub fn count() -> usize {
    match ACTIVE.get() {
        0 => STANDALONE.with_borrow(|pool| {
            pool.as_ref()
                .and_then(|pool| pool.0.as_ref())
                .map_or(1, rayon::ThreadPool::current_num_threads)
        }),
        n => n,
    }
}

/// Configures standalone kernel calls on this thread. Engine workers use the runner's pool.
pub fn set_count(threads: usize) {
    STANDALONE.replace(Some(
        ThreadPool::new(threads).expect("creating kernel workers"),
    ));
}

/// Called only for parallel work. Never starts Rayon's global pool.
pub(super) fn parallel<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    if ACTIVE.get() > 1 {
        f()
    } else {
        STANDALONE.with_borrow(|pool| pool.as_ref().unwrap().install(f))
    }
}

/// The threads a process with `available` CPUs may use: the CPU quota of its cgroup when one
/// is set, as on a pod, else the CPUs available.
pub fn default_count(available: usize) -> usize {
    cgroup_cpu_quota()
        .unwrap_or(available)
        .min(available)
        .max(1)
}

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

/// Splits the range into numbered, nonempty pieces and waits for all pieces to finish.
pub fn for_chunks(len: usize, piece: &(dyn Fn(usize, usize, usize) + Sync)) {
    for_chunks_by(count(), len, piece);
}

pub fn for_chunks_by(by: usize, len: usize, piece: &(dyn Fn(usize, usize, usize) + Sync)) {
    if len == 0 {
        return;
    }
    let chunk = len.div_ceil(by.max(1));
    let pieces = 0..len.div_ceil(chunk);
    let run = |c| piece(c, c * chunk, ((c + 1) * chunk).min(len));
    if chunk == len || count() == 1 {
        pieces.for_each(run);
    } else {
        parallel(|| pieces.into_par_iter().for_each(run));
    }
}

/// Each index owns a contiguous span of output values.
pub fn for_pieces<F>(by: usize, len: usize, each: usize, out: &mut [f32], f: F)
where
    F: Fn(usize, usize, usize, &mut [f32]) + Send + Sync,
{
    if len == 0 {
        return;
    }
    let chunk = len.div_ceil(by.max(1));
    let out = &mut out[..len * each];
    let run = |(c, span): (usize, &mut [f32])| {
        f(c, c * chunk, ((c + 1) * chunk).min(len), span);
    };
    if chunk == len || count() == 1 {
        out.chunks_mut(chunk * each).enumerate().for_each(run);
    } else {
        parallel(|| out.par_chunks_mut(chunk * each).enumerate().for_each(run));
    }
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
    fn runner_counts_are_independent_of_the_caller_and_each_other() {
        let serial = ThreadPool::new(1).unwrap();
        let parallel = ThreadPool::new(2).unwrap();
        set_count(3);
        serial.install(|| assert_eq!(count(), 1));
        parallel.install(|| {
            for_range(8, |_| assert_eq!(count(), 2));
            serial.install(|| assert_eq!(count(), 1));
            assert_eq!(count(), 2);
        });
        assert_eq!(count(), 3);
        set_count(1);
    }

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
