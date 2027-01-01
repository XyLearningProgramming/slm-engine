use std::any::Any;
use std::cell::Cell;
use std::cell::RefCell;
use std::hint::spin_loop;
use std::ptr;
use std::sync::Arc;
use std::sync::Condvar;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicPtr;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::thread;
use std::thread::JoinHandle;
use std::time::Duration;
use std::time::Instant;

use crate::error::Error;
use crate::error::Result;

thread_local! {
    static ACTIVE: Cell<usize> = const { Cell::new(0) };
    static STANDALONE: RefCell<Option<ThreadPool>> = const { RefCell::new(None) };
    static BOARD: RefCell<Option<Arc<Board>>> = const { RefCell::new(None) };
}

/// A worker spins this long for the next job before it sleeps, woken only by the next
/// publication: the gap between two kernels inside one step is a fraction of a millisecond,
/// so this bridges every gap within a step, and only a request's idle lets a worker sleep.
const SPIN_BETWEEN_JOBS: Duration = Duration::from_millis(2);

/// The publishing thread spins this long for the workers' remaining pieces before it sleeps
/// on the job: the pieces of one kernel call finish in microseconds, so it rarely sleeps.
const WAIT_FOR_PIECES: Duration = Duration::from_micros(100);

/// The model runner keeps its workers across steps. A single-thread runner executes inline.
pub struct ThreadPool(Option<Arc<Board>>);

impl ThreadPool {
    pub fn new(num_threads: usize) -> Result<Self> {
        Self::with_spawn(num_threads, |index, worker| {
            thread::Builder::new()
                .name(format!("slm-kernel-{index}"))
                .spawn(move || work(worker, num_threads))
        })
    }

    fn with_spawn(
        num_threads: usize,
        mut spawn: impl FnMut(usize, Arc<Board>) -> std::io::Result<JoinHandle<()>>,
    ) -> Result<Self> {
        if num_threads <= 1 {
            return Ok(Self(None));
        }
        let board = Arc::new(Board {
            threads: num_threads,
            state: Mutex::new(State {
                current: AtomicPtr::new(ptr::null_mut()),
                stopping: false,
            }),
            posted: AtomicUsize::new(0),
            wake: Condvar::new(),
            gate: Mutex::new(()),
            drained: Condvar::new(),
            workers: Mutex::new(Vec::new()),
        });
        // Install the owner before spawning so a partial startup also stops and joins.
        let pool = Self(Some(board.clone()));
        {
            let mut workers = board.workers.lock().unwrap();
            for index in 0..num_threads - 1 {
                workers.push(
                    spawn(index, board.clone())
                        .map_err(|e| Error::Engine(format!("creating kernel workers: {e}")))?,
                );
            }
        }
        Ok(pool)
    }

    pub fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        let Some(board) = &self.0 else {
            struct Restore(usize);
            impl Drop for Restore {
                fn drop(&mut self) {
                    ACTIVE.set(self.0);
                }
            }
            let _restore = Restore(ACTIVE.replace(1));
            return f();
        };
        struct Restore {
            active: usize,
            board: Option<Arc<Board>>,
        }
        impl Drop for Restore {
            fn drop(&mut self) {
                ACTIVE.set(self.active);
                BOARD.with_borrow_mut(|board| *board = self.board.take());
            }
        }
        let _restore = Restore {
            active: ACTIVE.replace(board.threads),
            board: BOARD.with_borrow_mut(|slot| slot.replace(board.clone())),
        };
        f()
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        if let Some(board) = &self.0 {
            board.stop();
        }
    }
}

pub fn count() -> usize {
    match ACTIVE.get() {
        0 => STANDALONE.with_borrow(|pool| {
            pool.as_ref()
                .and_then(|pool| pool.0.as_ref())
                .map_or(1, |board| board.threads)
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

/// Runs the pieces over the current pool: the one `install` entered, else the standalone pool
/// that `set_count` built. Never starts workers on its own.
fn parallel(pieces: usize, run: Box<dyn Fn(usize) + Send + Sync + '_>) {
    let board = BOARD
        .with_borrow(|board| board.clone())
        .or_else(|| STANDALONE.with_borrow(|pool| pool.as_ref().and_then(|pool| pool.0.clone())));
    let Some(board) = board else {
        // count() > 1 always means a pool exists: the sequential path handled count() == 1.
        unreachable!("parallel kernel work without a pool");
    };
    // SAFETY: a trait object's lifetime bound is erased at run time. The boxed closure is
    // only called inside `run`, which returns before any borrow it holds can end.
    let run: Box<dyn Fn(usize) + Send + Sync> = unsafe { std::mem::transmute(run) };
    board.run(pieces, run);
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
    let pieces = len.div_ceil(chunk);
    let run = move |c: usize| {
        piece(c, c * chunk, ((c + 1) * chunk).min(len));
    };
    if chunk == len || count() == 1 {
        (0..pieces).for_each(run);
    } else {
        parallel(pieces, Box::new(run));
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
    if chunk == len || count() == 1 {
        out.chunks_mut(chunk * each)
            .enumerate()
            .for_each(|(c, span)| f(c, c * chunk, ((c + 1) * chunk).min(len), span));
        return;
    }
    // Every piece's span is handed out once, to whichever thread claims the piece.
    let spans: Vec<Mutex<Option<&mut [f32]>>> = out
        .chunks_mut(chunk * each)
        .map(|span| Mutex::new(Some(span)))
        .collect();
    let pieces = spans.len();
    let run = move |c: usize| {
        let span = spans[c].lock().unwrap().take().expect("one span per piece");
        f(c, c * chunk, ((c + 1) * chunk).min(len), span);
    };
    parallel(pieces, Box::new(run));
}

/// Runs `f` on every index of `[0, len)`, spread over the threads as `for_chunks` splits them.
pub fn for_range<F: Fn(usize) + Sync>(len: usize, f: F) {
    for_chunks(len, &|_, start, end| {
        for i in start..end {
            f(i);
        }
    });
}

/// One published job: the piece runner, the claiming counter, the count of workers inside
/// its section and the panic a piece left behind. It lives on the publishing thread's
/// stack for the whole `run`; a worker stops touching it before it decrements the count,
/// so the publisher may drop it once the count reads zero.
struct Job {
    run: Box<dyn Fn(usize) + Send + Sync>,
    pieces: usize,
    next: AtomicUsize,
    holders: AtomicUsize,
    /// A panicking piece's payload, stored once; the publisher resumes it after the drain.
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    /// Set by a panicking piece: no thread claims another piece of this job.
    abort: AtomicBool,
}

enum Entry<'a> {
    Job(&'a Job),
    Missed,
    Stop,
}

/// The job board the publisher and the workers share. `posted` moves whenever a job is
/// published or the pool stops; workers spin on it, and sleep on `wake` once their budget is
/// spent. The `state` lock orders a counted entry against the publisher's unpublish. A
/// leaving worker touches only the board after its `holders` decrement, so the publisher may
/// return as soon as it observes zero.
struct Board {
    threads: usize,
    state: Mutex<State>,
    posted: AtomicUsize,
    wake: Condvar,
    gate: Mutex<()>,
    drained: Condvar,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

struct State {
    current: AtomicPtr<Job>,
    stopping: bool,
}

impl Board {
    fn stop(&self) {
        {
            let mut state = self.state.lock().unwrap();
            state.stopping = true;
            self.posted.fetch_add(1, Ordering::Relaxed);
        }
        self.wake.notify_all();
        for handle in self.workers.lock().unwrap().drain(..) {
            handle.join().expect("a kernel worker panicked");
        }
    }

    /// Publishes the job, runs pieces on this thread, then waits for the workers' sections.
    fn run(&self, pieces: usize, run: Box<dyn Fn(usize) + Send + Sync>) {
        let job = Job {
            run,
            pieces,
            next: AtomicUsize::new(0),
            holders: AtomicUsize::new(0),
            panic: Mutex::new(None),
            abort: AtomicBool::new(false),
        };
        let address = ptr::from_ref(&job) as *mut Job;
        let published = {
            let state = self.state.lock().unwrap();
            if state.stopping || !state.current.load(Ordering::Relaxed).is_null() {
                false
            } else {
                state.current.store(address, Ordering::Relaxed);
                // Under the lock, so a sleeping worker cannot miss the publication.
                self.posted.fetch_add(1, Ordering::Relaxed);
                true
            }
        };
        if !published {
            // A job already runs on this board, nested in a piece or from another thread:
            // every piece still runs once, in line.
            for piece in 0..pieces {
                (job.run)(piece);
            }
            return;
        }
        self.wake.notify_all();
        // Unpublishes and drains the workers' sections, on return and on a panic alike,
        // before the job and its borrows can leave this frame.
        struct Drain<'a> {
            board: &'a Board,
            job: &'a Job,
            address: *mut Job,
        }
        impl Drop for Drain<'_> {
            fn drop(&mut self) {
                let state = self.board.state.lock().unwrap();
                debug_assert_eq!(state.current.load(Ordering::Relaxed), self.address);
                state.current.store(ptr::null_mut(), Ordering::Relaxed);
                drop(state);
                let deadline = Instant::now() + WAIT_FOR_PIECES;
                while self.job.holders.load(Ordering::Acquire) != 0 {
                    if Instant::now() < deadline {
                        for _ in 0..64 {
                            spin_loop();
                        }
                        continue;
                    }
                    let mut guard = self.board.gate.lock().unwrap();
                    while self.job.holders.load(Ordering::Acquire) != 0 {
                        guard = self.board.drained.wait(guard).unwrap();
                    }
                }
            }
        }
        let _drain = Drain {
            board: self,
            job: &job,
            address,
        };
        loop {
            if job.abort.load(Ordering::Acquire) {
                break;
            }
            let piece = job.next.fetch_add(1, Ordering::Relaxed);
            if piece >= pieces {
                break;
            }
            run_piece(&job, piece);
        }
        // The drain must finish before the panic is resumed: a worker may still be storing
        // the payload while its section runs.
        drop(_drain);
        if let Some(payload) = job.panic.lock().unwrap().take() {
            std::panic::resume_unwind(payload);
        }
    }

    /// Counts this thread inside the published job's section, under the same lock the
    /// publisher's unpublish takes, so the publisher cannot miss it.
    fn enter(&self) -> Entry<'_> {
        let state = self.state.lock().unwrap();
        if state.stopping {
            return Entry::Stop;
        }
        let job = state.current.load(Ordering::Relaxed);
        if job.is_null() {
            return Entry::Missed;
        }
        // SAFETY: the job outlives every section: its publisher waits inside `run` until
        // `holders` is zero, and only then returns and drops the job.
        let job = unsafe { &*job };
        job.holders.fetch_add(1, Ordering::Relaxed);
        Entry::Job(job)
    }

    /// Sleeps until the board publishes again or stops. `false` means stop.
    fn sleep(&self, seen: usize) -> bool {
        let mut state = self.state.lock().unwrap();
        while !state.stopping && self.posted.load(Ordering::Relaxed) == seen {
            state = self.wake.wait(state).unwrap();
        }
        !state.stopping
    }
}

/// A worker: runs pieces of the published job, then spins for the next job within its budget
/// and sleeps until the board publishes again.
fn work(board: Arc<Board>, threads: usize) {
    ACTIVE.set(threads);
    BOARD.with_borrow_mut(|slot| *slot = Some(board.clone()));
    let mut seen = board.posted.load(Ordering::Acquire);
    let mut until = Instant::now() + SPIN_BETWEEN_JOBS;
    loop {
        let now = board.posted.load(Ordering::Acquire);
        if now != seen {
            seen = now;
            until = Instant::now() + SPIN_BETWEEN_JOBS;
            match board.enter() {
                Entry::Job(job) => section(&board, job),
                Entry::Stop => break,
                Entry::Missed => {}
            }
            continue;
        }
        if Instant::now() < until {
            for _ in 0..32 {
                spin_loop();
            }
            continue;
        }
        if !board.sleep(seen) {
            break;
        }
        until = Instant::now() + SPIN_BETWEEN_JOBS;
    }
}

/// Runs pieces until none are left or a piece panics, then leaves the section, even on a
/// panic. After the `holders` decrement the worker touches only the board, never the job.
fn section(board: &Board, job: &Job) {
    struct Leave<'a> {
        board: &'a Board,
        job: &'a Job,
    }
    impl Drop for Leave<'_> {
        fn drop(&mut self) {
            if self.job.holders.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _guard = self.board.gate.lock().unwrap();
                self.board.drained.notify_all();
            }
        }
    }
    let _leave = Leave { board, job };
    loop {
        if job.abort.load(Ordering::Acquire) {
            return;
        }
        let piece = job.next.fetch_add(1, Ordering::Relaxed);
        if piece >= job.pieces {
            return;
        }
        run_piece(job, piece);
    }
}

/// Runs one piece, catching a panic so this thread survives: the payload is stored once and
/// the job is marked so no thread claims another piece. The publisher resumes the panic
/// after the drain.
fn run_piece(job: &Job, piece: usize) {
    let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (job.run)(piece)));
    if let Err(payload) = run {
        job.abort.store(true, Ordering::Release);
        job.panic.lock().unwrap().get_or_insert(payload);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn failed_startup_joins_the_workers_already_started() {
        let mut started = std::sync::Weak::new();
        let result = ThreadPool::with_spawn(3, |index, board| {
            if index == 1 {
                return Err(std::io::Error::other("injected failure"));
            }
            started = Arc::downgrade(&board);
            Ok(thread::spawn(move || work(board, 3)))
        });
        assert!(result.is_err());
        assert!(started.upgrade().is_none());
    }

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
    fn a_panicking_piece_fails_the_call_and_the_pool_survives() {
        set_count(4);
        let failed = std::panic::catch_unwind(|| {
            for_range(8, |i| {
                if i == 3 {
                    panic!("a piece fails");
                }
            });
        });
        assert!(failed.is_err(), "the panic reached the caller");
        let seen = Mutex::new(vec![0usize; 8]);
        for_range(8, |i| {
            seen.lock().unwrap()[i] += 1;
        });
        assert!(seen.into_inner().unwrap().iter().all(|&n| n == 1));
        set_count(1);
        let failed = std::panic::catch_unwind(|| {
            for_range(8, |i| {
                if i == 3 {
                    panic!("a piece fails");
                }
            });
        });
        assert!(failed.is_err(), "the inline path propagates too");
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
