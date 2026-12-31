//! The time each kernel family took on the calling thread, always on: two clock reads per kernel
//! call cost a few microseconds per step.

use std::cell::Cell;
use std::cell::RefCell;
use std::mem;
use std::time::Duration;
use std::time::Instant;

thread_local! {
    static TIMES: RefCell<KernelTimes> = RefCell::new(KernelTimes::default());
    static INSIDE: Cell<bool> = const { Cell::new(false) };
}

/// The time spent in each kernel family on the calling thread since the last `take`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KernelTimes {
    pub matmul: Duration,
    pub kv_store: Duration,
    pub attention: Duration,
    pub delta_net: Duration,
    /// `rms_norm`, `fused_add_rms_norm` and `l2_norm`.
    pub norm: Duration,
    pub rotary_embedding: Duration,
    pub embedding: Duration,
    pub dequantize: Duration,
}

/// Runs one kernel call and adds its time to the family `add` names. A kernel that another kernel
/// calls (`delta_net` normalizes with `l2_norm`, `embedding` dequantizes its rows) is part of that
/// kernel's time and is not counted again, so the families add up to the forward's own time.
pub(super) fn timed<R>(add: impl Fn(&mut KernelTimes, Duration), f: impl FnOnce() -> R) -> R {
    if INSIDE.get() {
        return f();
    }
    INSIDE.set(true);
    struct Outside;
    impl Drop for Outside {
        fn drop(&mut self) {
            INSIDE.set(false);
        }
    }
    let _outside = Outside;
    let started = Instant::now();
    let value = f();
    let spent = started.elapsed();
    TIMES.with_borrow_mut(|times| add(times, spent));
    value
}

/// The calling thread's kernel times, reset to zero.
pub fn take() -> KernelTimes {
    TIMES.with_borrow_mut(mem::take)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kernel_adds_its_time_to_its_family_and_take_resets_it() {
        timed(|times, spent| times.matmul += spent, || ());
        timed(
            |times, spent| times.attention += spent,
            || {
                std::thread::sleep(Duration::from_millis(5));
            },
        );
        let times = take();
        assert!(times.attention >= Duration::from_millis(4), "{times:?}");
        assert_eq!(times.norm, Duration::ZERO);
        assert_eq!(times.kv_store, Duration::ZERO);
        assert_eq!(take(), KernelTimes::default());
    }

    #[test]
    fn a_kernel_called_by_a_kernel_is_part_of_its_time_only() {
        timed(
            |times, spent| times.delta_net += spent,
            || {
                timed(
                    |times, spent| times.norm += spent,
                    || {
                        std::thread::sleep(Duration::from_millis(5));
                    },
                );
            },
        );
        let times = take();
        assert!(times.delta_net >= Duration::from_millis(5), "{times:?}");
        assert_eq!(times.norm, Duration::ZERO);
        timed(
            |times, spent| times.norm += spent,
            || {
                std::thread::sleep(Duration::from_millis(2));
            },
        );
        assert!(take().norm >= Duration::from_millis(1));
    }
}
