//! Concurrency primitives, switched between production and model-checking backends at compile time.
//!
//! * Normal builds use `std` atomics plus the [`atomic-wait`] futex crate.
//! * `--cfg loom` uses `loom`'s instrumented atomics plus a cooperative mock waiter, so the ordering
//!   core in [`crate::state`] can be exhaustively model-checked.
//! * `--cfg shuttle` uses `shuttle`'s instrumented atomics plus a cooperative mock waiter, for
//!   randomized schedule exploration at larger thread counts than loom can exhaust.
//!
//! Neither `loom` nor `shuttle` can perform real futex syscalls, so under both the mock waiter simply
//! yields to the model checker's scheduler and the caller re-polls. Correctness relies on every
//! acquisition loop re-reading the state after `wait`.
//!
//! [`atomic-wait`]: https://crates.io/crates/atomic-wait

#[cfg(all(not(loom), not(shuttle)))]
pub(crate) use std::sync::atomic::{AtomicU32, Ordering};

#[cfg(loom)]
pub(crate) use loom::sync::atomic::{AtomicU32, Ordering};

#[cfg(shuttle)]
pub(crate) use shuttle::sync::atomic::{AtomicU32, Ordering};

/// If `atom`'s value is still `expected`, block until another thread wakes it.
#[cfg(all(not(loom), not(shuttle), not(miri)))]
#[inline]
pub(crate) fn wait(atom: &AtomicU32, expected: u32) {
    atomic_wait::wait(atom, expected);
}

/// Wake one thread waiting on `atom`.
#[cfg(all(not(loom), not(shuttle), not(miri)))]
#[inline]
pub(crate) fn wake_one(atom: &AtomicU32) {
    atomic_wait::wake_one(atom);
}

/// Wake all threads waiting on `atom`.
#[cfg(all(not(loom), not(shuttle), not(miri)))]
#[inline]
pub(crate) fn wake_all(atom: &AtomicU32) {
    atomic_wait::wake_all(atom);
}

// --- non-futex `wait` backends ---------------------------------------------
//
// None of these can issue the real futex syscall. Miri has no futex, so `wait` spins and Miri's
// scheduler (which preempts at atomic accesses) drives progress. A model checker controls scheduling
// itself, so `wait` just yields and the caller's acquisition loop re-checks the condition. In all
// three the `expected` argument is ignored; correctness relies on the caller re-reading state.

#[cfg(all(not(loom), not(shuttle), miri))]
#[inline]
pub(crate) fn wait(_atom: &AtomicU32, _expected: u32) {
    std::hint::spin_loop();
}

#[cfg(loom)]
#[inline]
pub(crate) fn wait(_atom: &AtomicU32, _expected: u32) {
    loom::thread::yield_now();
}

#[cfg(shuttle)]
#[inline]
pub(crate) fn wait(_atom: &AtomicU32, _expected: u32) {
    shuttle::thread::yield_now();
}

// `wake` is a no-op for every non-futex backend: the woken thread re-polls on its next scheduled step.
#[cfg(any(loom, shuttle, miri))]
#[inline]
pub(crate) fn wake_one(_atom: &AtomicU32) {}

#[cfg(any(loom, shuttle, miri))]
#[inline]
pub(crate) fn wake_all(_atom: &AtomicU32) {}
