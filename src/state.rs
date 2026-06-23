//! The raw reader-writer protocol: a writer-preferring lock state machine over two `AtomicU32`s.
//!
//! This is the model-checkable core. It knows nothing about reentrancy, the guarded data, or
//! poisoning — it only sequences readers and writers correctly and parks/wakes them via the
//! [`crate::sync`] waiter. The reentrant layer ([`crate::lock`]) composes this with an owner token and
//! thread-local recursion counts.
//!
//! # State encoding (`state`)
//!
//! * `0` — unlocked.
//! * even and `> 0` — `state / 2` readers hold the lock; no writer is waiting.
//! * odd and `< u32::MAX` — `(state - 1) / 2` readers, **and** at least one writer is waiting
//!   (the low bit is the writer-waiting flag). New readers must block (writer preference).
//! * `u32::MAX` — write-locked (exclusive).
//!
//! Writers park on `writer_wake_counter`, not on the writer-waiting bit, so a write release can wake
//! a parked writer without the lost-wakeup hazard of waiting on a value that readers also mutate.

use crate::sync::{AtomicU32, Ordering::*, wait, wake_all, wake_one};

const WRITE_LOCKED: u32 = u32::MAX;
/// One reader contributes this much to `state` (the low bit is the writer-waiting flag).
const READER_UNIT: u32 = 2;
/// Largest `state` value that still admits one more reader without colliding with `WRITE_LOCKED`.
const MAX_READERS_STATE: u32 = WRITE_LOCKED - READER_UNIT;

pub(crate) struct RawRwLock {
    state: AtomicU32,
    writer_wake_counter: AtomicU32,
}

/// The field initializer for [`RawRwLock::new`], written once so the `const` (real) and non-`const`
/// (loom) constructors cannot drift.
macro_rules! raw_new {
    () => {
        Self {
            state: AtomicU32::new(0),
            writer_wake_counter: AtomicU32::new(0),
        }
    };
}

impl RawRwLock {
    #[cfg(not(loom))]
    pub(crate) const fn new() -> Self {
        raw_new!()
    }

    #[cfg(loom)]
    pub(crate) fn new() -> Self {
        raw_new!()
    }

    /// Acquire a fresh shared (read) lock, blocking while a writer holds or is waiting for the lock.
    pub(crate) fn lock_shared(&self) {
        let mut s = self.state.load(Relaxed);
        loop {
            // Even state (and `< u32::MAX`, which is guaranteed since `u32::MAX` is odd) means the
            // lock is not write-locked and no writer is waiting: a reader may enter.
            if s % 2 == 0 {
                assert!(s <= MAX_READERS_STATE, "too many readers");
                match self
                    .state
                    .compare_exchange_weak(s, s + READER_UNIT, Acquire, Relaxed)
                {
                    Ok(_) => return,
                    Err(e) => {
                        s = e;
                        continue;
                    }
                }
            }
            // Odd state: a writer holds (`u32::MAX`) or is waiting. Park until the state changes.
            wait(&self.state, s);
            s = self.state.load(Relaxed);
        }
    }

    /// Try to acquire a fresh shared lock without blocking. Honours writer preference: fails if a
    /// writer holds or is waiting for the lock.
    pub(crate) fn try_lock_shared(&self) -> bool {
        let mut s = self.state.load(Relaxed);
        loop {
            if s % 2 != 0 {
                return false; // write-locked or writer waiting
            }
            assert!(s <= MAX_READERS_STATE, "too many readers");
            match self
                .state
                .compare_exchange_weak(s, s + READER_UNIT, Acquire, Relaxed)
            {
                Ok(_) => return true,
                Err(e) => s = e,
            }
        }
    }

    /// Add one more shared holder unconditionally, bypassing the writer-preference gate. Sound only
    /// when the caller already holds a shared lock on this instance (a reentrant read), so there is at
    /// least one reader present. A writer may be waiting (low bit set, making the state odd); `+2`
    /// preserves that bit either way.
    pub(crate) fn add_shared_reentrant(&self) {
        // A hard `assert!` (matching the fresh-read paths), not `debug_assert!`: an unconditional
        // `fetch_add` that wrapped past `WRITE_LOCKED` in release would alias the write-locked /
        // writer-waiting encodings — a soundness break, not just a lost panic. The check must hold in
        // every profile so the "panics on reader overflow" contract is uniform across all read paths.
        let old = self.state.fetch_add(READER_UNIT, Acquire);
        assert!(old < MAX_READERS_STATE, "too many readers");
    }

    /// Try to upgrade the caller's `reader_count` shared holders to exclusive in one step, succeeding
    /// only when those are the *only* holders (no other readers, no waiting writer) — i.e. the state is
    /// exactly `reader_count` readers. Race-free: the CAS fails if any other holder appears. Returns
    /// whether the upgrade succeeded.
    pub(crate) fn try_upgrade(&self, reader_count: u32) -> bool {
        self.state
            .compare_exchange(reader_count * READER_UNIT, WRITE_LOCKED, Acquire, Relaxed)
            .is_ok()
    }

    /// Release one shared holder, waking a waiting writer if this was the last reader.
    pub(crate) fn unlock_shared(&self) {
        // `fetch_sub` returns the value *before* the subtraction. `3` means exactly one reader plus
        // the writer-waiting bit, so this call drains the last reader while a writer waits: wake it.
        // Deciding from the returned old value (never a separate load) is what avoids a lost wakeup.
        if self.state.fetch_sub(2, Release) == 3 {
            self.writer_wake_counter.fetch_add(1, Release);
            wake_one(&self.writer_wake_counter);
        }
    }

    /// Acquire the exclusive (write) lock, blocking until no readers or writers hold it.
    pub(crate) fn lock_exclusive(&self) {
        let mut s = self.state.load(Relaxed);
        loop {
            // `s <= 1` means no readers: either fully unlocked (0) or only the writer-waiting bit set
            // (1). Either way the writer can take exclusive ownership.
            if s <= 1 {
                match self
                    .state
                    .compare_exchange(s, WRITE_LOCKED, Acquire, Relaxed)
                {
                    Ok(_) => return,
                    Err(e) => {
                        s = e;
                        continue;
                    }
                }
            }
            // Readers hold the lock. Set the writer-waiting bit (block new readers) if it is not set.
            if s % 2 == 0 {
                if let Err(e) = self.state.compare_exchange(s, s + 1, Relaxed, Relaxed) {
                    s = e;
                    continue;
                }
            }
            // Park on the wake counter until a release signals us, then re-check.
            let w = self.writer_wake_counter.load(Acquire);
            s = self.state.load(Relaxed);
            if s >= 2 {
                wait(&self.writer_wake_counter, w);
                s = self.state.load(Relaxed);
            }
        }
    }

    /// Try to acquire the exclusive lock without blocking. Succeeds only from a fully unlocked state.
    pub(crate) fn try_lock_exclusive(&self) -> bool {
        self.state
            .compare_exchange(0, WRITE_LOCKED, Acquire, Relaxed)
            .is_ok()
    }

    /// Whether the lock is currently held exclusively (write-locked).
    pub(crate) fn is_write_locked(&self) -> bool {
        self.state.load(Relaxed) == WRITE_LOCKED
    }

    /// End the exclusive section, leaving `readers` shared holders behind, and wake everyone who might
    /// now proceed.
    ///
    /// `readers == 0` fully releases the lock; `readers > 0` downgrades it to that many shared holders
    /// (used when the writer thread still holds reads it took during the exclusive section). Waking is
    /// the same in both cases: bump and `wake_one` the writer counter so a writer that parked while the
    /// lock was exclusive re-checks — it could not set its waiting bit while the state was `u32::MAX`,
    /// so on a downgrade it must re-arm or it would never be woken when the downgraded readers drain —
    /// and `wake_all` the state word so parked readers can retry.
    pub(crate) fn end_exclusive(&self, readers: u32) {
        self.state.store(readers * READER_UNIT, Release);
        self.writer_wake_counter.fetch_add(1, Release);
        wake_one(&self.writer_wake_counter);
        wake_all(&self.state);
    }

    /// Release the exclusive lock fully (no surviving reads). A readable convenience for tests; the
    /// reentrant layer calls [`end_exclusive`](Self::end_exclusive) directly with the surviving count.
    #[cfg(test)]
    pub(crate) fn unlock_exclusive(&self) {
        self.end_exclusive(0);
    }
}

#[cfg(all(test, loom))]
mod loom_tests {
    use super::*;
    use loom::sync::Arc;

    // Each model explores thread interleavings of the raw protocol. The `wait` mock yields to loom's
    // scheduler, so acquisition loops re-poll under every schedule. Because a yield/re-poll loop reads
    // to loom like a spin lock, we bound preemptions: this keeps exploration meaningful and
    // terminating instead of exploding combinatorially. Scenarios use 2–3 threads, one op each.
    fn model(f: impl Fn() + Sync + Send + 'static) {
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(3);
        builder.check(f);
    }

    #[test]
    fn two_writers_hand_off() {
        model(|| {
            let lock = Arc::new(RawRwLock::new());
            let l2 = Arc::clone(&lock);
            let t = loom::thread::spawn(move || {
                l2.lock_exclusive();
                l2.unlock_exclusive();
            });
            lock.lock_exclusive();
            lock.unlock_exclusive();
            t.join().unwrap();
            // Both writers ran; the lock must be fully unlocked.
            assert!(lock.try_lock_exclusive());
        });
    }

    #[test]
    fn writer_and_reader() {
        model(|| {
            let lock = Arc::new(RawRwLock::new());
            let l2 = Arc::clone(&lock);
            let t = loom::thread::spawn(move || {
                lock.lock_shared();
                lock.unlock_shared();
            });
            l2.lock_exclusive();
            l2.unlock_exclusive();
            t.join().unwrap();
            assert!(l2.try_lock_exclusive());
        });
    }

    #[test]
    fn reentrant_reader_vs_writer() {
        // A thread takes a read, then a reentrant read (bypassing the gate), while another thread
        // contends for the write lock. Exercises `add_shared_reentrant` and the last-reader wake under
        // every interleaving. Kept to two threads: reader/reader concurrency adds no new ordering
        // hazard (covered exhaustively by the TSan stress test) but explodes loom's spin exploration.
        model(|| {
            let lock = Arc::new(RawRwLock::new());
            let w = Arc::clone(&lock);
            let tw = loom::thread::spawn(move || {
                w.lock_exclusive();
                w.unlock_exclusive();
            });
            lock.lock_shared();
            lock.add_shared_reentrant();
            lock.unlock_shared();
            lock.unlock_shared();
            tw.join().unwrap();
            assert!(lock.try_lock_exclusive());
        });
    }

    #[test]
    fn downgrade_then_drain_wakes_writer() {
        // The write→read downgrade primitive: a writer ends its exclusive section leaving one reader,
        // then drains it, while another thread contends for the write lock. The contending writer must
        // be woken after the downgraded reader leaves (it could not arm its waiting bit while exclusive).
        model(|| {
            let lock = Arc::new(RawRwLock::new());
            let w = Arc::clone(&lock);
            let tw = loom::thread::spawn(move || {
                w.lock_exclusive();
                w.unlock_exclusive();
            });
            lock.lock_exclusive();
            lock.end_exclusive(1); // downgrade: one shared holder remains
            lock.unlock_shared(); // drain it -> the contending writer can proceed
            tw.join().unwrap();
            assert!(lock.try_lock_exclusive());
        });
    }

    #[test]
    fn multi_reader_downgrade_drains_in_order() {
        // Downgrade to *more than one* reader: a writer ends its exclusive section leaving two shared
        // holders (as the reentrant layer does when the writer took two reads during the section), then
        // drains them one at a time while another thread contends for the write lock. Only the last
        // `unlock_shared` may wake the contending writer; the `end_exclusive(2)` arithmetic must leave
        // exactly two readers behind.
        model(|| {
            let lock = Arc::new(RawRwLock::new());
            let w = Arc::clone(&lock);
            let tw = loom::thread::spawn(move || {
                w.lock_exclusive();
                w.unlock_exclusive();
            });
            lock.lock_exclusive();
            lock.end_exclusive(2); // downgrade: two shared holders remain
            lock.unlock_shared(); // one left -> writer must NOT proceed yet
            lock.unlock_shared(); // drained -> the contending writer can proceed
            tw.join().unwrap();
            assert!(lock.try_lock_exclusive());
        });
    }

    #[test]
    fn sole_reader_upgrade_races_foreign_reader() {
        // The sole-reader upgrade CAS racing another reader: it must succeed only when we are the only
        // reader, and either outcome must leave the lock consistent.
        model(|| {
            let lock = Arc::new(RawRwLock::new());
            let r = Arc::clone(&lock);
            let tr = loom::thread::spawn(move || {
                r.lock_shared();
                r.unlock_shared();
            });
            lock.lock_shared();
            if lock.try_upgrade(1) {
                lock.end_exclusive(0); // upgraded (we were sole reader) -> release fully
            } else {
                lock.unlock_shared();
            }
            tr.join().unwrap();
            assert!(lock.try_lock_exclusive());
        });
    }
}

#[cfg(all(test, shuttle))]
mod shuttle_tests {
    use super::*;
    use shuttle::sync::Arc;

    // Shuttle multiplexes tasks cooperatively, so `std` thread-locals would be shared across tasks;
    // we therefore exercise the thread-local-free raw core (the reentrant layer is covered by the
    // loom models and the TSan stress test). Shuttle's randomized scheduler handles the yield/re-poll
    // waiter without loom's combinatorial blow-up, so we can run more threads and more iterations.
    fn contention() {
        let lock = Arc::new(RawRwLock::new());
        let mut handles = Vec::new();
        for _ in 0..3 {
            let l = Arc::clone(&lock);
            handles.push(shuttle::thread::spawn(move || {
                l.lock_exclusive();
                l.unlock_exclusive();
            }));
        }
        for _ in 0..2 {
            let l = Arc::clone(&lock);
            handles.push(shuttle::thread::spawn(move || {
                l.lock_shared();
                // A reentrant read on the same task, then balanced release.
                l.add_shared_reentrant();
                l.unlock_shared();
                l.unlock_shared();
            }));
        }
        // A task exercising the downgrade primitive: take exclusive, leave one reader behind, drain it.
        {
            let l = Arc::clone(&lock);
            handles.push(shuttle::thread::spawn(move || {
                l.lock_exclusive();
                l.end_exclusive(1);
                l.unlock_shared();
            }));
        }
        // A task exercising the sole-reader upgrade CAS.
        {
            let l = Arc::clone(&lock);
            handles.push(shuttle::thread::spawn(move || {
                l.lock_shared();
                if l.try_upgrade(1) {
                    l.end_exclusive(0);
                } else {
                    l.unlock_shared();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert!(lock.try_lock_exclusive());
    }

    #[test]
    fn raw_protocol_under_random_schedules() {
        shuttle::check_random(contention, 5_000);
    }
}

#[cfg(all(test, not(loom), not(shuttle)))]
mod tests {
    use super::*;

    #[test]
    fn fresh_exclusive_acquire_release() {
        let lock = RawRwLock::new();
        assert!(lock.try_lock_exclusive());
        // Raw lock is non-reentrant: a second exclusive acquire must fail while held.
        assert!(!lock.try_lock_exclusive());
        lock.unlock_exclusive();
        assert!(lock.try_lock_exclusive());
        lock.unlock_exclusive();
    }

    #[test]
    fn readers_block_writers_and_vice_versa() {
        let lock = RawRwLock::new();
        assert!(lock.try_lock_shared());
        // A writer cannot acquire while a reader holds the lock.
        assert!(!lock.try_lock_exclusive());
        // A second reader can join.
        assert!(lock.try_lock_shared());
        assert!(!lock.try_lock_exclusive());
        lock.unlock_shared();
        // Still one reader left.
        assert!(!lock.try_lock_exclusive());
        lock.unlock_shared();
        // Now drained: a writer can acquire.
        assert!(lock.try_lock_exclusive());
        lock.unlock_exclusive();
    }

    #[test]
    fn reentrant_shared_add_does_not_block_writer_accounting() {
        let lock = RawRwLock::new();
        assert!(lock.try_lock_shared());
        lock.add_shared_reentrant(); // now two shared holders
        lock.unlock_shared(); // back to one
        assert!(!lock.try_lock_exclusive());
        lock.unlock_shared(); // drained
        assert!(lock.try_lock_exclusive());
        lock.unlock_exclusive();
    }

    #[test]
    fn writer_handoff_between_threads() {
        use std::sync::Arc;
        let lock = Arc::new(RawRwLock::new());
        lock.lock_exclusive();
        let l2 = Arc::clone(&lock);
        let h = std::thread::spawn(move || {
            // Blocks until the main thread releases, then acquires.
            l2.lock_exclusive();
            l2.unlock_exclusive();
        });
        // Give the spawned writer time to park.
        std::thread::sleep(std::time::Duration::from_millis(50));
        lock.unlock_exclusive();
        h.join().unwrap();
        // Lock is free again.
        assert!(lock.try_lock_exclusive());
        lock.unlock_exclusive();
    }
}
