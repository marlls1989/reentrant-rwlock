//! The public [`ReentrantRwLock`] type and its acquisition logic.

use crate::depth;
use crate::guard::{ReentrantRwLockReadGuard, ReentrantRwLockWriteGuard};
use crate::state::RawRwLock;
use crate::thread_id::thread_token;
use std::cell::UnsafeCell;
use std::fmt;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64};
use std::sync::{LockResult, PoisonError, TryLockError, TryLockResult};

/// How an acquisition should behave when the lock is not immediately available: block until it can be
/// taken, or give up and report `WouldBlock`. Clearer at call sites than a bare `bool`.
#[derive(Clone, Copy)]
enum Mode {
    Block,
    Try,
}

/// The field initializer for [`ReentrantRwLock::new`], written once so the `const` (real) and
/// non-`const` (loom) constructors cannot drift.
macro_rules! lock_new {
    ($value:expr) => {
        Self {
            raw: RawRwLock::new(),
            owner: AtomicU64::new(0),
            write_recursion: AtomicU32::new(0),
            poisoned: AtomicBool::new(false),
            data: UnsafeCell::new($value),
        }
    };
}

/// A reader-writer lock that a single thread may re-enter.
///
/// See the [crate docs](crate) for the reentrancy rules and fairness policy. The API mirrors
/// [`std::sync::RwLock`], so existing `.read().unwrap()` / `.write().unwrap()` call sites work
/// unchanged.
///
/// # Examples
///
/// ```
/// use reentrant_rwlock::ReentrantRwLock;
///
/// let lock = ReentrantRwLock::new(0);
/// {
///     let mut w = lock.write().unwrap();
///     *w += 1;
///     // Re-acquire the write lock on the same thread without deadlocking.
///     let mut nested = lock.write().unwrap();
///     *nested += 1;
/// }
/// assert_eq!(*lock.read().unwrap(), 2);
/// ```
pub struct ReentrantRwLock<T: ?Sized> {
    raw: RawRwLock,
    /// Identity token of the thread currently holding the write lock, or `0` if write-unlocked.
    owner: AtomicU64,
    /// Re-entry depth of the current writer; `0` when not write-held. Only the current owner thread
    /// ever touches it, and the next writer cannot acquire until this one's release stores `state`
    /// (Release) and that writer's acquiring CAS reads it (Acquire) — so the `state` handoff supplies
    /// the happens-before edge and `Relaxed` access here is sufficient.
    write_recursion: AtomicU32,
    poisoned: AtomicBool,
    data: UnsafeCell<T>,
}

// The lock is shareable across threads under the same bounds as `std::sync::RwLock`.
unsafe impl<T: ?Sized + Send> Send for ReentrantRwLock<T> {}
unsafe impl<T: ?Sized + Send + Sync> Sync for ReentrantRwLock<T> {}

// Like `std::sync::RwLock`, the lock is an unwind-safety recovery point: a panic while the write lock
// is held poisons it, so observing the lock after a panic is sound regardless of `T`.
impl<T: ?Sized> std::panic::UnwindSafe for ReentrantRwLock<T> {}
impl<T: ?Sized> std::panic::RefUnwindSafe for ReentrantRwLock<T> {}

impl<T> ReentrantRwLock<T> {
    /// Creates a new, unlocked lock holding `value`.
    #[cfg(not(loom))]
    pub const fn new(value: T) -> Self {
        lock_new!(value)
    }

    /// Creates a new, unlocked lock holding `value`. Not `const` under `--cfg loom`, where the
    /// instrumented atomics have non-`const` constructors.
    #[cfg(loom)]
    pub fn new(value: T) -> Self {
        lock_new!(value)
    }

    /// Consumes the lock, returning the inner value.
    ///
    /// # Errors
    ///
    /// Returns [`PoisonError`] if the lock is poisoned; its [`into_inner`](PoisonError::into_inner)
    /// still yields the value.
    pub fn into_inner(self) -> LockResult<T> {
        let poisoned = self.poisoned.load(Acquire);
        let value = self.data.into_inner();
        if poisoned {
            Err(PoisonError::new(value))
        } else {
            Ok(value)
        }
    }
}

impl<T: ?Sized> ReentrantRwLock<T> {
    /// Acquires a shared (read) lock, blocking until it can be obtained.
    ///
    /// Re-entrant: a thread already holding a read lock — or the write lock — may call this without
    /// deadlocking. A *fresh* read blocks while a writer holds or is waiting for the lock (writer
    /// preference); a reentrant read, or a read taken while this thread holds the write lock, does not.
    ///
    /// # Errors
    ///
    /// Returns [`PoisonError`] if the lock is poisoned (a thread panicked while holding the write lock).
    ///
    /// # Panics
    ///
    /// Panics if the number of concurrent readers would overflow (~`u32::MAX / 2`).
    pub fn read(&self) -> LockResult<ReentrantRwLockReadGuard<'_, T>> {
        self.acquire_read(Mode::Block);
        self.lock_result(ReentrantRwLockReadGuard::new(self))
    }

    /// Acquires the exclusive (write) lock, blocking until it can be obtained.
    ///
    /// Re-entrant: a thread already holding the write lock may call this again. While the returned
    /// guard is alive, any other guard this thread already holds on the lock must lie dormant — see the
    /// [crate aliasing invariant](crate#aliasing-invariant).
    ///
    /// # Errors
    ///
    /// Returns [`PoisonError`] if the lock is poisoned.
    ///
    /// # Panics
    ///
    /// This method does **not** upgrade: calling it while holding *only* a read lock on the same
    /// instance would deadlock, so it **panics** instead. To upgrade a held read, consume it with
    /// [`ReentrantRwLockReadGuard::try_upgrade`].
    pub fn write(&self) -> LockResult<ReentrantRwLockWriteGuard<'_, T>> {
        self.acquire_write(Mode::Block);
        self.lock_result(ReentrantRwLockWriteGuard::new(self))
    }

    /// Attempts to acquire a shared lock without blocking.
    ///
    /// Like [`read`](Self::read), a reentrant read (or a read taken while this thread holds the write
    /// lock) always succeeds; only a *fresh* read can report `WouldBlock`.
    ///
    /// # Errors
    ///
    /// Returns [`TryLockError::WouldBlock`] if a *fresh* read would block — a writer holds or is waiting
    /// for the lock and this thread does not already hold it. Returns [`TryLockError::Poisoned`] if the
    /// lock is poisoned.
    ///
    /// # Panics
    ///
    /// Panics if the number of concurrent *fresh* readers would overflow (~`u32::MAX / 2`).
    pub fn try_read(&self) -> TryLockResult<ReentrantRwLockReadGuard<'_, T>> {
        self.finish_try(self.acquire_read(Mode::Try), || {
            ReentrantRwLockReadGuard::new(self)
        })
    }

    /// Attempts to acquire the exclusive lock without blocking.
    ///
    /// Re-entrant: succeeds immediately if this thread already holds the write lock. This method does
    /// **not** upgrade — a thread holding *only* read locks gets [`TryLockError::WouldBlock`]. To
    /// upgrade a held read, consume it with [`ReentrantRwLockReadGuard::try_upgrade`] (the only upgrade
    /// path; it is statically alias-safe because it consumes the read guard). While the returned guard
    /// is alive, any other guard this thread already holds must lie dormant — see the
    /// [crate aliasing invariant](crate#aliasing-invariant).
    ///
    /// # Errors
    ///
    /// Returns [`TryLockError::WouldBlock`] if the lock cannot be taken immediately (it is read- or
    /// write-held by anyone, including a read held by this thread), or [`TryLockError::Poisoned`] if the
    /// lock is poisoned.
    pub fn try_write(&self) -> TryLockResult<ReentrantRwLockWriteGuard<'_, T>> {
        self.finish_try(self.acquire_write(Mode::Try), || {
            ReentrantRwLockWriteGuard::new(self)
        })
    }

    /// Returns `true` if the lock has been poisoned by a panic in a write critical section.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Acquire)
    }

    /// Clears the poisoned state, allowing subsequent `read`/`write` calls to succeed again.
    ///
    /// Like [`std::sync::RwLock::clear_poison`] this takes `&self` (so it is reachable through a shared
    /// `Arc<…>`, the usual recovery path). Clearing is a manual recovery operation: it does not affect
    /// currently-held guards, and any [`PoisonError`] already obtained stays usable. Because it is a
    /// plain store, calling it *concurrently* with a thread unwinding out of a write critical section
    /// can race that thread's poison-set and lose it — only clear once you know no writer can be
    /// dropping a guard at the same time.
    pub fn clear_poison(&self) {
        self.poisoned.store(false, Release);
    }

    /// Returns a mutable reference to the inner value. No locking is needed because the borrow is
    /// statically exclusive.
    ///
    /// # Errors
    ///
    /// Returns [`PoisonError`] if the lock is poisoned; its [`into_inner`](PoisonError::into_inner)
    /// still yields the reference.
    pub fn get_mut(&mut self) -> LockResult<&mut T> {
        let poisoned = *self.poisoned.get_mut();
        let value = self.data.get_mut();
        if poisoned {
            Err(PoisonError::new(value))
        } else {
            Ok(value)
        }
    }

    // --- acquisition ladders (shared by the blocking and non-blocking entry points) -----------

    /// Acquire a read on behalf of `read`/`try_read`. Returns `false` only in [`Mode::Try`] when a
    /// fresh acquire would have blocked.
    fn acquire_read(&self, mode: Mode) -> bool {
        let addr = self.addr();
        if self.holds_write() {
            // Read taken while we hold the write lock: absorbed into the exclusive section. It is
            // recorded thread-locally but does not enter `state` (which is `u32::MAX`); on write
            // release it materializes as a shared reader (downgrade).
            depth::inc_read(addr);
            return true;
        }
        if depth::read_depth(addr) > 0 {
            // Reentrant read: bypass the writer-preference gate so we cannot self-deadlock.
            self.raw.add_shared_reentrant();
            depth::inc_read(addr);
            return true;
        }
        // Fresh read.
        match mode {
            Mode::Block => self.raw.lock_shared(),
            Mode::Try => {
                if !self.raw.try_lock_shared() {
                    return false;
                }
            }
        }
        depth::inc_read(addr);
        true
    }

    /// Acquire the write lock on behalf of `write`/`try_write`. Returns `false` only in [`Mode::Try`]
    /// when the lock could not be taken immediately. This path never upgrades a held read — the only
    /// upgrade is the consuming [`ReentrantRwLockReadGuard::try_upgrade`], which keeps the held read
    /// statically unavailable while the write guard lives.
    fn acquire_write(&self, mode: Mode) -> bool {
        if self.holds_write() {
            self.write_recursion.fetch_add(1, Relaxed);
            return true;
        }
        match mode {
            Mode::Block => {
                // A thread holding only a read that blocks for the write lock would wait forever (its
                // own read keeps `state` from draining). That is a programming error; fail loudly in
                // every build rather than deadlock silently. `try_upgrade` is the supported path.
                assert!(
                    depth::read_depth(self.addr()) == 0,
                    "read-to-write upgrade via write() deadlocks; use ReentrantRwLockReadGuard::try_upgrade()"
                );
                self.raw.lock_exclusive();
            }
            Mode::Try => {
                // Fresh exclusive only (CAS from fully unlocked). A held read leaves `state` non-zero,
                // so this reports `WouldBlock` rather than upgrading.
                if !self.raw.try_lock_exclusive() {
                    return false;
                }
            }
        }
        self.owner.store(thread_token(), Release);
        self.write_recursion.store(1, Relaxed);
        true
    }

    /// Upgrade the calling thread's held read(s) to the write lock, consuming one read guard. Backs
    /// [`ReentrantRwLockReadGuard::try_upgrade`]; returns whether the upgrade succeeded. Non-blocking
    /// and race-free: it succeeds only when this thread is the *sole* holder (the CAS fails if any
    /// other reader exists or a writer is waiting), so it can never deadlock.
    pub(crate) fn try_upgrade_read(&self) -> bool {
        let addr = self.addr();
        let held = depth::read_depth(addr);
        debug_assert!(held > 0, "try_upgrade_read requires a held read");
        if !self.raw.try_upgrade(held) {
            return false;
        }
        // The consumed guard's read is now absorbed into the exclusive section: drop its depth entry so
        // only the *other* reads this thread still holds (if any) re-materialize on release (downgrade).
        depth::dec_read(addr);
        self.owner.store(thread_token(), Release);
        self.write_recursion.store(1, Relaxed);
        true
    }

    // --- release paths, called from the guards' `Drop` ----------------------------------------

    /// Release one read guard.
    pub(crate) fn release_read(&self) {
        depth::dec_read(self.addr());
        // A read still inside this thread's own exclusive section never entered `state`, so there is
        // nothing to release — the eventual write release (downgrade) accounts for it. Otherwise it is
        // a genuine shared holder.
        if !self.holds_write() {
            self.raw.unlock_shared();
        }
    }

    /// Release one write guard; the call that drops the recursion count to zero performs the real
    /// release, either fully unlocking or downgrading to the reads taken during the exclusive section.
    pub(crate) fn release_write(&self) {
        if self.write_recursion.fetch_sub(1, Relaxed) == 1 {
            // Clear ownership before reopening `state`, so a thread that acquires next cannot have its
            // freshly stored owner clobbered.
            let readers = depth::read_depth(self.addr());
            self.clear_owner();
            self.raw.end_exclusive(readers);
        }
    }

    /// Records the panic flag from a write guard dropped while unwinding.
    pub(crate) fn set_poisoned(&self) {
        self.poisoned.store(true, Release);
    }

    /// Raw data pointer for the guards' `Deref`/`DerefMut`.
    pub(crate) fn data_ptr(&self) -> *mut T {
        self.data.get()
    }

    // --- internals ----------------------------------------------------------------------------

    /// Whether the calling thread currently holds the write lock on this instance.
    fn holds_write(&self) -> bool {
        // Any thread may call this, but only the true owner passes the token comparison: tokens are
        // unique and never reused (`thread_id`), so no foreign thread's token can collide with a stored
        // owner. The `Relaxed` `is_write_locked` read is therefore only ever evaluated by the owner,
        // observing a value it published itself in program order after its own acquiring CAS — so the
        // weak orderings are sufficient here.
        self.owner.load(Acquire) == thread_token() && self.raw.is_write_locked()
    }

    fn clear_owner(&self) {
        self.owner.store(0, Release);
    }

    /// Stable per-instance key for the thread-local read-recursion map.
    fn addr(&self) -> usize {
        (self as *const Self).addr()
    }

    /// Wrap an acquired guard in a [`LockResult`], degrading to [`PoisonError`] when poisoned.
    fn lock_result<G>(&self, guard: G) -> LockResult<G> {
        if self.poisoned.load(Acquire) {
            Err(PoisonError::new(guard))
        } else {
            Ok(guard)
        }
    }

    /// Wrap an acquired guard in a [`TryLockResult`] (a poisoned lock yields `TryLockError::Poisoned`,
    /// which wraps exactly the same [`PoisonError`] as [`lock_result`](Self::lock_result)).
    fn try_lock_result<G>(&self, guard: G) -> TryLockResult<G> {
        self.lock_result(guard).map_err(TryLockError::Poisoned)
    }

    /// Finish a non-blocking acquisition: wrap the guard when `acquired`, else report `WouldBlock`. The
    /// guard is built lazily via `make` so it is never constructed (and thus never dropped/released) on
    /// the would-block path. Shared by `try_read`/`try_write`.
    fn finish_try<G>(&self, acquired: bool, make: impl FnOnce() -> G) -> TryLockResult<G> {
        if acquired {
            self.try_lock_result(make())
        } else {
            Err(TryLockError::WouldBlock)
        }
    }
}

impl<T: Default> Default for ReentrantRwLock<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T> From<T> for ReentrantRwLock<T> {
    fn from(value: T) -> Self {
        Self::new(value)
    }
}

impl<T: ?Sized + fmt::Debug> fmt::Debug for ReentrantRwLock<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut d = f.debug_struct("ReentrantRwLock");
        match self.try_read() {
            Ok(guard) => {
                d.field("data", &&*guard);
            }
            Err(TryLockError::Poisoned(err)) => {
                d.field("data", &&**err.get_ref());
            }
            Err(TryLockError::WouldBlock) => {
                d.field("data", &format_args!("<locked>"));
            }
        }
        d.field("poisoned", &self.is_poisoned());
        d.finish_non_exhaustive()
    }
}
