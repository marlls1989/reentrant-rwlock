//! RAII guards returned by [`ReentrantRwLock`](crate::ReentrantRwLock).
//!
//! Guards are deliberately **not** `Send`: the recursion bookkeeping that decides what a guard's drop
//! must do is thread-local, so a guard may only be released on the thread that created it.

use crate::lock::ReentrantRwLock;
use std::fmt;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};

/// Shared-access guard from [`ReentrantRwLock::read`](crate::ReentrantRwLock::read). Dereferences to
/// the protected value.
///
/// Guards are `!Send` **and** `!Sync`: the recursion bookkeeping is thread-local, so a guard may
/// neither move to nor be shared by reference with another thread. (This is stricter than
/// [`std::sync::RwLock`]'s read guard, which is `Sync`.)
///
/// ```compile_fail,E0277
/// use reentrant_rwlock::ReentrantRwLock;
/// fn assert_send<T: Send>(_: T) {}
/// let lock = ReentrantRwLock::new(0);
/// let guard = lock.read().unwrap();
/// assert_send(guard); // error[E0277]: the guard is not `Send`
/// ```
#[must_use = "if unused, the lock is immediately released"]
pub struct ReentrantRwLockReadGuard<'a, T: ?Sized> {
    lock: &'a ReentrantRwLock<T>,
    // Raw pointer marker makes the guard `!Send + !Sync`.
    _not_send: PhantomData<*const ()>,
}

/// Exclusive-access guard from [`ReentrantRwLock::write`](crate::ReentrantRwLock::write). Dereferences
/// mutably to the protected value.
///
/// While this guard is alive, any other guard the same thread holds on this lock — an outer reentrant
/// write guard, or a read taken during the exclusive section (read-while-write) — must lie **dormant**;
/// see the [crate aliasing invariant](crate#aliasing-invariant).
///
/// Like the read guard, this is `!Send` and `!Sync`.
///
/// ```compile_fail,E0277
/// use reentrant_rwlock::ReentrantRwLock;
/// fn assert_send<T: Send>(_: T) {}
/// let lock = ReentrantRwLock::new(0);
/// let guard = lock.write().unwrap();
/// assert_send(guard); // error[E0277]: the guard is not `Send`
/// ```
#[must_use = "if unused, the lock is immediately released"]
pub struct ReentrantRwLockWriteGuard<'a, T: ?Sized> {
    lock: &'a ReentrantRwLock<T>,
    _not_send: PhantomData<*const ()>,
}

impl<'a, T: ?Sized> ReentrantRwLockReadGuard<'a, T> {
    pub(crate) fn new(lock: &'a ReentrantRwLock<T>) -> Self {
        Self {
            lock,
            _not_send: PhantomData,
        }
    }

    /// Attempts to upgrade this read guard to a write guard without blocking, **consuming** it.
    ///
    /// This is the only read-to-write upgrade path. It succeeds only when the calling thread is the
    /// **sole** holder of the lock (no other thread holds a read, no writer is waiting); otherwise it
    /// hands the read guard back unchanged in `Err`. It is non-blocking and race-free, so it can never
    /// deadlock.
    ///
    /// Because it consumes the read guard, there is no live read guard left to dereference while the
    /// returned write guard is alive — the upgrade is statically free of the aliasing footgun that a
    /// `lock.read()` + `lock.try_write()` pair would have. If this thread holds *several* reads, the
    /// others stay held and the lock downgrades back to them when the write guard is released.
    ///
    /// # Errors
    ///
    /// Returns `Err(self)` — the original, still-usable read guard — if the upgrade would not succeed
    /// immediately (another holder exists, a writer is waiting, or this thread already holds the write
    /// lock).
    ///
    /// # Examples
    ///
    /// ```
    /// use reentrant_rwlock::ReentrantRwLock;
    ///
    /// let lock = ReentrantRwLock::new(1);
    /// let r = lock.read().unwrap();
    /// let mut w = r.try_upgrade().unwrap(); // sole reader -> upgrades; `r` is consumed
    /// *w += 10;
    /// drop(w);
    /// assert_eq!(*lock.read().unwrap(), 11);
    /// ```
    pub fn try_upgrade(self) -> Result<ReentrantRwLockWriteGuard<'a, T>, Self> {
        if self.lock.try_upgrade_read() {
            let lock = self.lock;
            // `try_upgrade_read` already dropped this guard's depth entry; skip our own `release_read`.
            std::mem::forget(self);
            Ok(ReentrantRwLockWriteGuard::new(lock))
        } else {
            Err(self)
        }
    }
}

impl<'a, T: ?Sized> ReentrantRwLockWriteGuard<'a, T> {
    pub(crate) fn new(lock: &'a ReentrantRwLock<T>) -> Self {
        Self {
            lock,
            _not_send: PhantomData,
        }
    }
}

impl<T: ?Sized> Deref for ReentrantRwLockReadGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        // SAFETY: holding a read guard guarantees shared access to the data for the guard's lifetime.
        unsafe { &*self.lock.data_ptr() }
    }
}

impl<T: ?Sized> Deref for ReentrantRwLockWriteGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        // SAFETY: holding the write guard guarantees exclusive access to the data.
        unsafe { &*self.lock.data_ptr() }
    }
}

impl<T: ?Sized> DerefMut for ReentrantRwLockWriteGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: holding the write guard guarantees exclusive access. The caller upholds the
        // documented invariant that any dormant outer guard is not dereferenced while this is alive,
        // so this `&mut T` does not alias another reference to the data.
        unsafe { &mut *self.lock.data_ptr() }
    }
}

impl<T: ?Sized> Drop for ReentrantRwLockReadGuard<'_, T> {
    fn drop(&mut self) {
        self.lock.release_read();
    }
}

impl<T: ?Sized> Drop for ReentrantRwLockWriteGuard<'_, T> {
    fn drop(&mut self) {
        // Poison on panic regardless of nesting depth, so a panic caught by `catch_unwind` between a
        // nested drop and the outer drop still leaves the lock poisoned.
        if std::thread::panicking() {
            self.lock.set_poisoned();
        }
        self.lock.release_write();
    }
}

impl<T: ?Sized + fmt::Debug> fmt::Debug for ReentrantRwLockReadGuard<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (**self).fmt(f)
    }
}

impl<T: ?Sized + fmt::Debug> fmt::Debug for ReentrantRwLockWriteGuard<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (**self).fmt(f)
    }
}
