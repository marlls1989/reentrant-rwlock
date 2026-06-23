//! A **reentrant** reader-writer lock built directly from atomics and OS wait/wake primitives (via
//! the [`atomic-wait`] crate) — *not* a wrapper around [`std::sync::RwLock`].
//!
//! Unlike the standard library lock, [`ReentrantRwLock`] lets a thread that already holds the
//! write lock re-enter it:
//!
//! * **Reentrant write** — a thread holding the write lock may acquire it again (recursively). Each
//!   acquire bumps a recursion count, and the lock is released to other threads only when that count
//!   returns to zero — when the last write guard drops.
//! * **Read-while-write** — a thread holding the write lock may also take a read lock. If that read
//!   outlives the write guard, the lock **downgrades** to a normal shared read (it keeps blocking
//!   other threads' writes but allows their reads).
//! * **Reentrant read** — a thread holding a read lock may take another read lock without
//!   deadlocking, even when a writer is waiting.
//! * **Sole-reader upgrade** — [`ReentrantRwLockReadGuard::try_upgrade`] turns a held read into the
//!   write lock, but only when the calling thread is the *sole* reader.
//!
//! The API mirrors [`std::sync::RwLock`] closely enough to be a drop-in replacement: it returns the
//! same [`LockResult`]/[`TryLockResult`] types and poisons on panic the same way, so existing
//! `.read().unwrap()` / `.write().unwrap()` call sites keep working.
//!
//! # Upgrades
//!
//! The only read-to-write upgrade path is [`ReentrantRwLockReadGuard::try_upgrade`], which **consumes**
//! the read guard. It is non-blocking and succeeds only when the calling thread is the sole reader,
//! otherwise returning the read guard unchanged — so it can never deadlock, and because it consumes the
//! read there is no live read guard to alias the resulting `&mut T`.
//!
//! Neither lock method upgrades. [`try_write`](ReentrantRwLock::try_write) reports
//! [`WouldBlock`](std::sync::TryLockError::WouldBlock) when the thread holds only reads. Blocking
//! [`write`](ReentrantRwLock::write) while holding *only* a read would deadlock, so it **panics**
//! instead (in every build).
//!
//! # Aliasing invariant
//!
//! A write guard hands out `&mut T`. While it is alive, any other guard the same thread holds on the
//! lock — an outer reentrant write guard, or a read taken during the exclusive section
//! (read-while-write) — must lie **dormant** (never dereferenced), so no two references to the data
//! alias. (`try_upgrade` sidesteps this for upgrades by consuming the read guard.) The usual nested,
//! single-threaded usage upholds this automatically.
//!
//! # `std` only
//!
//! Recursion tracking uses thread-locals, so there is no `no_std` build.
//!
//! # Fairness
//!
//! The lock is **writer-preferring**: once a writer is waiting, new (non-reentrant) readers block
//! until the writer has had its turn. This prevents writer starvation under continuous read load.
//!
//! [`atomic-wait`]: https://crates.io/crates/atomic-wait

#![forbid(unsafe_op_in_unsafe_fn)]
#![deny(missing_docs)]

mod depth;
mod guard;
mod lock;
mod state;
mod sync;
mod thread_id;

pub use guard::{ReentrantRwLockReadGuard, ReentrantRwLockWriteGuard};
pub use lock::ReentrantRwLock;

// Re-export the std result/error types so consumers can treat this as a drop-in replacement.
#[doc(no_inline)]
pub use std::sync::{LockResult, PoisonError, TryLockError, TryLockResult};
