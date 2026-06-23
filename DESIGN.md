# Design requirements: `reentrant-rwlock`

> Handoff brief for planning this crate. Produced from the espresso-logic 4.1.0 blind review, where the
> originating bug was found. A separate Claude Code session should turn this into an implementation plan.

## Purpose & origin

A standalone, reusable Rust crate providing a **reentrant reader-writer lock** built from primitives. It
exists to fix a concrete bug in `espresso-logic`: `BoolExpr::build` holds the BDD manager's write lock
across a user closure, so any nested `BoolExpr` constructor/operator/`parse` re-acquires the same lock on
the same thread and **silently deadlocks** (std `RwLock` is not reentrant). The lock must let a thread that
already holds the write lock re-enter — taking further write *or* read access — without deadlocking,
because that access is always strictly nested and single-threaded (nothing yields while the lock is held).

## Non-negotiable requirements

1. **Reentrant write.** A thread already holding the write lock may acquire the write lock again
   (recursively). Releases are balanced; the lock is released to other threads only when the outermost
   write guard drops.
2. **Permissive read-while-write.** A thread already holding the write lock may acquire a read lock — it
   already has exclusive access, so this is sound and must not deadlock.
3. **Reentrant read** (a thread holding a read lock taking another read) — standard rwlock behaviour;
   support it.
4. **Built from primitives — NOT a wrapper over `std::sync::RwLock`.** Use atomics + thread-locals
   directly. Agreed shape: per-thread read-recursion and write-recursion counters, a global atomic readers
   count, and a global atomic writer state.
5. **Blocking via futex — use the [`atomic-wait`](https://crates.io/crates/atomic-wait) crate**
   (`wait`/`wake_one`/`wake_all` over `AtomicU32`). No busy-spin as the primary wait strategy (a short,
   bounded spin before parking is acceptable).
6. **Explicit poison-on-panic.** If a thread panics while holding the **write** lock, the lock becomes
   poisoned (its own `poisoned` flag, set in the write guard's `Drop` when `std::thread::panicking()`).
   `read()`/`write()` then return `Err(PoisonError<Guard>)`. **Never auto-recover** from poison — propagate
   it. Read-only critical sections do **not** poison (match std semantics). Poisoning must cover the
   reentrant write path too (which holds no underlying std guard).
7. **`std`-compatible API.** Mirror `std::sync::RwLock<T>` closely enough that a consumer can swap
   `RwLock<T>` → `ReentrantRwLock<T>` and keep `.read().unwrap()` / `.write().unwrap()` call sites
   unchanged.

## API surface (target)

```rust
pub struct ReentrantRwLock<T: ?Sized> { /* … */ }
pub struct ReentrantRwLockReadGuard<'a, T: ?Sized>  { /* Deref<Target = T> */ }
pub struct ReentrantRwLockWriteGuard<'a, T: ?Sized> { /* Deref + DerefMut */ }

impl<T> ReentrantRwLock<T> {
    pub const fn new(value: T) -> Self;            // const fn if achievable
    pub fn read(&self)  -> LockResult<ReentrantRwLockReadGuard<'_, T>>;
    pub fn write(&self) -> LockResult<ReentrantRwLockWriteGuard<'_, T>>;
    pub fn try_read(&self)  -> TryLockResult<ReentrantRwLockReadGuard<'_, T>>;
    pub fn try_write(&self) -> TryLockResult<ReentrantRwLockWriteGuard<'_, T>>;
    pub fn is_poisoned(&self) -> bool;
    pub fn into_inner(self) -> LockResult<T>;
    pub fn get_mut(&mut self) -> LockResult<&mut T>;
}
// LockResult / PoisonError / TryLockError: reuse std's or provide equivalents.
```

- Write guard is `DerefMut`; **a reentrant write guard must NOT hand out a second `&mut T` that aliases an
  outer one** — the safety story relies on nested, non-overlapping borrows. Document this invariant
  precisely (the consumer's outer guard is dormant — never dereferenced — while a nested guard is alive).
- `Send`/`Sync`: `ReentrantRwLock<T>: Send + Sync where T: Send + Sync`. Guards are **not** `Send`
  (recursion counts are thread-local).

## Soundness & semantics to nail down (the hard parts — for the planner to resolve)

- **Per-instance, per-thread recursion tracking.** Thread-locals are keyed by thread only, but a generic
  crate has many lock instances. A single thread-local counter pair would conflate instances. Resolve via
  either (a) the writer's owning-thread id stored *in the instance* + an in-instance recursion count only
  the owner touches (works for the write side since there's one writer), plus a thread-local keyed by lock
  address for read recursion; or (b) a thread-local map `addr → (read_count, write_count)`. Pick one;
  justify the cost.
- **Read→write upgrade hazard.** Define what happens when a thread holding **only** a read lock calls
  `write()`. Safest initial policy: **forbid** (document as deadlock/panic; debug-assert `read_count == 0`
  on a fresh write acquire). The espresso use case never upgrades. Don't silently support upgrade unless
  proven race-free.
- **The acquisition races.** The reader-increment-vs-writer-acquire race and writer-vs-readers-draining are
  the classic footguns — specify the exact atomic protocol and **memory orderings** (Acquire on lock,
  Release on unlock; SeqCst only where genuinely needed). State the writer-starvation/fairness policy
  (writer-preference is fine for this workload; document it).
- **Futex state layout.** Decide what `AtomicU32`(s) threads `wait`/`wake` on (e.g. a packed state word:
  writer bit + reader count, or separate words). `atomic-wait` waits on one `AtomicU32`, so the blocking
  variable must encode enough to detect the wake condition without lost wakeups.
- **Poison + reentrancy interaction.** A panic during a nested write, possibly caught by `catch_unwind`
  inside the outer critical section, must still poison. The own-flag-set-on-panicking-`Drop` approach
  covers this; verify it.

## Packaging

- **Its own repository** (this folder), published to **crates.io** under a suitable name (e.g.
  `reentrant-rwlock`; verify availability). `espresso-logic` will later depend on the *published* version —
  a path-only dep blocks publishing espresso-logic.
- Keep the dependency surface minimal: ideally just `atomic-wait`. Thread-locals imply `std`, so realistically
  `std`-only (no `no_std`), but state that explicitly.
- MSRV statement; `#![forbid(unsafe_op_in_unsafe_fn)]`; deny missing docs.

## Testing (a from-scratch concurrent primitive demands more than unit tests)

- **Correctness unit tests:** reentrant write, reentrant read, read-while-write, balanced release ordering,
  poison propagation, `try_*` non-blocking paths, guard `Deref`/`DerefMut`.
- **Concurrency stress tests:** many threads × many iterations hammering mixed read/write/reentrant patterns
  under a counter/invariant that must never be violated; run under **ThreadSanitizer**
  (`-Z sanitizer=thread`) in CI.
- **Model checking:** `loom` cannot model `atomic-wait` futex syscalls. Mitigation: **abstract the
  wait/wake primitive behind a trait** so the ordering core can be model-checked under `loom` (with a
  loom-friendly mock waiter), while the futex impl is used in production. Alternatively evaluate `shuttle`.
  Decide and justify.
- **Poison-under-panic tests** and a **Miri** run for the `unsafe`/`UnsafeCell` paths (Miri won't run the
  futex but will check the non-blocking single-thread reentrancy paths).

## Acceptance criteria

- Drop-in replaces `std::sync::RwLock` at espresso-logic's manager lock site such that a `BoolExpr::build`
  closure can call `BoolExpr::parse` / operators / `evaluate` **without deadlocking**, with all
  espresso-logic tests + the 363-case byte-exact regression still green.
- Clean under TSan and Miri (for the paths each can reach); no clippy warnings; full rustdoc with examples.

## Context links (for the planning session)

- Consumer bug site: `espresso-logic` → `src/expression/builder.rs` (`BoolExpr::build` holds
  `manager.write()` across the closure); the manager is `src/expression/manager.rs`. The intended swap is
  the manager's lock type only — call sites keep `.read().unwrap()` / `.write().unwrap()`.
- The espresso-logic 4.1.0 release ships an **interim documented precondition** on `build` (handles only
  from the `BddBuilder`); this crate is the real fix and lands in a later espresso-logic release.
