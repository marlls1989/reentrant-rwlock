# reentrant-rwlock

A **reentrant** reader-writer lock for Rust, built directly from atomics and OS wait/wake primitives
(via [`atomic-wait`]) — *not* a wrapper around `std::sync::RwLock`.

Unlike the standard library lock, a thread that already holds the write lock may re-enter it:

- **Reentrant write** — re-acquire the write lock recursively. Each acquire increments a recursion
  count and each guard drop decrements it; the lock is released to other threads when that count
  returns to zero.
- **Read-while-write** — a thread holding the write lock may also take a read lock. If that read
  outlives the write guard, the lock **downgrades** to a normal shared read (it keeps blocking other
  threads' writes but allows their reads).
- **Reentrant read** — a thread holding a read lock may take another read, even while a writer is
  waiting.
- **Sole-reader upgrade** — `ReentrantRwLockReadGuard::try_upgrade()` turns a held read into the write
  lock, but only when the calling thread is the *sole* reader. It consumes the read guard, so the
  upgrade is statically free of aliasing hazards.

[`atomic-wait`]: https://crates.io/crates/atomic-wait

The API mirrors `std::sync::RwLock` closely enough to be a drop-in replacement: same
`LockResult`/`TryLockResult` types, same poison-on-panic semantics, so `.read().unwrap()` /
`.write().unwrap()` call sites keep working.

```rust
use reentrant_rwlock::ReentrantRwLock;

let lock = ReentrantRwLock::new(0);
{
    let mut w = lock.write().unwrap();
    *w += 1;
    // Re-acquire the write lock on the same thread without deadlocking.
    let mut nested = lock.write().unwrap();
    *nested += 1;
}
assert_eq!(*lock.read().unwrap(), 2);
```

## Why

`std::sync::RwLock` is not reentrant: a thread that holds the write lock and tries to lock it again
deadlocks. Some designs hold a write lock across a user callback that legitimately needs to re-enter
the lock (e.g. a manager that builds nested values). This crate makes that pattern sound.

## Semantics

- **Writer-preferring.** Once a writer is waiting, new (non-reentrant) readers block until the writer
  has had its turn. This prevents writer starvation under continuous read load.
- **Upgrade only via `ReentrantRwLockReadGuard::try_upgrade()`, only when sole reader.** It consumes
  the read guard and succeeds only when the calling thread is the sole reader, else returns the guard
  unchanged — so it can never deadlock and leaves no live read guard to alias the new `&mut T`. The
  lock methods never upgrade: `try_write()` reports `WouldBlock` when the thread holds only reads, and
  blocking `write()` while holding only a read **panics** (it would otherwise deadlock).
- **Poisoning.** A panic while holding the **write** lock poisons it, after which `read()`/`write()`
  return `Err`. Read-only critical sections do not poison. Matches `std` semantics, and poisoning works
  through reentrant write sections (even when a panic is caught by `catch_unwind` between nested drops).
  `clear_poison()` and `is_poisoned()` are provided, as in std.
- **`std` only.** Recursion tracking uses thread-locals, so there is no `no_std` build.

## Aliasing invariant (dormant guards)

A write guard hands out `&mut T`. While it is alive, any *other* guard the same thread holds on the
lock — an outer reentrant write guard, or a read taken during the exclusive section (read-while-write)
— must lie **dormant** (never dereferenced), so that no two references to the data ever alias. The
usual nested, single-threaded usage upholds this automatically. (`try_upgrade()` avoids the issue for
upgrades by consuming the read guard.)

## Testing

This is a from-scratch concurrency primitive, so it is verified several ways:

- **Unit + behavioural tests** — reentrancy, read-while-write, poisoning, `try_*`, guard `Deref`.
- **Concurrency stress tests** under an invariant counter, runnable under **ThreadSanitizer**:

  ```sh
  rustup component add rust-src --toolchain nightly
  RUSTFLAGS="-Zsanitizer=thread" cargo +nightly test -Zbuild-std \
      --test stress --target $(rustc -vV | sed -n 's/host: //p')
  ```

- **`loom`** exhaustive model checking of the ordering core:

  ```sh
  RUSTFLAGS="--cfg loom" cargo test --lib state
  ```

- **`shuttle`** randomized schedule exploration of the ordering core:

  ```sh
  RUSTFLAGS="--cfg shuttle" cargo test --lib state
  ```

- **Miri** for the `unsafe`/`UnsafeCell` paths:

  ```sh
  MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test
  ```

## MSRV

Rust 1.85 (edition 2024).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT)
at your option.
