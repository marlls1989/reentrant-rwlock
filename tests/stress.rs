//! Concurrency stress tests. Many threads hammer mixed read/write/reentrant patterns under a shared
//! invariant that must never be violated. Designed to also run under ThreadSanitizer:
//!
//! ```text
//! RUSTFLAGS="-Zsanitizer=thread" cargo +nightly test --test stress --target <host-triple>
//! ```

use reentrant_rwlock::ReentrantRwLock;
use std::sync::Arc;
use std::thread;

/// Protected state. `writer_active` is the exclusivity canary: while a writer holds the lock it is
/// `true`, and no *foreign* reader may ever observe it `true`.
struct Data {
    value: u64,
    writer_active: bool,
}

/// One exclusive critical section: assert nobody else is in it, flip the canary, bump the counter.
fn critical_section(d: &mut Data) {
    assert!(!d.writer_active, "two writers in the critical section");
    d.writer_active = true;
    d.value += 1;
    d.writer_active = false;
}

const WRITERS: u64 = 8;
const READERS: u64 = 8;
const ITERS: u64 = 2_000;

#[test]
fn mixed_load_preserves_invariants() {
    let lock = Arc::new(ReentrantRwLock::new(Data {
        value: 0,
        writer_active: false,
    }));
    let mut handles = Vec::new();

    for w in 0..WRITERS {
        let lock = Arc::clone(&lock);
        handles.push(thread::spawn(move || {
            for i in 0..ITERS {
                let mut guard = lock.write().unwrap();
                // Exclusivity: no other writer may be active.
                assert!(!guard.writer_active, "two writers in the critical section");
                guard.writer_active = true;

                // Every other iteration, do the increment through a nested (reentrant) write guard,
                // leaving the outer guard dormant while the inner one is alive.
                if i % 2 == 0 {
                    let mut nested = lock.write().unwrap();
                    assert!(nested.writer_active, "nested guard sees our own flag");
                    nested.value += 1;
                } else {
                    guard.value += 1;
                }

                // Read-while-write: the owner can take a read and sees its own in-progress state.
                {
                    let r = lock.read().unwrap();
                    assert!(r.writer_active);
                }

                guard.writer_active = false;
                drop(guard);

                // Occasionally yield to interleave threads more aggressively.
                if w == 0 && i % 256 == 0 {
                    thread::yield_now();
                }
            }
        }));
    }

    for _ in 0..READERS {
        let lock = Arc::clone(&lock);
        handles.push(thread::spawn(move || {
            for i in 0..ITERS {
                let guard = lock.read().unwrap();
                assert!(!guard.writer_active, "reader observed a writer mid-section");
                let seen = guard.value;
                if i % 2 == 0 {
                    // Reentrant read: still must never see a writer active.
                    let nested = lock.read().unwrap();
                    assert!(!nested.writer_active);
                    assert!(nested.value >= seen, "value went backwards");
                }
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    let final_guard = lock.read().unwrap();
    assert!(!final_guard.writer_active);
    assert_eq!(
        final_guard.value,
        WRITERS * ITERS,
        "lost or double-counted increments"
    );
}

#[test]
fn try_variants_under_contention() {
    // try_read/try_write must never hand out access that violates exclusivity, even under heavy
    // contention with blocking acquirers.
    let lock = Arc::new(ReentrantRwLock::new(Data {
        value: 0,
        writer_active: false,
    }));
    let mut handles = Vec::new();

    for _ in 0..WRITERS {
        let lock = Arc::clone(&lock);
        handles.push(thread::spawn(move || {
            for _ in 0..ITERS {
                // Prefer the non-blocking path, fall back to blocking so progress is still made.
                if let Ok(mut g) = lock.try_write() {
                    critical_section(&mut g);
                } else {
                    critical_section(&mut lock.write().unwrap());
                }
            }
        }));
    }

    let try_read_successes = Arc::new(std::sync::atomic::AtomicU64::new(0));
    for _ in 0..READERS {
        let lock = Arc::clone(&lock);
        let successes = Arc::clone(&try_read_successes);
        handles.push(thread::spawn(move || {
            for _ in 0..ITERS {
                if let Ok(g) = lock.try_read() {
                    assert!(!g.writer_active);
                    successes.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    assert_eq!(lock.read().unwrap().value, WRITERS * ITERS);
    // Guard against a vacuous pass: `try_read` must actually succeed sometimes, or the assertion above
    // proved nothing about read access.
    assert!(
        try_read_successes.load(std::sync::atomic::Ordering::Relaxed) > 0,
        "try_read never succeeded under contention"
    );
}

#[test]
fn upgrade_and_downgrade_under_contention() {
    // Hammer the sole-reader upgrade and the write→read downgrade against pure readers. The canary
    // must never be observed by a foreign reader, and no increment may be lost. Bounded loops
    // guarantee termination even though the upgrader only succeeds in sole-reader windows.
    const N: u64 = 400;
    let lock = Arc::new(ReentrantRwLock::new(Data {
        value: 0,
        writer_active: false,
    }));
    let mut handles = Vec::new();

    // One upgrader: read -> consuming sole-reader try_upgrade -> critical section -> release.
    {
        let lock = Arc::clone(&lock);
        handles.push(thread::spawn(move || {
            let mut done = 0;
            while done < N {
                let r = lock.read().unwrap();
                match r.try_upgrade() {
                    Ok(mut w) => {
                        critical_section(&mut w); // consumed the read; full release on drop
                        done += 1;
                    }
                    Err(_r) => { /* not the sole reader this round; the read drops, retry */ }
                }
            }
        }));
    }

    // Downgraders: write, take a read (read-while-write), release write (downgrade), then read it.
    for _ in 0..2 {
        let lock = Arc::clone(&lock);
        handles.push(thread::spawn(move || {
            for _ in 0..N {
                let mut w = lock.write().unwrap();
                critical_section(&mut w);
                let r = lock.read().unwrap(); // read-while-write (does not enter `state`)
                drop(w); // downgrade: r survives as a shared reader
                assert!(!r.writer_active); // dormant w is gone; r is now a normal read
                drop(r);
            }
        }));
    }

    // Pure readers contending: they cause upgrade misses and exercise shared access after downgrade.
    for _ in 0..READERS {
        let lock = Arc::clone(&lock);
        handles.push(thread::spawn(move || {
            for _ in 0..N {
                assert!(!lock.read().unwrap().writer_active);
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    assert_eq!(lock.read().unwrap().value, N * 3); // 1 upgrader + 2 downgraders
}
