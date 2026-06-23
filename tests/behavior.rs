//! Behavioural tests for the public API: reentrancy, read-while-write, poisoning, and the std-like
//! result surface. Concurrency stress lives in `tests/stress.rs`.

use reentrant_rwlock::ReentrantRwLock;
use std::sync::Arc;

#[test]
fn read_and_write_deref() {
    let lock = ReentrantRwLock::new(5);
    assert_eq!(*lock.read().unwrap(), 5);
    *lock.write().unwrap() += 10;
    assert_eq!(*lock.read().unwrap(), 15);
}

#[test]
fn reentrant_write_three_deep() {
    let lock = ReentrantRwLock::new(0);
    let mut g1 = lock.write().unwrap();
    *g1 += 1;
    {
        let mut g2 = lock.write().unwrap();
        *g2 += 1;
        {
            let mut g3 = lock.write().unwrap();
            *g3 += 1;
        }
    }
    assert_eq!(*g1, 3);
}

#[test]
fn lock_released_only_after_outermost_write_drops() {
    // A foreign thread must observe the lock as held until the outermost write guard drops.
    // (The holding thread itself would re-enter, so the check has to come from another thread.)
    fn foreign_try_write_fails(lock: &Arc<ReentrantRwLock<i32>>) -> bool {
        let l = Arc::clone(lock);
        std::thread::spawn(move || l.try_write().is_err())
            .join()
            .unwrap()
    }

    let lock = Arc::new(ReentrantRwLock::new(0));
    let outer = lock.write().unwrap();
    {
        // Re-entry: still held; another thread must not be able to acquire.
        let _inner = lock.write().unwrap();
        assert!(
            foreign_try_write_fails(&lock),
            "inner re-entry still holds the lock"
        );
    }
    // Inner dropped, outer still alive: still held.
    assert!(
        foreign_try_write_fails(&lock),
        "outer guard still holds the lock"
    );
    drop(outer);
    // Now free.
    assert!(lock.try_write().is_ok());
}

#[test]
fn read_while_holding_write() {
    let lock = ReentrantRwLock::new(7);
    let mut w = lock.write().unwrap();
    *w = 8;
    // A writer can take a read of its own exclusive section without deadlocking.
    let r = lock.read().unwrap();
    assert_eq!(*r, 8);
    drop(r);
    *w = 9;
    drop(w);
    assert_eq!(*lock.read().unwrap(), 9);
}

#[test]
fn reentrant_read_does_not_deadlock_with_writer_waiting() {
    // Regression: a thread holding a read takes a second read while a writer is parked. Under
    // writer preference a naive lock would block the second read forever.
    let lock = Arc::new(ReentrantRwLock::new(0));
    let first = lock.read().unwrap();

    let l2 = Arc::clone(&lock);
    let writer = std::thread::spawn(move || {
        // Blocks: a reader is present. This sets the writer-waiting bit.
        let mut w = l2.write().unwrap();
        *w += 100;
    });
    // Give the writer time to park and flag itself waiting.
    std::thread::sleep(std::time::Duration::from_millis(50));

    // Reentrant read must succeed despite the waiting writer.
    let second = lock.read().unwrap();
    assert_eq!(*second, 0);

    drop(second);
    drop(first); // last reader gone -> writer proceeds
    writer.join().unwrap();
    assert_eq!(*lock.read().unwrap(), 100);
}

#[test]
fn try_read_and_try_write() {
    let lock = ReentrantRwLock::new(0);
    {
        let _r = lock.try_read().unwrap();
        // Holding a read: `try_write` does NOT upgrade — it reports `WouldBlock`. (Upgrading is only via
        // the consuming `ReadGuard::try_upgrade`.) A reentrant `try_read` still succeeds.
        assert!(
            lock.try_write().is_err(),
            "try_write must not upgrade a held read"
        );
        assert!(lock.try_read().is_ok());
    }
    {
        let _w = lock.try_write().unwrap();
        // Writer held by us: reentrant try_write succeeds, and a read-while-write on the same thread
        // succeeds (absorbed into our exclusive section).
        assert!(lock.try_write().is_ok());
        assert!(lock.try_read().is_ok());
    }
    assert!(lock.try_write().is_ok());
}

#[test]
fn poison_on_panic_in_write() {
    let lock = Arc::new(ReentrantRwLock::new(0));
    let l2 = Arc::clone(&lock);
    let _ = std::thread::spawn(move || {
        let _w = l2.write().unwrap();
        panic!("boom");
    })
    .join();

    assert!(lock.is_poisoned());
    assert!(lock.read().is_err());
    assert!(lock.write().is_err());
    // The guard inside the PoisonError is still usable.
    let recovered = lock.read().unwrap_err().into_inner();
    assert_eq!(*recovered, 0);
}

#[test]
fn read_only_panic_does_not_poison() {
    let lock = Arc::new(ReentrantRwLock::new(0));
    let l2 = Arc::clone(&lock);
    let _ = std::thread::spawn(move || {
        let _r = l2.read().unwrap();
        panic!("boom");
    })
    .join();
    assert!(!lock.is_poisoned());
    assert!(lock.read().is_ok());
}

#[test]
fn poison_survives_caught_panic_in_nested_write() {
    // A panic in a nested write section, caught by catch_unwind between the inner and outer sections,
    // must still poison the lock.
    let lock = ReentrantRwLock::new(0);
    let outer = lock.write().unwrap();
    // No `AssertUnwindSafe` needed: the lock is `RefUnwindSafe` (poison is the recovery point).
    let result = std::panic::catch_unwind(|| {
        let _inner = lock.write().unwrap();
        panic!("inner boom");
    });
    assert!(result.is_err());
    // Outer guard is still alive and the lock is already poisoned.
    assert!(lock.is_poisoned());
    drop(outer);
    assert!(lock.write().is_err());
}

#[test]
fn get_mut_and_into_inner() {
    let mut lock = ReentrantRwLock::new(vec![1, 2, 3]);
    lock.get_mut().unwrap().push(4);
    let v = lock.into_inner().unwrap();
    assert_eq!(v, vec![1, 2, 3, 4]);
}

#[test]
fn const_new_in_static() {
    static LOCK: ReentrantRwLock<i32> = ReentrantRwLock::new(42);
    assert_eq!(*LOCK.read().unwrap(), 42);
}

// Compile-time guarantee that the lock is Send + Sync.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ReentrantRwLock<i32>>();
};

// --- write→read downgrade and sole-reader upgrade ---------------------------

fn foreign<R: Send + 'static>(
    lock: &Arc<ReentrantRwLock<i32>>,
    f: impl FnOnce(&ReentrantRwLock<i32>) -> R + Send + 'static,
) -> R {
    let l = Arc::clone(lock);
    std::thread::spawn(move || f(&l)).join().unwrap()
}

#[test]
fn read_taken_during_write_downgrades_when_write_released() {
    let lock = Arc::new(ReentrantRwLock::new(10));
    let w = lock.write().unwrap();
    let r = lock.read().unwrap(); // read-while-write (dormant outer w from here on)
    drop(w); // downgrade: r becomes a normal shared read
    assert_eq!(*r, 10);
    // A foreign write must be blocked by the surviving read...
    assert!(
        foreign(&lock, |l| l.try_write().is_err()),
        "downgraded read must block writers"
    );
    // ...but a foreign read must succeed alongside it (shared mode).
    assert!(
        foreign(&lock, |l| l.try_read().is_ok()),
        "downgraded read must allow other readers"
    );
    drop(r);
    assert!(lock.try_write().is_ok());
}

#[test]
fn out_of_order_guard_drops_keep_lock_held() {
    let lock = Arc::new(ReentrantRwLock::new(0));
    let w = lock.write().unwrap();
    let r1 = lock.read().unwrap();
    let r2 = lock.read().unwrap();
    drop(w); // downgrade to two shared readers
    assert!(foreign(&lock, |l| l.try_write().is_err()));
    drop(r1);
    assert!(
        foreign(&lock, |l| l.try_write().is_err()),
        "still one reader left"
    );
    drop(r2);
    assert!(lock.try_write().is_ok());
}

#[test]
fn foreign_writer_parked_during_write_is_woken_after_downgrade() {
    let lock = Arc::new(ReentrantRwLock::new(0));
    let w = lock.write().unwrap();
    let r = lock.read().unwrap(); // read-while-write
    let l = Arc::clone(&lock);
    let writer = std::thread::spawn(move || {
        *l.write().unwrap() += 5; // parks while exclusive; must proceed after the read drains
    });
    std::thread::sleep(std::time::Duration::from_millis(50));
    drop(w); // downgrade: state has one reader; the parked writer must re-arm, not be lost
    std::thread::sleep(std::time::Duration::from_millis(20));
    drop(r); // last reader gone -> writer proceeds
    writer.join().unwrap();
    assert_eq!(*lock.read().unwrap(), 5);
}

#[test]
fn read_guard_try_upgrade_when_sole_reader() {
    let lock = ReentrantRwLock::new(1);
    let r = lock.read().unwrap(); // sole reader
    let mut w = r.try_upgrade().expect("sole reader should upgrade"); // consumes r
    *w += 10;
    drop(w); // no surviving reads on this thread -> fully released
    assert_eq!(*lock.read().unwrap(), 11);
}

#[test]
fn read_guard_try_upgrade_downgrades_to_surviving_read() {
    // Holding two reads, upgrading one consumes it; releasing the write guard must downgrade back to
    // the *other* still-held read (not fully release).
    let lock = Arc::new(ReentrantRwLock::new(5));
    let r1 = lock.read().unwrap();
    let r2 = lock.read().unwrap(); // depth == 2
    let mut w = r1.try_upgrade().expect("sole-thread reader should upgrade"); // consumes r1
    *w += 1;
    drop(w); // downgrade: one surviving read (r2) remains
    assert_eq!(*r2, 6); // r2 reads the committed write
    assert!(
        foreign(&lock, |l| l.try_write().is_err()),
        "surviving read must still block foreign writers"
    );
    drop(r2);
    assert!(lock.try_write().is_ok());
}

#[test]
fn read_guard_try_upgrade_fails_and_returns_guard_when_not_sole_reader() {
    use std::sync::mpsc::channel;
    let lock = Arc::new(ReentrantRwLock::new(0));
    let r = lock.read().unwrap(); // our read

    let (holding_tx, holding_rx) = channel();
    let (release_tx, release_rx) = channel();
    let l = Arc::clone(&lock);
    let other = std::thread::spawn(move || {
        let _r2 = l.read().unwrap();
        holding_tx.send(()).unwrap();
        release_rx.recv().unwrap();
    });
    holding_rx.recv().unwrap(); // another thread now holds a read

    // Upgrade must fail and hand the read guard back intact (no state corruption on CAS failure).
    let r = match r.try_upgrade() {
        Ok(_) => panic!("upgrade must fail when not the sole reader"),
        Err(r) => r,
    };
    assert_eq!(
        *r, 0,
        "returned read guard still derefs after a failed upgrade"
    );

    release_tx.send(()).unwrap();
    other.join().unwrap();
    // Now sole reader again: upgrade succeeds.
    let w = r.try_upgrade().expect("sole reader should upgrade now");
    drop(w);
}

// --- panic / poison interactions --------------------------------------------

#[test]
#[should_panic(expected = "read-to-write upgrade via write() deadlocks")]
fn blocking_write_while_holding_read_panics() {
    // A read-holder calling blocking `write()` would deadlock; it must panic loudly instead (in every
    // build profile), per the documented contract.
    let lock = ReentrantRwLock::new(0);
    let _r = lock.read().unwrap();
    let _w = lock.write().unwrap();
}

#[test]
fn panic_while_holding_read_during_write_poisons() {
    // A read taken during the exclusive section, then a panic before the write guard drops: the write
    // guard's unwind drop must still poison the lock.
    let lock = Arc::new(ReentrantRwLock::new(0));
    let l = Arc::clone(&lock);
    let _ = std::thread::spawn(move || {
        let _w = l.write().unwrap();
        let _r = l.read().unwrap(); // read-while-write
        panic!("boom");
    })
    .join();
    assert!(lock.is_poisoned());
}

#[test]
fn clear_poison_round_trip() {
    let lock = Arc::new(ReentrantRwLock::new(3));
    let l = Arc::clone(&lock);
    let _ = std::thread::spawn(move || {
        let _w = l.write().unwrap();
        panic!("boom");
    })
    .join();
    assert!(lock.is_poisoned());
    assert!(lock.read().is_err());

    lock.clear_poison();
    assert!(!lock.is_poisoned());
    assert_eq!(*lock.read().unwrap(), 3);
    assert!(lock.write().is_ok());
}

#[test]
fn poisoned_into_inner_and_get_mut_recover_value() {
    let mut lock = ReentrantRwLock::new(42);
    std::thread::scope(|s| {
        let _ = s
            .spawn(|| {
                let _w = lock.write().unwrap();
                panic!("boom");
            })
            .join();
    });
    assert!(lock.is_poisoned());
    // Both fallible accessors report poison but still hand back the value.
    assert_eq!(*lock.get_mut().unwrap_err().into_inner(), 42);
    assert_eq!(lock.into_inner().unwrap_err().into_inner(), 42);
}

// --- deeper reentrancy ------------------------------------------------------

#[test]
fn reentrant_read_three_deep() {
    let lock = Arc::new(ReentrantRwLock::new(7));
    let r1 = lock.read().unwrap();
    let r2 = lock.read().unwrap();
    let r3 = lock.read().unwrap();
    assert_eq!((*r1, *r2, *r3), (7, 7, 7));
    drop(r3);
    drop(r2);
    // Still one read held: a foreign writer is blocked.
    assert!(foreign(&lock, |l| l.try_write().is_err()));
    drop(r1);
    assert!(lock.try_write().is_ok());
}

#[test]
fn mixed_write_read_nest_downgrades_and_releases_cleanly() {
    let lock = Arc::new(ReentrantRwLock::new(0));
    {
        let mut w = lock.write().unwrap();
        *w += 1;
        {
            let mut w2 = lock.write().unwrap(); // reentrant write
            *w2 += 1;
        }
        let r1 = lock.read().unwrap(); // read-while-write (dormant while `w` is alive)
        let r2 = lock.read().unwrap();
        drop(w); // downgrade to two shared reads; r1/r2 become normal reads
        assert_eq!((*r1, *r2), (2, 2));
        drop(r1);
        drop(r2);
    }
    assert!(
        foreign(&lock, |l| l.try_write().is_ok()),
        "balanced nest leaves the lock fully released"
    );
}

// --- trait surface ----------------------------------------------------------

#[test]
fn default_and_from() {
    let d: ReentrantRwLock<i32> = ReentrantRwLock::default();
    assert_eq!(*d.read().unwrap(), 0);
    let f = ReentrantRwLock::from(9);
    assert_eq!(*f.read().unwrap(), 9);
}

#[test]
fn debug_shows_value_then_locked_then_poisoned() {
    use std::sync::mpsc::channel;

    // Unlocked: shows the value and the poisoned flag.
    let lock = ReentrantRwLock::new(7);
    let s = format!("{lock:?}");
    assert!(s.contains('7'), "debug shows the value: {s}");
    assert!(s.contains("poisoned"), "debug shows the poisoned flag: {s}");

    // A foreign thread holds the write lock: shows `<locked>`.
    let lock = Arc::new(ReentrantRwLock::new(0));
    let l = Arc::clone(&lock);
    let (held_tx, held_rx) = channel();
    let (release_tx, release_rx) = channel();
    let h = std::thread::spawn(move || {
        let _w = l.write().unwrap();
        held_tx.send(()).unwrap();
        release_rx.recv().unwrap();
    });
    held_rx.recv().unwrap();
    assert!(format!("{lock:?}").contains("<locked>"));
    release_tx.send(()).unwrap();
    h.join().unwrap();
}
