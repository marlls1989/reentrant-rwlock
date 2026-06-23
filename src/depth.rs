//! Per-thread, per-lock read-recursion tracking.
//!
//! Reentrant *reads* need a thread-local record so a reader that already holds this lock can take a
//! further read without being blocked by a waiting writer (which would otherwise deadlock under the
//! writer-preferring policy). The record is keyed by lock address, so a single thread can hold reads
//! on many distinct locks without conflating them.
//!
//! Write recursion needs no record here: the lock recognises its own writer via the in-instance owner
//! token, and each write guard already knows whether it is the outermost or a re-entry.

use std::cell::RefCell;
use std::collections::HashMap;

thread_local! {
    static READ_DEPTH: RefCell<HashMap<usize, u32>> = RefCell::new(HashMap::new());
}

/// How many read guards this thread currently holds on the lock at `addr`.
pub(crate) fn read_depth(addr: usize) -> u32 {
    READ_DEPTH.with(|m| m.borrow().get(&addr).copied().unwrap_or(0))
}

/// Records that this thread acquired another read guard on the lock at `addr`.
pub(crate) fn inc_read(addr: usize) {
    READ_DEPTH.with(|m| *m.borrow_mut().entry(addr).or_insert(0) += 1);
}

/// Records that this thread released a read guard on the lock at `addr`, forgetting the lock once the
/// count reaches zero so the map does not grow without bound.
pub(crate) fn dec_read(addr: usize) {
    READ_DEPTH.with(|m| {
        let mut map = m.borrow_mut();
        // Fail loud on an unbalanced release: a missing entry or a zero count means the read
        // accounting has drifted, which would otherwise silently wrap to a huge count and corrupt the
        // reentrant-read fast path. This is unreachable given balanced guard drops.
        let count = map
            .get_mut(&addr)
            .expect("dec_read without a matching inc_read (read accounting underflow)");
        *count = count
            .checked_sub(1)
            .expect("dec_read underflow (read accounting drift)");
        if *count == 0 {
            map.remove(&addr);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starts_at_zero() {
        assert_eq!(read_depth(0xAAAA), 0);
    }

    #[test]
    fn inc_and_dec_are_balanced() {
        let addr = 0xBBBB;
        inc_read(addr);
        assert_eq!(read_depth(addr), 1);
        inc_read(addr);
        assert_eq!(read_depth(addr), 2);
        dec_read(addr);
        assert_eq!(read_depth(addr), 1);
        dec_read(addr);
        assert_eq!(read_depth(addr), 0);
    }

    #[test]
    fn distinct_addresses_are_independent() {
        let a = 0xC000;
        let b = 0xD000;
        inc_read(a);
        assert_eq!(read_depth(a), 1);
        assert_eq!(read_depth(b), 0);
        dec_read(a);
    }

    #[test]
    #[should_panic(expected = "without a matching inc_read")]
    fn dec_without_inc_panics() {
        // An unbalanced release must fail loud, never silently wrap the count.
        dec_read(0xDEAD_0001);
    }

    #[test]
    #[should_panic(expected = "without a matching inc_read")]
    fn dec_past_balance_panics() {
        let addr = 0xDEAD_0002;
        inc_read(addr);
        dec_read(addr); // balanced: entry removed
        dec_read(addr); // one too many: entry is gone -> panic
    }
}
