//! Stable per-thread identity tokens.
//!
//! The lock stores the writing thread's token in-instance so that thread can recognise its own
//! re-entry. We cannot use [`std::thread::ThreadId`] as an integer (its `as_u64` is unstable), so we
//! hand out our own monotonically increasing tokens. Token `0` is reserved for "no owner".
//!
//! Tokens are never reused, even after a thread exits, so a stored token unambiguously identifies one
//! thread for the whole program run. This dispenser is a plain unique-id source with no ordering
//! requirements, so it uses `std` atomics directly rather than the model-check-switched
//! [`crate::sync`] layer.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static TOKEN: Cell<u64> = const { Cell::new(0) };
}

/// Returns the calling thread's stable, nonzero identity token.
pub(crate) fn thread_token() -> u64 {
    TOKEN.with(|slot| {
        let mut token = slot.get();
        if token == 0 {
            token = NEXT.fetch_add(1, Ordering::Relaxed);
            slot.set(token);
        }
        token
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_is_nonzero() {
        assert_ne!(thread_token(), 0);
    }

    #[test]
    fn token_is_stable_within_a_thread() {
        assert_eq!(thread_token(), thread_token());
    }

    #[test]
    fn tokens_differ_across_threads() {
        let main = thread_token();
        let other = std::thread::spawn(thread_token).join().unwrap();
        assert_ne!(main, other);
    }
}
