//! A byte-budgeted blocking queue. Producers block while the queued bytes would exceed the budget (one item
//! is always admitted into an empty queue, so a single large item cannot deadlock). Used for both directions
//! of the pipe protocol so that neither a flooding host nor a host that stops reading can grow the
//! worker's memory without bound: the pressure ends up in the OS pipe, where the host's own write blocks.
use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

pub struct BQueue<T> {
    st: Mutex<St<T>>,
    not_empty: Condvar,
    not_full: Condvar,
    budget: usize,
}

struct St<T> {
    q: VecDeque<(T, usize)>,
    bytes: usize,
    closed: bool,
}

impl<T> BQueue<T> {
    pub fn new(budget: usize) -> BQueue<T> {
        BQueue { st: Mutex::new(St { q: VecDeque::new(), bytes: 0, closed: false }), not_empty: Condvar::new(), not_full: Condvar::new(), budget }
    }

    /// Blocks while full. Err(item) if the queue is closed (or the deadline passed, when given).
    pub fn push(&self, item: T, bytes: usize, deadline: Option<Instant>) -> Result<(), T> {
        let mut st = self.st.lock().unwrap();
        loop {
            if st.closed {
                return Err(item);
            }
            if st.q.is_empty() || st.bytes + bytes <= self.budget {
                st.bytes += bytes;
                st.q.push_back((item, bytes));
                self.not_empty.notify_one();
                return Ok(());
            }
            match deadline {
                None => st = self.not_full.wait(st).unwrap(),
                Some(d) => {
                    let now = Instant::now();
                    if now >= d {
                        return Err(item);
                    }
                    st = self.not_full.wait_timeout(st, d - now).unwrap().0;
                }
            }
        }
    }

    /// Ignores the budget (for the end-of-input marker).
    pub fn push_force(&self, item: T) {
        let mut st = self.st.lock().unwrap();
        st.q.push_back((item, 0));
        self.not_empty.notify_one();
    }

    /// None once the queue is closed and empty.
    pub fn pop(&self) -> Option<T> {
        let mut st = self.st.lock().unwrap();
        loop {
            if let Some((it, b)) = st.q.pop_front() {
                st.bytes -= b;
                self.not_full.notify_all();
                return Some(it);
            }
            if st.closed {
                return None;
            }
            st = self.not_empty.wait(st).unwrap();
        }
    }

    /// Wait until empty (all items taken) or the timeout passes. True if empty.
    pub fn drained(&self, timeout: Duration) -> bool {
        let end = Instant::now() + timeout;
        let mut st = self.st.lock().unwrap();
        while !st.q.is_empty() {
            let now = Instant::now();
            if now >= end {
                return false;
            }
            st = self.not_full.wait_timeout(st, end - now).unwrap().0;
        }
        true
    }

    pub fn close(&self) {
        let mut st = self.st.lock().unwrap();
        st.closed = true;
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }

    pub fn bytes(&self) -> usize {
        self.st.lock().unwrap().bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn budget_blocks_and_releases() {
        let q = Arc::new(BQueue::<u32>::new(10));
        q.push(1, 6, None).unwrap();
        // second item would exceed the budget: times out
        assert!(q.push(2, 6, Some(Instant::now() + Duration::from_millis(50))).is_err());
        let q2 = q.clone();
        let h = std::thread::spawn(move || q2.push(3, 6, None).is_ok());
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(q.pop(), Some(1));
        assert!(h.join().unwrap());
        assert_eq!(q.bytes(), 6);
        q.close();
        assert_eq!(q.pop(), Some(3));
        assert_eq!(q.pop(), None);
        assert!(q.push(4, 1, None).is_err());
    }

    #[test]
    fn oversize_item_admitted_when_empty() {
        let q = BQueue::<u32>::new(10);
        q.push(1, 100, None).unwrap();
        assert_eq!(q.pop(), Some(1));
    }
}
