//! The speaker worker's pipes: the thread that reads its events (bounded
//! lines, a byte budget, never outliving the worker), the one that writes
//! its requests, and the one that keeps its stderr's tail. Split from
//! [`super::worker`], which owns the process.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::process::ChildStdin;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError};
use std::thread;
use std::time::Duration;

use super::worker::Event;

/// Longest event line read; longer output fails the run.
pub(super) const MAX_LINE: usize = 32 * 1024 * 1024;
/// How much of the worker's stderr is kept for an error message.
pub(super) const STDERR_TAIL: usize = 4 * 1024;
/// Most bytes of event lines read ahead of Hex at once. A single line may
/// still be up to [`MAX_LINE`].
pub(super) const EVENT_BUDGET: usize = 1024 * 1024;
/// How often a waiting reader looks again.
const POLL: Duration = Duration::from_millis(50);

/// What the stdout reader passes on.
pub(super) enum Incoming {
    Event(Event),
    /// A line that is not an event, too long, or unreadable.
    Bad(String),
    Eof,
}

/// Hands the reader's last record (EOF, an oversize or unreadable line) to
/// Hex without ever waiting past the worker's shutdown: a full queue is
/// retried until Hex takes it or the worker is closed.
fn deliver(
    sender: &SyncSender<(Incoming, usize)>,
    mut item: (Incoming, usize),
    closed: &AtomicBool,
) {
    loop {
        match sender.try_send(item) {
            Ok(()) | Err(TrySendError::Disconnected(_)) => return,
            Err(TrySendError::Full(back)) => {
                if closed.load(Ordering::Acquire) {
                    return;
                }
                item = back;
                thread::sleep(Duration::from_millis(1));
            }
        }
    }
}

/// Standard base64 with padding, for live audio pieces.
pub(super) fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = (u32::from(chunk[0]) << 16)
            | (u32::from(*chunk.get(1).unwrap_or(&0)) << 8)
            | u32::from(*chunk.get(2).unwrap_or(&0));
        for (index, shift) in [18, 12, 6, 0].into_iter().enumerate() {
            if index <= chunk.len() {
                out.push(ALPHABET[(n >> shift & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

pub(super) trait ContiguousCopy {
    fn make_contiguous_copy(&self) -> Vec<u8>;
}

impl ContiguousCopy for VecDeque<u8> {
    fn make_contiguous_copy(&self) -> Vec<u8> {
        self.iter().copied().collect()
    }
}

/// Reads event lines until EOF, a line longer than [`MAX_LINE`], or one
/// that isn't an event.
pub(super) fn read_events(
    stdout: impl Read,
    sender: &SyncSender<(Incoming, usize)>,
    queued: &AtomicUsize,
    closed: &AtomicBool,
) {
    let mut reader = BufReader::new(stdout);
    let mut line = Vec::new();
    loop {
        line.clear();
        let read = (&mut reader)
            .take(MAX_LINE as u64 + 1)
            .read_until(b'\n', &mut line);
        match read {
            Ok(0) => {
                deliver(sender, (Incoming::Eof, 0), closed);
                return;
            }
            Ok(_) if line.len() > MAX_LINE => {
                deliver(
                    sender,
                    (
                        Incoming::Bad(format!(
                            "the speaker worker wrote a line longer than {MAX_LINE} bytes"
                        )),
                        0,
                    ),
                    closed,
                );
                return;
            }
            Ok(_) => {
                let text = String::from_utf8_lossy(&line);
                let text = text.trim();
                if text.is_empty() {
                    continue;
                }
                let incoming = match serde_json::from_str::<Event>(text) {
                    Ok(event) => Incoming::Event(event),
                    Err(error) => Incoming::Bad(format!(
                        "the speaker worker wrote something other than an event ({error})"
                    )),
                };
                let bad = matches!(incoming, Incoming::Bad(_));
                // Past the byte budget, wait for Hex to take what it has
                // (the worker then waits on its full pipe), unless the
                // worker is being shut down.
                while queued.load(Ordering::Acquire) > 0
                    && queued.load(Ordering::Acquire) + line.len() > EVENT_BUDGET
                {
                    if closed.load(Ordering::Acquire) {
                        return;
                    }
                    thread::sleep(POLL);
                }
                queued.fetch_add(line.len(), Ordering::AcqRel);
                let mut item = (incoming, line.len());
                loop {
                    match sender.try_send(item) {
                        Ok(()) => break,
                        Err(TrySendError::Full(back)) => {
                            if closed.load(Ordering::Acquire) {
                                return;
                            }
                            item = back;
                            // Short, so a full queue drains at Hex's pace
                            // (a storm is still counted), and short enough
                            // to see the worker close at once.
                            thread::sleep(Duration::from_millis(1));
                        }
                        Err(TrySendError::Disconnected(_)) => return,
                    }
                }
                if bad {
                    return;
                }
            }
            Err(error) => {
                deliver(
                    sender,
                    (
                        Incoming::Bad(format!(
                            "the speaker worker's output could not be read: {error}"
                        )),
                        0,
                    ),
                    closed,
                );
                return;
            }
        }
    }
}

/// Writes queued requests to the worker's input until the queue closes or
/// the worker stops reading for good (its group is killed, the pipe breaks).
pub(super) fn write_requests(mut stdin: ChildStdin, requests: &Receiver<Vec<u8>>) {
    while let Ok(line) = requests.recv() {
        if stdin.write_all(&line).and_then(|()| stdin.flush()).is_err() {
            return;
        }
    }
}

/// Keeps the last [`STDERR_TAIL`] bytes of the worker's stderr.
pub(super) fn drain(stderr: impl Read, tail: &Mutex<VecDeque<u8>>) {
    let mut reader = BufReader::new(stderr);
    let mut buffer = [0_u8; 4096];
    loop {
        match reader.read(&mut buffer) {
            Ok(0) | Err(_) => return,
            Ok(read) => {
                let mut tail = tail.lock().unwrap_or_else(|error| error.into_inner());
                tail.extend(&buffer[..read]);
                while tail.len() > STDERR_TAIL {
                    tail.pop_front();
                }
            }
        }
    }
}
