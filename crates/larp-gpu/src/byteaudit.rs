//! Diagnostics: how many of the bytes the copy queue carries are bytes the
//! card already holds. Counts only: what goes up, in what order, is the same
//! as without them.
//!
//! The fed graphics heap, with its check on (`LARP_HEAP_CHECK=1`, whose
//! model holds every byte the feed queued): each announced range queued is
//! held against the model before the model takes it ([`heap`]), by the
//! announcement's [`crate::heapfeed::Event`]. A transient page's release is
//! also measured from the page's start upward to the first byte that
//! differs: the allocator takes a page from its end down, so that prefix
//! bounds from above the part of the page this lifetime never allocated.
//!
//! Buffer objects and taken buffers: each send's bytes are hashed by 64 KiB
//! and held against the hashes of the copy's last send ([`Hashes`], kept on
//! the copy, so a copy made anew starts with none). Taken buffers are
//! written by shaders too: equal title bytes there do not say the card's
//! copy holds them.
//!
//! And two sums no other counter has: list scratch handed out
//! (`HostList::scratch_at`) and readback objects' bytes sent up
//! (`Host::readback_up_send`).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The units the heap's ranges are judged by, on the card buffer's offsets.
const LINE: usize = 64;
const PAGE: usize = 4096;

/// The heap's announcements by kind: cache write-backs, transient
/// releases, the rest.
const KINDS: usize = 3;

/// Since the last line, per kind: bytes announced, bytes equal to the
/// model, bytes in 64 B lines whose bytes of the range are all equal, the
/// same in 4 KiB pages; then the transient releases' equal prefixes.
static HEAP: [AtomicU64; 4 * KINDS + 1] = [const { AtomicU64::new(0) }; 4 * KINDS + 1];
const PREFIX: usize = 4 * KINDS;

/// The heap's range at offset `at` of its card buffer was `was` (the model:
/// what went up before) and is announced as `now`, for `event`.
pub(crate) fn heap(event: crate::heapfeed::Event, at: usize, was: &[u8], now: &[u8]) {
    use crate::heapfeed::Event;
    debug_assert_eq!(was.len(), now.len());
    let n = now.len().min(was.len());
    let (mut equal, mut lines, mut pages) = (0usize, 0usize, 0usize);
    let mut i = 0;
    while i < n {
        let e = ((at + i) / PAGE * PAGE + PAGE - at).min(n);
        if was[i..e] == now[i..e] {
            (equal, lines, pages) = (equal + e - i, lines + e - i, pages + e - i);
        } else {
            let mut j = i;
            while j < e {
                let f = ((at + j) / LINE * LINE + LINE - at).min(e);
                if was[j..f] == now[j..f] {
                    (equal, lines) = (equal + f - j, lines + f - j);
                } else {
                    equal += was[j..f].iter().zip(&now[j..f]).filter(|(a, b)| a == b).count();
                }
                j = f;
            }
        }
        i = e;
    }
    let kind = match event {
        Event::WriteBack => 0,
        Event::TransientRelease => 1,
        _ => 2,
    };
    for (k, v) in [n, equal, lines, pages].into_iter().enumerate() {
        HEAP[4 * kind + k].fetch_add(v as u64, Relaxed);
    }
    if kind == 1 {
        let prefix = was[..n].iter().zip(&now[..n]).position(|(a, b)| a != b).unwrap_or(n);
        HEAP[PREFIX].fetch_add(prefix as u64, Relaxed);
    }
}

/// The line behind the fed heap's frame line (`crate::heapfeed::line`),
/// when the check held anything.
pub(crate) fn heap_line(frames: f64) {
    let c: [u64; 4 * KINDS + 1] = std::array::from_fn(|i| HEAP[i].swap(0, Relaxed));
    if (0..KINDS).all(|k| c[4 * k] == 0) {
        return;
    }
    let mb = |v: u64| v as f64 / 1e6 / frames;
    tracing::debug!(
        "the fed graphics heap's announced bytes against what went up before (LARP_HEAP_CHECK=1), MB per frame: at \
         cache write-backs {:.2} announced, {:.2} equal, {:.2} in equal 64 B lines, {:.2} in equal 4 KiB pages; at \
         transient releases {:.2} announced, {:.2} equal, {:.2} in equal 64 B lines, {:.2} in equal 4 KiB pages, {:.2} \
         equal from each page's start up to the first byte that differs; at the rest {:.2} announced, {:.2} equal, {:.2} \
         in equal 64 B lines, {:.2} in equal 4 KiB pages",
        mb(c[0]),
        mb(c[1]),
        mb(c[2]),
        mb(c[3]),
        mb(c[4]),
        mb(c[5]),
        mb(c[6]),
        mb(c[7]),
        mb(c[PREFIX]),
        mb(c[8]),
        mb(c[9]),
        mb(c[10]),
        mb(c[11]),
    );
}

/// The chunk a send is hashed by.
const CHUNK: usize = 64 << 10;

/// A copy's hashes of its last send's bytes, by [`CHUNK`] (none: no send
/// since the copy was made, or forgotten).
#[derive(Default)]
pub(crate) struct Hashes(Mutex<Vec<u64>>);

impl Hashes {
    /// Held from the send's section on (taken in the sends' order), so the
    /// hashing can go on with the sends' lock let go ([`sent`]).
    pub(crate) fn hold(&self) -> std::sync::MutexGuard<'_, Vec<u64>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// What the card's copy holds is no longer the last send's bytes (no
    /// upload memory, a write in place, the object out of the class).
    pub(crate) fn forget(&self) {
        self.hold().clear();
    }
}

/// The classes of [`sent`]: buffer objects, taken buffers.
pub(crate) const OBJECTS: usize = 0;
pub(crate) const TAKEN: usize = 1;

/// Since the last line, per class: sends counted, their bytes, sends
/// equal to the last send whole, bytes in chunks equal to the last send's,
/// sends with no last send to hold them against and their bytes.
static SENT: [AtomicU64; 2 * 6] = [const { AtomicU64::new(0) }; 2 * 6];

/// `bytes` go up to a copy of `class` whose last send's hashes are `last`
/// (held since the send's section): hashed by [`CHUNK`] and, if `counted`,
/// held against them. They are its last send's from now on.
pub(crate) fn sent(mut last: std::sync::MutexGuard<'_, Vec<u64>>, class: usize, counted: bool, bytes: &[u8]) {
    let now: Vec<u64> = bytes.chunks(CHUNK).map(crate::bufobj::check::hash).collect();
    if counted {
        let s = &SENT[6 * class..6 * class + 6];
        s[0].fetch_add(1, Relaxed);
        s[1].fetch_add(bytes.len() as u64, Relaxed);
        if last.is_empty() || last.len() != now.len() {
            s[4].fetch_add(1, Relaxed);
            s[5].fetch_add(bytes.len() as u64, Relaxed);
        } else {
            let mut same = 0usize;
            let mut whole = true;
            for ((chunk, old), new) in bytes.chunks(CHUNK).zip(last.iter()).zip(&now) {
                if old == new {
                    same += chunk.len();
                } else {
                    whole = false;
                }
            }
            s[2].fetch_add(u64::from(whole), Relaxed);
            s[3].fetch_add(same as u64, Relaxed);
        }
    }
    *last = now;
}

/// Since the last line, of buffer objects' closes that sent: by the lock's
/// mode (write, read-write, discard, no-overwrite, other), then the object
/// bytes outside the lock's range clipped to the object.
static LOCKS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A close of a write lock `[ptr, ptr + size)` of `mode` on the buffer
/// object `[start, start + len)` sent the object.
pub(crate) fn closed(mode: u8, ptr: usize, size: usize, start: usize, len: usize) {
    let i = match mode {
        2..=5 => mode as usize - 2,
        _ => 4,
    };
    LOCKS[i].fetch_add(1, Relaxed);
    let end = start.saturating_add(len);
    let (a, b) = (ptr.max(start), ptr.saturating_add(size).min(end));
    let inside = b.saturating_sub(a);
    LOCKS[5].fetch_add((len - inside.min(len)) as u64, Relaxed);
}

/// The line behind the buffer objects' uploads line (`crate::bufobj::report`).
pub(crate) fn objects_line(frames: f64) {
    let c: [u64; 2 * 6] = std::array::from_fn(|i| SENT[i].swap(0, Relaxed));
    let l: [u64; 6] = std::array::from_fn(|i| LOCKS[i].swap(0, Relaxed));
    let n = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / 1e6 / frames;
    tracing::debug!(
        "  buffer objects' sends against the copy's last send, by 64 KiB chunk, per frame (first sends left out): {:.1} \
         sends ({:.2} MB), {:.1} equal whole, {:.2} MB in equal chunks, {:.1} with no last send to hold them against \
         ({:.2} MB); closes that sent by lock mode: write {:.1}, read-write {:.1}, discard {:.1}, no-overwrite {:.1}, \
         other {:.1}, {:.2} MB of the objects outside the lock's range; taken buffers (title bytes equal; the card's \
         copy may differ) {:.1} sends ({:.2} MB), {:.1} equal whole, {:.2} MB in equal chunks, {:.1} with no last send \
         ({:.2} MB)",
        n(c[0]),
        mb(c[1]),
        n(c[2]),
        mb(c[3]),
        n(c[4]),
        mb(c[5]),
        n(l[0]),
        n(l[1]),
        n(l[2]),
        n(l[3]),
        n(l[4]),
        mb(l[5]),
        n(c[6]),
        mb(c[7]),
        n(c[8]),
        mb(c[9]),
        n(c[10]),
        mb(c[11]),
    );
}

/// Since the last line: list scratch bytes handed out, readback objects'
/// bytes sent up.
static PLAIN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `len` bytes of list scratch handed out.
pub(crate) fn scratch(len: u64) {
    PLAIN[0].fetch_add(len, Relaxed);
}

/// `len` bytes of readback objects go up.
pub(crate) fn readback_up(len: u64) {
    PLAIN[1].fetch_add(len, Relaxed);
}

/// The line behind the copy queue's (`crate::host::copy_line`).
pub(crate) fn plain_line(frames: f64) {
    let [scratch, readback] = PLAIN.each_ref().map(|c| c.swap(0, Relaxed) as f64 / 1e6 / frames);
    tracing::debug!(
        "bytes the card reads from the PC's memory beside the copy queue, MB per frame: list scratch handed out \
         {scratch:.2}, readback objects' bytes sent up {readback:.2}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heap_counts_lines_pages_and_prefix() {
        // Read as differences: only `heap_line` takes the counts.
        let before: [u64; 4 * KINDS + 1] = std::array::from_fn(|i| HEAP[i].load(Relaxed));
        let was = vec![7u8; 2 * PAGE];
        let mut now = was.clone();
        now[PAGE + 100] = 8;
        heap(crate::heapfeed::Event::TransientRelease, 0, &was, &now);
        let d: [u64; 4 * KINDS + 1] = std::array::from_fn(|i| HEAP[i].load(Relaxed) - before[i]);
        assert_eq!(d[4], 2 * PAGE as u64);
        assert_eq!(d[5], 2 * PAGE as u64 - 1);
        assert_eq!(d[6], 2 * PAGE as u64 - LINE as u64);
        assert_eq!(d[7], PAGE as u64);
        assert_eq!(d[PREFIX], PAGE as u64 + 100);
    }
}
