//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next. vkd3d-proton cuts its buffers so by itself.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not. So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), and a list's indirect arguments. Host copies of
//! title memory, which are read where nothing was written, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap`). The one exception is a buffer
//! object's copy of 1 MiB or less ([`Kind::Copies`]), whose view may be read
//! before its first send lands and must read zeros then, as a committed
//! buffer's would. So a piece of that kind comes back dirty, not free: it is
//! zeroed on the copy queue through a buffer placed over it alone
//! (`Host::zero_send`), and is free again only once the copy queue's fence
//! has passed that fill and the buffer is gone ([`zero_finish`]). A piece
//! taken there is zero, as a new heap's is.
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory and positions' pool (`crate::sparse`), whose takers write every
//! byte before it is read too. Those two never move and lie in small card
//! heaps of their own ([`Kind::CardTilesFixed`], [`FIXED_TILE_HEAP`]).
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it, so that pieces gather in few heaps and the others empty. A heap
//! with every piece free is released, but for one spare of each kind kept
//! empty for the next buffers: made and let go every frame, they would
//! otherwise make and release a heap at the boundary. When memory use
//! reaches the target on a tight-budget card, the sweep can release a card
//! spare that has stayed empty for several seconds. Upload heaps
//! ([`keeps_empties`]) are not released when they empty: a new one is 128
//! MiB the driver commits and zeroes, 20-110 ms on whichever thread is short
//! of room, and play released and made them again within seconds. The sweep
//! lets their empties go instead, one at a time, by age, count and the
//! machine's free memory ([`upload_release`]). In loading, a thread of its
//! own makes upload heaps up to that count ahead of need ([`fill_ahead`]).
//! A heap's number stays
//! its own while it lives (pieces name it); a released
//! one's number is taken by the next heap made. Releasing is safe once every
//! piece is free: a buffer's piece is given back when the host destroys the
//! buffer, and a [`Tiles`] only once no tile is mapped to it and no
//! submission may use it. A heap of [`Kind::Copies`] whose pieces are all
//! free or dirty goes too when another is empty: a new heap is zero, so
//! letting dirty memory go costs less than zeroing it. One with a zero fill
//! in the air stays until the fill has finished.
//!
//! **The lock.** `POOLS` protects the table of heaps and their free pieces.
//! The driver call that makes a heap is made with no lock held; the heap is
//! installed under the lock afterwards, its number looked for again there
//! ([`take`]). A heap is released after the lock is let go ([`put_back`]).
//! Takes of a kind short of room make one heap at a time, the others waiting
//! on `MADE` with no lock held, for a bounded time ([`wait_turn`]).

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// A heap's size, and the largest buffer cut from one (larger ones are
/// committed, as before).
const HEAP: u64 = 128 << 20;
const MOST: u64 = 32 << 20;
/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;
/// Let buffers made every frame keep reusing the spare under pressure.
const SPARE_IDLE_MS: u64 = 5_000;

/// Upload heaps held through play with no age rule ([`upload_release`]):
/// the most alive at once in any of the lab's runs with one heap made at a
/// time (heap-11b, heap-12).
const UPLOAD_KEEP: usize = 6;
/// How long an empty upload heap stays above [`UPLOAD_KEEP`], or while the
/// machine's free memory is under [`SOME_RAM`].
const UPLOAD_IDLE_MS: u64 = 120_000;
/// The machine's free memory under which empty upload heaps go at once
/// (but the last), and under which they go after [`UPLOAD_IDLE_MS`]: the
/// tiers of `crate::host::ram_idle_ms`.
const LOW_RAM: u64 = 2 << 30;
const SOME_RAM: u64 = 4 << 30;

/// A heap's size for [`Kind::CardTilesFixed`]. Port of the standalone
/// fixed-heap sizing of LarpCity PR #5692 (commit `15e0c686`), without the
/// PR's chunk moves. Its chunks are the ray tracing structures' single
/// tiles (`crate::rt` `BLOCK_CHUNK`, 64 KiB) and the positions' pool's
/// 1 MiB (`crate::rt` `POOL_CHUNK`), let go in no order and never moved, so
/// a heap goes back only once its last chunk does. Among the frame's
/// buffers in the card's [`HEAP`]s they kept those from emptying; in heaps
/// of 16 MiB of their own a 6 GB card still kept 13 of them with 125-145 MB
/// free after the world loaded. In 4 MiB heaps: 39 heaps holding 15-38 MB
/// free, about 90 MB back to the texture streamer, fps unchanged (#5692).
const FIXED_TILE_HEAP: u64 = 4 << 20;

/// A heap's size for [`Kind::Copies`], and the largest copy cut from one
/// ([`most_of`]). Buffer objects' copies live as long as the title keeps the
/// object, seconds to the whole session, and come by the thousand at a
/// world's entry: among the frame's buffers in the card's [`HEAP`]s they
/// would keep those from emptying, as the fixed chunks did (#5692). A piece
/// must fit its heap, several times over.
const COPIES_HEAP: u64 = 16 << 20;
pub(crate) const COPIES_MOST: u64 = 1 << 20;

// `take` cuts `len` from a new heap of `heap_size_of` bytes: no piece may be
// larger than its kind's heap (the card's heaps are checked in the tests,
// their size being the run's).
const _: () = assert!(COPIES_MOST * 16 <= COPIES_HEAP && COPIES_HEAP % STEP == 0);

/// Where a buffer's memory is and how it is reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s).
    Shared = 3,
    /// The card's memory for [`Tiles`] of chunks that never move: ray
    /// tracing's structures and positions' pool (`crate::sparse`), in heaps
    /// of [`FIXED_TILE_HEAP`] apart from the buffers a frame makes (LarpCity
    /// #5692). Chosen by [`tiles`] only; callers ask for [`Kind::Card`].
    CardTilesFixed = 4,
    /// The card's memory for buffer objects' copies (`crate::shadow`'s
    /// uploaded copies), in heaps of [`COPIES_HEAP`] apart from the buffers
    /// a frame makes. Asked for by `Host::object_buffer` only.
    Copies = 5,
}

/// How many [`Kind`]s there are.
const KINDS: usize = 6;

/// Every [`Kind`], by number.
const ALL: [Kind; KINDS] = [Kind::Card, Kind::Upload, Kind::ReadBack, Kind::Shared, Kind::CardTilesFixed, Kind::Copies];

/// A heap's size on a card with under [`SMALL_CARD`] of its own memory. A
/// heap goes back only when every piece of it is free, and the buffers a
/// frame makes come and go a few megabytes at a time: half the size lets a
/// heap empty sooner, and the spare kept empty is half as large.
/// (LarpCity PR #5691.)
const SMALL_CARD_HEAP: u64 = 64 << 20;
const SMALL_CARD: u64 = 10 << 30;

/// The heap size for a card of `dedicated` bytes of its own memory (0:
/// unknown).
/// (LarpCity PR #5691.)
fn heap_size_for(dedicated: u64) -> u64 {
    if dedicated != 0 && dedicated < SMALL_CARD { SMALL_CARD_HEAP } else { HEAP }
}

/// The heaps' size for the run, by the adapter's memory at the first heap.
/// (LarpCity PR #5691.)
fn heap_size() -> u64 {
    static SIZE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    if let Some(&size) = SIZE.get() {
        return size;
    }
    // Before the host is made the default, not kept: each heap keeps its own size.
    let Some(host) = crate::host::host() else { return HEAP };
    *SIZE.get_or_init(|| heap_size_for(host.adapter_memory()))
}

/// The size of a new heap of `kind`: [`FIXED_TILE_HEAP`] for tiles that
/// never move, [`COPIES_HEAP`] for buffer objects' copies, else
/// [`heap_size`] (smaller on a card under [`SMALL_CARD`]).
fn heap_size_of(kind: Kind) -> u64 {
    match kind {
        Kind::CardTilesFixed => FIXED_TILE_HEAP,
        Kind::Copies => COPIES_HEAP,
        _ => heap_size(),
    }
}

/// The largest piece cut from a heap of `kind`; larger buffers are
/// committed, as before. Never more than [`heap_size_of`] the kind: `take`
/// cuts the piece from a new heap of that size.
fn most_of(kind: Kind) -> u64 {
    match kind {
        Kind::CardTilesFixed => FIXED_TILE_HEAP,
        Kind::Copies => COPIES_MOST,
        _ => MOST,
    }
}

impl Kind {
    /// Where its heaps lie, for `crate::hostmem`.
    fn place(self) -> crate::hostmem::Place {
        if self.on_card() { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc }
    }

    /// Whether its heaps are in the card's own memory.
    fn on_card(self) -> bool {
        matches!(self, Kind::Card | Kind::CardTilesFixed | Kind::Copies)
    }
}

struct Heap {
    heap: ID3D12Heap,
    /// Where its bytes are; its size is [`heap_size_of`] its kind.
    runs: Runs,
    /// Of [`Kind::Card`] and [`Kind::Upload`]: when it became completely
    /// free, cleared on reuse.
    empty_since: Option<u64>,
    /// Of [`Kind::Copies`]: the buffers placed over its filling runs, by
    /// offset ([`zero_sent`]), alive until their fill has finished.
    temps: BTreeMap<u64, ID3D12Resource>,
}

impl AsRef<Runs> for Heap {
    fn as_ref(&self) -> &Runs {
        &self.runs
    }
}

impl AsMut<Runs> for Heap {
    fn as_mut(&mut self) -> &mut Runs {
        &mut self.runs
    }
}

/// Where a heap's bytes are. Each byte is in one of free, dirty or filling,
/// or in a live piece (a buffer or [`Tiles`] holds it). Free bytes are cut
/// for pieces; of [`Kind::Copies`] they are zero. Dirty ones were given back
/// by a destroyed buffer and still hold its bytes. Filling ones are being
/// zeroed: tagged with the copy queue's fence value behind their fill, 0
/// while the fill is not sent yet. Free runs never touch one another, nor do
/// dirty ones; a filling run keeps the bounds it was started with.
#[derive(Debug)]
struct Runs {
    size: u64,
    /// Offset to length.
    free: BTreeMap<u64, u64>,
    free_bytes: u64,
    /// Offset to length.
    dirty: BTreeMap<u64, u64>,
    dirty_bytes: u64,
    /// Offset to length and tag.
    filling: BTreeMap<u64, (u64, u64)>,
    filling_bytes: u64,
}

impl AsRef<Runs> for Runs {
    fn as_ref(&self) -> &Runs {
        self
    }
}

impl AsMut<Runs> for Runs {
    fn as_mut(&mut self) -> &mut Runs {
        self
    }
}

impl Runs {
    /// A heap of `size` bytes, all free.
    fn new(size: u64) -> Runs {
        Runs {
            size,
            free: BTreeMap::from([(0, size)]),
            free_bytes: size,
            dirty: BTreeMap::new(),
            dirty_bytes: 0,
            filling: BTreeMap::new(),
            filling_bytes: 0,
        }
    }

    /// Whether a free run of `len` bytes is there.
    fn fits(&self, len: u64) -> bool {
        self.free.values().any(|&n| n >= len)
    }

    /// A piece of `len` bytes cut from the first free run that long.
    fn cut(&mut self, len: u64) -> Option<u64> {
        let (&at, &n) = self.free.iter().find(|&(_, &n)| n >= len)?;
        self.free.remove(&at);
        if n > len {
            self.free.insert(at + len, n - len);
        }
        self.free_bytes -= len;
        Some(at)
    }

    /// `[at, at + len)` free, joined with the free runs beside it.
    fn join(&mut self, at: u64, len: u64) {
        self.free_bytes += len;
        merge(&mut self.free, at, len);
    }

    /// `[at, at + len)` dirty, joined with the dirty runs beside it only:
    /// never with a free run, which must stay zero.
    fn back(&mut self, at: u64, len: u64) {
        self.dirty_bytes += len;
        merge(&mut self.dirty, at, len);
    }

    /// Dirty runs moved to filling, untagged, in address order: at most
    /// `max_runs` of them and `max_bytes`. A run longer than the bytes left
    /// is cut on a [`STEP`] (where a buffer can be placed), its rest left
    /// dirty for the next start.
    fn start(&mut self, max_runs: usize, max_bytes: u64) -> Vec<(u64, u64)> {
        let mut started = Vec::new();
        let mut left = max_bytes;
        while started.len() < max_runs {
            let Some((&at, &n)) = self.dirty.iter().next() else { break };
            let len = if n <= left { n } else { left - left % STEP };
            if len == 0 {
                break;
            }
            self.dirty.remove(&at);
            if len < n {
                self.dirty.insert(at + len, n - len);
            }
            self.dirty_bytes -= len;
            self.filling.insert(at, (len, 0));
            self.filling_bytes += len;
            left -= len;
            started.push((at, len));
        }
        started
    }

    /// The filling run at `at` tagged with the fence value `tag` behind its fill.
    fn tag(&mut self, at: u64, tag: u64) {
        debug_assert!(tag != 0 && self.filling.contains_key(&at));
        if let Some(run) = self.filling.get_mut(&at) {
            run.1 = tag;
        }
    }

    /// The filling run at `at`, its fill not sent, dirty again.
    fn unstart(&mut self, at: u64) {
        if let Some((len, tag)) = self.filling.remove(&at) {
            debug_assert_eq!(tag, 0);
            self.filling_bytes -= len;
            self.back(at, len);
        }
    }

    /// The filling runs whose fill has finished, the copy queue's fence
    /// being at `completed`: tagged, at or below it. An untagged one never.
    fn done(&self, completed: u64) -> Vec<(u64, u64)> {
        self.filling
            .iter()
            .filter(|&(_, &(_, tag))| tag != 0 && tag <= completed)
            .map(|(&at, &(len, _))| (at, len))
            .collect()
    }

    /// The filling run at `at` free ([`Runs::join`]); its length.
    fn finish(&mut self, at: u64) -> u64 {
        let Some((len, _)) = self.filling.remove(&at) else { return 0 };
        self.filling_bytes -= len;
        self.join(at, len);
        len
    }

    /// Every byte free.
    fn empty(&self) -> bool {
        self.free_bytes == self.size
    }

    /// No live piece, no fill in the air, and some bytes dirty: a heap
    /// that is worth less than a new one.
    fn dead(&self) -> bool {
        self.free_bytes + self.dirty_bytes == self.size && self.filling_bytes == 0 && self.dirty_bytes > 0
    }

    /// The bytes live pieces hold.
    fn live(&self) -> u64 {
        self.size - self.free_bytes - self.dirty_bytes - self.filling_bytes
    }
}

/// `[at, at + len)` into `runs`, joined with the runs it touches.
fn merge(runs: &mut BTreeMap<u64, u64>, mut at: u64, mut len: u64) {
    if let Some((&before, &n)) = runs.range(..at).next_back()
        && before + n == at
    {
        runs.remove(&before);
        at = before;
        len += n;
    }
    if let Some(&n) = runs.get(&(at + len)) {
        runs.remove(&(at + len));
        len += n;
    }
    runs.insert(at, len);
}

/// The heaps of a pool to release now that heap `changed`'s runs have
/// changed (module comment, "Heaps go back"). A heap with a fill in the air
/// stays: its buffer lies in it. An empty one goes if another is empty, and
/// otherwise stays as the spare, and then every dead heap goes. A dead one
/// goes if another is empty, its dirty runs never zeroed. Kinds other than
/// [`Kind::Copies`] have no dirty runs, so for them only the first rule is
/// ever met, as before.
fn let_go<H: AsRef<Runs>>(heaps: &[Option<H>], changed: usize) -> Vec<usize> {
    let Some(Some(h)) = heaps.get(changed) else { return Vec::new() };
    let h = h.as_ref();
    if h.filling_bytes > 0 {
        return Vec::new();
    }
    let other_empty =
        || heaps.iter().enumerate().any(|(i, o)| i != changed && o.as_ref().is_some_and(|o| o.as_ref().empty()));
    if h.empty() {
        if other_empty() {
            return vec![changed];
        }
        return heaps
            .iter()
            .enumerate()
            .filter(|(i, o)| *i != changed && o.as_ref().is_some_and(|o| o.as_ref().dead()))
            .map(|(i, _)| i)
            .collect();
    }
    if h.dead() && other_empty() {
        return vec![changed];
    }
    Vec::new()
}

/// [`let_go`]'s heaps, taken out of `pool`, to be released once the lock is
/// let go.
fn release_rule(pool: &mut Pool, changed: usize) -> Vec<Heap> {
    let_go(&pool.heaps, changed).into_iter().filter_map(|i| pool.heaps[i].take()).collect()
}

#[derive(Default)]
struct Pool {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap>>,
    flight: Flight,
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Pool {}

/// A kind's heaps being made ([`take`]'s gate), under the pools' lock.
#[derive(Debug, Default)]
struct Flight {
    /// A take is making the kind's next heap; others short of room wait.
    making: bool,
    /// Heaps made, by the gate's takes and past it, and refusals by the
    /// gate's: a waiter that sees it change has seen progress.
    made: u64,
    /// Said once: no more heaps of this kind can be made.
    refused: bool,
}

impl Flight {
    const NONE: Flight = Flight { making: false, made: 0, refused: false };

    /// The gate open, a heap counted made.
    fn open(&mut self) {
        self.making = false;
        self.made += 1;
    }
}

/// What holds the [`Flight`]s of a table of pools, by kind: `POOLS`, or a
/// test's model.
trait Flights {
    fn flight(&mut self, kind: usize) -> &mut Flight;
}

impl Flights for [Pool; KINDS] {
    fn flight(&mut self, kind: usize) -> &mut Flight {
        &mut self[kind].flight
    }
}

static POOLS: Mutex<[Pool; KINDS]> = Mutex::new([
    Pool { heaps: Vec::new(), flight: Flight::NONE },
    Pool { heaps: Vec::new(), flight: Flight::NONE },
    Pool { heaps: Vec::new(), flight: Flight::NONE },
    Pool { heaps: Vec::new(), flight: Flight::NONE },
    Pool { heaps: Vec::new(), flight: Flight::NONE },
    Pool { heaps: Vec::new(), flight: Flight::NONE },
]);

/// Woken, with `POOLS`, when a heap is installed or a kind refused
/// ([`take`]).
static MADE: Condvar = Condvar::new();

/// The longest a take short of room waits at its kind's gate with no heap of
/// the kind made meanwhile, and the longest it waits in all ([`wait_turn`]).
/// At a world's entry 14 upload heaps were made one after another in the
/// driver, about 85 ms each: with a piece of 32 MiB, four takes to a heap,
/// the last taker is served in about four rounds (340 ms). A wait ends after
/// a stalled creation, not while the takes behind several are served.
const HEAP_WAIT_MS: u64 = 250;
const HEAP_WAIT_CAP_MS: u64 = 1_000;

/// Whether takes of `kind` short of room make one heap at a time
/// ([`take`]). Fixed tiles' heaps (4 MiB) and buffer objects' copies'
/// (16 MiB) take 2-6 ms to make and were made one after another on one
/// thread, never as a herd.
fn single_flight(kind: Kind) -> bool {
    !matches!(kind, Kind::CardTilesFixed | Kind::Copies)
}

/// What a take short of room does next ([`wait_turn`]).
#[derive(Debug, PartialEq, Eq)]
enum Turn<T> {
    /// It found room after all: the piece cut.
    Room(T),
    /// No heap of the kind can be made: the buffer is committed.
    Refused,
    /// It makes the kind's next heap, the gate shut behind it.
    Owner,
    /// The kind has no gate: it makes a heap, as any take may.
    Ungated,
    /// No heap of the kind was made for [`HEAP_WAIT_MS`]: it makes one past
    /// the gate.
    Quiet,
    /// It waited [`HEAP_WAIT_CAP_MS`] in all: it makes one past the gate.
    Capped,
}

/// A take's turn at its kind's gate: `room`, under `lock`, cuts a piece if a
/// heap has one. Every time round room is looked for first, then refusal,
/// then the gate: a take woken by a heap installed cuts from it even if a
/// take past the gate has refused the kind meanwhile. A waiter holds no lock
/// while it waits, and waits until a heap is made, for [`HEAP_WAIT_MS`] with
/// none made, or [`HEAP_WAIT_CAP_MS`] in all, whichever is first. Also how
/// long it waited, if it did.
fn wait_turn<S: Flights, T>(
    lock: &Mutex<S>,
    cv: &Condvar,
    kind: usize,
    gated: bool,
    mut room: impl FnMut(&mut S) -> Option<T>,
) -> (Turn<T>, Option<Duration>) {
    let quiet = Duration::from_millis(HEAP_WAIT_MS);
    let cap = Duration::from_millis(HEAP_WAIT_CAP_MS);
    // From the first wait: when it began, and when a heap was last made.
    let mut waiting: Option<(Instant, Instant)> = None;
    let waited = |w: Option<(Instant, Instant)>| w.map(|(began, _)| began.elapsed());
    let mut s = lock.lock().unwrap_or_else(PoisonError::into_inner);
    loop {
        if let Some(piece) = room(&mut *s) {
            return (Turn::Room(piece), waited(waiting));
        }
        let flight = s.flight(kind);
        if flight.refused {
            return (Turn::Refused, waited(waiting));
        }
        if !gated {
            return (Turn::Ungated, None);
        }
        if !flight.making {
            flight.making = true;
            return (Turn::Owner, waited(waiting));
        }
        let now = Instant::now();
        let (began, progress) = *waiting.get_or_insert((now, now));
        if now >= began + cap {
            return (Turn::Capped, Some(now - began));
        }
        if now >= progress + quiet {
            return (Turn::Quiet, Some(now - began));
        }
        let seen = flight.made;
        let until = (began + cap).min(progress + quiet);
        s = match cv.wait_timeout(s, until - now) {
            Ok((s, _)) => s,
            Err(e) => e.into_inner().0,
        };
        if s.flight(kind).made != seen
            && let Some((_, progress)) = waiting.as_mut()
        {
            *progress = Instant::now();
        }
    }
}

/// The gate a take shut as its kind's maker ([`Turn::Owner`]). Opened by
/// [`Gate::open`] under the lock guard that installs the heap or refuses the
/// kind, `cv` notified once that guard is let go. Its drop opens it only on
/// an early return or an unwind before that, and takes the lock to do so:
/// `Mutex` is not reentrant, so it must never be dropped shut while this
/// thread holds the lock. Declared before any guard of the lock, it is
/// dropped after one.
struct Gate<'a, S: Flights> {
    lock: &'a Mutex<S>,
    cv: &'a Condvar,
    kind: usize,
    shut: bool,
}

impl<'a, S: Flights> Gate<'a, S> {
    fn new(lock: &'a Mutex<S>, cv: &'a Condvar, kind: usize) -> Self {
        Gate { lock, cv, kind, shut: true }
    }

    /// Under the lock guard `s`: the gate open, a heap counted made, the drop
    /// disarmed. The caller notifies `cv`.
    fn open(&mut self, s: &mut S) {
        if std::mem::take(&mut self.shut) {
            s.flight(self.kind).open();
        }
    }
}

impl<S: Flights> Drop for Gate<'_, S> {
    fn drop(&mut self) {
        if std::mem::take(&mut self.shut) {
            self.lock.lock().unwrap_or_else(PoisonError::into_inner).flight(self.kind).open();
            self.cv.notify_all();
        }
    }
}

/// Buffers placed, buffers given back, pieces lost (a buffer that took no
/// private data), heaps released.
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Zero fills of [`Kind::Copies`] since the start: runs sent, runs
/// finished, bytes zeroed, runs left dirty because their buffer could not be
/// placed, and dirty bytes let go with their heap unzeroed.
static ZEROS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Some heap of [`Kind::Copies`] may have dirty or filling runs: set when a
/// piece comes back, recomputed under the lock by [`zero_finish`].
static ZERO_WORK: AtomicBool = AtomicBool::new(false);

/// Heaps being made by the driver now, of any kind ([`take`]).
static MAKING: AtomicU32 = AtomicU32::new(0);

/// By kind, since the last card memory summary ([`churn`]): heaps made and
/// heaps released.
static CHURN: [[AtomicU64; 2]; KINDS] = [const { [const { AtomicU64::new(0) }; 2] }; KINDS];

/// Bytes of heaps released since the last card memory summary, by why
/// ([`Why`]).
static LET_GO: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// By kind, since the last card memory summary ([`churn`]): takes that
/// waited at the gate, waits ended with no heap made for [`HEAP_WAIT_MS`],
/// waits ended at [`HEAP_WAIT_CAP_MS`], and the longest wait in
/// microseconds.
static GATE: [[AtomicU64; 4]; KINDS] = [const { [const { AtomicU64::new(0) }; 4] }; KINDS];

/// A take's wait at its kind's gate, counted for the card memory summary
/// and the hitch line: a thread that submits and waits there is not taken
/// for an unexplained stretch.
fn note_wait<T>(kind: Kind, turn: &Turn<T>, waited: Duration) {
    let us = waited.as_micros() as u64;
    crate::host::note_hitch_us(crate::host::HITCH_HEAP_GATE, us);
    let gate = &GATE[kind as usize];
    gate[0].fetch_add(1, Ordering::Relaxed);
    match turn {
        Turn::Quiet => gate[1].fetch_add(1, Ordering::Relaxed),
        Turn::Capped => gate[2].fetch_add(1, Ordering::Relaxed),
        _ => 0,
    };
    gate[3].fetch_max(us, Ordering::Relaxed);
}

/// Why a heap was released.
#[derive(Debug, Clone, Copy)]
enum Why {
    /// The card's spare, empty for [`SPARE_IDLE_MS`] under pressure
    /// ([`trim_idle_card_spare`]).
    IdleSpare = 0,
    /// Every piece free, with another heap of its kind empty ([`let_go`]).
    Emptied = 1,
    /// Nothing live, only free and dirty bytes, with another heap empty
    /// ([`let_go`]).
    Dead = 2,
    /// An upload heap empty past [`upload_release`]'s rule
    /// ([`trim_idle_uploads`]).
    IdleUpload = 3,
}

impl Why {
    fn says(self) -> &'static str {
        match self {
            Why::IdleSpare => "idle spare",
            Why::Emptied => "emptied with another empty",
            Why::Dead => "dead",
            Why::IdleUpload => "idle upload",
        }
    }
}

/// The driver's calls of this many microseconds or more are said ([`take`],
/// [`release`]).
const SLOW_US: u64 = 2_000;

fn pools() -> std::sync::MutexGuard<'static, [Pool; KINDS]> {
    POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A piece of `len` bytes of a heap of `kind`: the heap, its number and the
/// offset. Taken from the fullest heap with a free piece that long (module
/// comment, "Heaps go back"), first fit within it; a heap is made when none
/// has room.
///
/// `POOLS` protects the table only: the heap is made with no lock held, so
/// that a creation (a driver call of 128 MiB) never holds up the buffers the
/// host gives back ([`put_back`]) or another take that finds room. The made
/// heap is then installed under the lock, in a free number looked for again
/// (one may have been released meanwhile), with its first piece cut from it.
/// A heap is in `POOLS` only once installed, so nothing cuts from it or
/// releases it before.
///
/// Takes of a [`single_flight`] kind short of room make one heap at a time:
/// at a world's entry eleven made an upload heap each at once, queued on one
/// lock in the driver, with the translators behind it. One take makes the
/// heap; the others wait ([`wait_turn`]) and cut from it, a heap serving at
/// least two (a piece is at most [`MOST`], a heap at least twice that). A
/// wait that sees no heap made for [`HEAP_WAIT_MS`], or lasts
/// [`HEAP_WAIT_CAP_MS`], makes a heap past the gate, as every take did
/// before. A heap that empties goes by the rule for empty heaps, as any
/// other, or stays for the sweep if its kind [`keeps_empties`].
#[track_caller]
fn take(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    // The upload heaps' maker, from the first upload take on (in loading).
    #[cfg(not(test))]
    if kind == Kind::Upload {
        start_ahead(device);
    }
    // The heaps of the kind there were before this one, for the line said
    // of a slow making.
    let mut before = 0;
    let (turn, waited) = wait_turn(&POOLS, &MADE, kind as usize, single_flight(kind), |pools| {
        let pool = &mut pools[kind as usize];
        let fullest = pool
            .heaps
            .iter()
            .enumerate()
            .filter_map(|(i, h)| {
                let h = h.as_ref()?;
                h.runs.fits(len).then_some((h.runs.free_bytes, i))
            })
            .min_by_key(|&(free, _)| free);
        if let Some((_, i)) = fullest
            && let Some(h) = pool.heaps[i].as_mut()
            && let Some(at) = h.runs.cut(len)
        {
            h.empty_since = None;
            return Some((h.heap.clone(), i, at));
        }
        before = pool.heaps.iter().flatten().count();
        None
    });
    // Shut by this take as the kind's maker, opened below under the guard
    // that installs the heap or refuses the kind. Declared before any guard
    // of `POOLS`, so dropped after one: its drop takes `POOLS`.
    let mut gate = matches!(turn, Turn::Owner).then(|| Gate::new(&POOLS, &MADE, kind as usize));
    if let Some(waited) = waited {
        note_wait(kind, &turn, waited);
        crate::blame::add(crate::blame::Step::Gate, waited);
    }
    match turn {
        Turn::Room(piece) => return Some(piece),
        Turn::Refused => return None,
        Turn::Owner | Turn::Ungated | Turn::Quiet | Turn::Capped => {}
    }
    let Some((heap, size)) = make_heap(device, kind, before) else {
        {
            let mut pools = pools();
            let flight = pools.flight(kind as usize);
            if !flight.refused {
                flight.refused = true;
                tracing::warn!(kind = kind as usize, "no heap for placed buffers: buffers of this kind are committed from now on");
            }
            // The waiters wake to the refusal and commit their buffers too.
            if let Some(gate) = gate.as_mut() {
                gate.open(&mut pools);
            }
        }
        MADE.notify_all();
        return None;
    };
    let mut runs = Runs::new(size);
    let first = runs.cut(len);
    debug_assert_eq!(first, Some(0));
    let made = Heap { heap: heap.clone(), runs, empty_since: None, temps: BTreeMap::new() };
    let number = install(kind, made, gate.as_mut());
    Some((heap, number, 0))
}

/// The driver's call that makes a heap of `kind`, with no lock held: the
/// heap and its size, or `None` where the driver made none. Timed for the
/// hitch line (on any thread) and said when slow, `before` the heaps of the
/// kind there were before it; counted made for the card memory summary.
fn make_heap(device: &ID3D12Device, kind: Kind, before: usize) -> Option<(ID3D12Heap, u64)> {
    let size = heap_size_of(kind);
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: match kind {
            Kind::Card | Kind::CardTilesFixed | Kind::Copies => {
                D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }
            }
            Kind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            Kind::ReadBack => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            Kind::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // Timed for the hitch line (on any thread) and said when slow: several
    // takes short of room at once each make a heap, and at a world's entry
    // the stack dumps found eleven such calls queued on one lock in the
    // driver. `in_flight` counts the others being made when this one began.
    let in_flight = MAKING.fetch_add(1, Ordering::Relaxed);
    let started = std::time::Instant::now();
    // SAFETY: plain creation.
    let made = unsafe { device.CreateHeap(&desc, &mut heap) };
    let elapsed = started.elapsed();
    crate::blame::add(crate::blame::Step::HeapMade, elapsed);
    let elapsed_us = elapsed.as_micros() as u64;
    MAKING.fetch_sub(1, Ordering::Relaxed);
    crate::host::note_hitch_us(crate::host::HITCH_HEAP_MADE, elapsed_us);
    if made.is_ok() && heap.is_some() {
        CHURN[kind as usize][0].fetch_add(1, Ordering::Relaxed);
        if elapsed_us >= SLOW_US {
            tracing::info!(
                kind = ?kind,
                size_mb = size >> 20,
                elapsed_us,
                thread = %crate::stall::this_thread(),
                in_flight,
                before,
                "heaps: made a heap"
            );
        }
    }
    made.ok().and(heap).map(|heap| (heap, size))
}

/// A heap [`make_heap`] made, installed in its kind's pool under the lock,
/// in a free number looked for there (one may have been released since the
/// take looked): its number. With `gate`, the gate this thread shut as the
/// kind's maker, opened under the same guard (its [`Gate`] declared by the
/// caller before it); without, a heap made past the gate, counted as
/// progress too. The waiters are woken once the guard is let go.
#[track_caller]
fn install(kind: Kind, made: Heap, gate: Option<&mut Gate<'_, [Pool; KINDS]>>) -> usize {
    let heap = made.heap.clone();
    let size = made.runs.size;
    // Before it is installed: a heap installed empty (made ahead,
    // [`fill_ahead`]) may be released at once, and is then counted gone.
    crate::hostmem::heap_of_pieces(kind.place(), size);
    let number = {
        let mut pools = pools();
        let pool = &mut pools[kind as usize];
        let number = match pool.heaps.iter().position(Option::is_none) {
            Some(i) => {
                pool.heaps[i] = Some(made);
                i
            }
            None => {
                pool.heaps.push(Some(made));
                pool.heaps.len() - 1
            }
        };
        // A take past the gate counts its heap as progress too.
        match gate {
            Some(gate) => gate.open(&mut pools),
            None => pools.flight(kind as usize).made += 1,
        }
        number
    };
    MADE.notify_all();
    crate::made::at("heap of placed buffers", size);
    crate::host::name(&heap, || "a heap of placed buffers".into());
    number
}

/// The upload heaps' maker's device.
#[cfg_attr(test, allow(dead_code))]
struct Ahead(ID3D12Device);
// SAFETY: D3D12 devices are free-threaded.
unsafe impl Send for Ahead {}

#[cfg_attr(test, allow(dead_code))]
impl Ahead {
    fn device(self) -> ID3D12Device {
        self.0
    }
}

/// Upload heaps made ahead by [`fill_ahead`] since the last card memory
/// summary ([`churn`]).
static AHEAD: AtomicU64 = AtomicU64::new(0);

/// How long the upload heaps' maker rests between two heaps: the takes of
/// loading go first at the driver.
const AHEAD_REST_MS: u64 = 200;

/// Starts the upload heaps' maker once, at the first upload take.
#[cfg(not(test))]
fn start_ahead(device: &ID3D12Device) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let ahead = Ahead(device.clone());
        let spawned = std::thread::Builder::new().name("larp-heaps".into()).spawn(move || fill_ahead(&ahead.device()));
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "upload heaps: no thread to make them ahead; takes make their own");
        }
    });
}

/// Whether the upload heaps' maker makes another: fewer than
/// [`UPLOAD_KEEP`] `held`, the kind not `refused`, and the machine's free
/// memory `avail` at least [`SOME_RAM`] (`None`: unknown, taken as plenty).
fn more_ahead(held: usize, refused: bool, avail: Option<u64>) -> bool {
    held < UPLOAD_KEEP && !refused && avail.is_none_or(|a| a >= SOME_RAM)
}

/// The upload heaps' maker's room at the gate ([`wait_turn`]): enough
/// `held` already, [`UPLOAD_KEEP`] or more, and it makes none.
fn ahead_room(held: usize) -> Option<()> {
    (held >= UPLOAD_KEEP).then_some(())
}

/// Whether the upload heaps' maker makes a heap on its `turn`: only as the
/// gate's maker, never past the gate ([`Turn::Quiet`], [`Turn::Capped`]).
fn ahead_makes<T>(turn: &Turn<T>) -> bool {
    matches!(turn, Turn::Owner)
}

/// The upload heaps' maker (`larp-heaps`): makes upload heaps up to
/// [`UPLOAD_KEEP`], one at a time as the gate's maker, installed empty for
/// the sweep's rule ([`upload_release`]), in loading, so that play's first
/// takes short of room find one made instead of waiting for the driver. A
/// creation in play stalls the other threads in the driver too (heap11a-long:
/// one of 130 ms, five translators and the submitting thread behind it), so
/// it makes at most [`UPLOAD_KEEP`] rounds and then ends. It stops at the
/// first heap it need not or may not make: enough held, the kind refused,
/// memory short, a take's heap being made for long ([`Turn::Quiet`],
/// [`Turn::Capped`]: it never makes one past the gate), or the driver
/// making none (the kind is then left to the takes, unrefused).
#[cfg_attr(test, allow(dead_code))]
fn fill_ahead(device: &ID3D12Device) {
    let kind = Kind::Upload;
    for _ in 0..UPLOAD_KEEP {
        let (held, refused) = {
            let mut pools = pools();
            (pools[kind as usize].heaps.iter().flatten().count(), pools.flight(kind as usize).refused)
        };
        if !more_ahead(held, refused, crate::host::available_physical_ram()) {
            return;
        }
        let mut before = 0;
        let (turn, _) = wait_turn(&POOLS, &MADE, kind as usize, true, |pools| {
            before = pools[kind as usize].heaps.iter().flatten().count();
            ahead_room(before)
        });
        if !ahead_makes(&turn) {
            return;
        }
        // Declared before any guard of `POOLS` (its drop takes it): opened by
        // the install, or by its drop if the driver makes none.
        let mut gate = Gate::new(&POOLS, &MADE, kind as usize);
        let Some((heap, size)) = make_heap(device, kind, before) else { return };
        let made =
            Heap { heap, runs: Runs::new(size), empty_since: Some(crate::host::now_ms()), temps: BTreeMap::new() };
        install(kind, made, Some(&mut gate));
        AHEAD.fetch_add(1, Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(AHEAD_REST_MS));
    }
}

/// Whether a piece of `kind` a buffer gives back is dirty, not free: only
/// [`Kind::Copies`] keeps its free bytes zero (module comment).
fn comes_back_dirty(kind: Kind) -> bool {
    kind == Kind::Copies
}

/// Gives a placed buffer's piece back, counted: dirty where
/// [`comes_back_dirty`] says so ([`returned`]), else free ([`put_back`]).
fn give(kind: Kind, heap: usize, at: u64, len: u64) {
    if comes_back_dirty(kind) {
        returned(heap, at, len);
    } else {
        put_back(kind, heap, at, len);
    }
    COUNT[1].fetch_add(1, Ordering::Relaxed);
}

/// Whether a heap of `kind` that empties stays, for the sweep to let go
/// ([`trim_idle_uploads`]), instead of going by the rule ([`let_go`]): upload
/// heaps only, 128 MiB each and 20-110 ms to make (module comment, "Heaps go
/// back").
fn keeps_empties(kind: Kind) -> bool {
    kind == Kind::Upload
}

/// Whether an emptied heap of `kind` is stamped `empty_since`, for the trims
/// (`trim_idle_card_spare`, [`trim_idle_uploads`]): the card's frame heaps
/// and upload heaps only. The other kinds, buffer objects' copies among
/// them, keep their one empty spare (16 MiB for those) for the whole run.
fn ages_empty(kind: Kind) -> bool {
    matches!(kind, Kind::Card | Kind::Upload)
}

/// What a piece back does to its kind's `heaps` once joined into heap
/// `changed` ([`put_back`]): the heaps to release ([`let_go`]), and whether
/// the rule would have released some that are kept instead, as a kind that
/// [`keeps_empties`] does.
fn back_rule<H: AsRef<Runs>>(kind: Kind, heaps: &[Option<H>], changed: usize) -> (Vec<usize>, bool) {
    let gone = let_go(heaps, changed);
    if keeps_empties(kind) {
        (Vec::new(), !gone.is_empty())
    } else {
        (gone, false)
    }
}

/// Said once: an emptied upload heap kept that the rule would have released.
static KEPT_SAID: AtomicBool = AtomicBool::new(false);

/// A piece free again: joined with the free pieces beside it. A heap it
/// leaves empty is released unless it is its kind's spare (module comment,
/// "Heaps go back"), or kept if its kind [`keeps_empties`].
fn put_back(kind: Kind, heap: usize, at: u64, len: u64) {
    let mut first_kept = false;
    let released = {
        let mut pools = pools();
        let pool = &mut pools[kind as usize];
        let Some(Some(h)) = pool.heaps.get_mut(heap) else { return };
        h.runs.join(at, len);
        if ages_empty(kind) && h.runs.empty() {
            h.empty_since = Some(crate::host::now_ms());
        }
        let (gone, kept) = back_rule(kind, &pool.heaps, heap);
        first_kept = kept && !KEPT_SAID.load(Ordering::Relaxed);
        gone.into_iter().filter_map(|i| pool.heaps[i].take()).collect::<Vec<_>>()
    };
    if first_kept && !KEPT_SAID.swap(true, Ordering::Relaxed) {
        tracing::info!("heaps: keeping emptied upload heaps (keep {UPLOAD_KEEP})");
    }
    // Dropped outside the lock: the host's release of the heap.
    for h in released {
        release(kind, Some(h), None);
    }
}

/// A piece of [`Kind::Copies`] back from the buffer the host destroyed:
/// dirty until a zero fill has passed over it ([`zero_start`]). Only the
/// table changes here, as in [`put_back`]: this runs on whichever thread
/// lets the buffer go, under whatever locks it holds, so nothing is made
/// and no fence is read.
fn returned(heap: usize, at: u64, len: u64) {
    let released = {
        let mut pools = pools();
        let pool = &mut pools[Kind::Copies as usize];
        let Some(Some(h)) = pool.heaps.get_mut(heap) else { return };
        h.runs.back(at, len);
        ZERO_WORK.store(true, Ordering::Relaxed);
        release_rule(pool, heap)
    };
    for h in released {
        release(Kind::Copies, Some(h), None);
    }
}

/// A heap taken out of its pool, released: by the rule ([`release_rule`],
/// empty or dead by its runs) or, with `idle`, by a sweep's trim, for that
/// reason ([`Why::IdleSpare`], [`Why::IdleUpload`]). Counted for the card
/// memory summary ([`churn`]), and said when the driver's release takes
/// [`SLOW_US`] or more.
fn release(kind: Kind, released: Option<Heap>, idle: Option<Why>) {
    if let Some(h) = released {
        debug_assert!(h.runs.filling_bytes == 0 && h.temps.is_empty());
        let size = h.runs.size;
        let why = match idle {
            Some(why) => why,
            None if h.runs.empty() => Why::Emptied,
            None => Why::Dead,
        };
        crate::hostmem::heap_of_pieces_gone(kind.place(), size);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        ZEROS[4].fetch_add(h.runs.dirty_bytes, Ordering::Relaxed);
        CHURN[kind as usize][1].fetch_add(1, Ordering::Relaxed);
        LET_GO[why as usize].fetch_add(size, Ordering::Relaxed);
        let started = std::time::Instant::now();
        drop(h);
        let elapsed_us = started.elapsed().as_micros() as u64;
        if elapsed_us >= SLOW_US {
            tracing::info!(
                kind = ?kind,
                size_mb = size >> 20,
                elapsed_us,
                thread = %crate::stall::this_thread(),
                why = why.says(),
                "heaps: let a heap go"
            );
        }
    }
}

/// For the card memory summary (`crate::cardmem`), begun again: by kind the
/// heaps made and released since the last, then the MiB released as the
/// card's idle spare, emptied with another empty, dead, and as idle upload
/// heaps; then by kind with a gate the takes that waited there, the waits
/// ended with no heap made and at the cap, and the longest wait; then the
/// upload heaps held now, how many of them are empty, and how many were
/// made ahead ([`fill_ahead`]) since the last.
pub(crate) fn churn() -> String {
    const NAMES: [&str; KINDS] = ["card", "upload", "readback", "shared", "fixed tiles", "copies"];
    let gates = NAMES
        .iter()
        .zip(&GATE)
        .zip(ALL)
        .filter(|&(_, kind)| single_flight(kind))
        .map(|((name, gate), _)| {
            let [waited, quiet, capped, longest] = std::array::from_fn(|i| gate[i].swap(0, Ordering::Relaxed));
            format!(
                "{name} {waited} waited {quiet} quiet {capped} capped longest {:.1} ms",
                longest as f64 / 1e3
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    let kinds = NAMES
        .iter()
        .zip(&CHURN)
        .map(|(name, [made, gone])| {
            format!("{name} +{} -{}", made.swap(0, Ordering::Relaxed), gone.swap(0, Ordering::Relaxed))
        })
        .collect::<Vec<_>>()
        .join(", ");
    let [idle, emptied, dead, idle_upload] = std::array::from_fn(|i| LET_GO[i].swap(0, Ordering::Relaxed) >> 20);
    let (held, empty) = pools()[Kind::Upload as usize]
        .heaps
        .iter()
        .flatten()
        .fold((0, 0), |(held, empty), h| (held + 1, empty + usize::from(h.runs.empty())));
    format!(
        "{kinds}; let go {idle} MiB idle spare {emptied} MiB emptied {dead} MiB dead {idle_upload} MiB idle upload; \
         gate {gates}; upload held {held} empty {empty} ahead {}",
        AHEAD.swap(0, Ordering::Relaxed)
    )
}

/// Whether [`zero_finish`] and [`zero_start`] may find work.
pub(crate) fn zero_work() -> bool {
    ZERO_WORK.load(Ordering::Relaxed)
}

/// Dirty runs of [`Kind::Copies`] moved to filling, for the caller to zero
/// on the copy queue (`Host::zero_send`): at most `max_runs` of them and
/// `max_bytes`, from heaps with live pieces first (whose memory is in use
/// and will be cut again) and dead heaps last (which may yet be released
/// with no fill at all). Each as its heap's number, the heap, the offset and
/// the length. The caller hands every one back to [`zero_sent`]; until then
/// the heap is not released ([`let_go`]), so its number stays its own.
pub(crate) fn zero_start(max_runs: usize, max_bytes: u64) -> Vec<(usize, ID3D12Heap, u64, u64)> {
    let mut pools = pools();
    let pool = &mut pools[Kind::Copies as usize];
    start_across(&mut pool.heaps, max_runs, max_bytes)
        .into_iter()
        .filter_map(|(i, at, len)| Some((i, pool.heaps[i].as_ref()?.heap.clone(), at, len)))
        .collect()
}

/// [`zero_start`]'s choice over a pool's heaps: dirty runs moved to filling
/// ([`Runs::start`]) within the caps across all heaps, heaps with live
/// pieces first and dead heaps last; each as its heap's number, the offset
/// and the length.
fn start_across<H: AsMut<Runs>>(heaps: &mut [Option<H>], max_runs: usize, max_bytes: u64) -> Vec<(usize, u64, u64)> {
    let mut order: Vec<usize> =
        (0..heaps.len()).filter(|&i| heaps[i].as_mut().is_some_and(|h| h.as_mut().dirty_bytes > 0)).collect();
    order.sort_by_key(|&i| {
        heaps[i].as_mut().map_or(2, |h| {
            let r = h.as_mut();
            if r.live() > 0 { 0 } else { 1 + usize::from(r.dead()) }
        })
    });
    let mut started = Vec::new();
    let mut bytes = 0;
    for i in order {
        if started.len() >= max_runs || bytes >= max_bytes {
            break;
        }
        let Some(h) = heaps[i].as_mut() else { continue };
        for (at, len) in h.as_mut().start(max_runs - started.len(), max_bytes - bytes) {
            bytes += len;
            started.push((i, at, len));
        }
    }
    started
}

/// [`zero_start`]'s runs, each with the buffer placed over it whose fill
/// was sent, the copy queue's fence to reach `tag` behind it; or with none,
/// where no buffer could be placed: dirty again, for a later submission.
pub(crate) fn zero_sent(sent: &[(usize, u64, Option<ID3D12Resource>)], tag: u64) {
    let mut pools = pools();
    let pool = &mut pools[Kind::Copies as usize];
    for (heap, at, temp) in sent {
        let Some(Some(h)) = pool.heaps.get_mut(*heap) else {
            debug_assert!(false, "a heap released with a fill started");
            continue;
        };
        match temp {
            Some(temp) => {
                h.runs.tag(*at, tag);
                h.temps.insert(*at, temp.clone());
                ZEROS[0].fetch_add(1, Ordering::Relaxed);
            }
            None => {
                h.runs.unstart(*at);
                ZEROS[3].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// The fills the copy queue has finished, its fence at `completed`: their
/// runs free again, and the heaps that leaves to go by the rule
/// ([`let_go`]). The number of runs finished comes back.
pub(crate) fn zero_finish(completed: u64) -> usize {
    let mut temps = Vec::new();
    let mut done = Vec::new();
    {
        let mut pools = pools();
        for (i, h) in pools[Kind::Copies as usize].heaps.iter_mut().enumerate() {
            let Some(h) = h else { continue };
            for (at, _) in h.runs.done(completed) {
                temps.extend(h.temps.remove(&at));
                done.push((i, at));
            }
        }
    }
    // The buffers go before their runs are free, with no lock held (the
    // host's release): once a run is free a piece of it may be cut and a
    // buffer placed there, which must overlap no buffer still alive. The
    // runs stay filling meanwhile, so their heaps stay.
    drop(temps);
    let finished = done.len();
    let released = {
        let mut pools = pools();
        let pool = &mut pools[Kind::Copies as usize];
        let mut released = Vec::new();
        for (i, at) in done {
            let Some(Some(h)) = pool.heaps.get_mut(i) else { continue };
            let len = h.runs.finish(at);
            ZEROS[1].fetch_add(1, Ordering::Relaxed);
            ZEROS[2].fetch_add(len, Ordering::Relaxed);
            released.extend(release_rule(pool, i));
        }
        let work = pool.heaps.iter().flatten().any(|h| h.runs.dirty_bytes > 0 || h.runs.filling_bytes > 0);
        ZERO_WORK.store(work, Ordering::Relaxed);
        released
    };
    for h in released {
        release(Kind::Copies, Some(h), None);
    }
    finished
}

/// For the card's memory summary (`crate::cardmem`): [`ZEROS`].
pub(crate) fn zero_counts() -> [u64; 5] {
    std::array::from_fn(|i| ZEROS[i].load(Ordering::Relaxed))
}

/// The longest call of `Host::zero_send` in microseconds, and the most runs
/// one call finished, since the last summary ([`zero_peaks`]).
static ZERO_PEAKS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A call of `Host::zero_send`: `us` long, `finished` runs finished.
pub(crate) fn zero_call(us: u64, finished: u64) {
    ZERO_PEAKS[0].fetch_max(us, Ordering::Relaxed);
    ZERO_PEAKS[1].fetch_max(finished, Ordering::Relaxed);
}

/// For the card's memory summary: [`ZERO_PEAKS`], begun again.
pub(crate) fn zero_peaks() -> [u64; 2] {
    std::array::from_fn(|i| ZERO_PEAKS[i].swap(0, Ordering::Relaxed))
}

fn spare_idle(empty_since: Option<u64>, now: u64) -> bool {
    empty_since.is_some_and(|since| now.saturating_sub(since) >= SPARE_IDLE_MS)
}

/// Releases a cold, fully empty DEFAULT heap under local memory pressure.
/// The pool lock covers the age check and removal, so a racing allocation
/// either gets the heap and clears its age or searches for another one.
pub(crate) fn trim_idle_card_spare() {
    if !crate::cardmem::tight_budget() || !crate::cardmem::figures().is_some_and(|f| f.used >= f.target()) {
        return;
    }
    let now = crate::host::now_ms();
    let released = {
        let mut pools = pools();
        pools[Kind::Card as usize].heaps.iter_mut()
            .find(|h| h.as_ref().is_some_and(|h| spare_idle(h.empty_since, now)))
            .and_then(Option::take)
    };
    release(Kind::Card, released, Some(Why::IdleSpare));
}

/// The empty upload heap to let go now, if any, of a pool's live heaps,
/// each as whether it is empty and since when; the machine's free memory
/// `avail` (`None`: unknown, taken as plenty). The last empty heap is always
/// kept, and only one empty since a known time goes, the longest empty:
/// under [`LOW_RAM`] at once; above [`UPLOAD_KEEP`] heaps, or under
/// [`SOME_RAM`], once empty for [`UPLOAD_IDLE_MS`]; else none.
fn upload_release(heaps: &[(bool, Option<u64>)], now: u64, avail: Option<u64>) -> Option<usize> {
    if heaps.iter().filter(|&&(empty, _)| empty).count() < 2 {
        return None;
    }
    let (since, oldest) = heaps
        .iter()
        .enumerate()
        .filter_map(|(i, &(empty, since))| Some((since.filter(|_| empty)?, i)))
        .min()?;
    let avail = avail.unwrap_or(u64::MAX);
    if avail < LOW_RAM {
        return Some(oldest);
    }
    let aged = now.saturating_sub(since) >= UPLOAD_IDLE_MS;
    ((avail < SOME_RAM || heaps.len() > UPLOAD_KEEP) && aged).then_some(oldest)
}

/// Once a second (the host's sweep): releases at most one empty upload heap
/// by [`upload_release`]. The pool lock covers the choice and the removal,
/// so a racing take either cuts from the heap (and clears its age) first or
/// finds it gone.
pub(crate) fn trim_idle_uploads() {
    // Before the lock: a call into the system.
    let avail = crate::host::available_physical_ram();
    let now = crate::host::now_ms();
    let released = {
        let mut pools = pools();
        let pool = &mut pools[Kind::Upload as usize];
        let (numbers, heaps): (Vec<usize>, Vec<(bool, Option<u64>)>) = pool
            .heaps
            .iter()
            .enumerate()
            .filter_map(|(i, h)| h.as_ref().map(|h| (i, (h.runs.empty(), h.empty_since))))
            .unzip();
        upload_release(&heaps, now, avail).and_then(|j| pool.heaps[numbers[j]].take())
    };
    release(Kind::Upload, released, Some(Why::IdleUpload));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trim_requires_a_continuously_empty_spare() {
        assert!(!spare_idle(None, 20_000));
        assert!(!spare_idle(Some(1_000), 999));
        assert!(!spare_idle(Some(1_000), 1_000 + SPARE_IDLE_MS - 1));
        assert!(spare_idle(Some(1_000), 1_000 + SPARE_IDLE_MS));
        assert!(!spare_idle(Some(6_001), 6_001));
    }

    #[test]
    fn only_upload_heaps_are_kept_when_they_empty() {
        for kind in ALL {
            assert_eq!(keeps_empties(kind), kind == Kind::Upload, "kind {}", kind as usize);
            assert_eq!(ages_empty(kind), matches!(kind, Kind::Card | Kind::Upload), "kind {}", kind as usize);
        }
    }

    /// A piece back that leaves an upload heap empty beside another empty
    /// one releases nothing and says the rule was passed over; the card's
    /// frame heaps go by the rule, as before.
    #[test]
    fn a_piece_back_keeps_an_emptied_upload_heap_and_releases_a_card_one() {
        const SIZE: u64 = 16 << 20;
        let empty = || Runs::new(SIZE);
        let live = || {
            let mut r = Runs::new(SIZE);
            r.cut(STEP).unwrap();
            r
        };
        assert_eq!(back_rule(Kind::Upload, &[Some(empty()), Some(empty())], 0), (vec![], true));
        assert_eq!(back_rule(Kind::Card, &[Some(empty()), Some(empty())], 0), (vec![0], false));
        // The last empty one is the spare either way: nothing to pass over.
        assert_eq!(back_rule(Kind::Upload, &[Some(empty()), Some(live())], 0), (vec![], false));
        assert_eq!(back_rule(Kind::Card, &[Some(empty()), Some(live())], 0), (vec![], false));
        assert_eq!(back_rule(Kind::Upload, &[Some(live()), Some(empty())], 0), (vec![], false));
    }

    const GIB: u64 = 1 << 30;
    const HOUR: u64 = 3_600_000;

    #[test]
    fn the_last_empty_upload_heap_is_always_kept() {
        let now = 10 * HOUR;
        let shapes: [&[(bool, Option<u64>)]; 4] = [
            &[],
            &[(false, None), (false, None)],
            &[(true, Some(0)), (false, None), (false, None)],
            &[(false, None); 9],
        ];
        for heaps in shapes {
            for avail in [None, Some(GIB), Some(3 * GIB), Some(16 * GIB)] {
                for now in [0, UPLOAD_IDLE_MS, now] {
                    assert_eq!(upload_release(heaps, now, avail), None, "{heaps:?} {avail:?} {now}");
                }
            }
        }
        // Nine held, one of them empty: still kept.
        let mut nine = vec![(false, None); 9];
        nine[4] = (true, Some(0));
        assert_eq!(upload_release(&nine, now, Some(GIB)), None);
    }

    #[test]
    fn up_to_the_keep_with_plenty_of_memory_nothing_goes() {
        let heaps = [(true, Some(0)), (true, Some(0)), (false, None), (false, None), (false, None), (true, Some(5))];
        assert_eq!(heaps.len(), UPLOAD_KEEP);
        for avail in [None, Some(SOME_RAM), Some(16 * GIB)] {
            assert_eq!(upload_release(&heaps, 10 * HOUR, avail), None);
            assert_eq!(upload_release(&heaps[..2], 10 * HOUR, avail), None);
        }
    }

    #[test]
    fn above_the_keep_the_longest_empty_goes_once_idle() {
        let avail = Some(16 * GIB);
        // Eight held: live ones, and empties since 3_000, 1_000 and 2_000.
        let heaps = [
            (false, None),
            (true, Some(3_000)),
            (false, None),
            (true, Some(1_000)),
            (false, None),
            (true, Some(2_000)),
            (false, None),
            (false, None),
        ];
        assert!(heaps.len() > UPLOAD_KEEP);
        assert_eq!(upload_release(&heaps, 1_000 + UPLOAD_IDLE_MS - 1, avail), None);
        assert_eq!(upload_release(&heaps, 1_000 + UPLOAD_IDLE_MS, avail), Some(3));
        assert_eq!(upload_release(&heaps, 10 * HOUR, avail), Some(3));
        assert_eq!(upload_release(&heaps, 10 * HOUR, None), Some(3));
        // Never a heap with a live piece, whatever its age says.
        let live_old = [
            (false, Some(0)),
            (true, Some(5_000)),
            (true, Some(6_000)),
            (false, None),
            (false, None),
            (false, None),
            (false, None),
        ];
        assert_eq!(upload_release(&live_old, 10 * HOUR, avail), Some(1));
        assert_eq!(upload_release(&live_old, 10 * HOUR, Some(GIB)), Some(1));
    }

    #[test]
    fn under_some_memory_empties_go_once_idle_and_under_little_at_once() {
        let heaps = [(true, Some(2_000)), (false, None), (true, Some(1_000))];
        let some = Some(3 * GIB);
        assert_eq!(upload_release(&heaps, 1_000, some), None);
        assert_eq!(upload_release(&heaps, 1_000 + UPLOAD_IDLE_MS - 1, some), None);
        assert_eq!(upload_release(&heaps, 1_000 + UPLOAD_IDLE_MS, some), Some(2));
        // Under LOW_RAM: at once, even at age 0.
        assert_eq!(upload_release(&heaps, 1_000, Some(GIB)), Some(2));
        assert_eq!(upload_release(&heaps, 1_000, Some(LOW_RAM - 1)), Some(2));
        assert_eq!(upload_release(&heaps, 1_000, Some(LOW_RAM)), None);
        assert_eq!(upload_release(&heaps, 1_000 + UPLOAD_IDLE_MS, Some(SOME_RAM)), None);
    }

    #[test]
    fn an_empty_upload_heap_of_no_known_age_is_never_chosen() {
        let heaps = [(true, None), (true, Some(1_000)), (true, None)];
        assert_eq!(upload_release(&heaps, 0, Some(GIB)), Some(1));
        let ageless =
            [(true, None), (true, None), (false, Some(0)), (false, None), (false, None), (false, None), (false, None)];
        for avail in [None, Some(GIB), Some(3 * GIB)] {
            assert_eq!(upload_release(&ageless, 10 * HOUR, avail), None);
        }
    }

    #[test]
    fn fixed_chunks_have_small_card_heaps_of_their_own() {
        assert!(Kind::CardTilesFixed.on_card() && Kind::Card.on_card());
        assert!(!Kind::Upload.on_card() && !Kind::ReadBack.on_card() && !Kind::Shared.on_card());
        assert!(matches!(Kind::CardTilesFixed.place(), crate::hostmem::Place::Card));
        assert_eq!(Kind::CardTilesFixed as usize, 4);
        assert_eq!(heap_size_of(Kind::CardTilesFixed), FIXED_TILE_HEAP);
        assert_eq!(heap_size_of(Kind::Card), heap_size());
        // (LarpCity PR #5691: HEAP on a large card, SMALL_CARD_HEAP under 10 GiB.)
        assert!(heap_size() == HEAP || heap_size() == SMALL_CARD_HEAP);
        // The fixed chunks (a structure's 64 KiB tile, the positions' pool's 1 MiB) fit,
        // several of the largest to a heap.
        assert!(FIXED_TILE_HEAP < HEAP && FIXED_TILE_HEAP.is_multiple_of(STEP));
        assert!(FIXED_TILE_HEAP >= 4 * (1 << 20));
        assert_eq!(fixed_kind(Kind::Card, crate::hostmem::Pool::RayTracing, 1 << 20), Kind::CardTilesFixed);
        assert_eq!(fixed_kind(Kind::Card, crate::hostmem::Pool::RayTracing, 64 << 10), Kind::CardTilesFixed);
        // Geometry's chunks keep the card's buffer heaps (they are not fixed upstream either),
        // and so does anything larger than a fixed heap.
        assert_eq!(fixed_kind(Kind::Card, crate::hostmem::Pool::Geometry, 4 << 20), Kind::Card);
        assert_eq!(fixed_kind(Kind::Card, crate::hostmem::Pool::RayTracing, 8 << 20), Kind::Card);
        assert_eq!(fixed_kind(Kind::Upload, crate::hostmem::Pool::RayTracing, 1 << 20), Kind::Upload);
    }

    #[test]
    fn small_cards_get_smaller_buffer_heaps_that_still_hold_the_largest_buffer() {
        // (LarpCity PR #5691.)
        assert_eq!(heap_size_for(6 << 30), SMALL_CARD_HEAP);
        assert_eq!(heap_size_for(12 << 30), HEAP);
        assert_eq!(heap_size_for(0), HEAP);
        assert!(SMALL_CARD_HEAP >= 2 * MOST);
        assert_eq!(SMALL_CARD_HEAP % STEP, 0);
    }

    #[test]
    fn buffer_objects_copies_have_card_heaps_of_their_own() {
        assert!(Kind::Copies.on_card());
        assert!(matches!(Kind::Copies.place(), crate::hostmem::Place::Card));
        assert_eq!(Kind::Copies as usize, KINDS - 1);
        assert_eq!(pools().len(), KINDS);
        assert_eq!(heap_size_of(Kind::Copies), COPIES_HEAP);
        assert_eq!(most_of(Kind::Copies), COPIES_MOST);
        assert!(most_of(Kind::Copies) * 16 <= heap_size_of(Kind::Copies));
        // Not a chunk of ray tracing's: left as asked.
        assert_eq!(fixed_kind(Kind::Copies, crate::hostmem::Pool::RayTracing, 1 << 20), Kind::Copies);
        assert_eq!(fixed_kind(Kind::Copies, crate::hostmem::Pool::Copies, 64 << 10), Kind::Copies);
    }

    /// `take` cuts the piece from a new heap of the kind's size (`size - len`).
    #[test]
    fn no_piece_is_larger_than_its_kinds_heap() {
        let kinds = [Kind::Card, Kind::Upload, Kind::ReadBack, Kind::Shared, Kind::CardTilesFixed, Kind::Copies];
        assert_eq!(kinds.len(), KINDS);
        for kind in kinds {
            assert!(most_of(kind) <= heap_size_of(kind), "kind {}", kind as usize);
            assert_eq!(most_of(kind) % STEP, 0);
        }
        // Whatever the card: the smaller card heap holds the largest buffer too.
        assert!(MOST <= SMALL_CARD_HEAP && MOST <= HEAP);
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Unit {
        Free,
        Live,
        Dirty,
        Filling,
    }

    /// `runs` against the state of each of its 64 KiB units: every byte in
    /// one state, the totals summing to the size, free and dirty runs never
    /// touching runs of their own state.
    fn check(runs: &Runs, units: &[Unit]) {
        let mut seen: Vec<Option<Unit>> = vec![None; units.len()];
        let mut mark = |at: u64, len: u64, state: Unit| {
            assert!(len != 0 && at % STEP == 0 && len % STEP == 0);
            for u in at / STEP..(at + len) / STEP {
                assert!(seen[u as usize].replace(state).is_none(), "unit {u} in two runs");
            }
        };
        for (&at, &len) in &runs.free {
            mark(at, len, Unit::Free);
        }
        for (&at, &len) in &runs.dirty {
            mark(at, len, Unit::Dirty);
        }
        for (&at, &(len, _)) in &runs.filling {
            mark(at, len, Unit::Filling);
        }
        for (u, (s, &want)) in seen.iter().zip(units).enumerate() {
            assert_eq!(s.unwrap_or(Unit::Live), want, "unit {u}");
        }
        let bytes = |state| units.iter().filter(|&&s| s == state).count() as u64 * STEP;
        assert_eq!(runs.free_bytes, bytes(Unit::Free));
        assert_eq!(runs.dirty_bytes, bytes(Unit::Dirty));
        assert_eq!(runs.filling_bytes, bytes(Unit::Filling));
        assert_eq!(runs.live(), bytes(Unit::Live));
        assert_eq!(runs.free_bytes + runs.dirty_bytes + runs.filling_bytes + runs.live(), runs.size);
        for map in [&runs.free, &runs.dirty] {
            for ((&a, &n), (&b, _)) in map.iter().zip(map.iter().skip(1)) {
                assert!(a + n < b, "runs at {a} and {b} touch");
            }
        }
    }

    fn set(units: &mut [Unit], at: u64, len: u64, from: Unit, to: Unit) {
        for u in at / STEP..(at + len) / STEP {
            assert_eq!(units[u as usize], from, "unit {u}");
            units[u as usize] = to;
        }
    }

    /// Random takes, give-backs, fills started, sent, failed and finished on
    /// one heap: a cut never returns a byte that is not free, so never one
    /// dirty or being zeroed.
    #[test]
    fn pieces_are_never_handed_out_dirty_or_filling() {
        const SIZE: u64 = 16 << 20;
        let mut seed: u64 = 0x2545_f491_4f6c_dd1d;
        let mut next = move |n: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % n
        };
        let mut runs = Runs::new(SIZE);
        let mut units = vec![Unit::Free; (SIZE / STEP) as usize];
        let mut live: Vec<(u64, u64)> = Vec::new();
        // (at, len, tag)
        let mut filling: Vec<(u64, u64, u64)> = Vec::new();
        let (mut tags, mut completed) = (0u64, 0u64);
        let mut cuts = 0;
        for _ in 0..10_000 {
            match next(6) {
                0 | 1 => {
                    let len = (1 + next(16)) * STEP;
                    match runs.cut(len) {
                        Some(at) => {
                            set(&mut units, at, len, Unit::Free, Unit::Live);
                            live.push((at, len));
                            cuts += 1;
                        }
                        None => assert!(runs.free.values().all(|&n| n < len)),
                    }
                }
                2 if !live.is_empty() => {
                    let (at, len) = live.swap_remove(next(live.len() as u64) as usize);
                    runs.back(at, len);
                    set(&mut units, at, len, Unit::Live, Unit::Dirty);
                }
                3 => {
                    let started = runs.start(8, 4 << 20);
                    assert!(started.len() <= 8 && started.iter().map(|r| r.1).sum::<u64>() <= 4 << 20);
                    for (at, len) in started {
                        set(&mut units, at, len, Unit::Dirty, Unit::Filling);
                        filling.push((at, len, 0));
                    }
                }
                4 => {
                    // Send or fail one not sent yet.
                    if let Some(i) = filling.iter().position(|f| f.2 == 0) {
                        if next(4) == 0 {
                            let (at, len, _) = filling.swap_remove(i);
                            runs.unstart(at);
                            set(&mut units, at, len, Unit::Filling, Unit::Dirty);
                        } else {
                            tags += 1;
                            runs.tag(filling[i].0, tags);
                            filling[i].2 = tags;
                        }
                    }
                }
                _ => {
                    completed = (completed + next(3)).min(tags);
                    let done = runs.done(completed);
                    for &(at, len) in &done {
                        let i = filling.iter().position(|f| f.0 == at).expect("a run the test started");
                        let (_, flen, tag) = filling.swap_remove(i);
                        assert!(tag != 0 && tag <= completed && flen == len);
                        assert_eq!(runs.finish(at), len);
                        set(&mut units, at, len, Unit::Filling, Unit::Free);
                    }
                    assert!(filling.iter().all(|f| f.2 == 0 || f.2 > completed));
                }
            }
            check(&runs, &units);
        }
        assert!(cuts > 500, "the walk cut too little: {cuts}");
    }

    #[test]
    fn fills_finish_only_behind_their_fence() {
        let mut runs = Runs::new(16 << 20);
        let a = runs.cut(STEP).unwrap();
        let _gap = runs.cut(STEP).unwrap();
        let b = runs.cut(2 * STEP).unwrap();
        runs.back(a, STEP);
        runs.back(b, 2 * STEP);
        assert_eq!(runs.start(8, 4 << 20), [(a, STEP), (b, 2 * STEP)]);
        // Not sent: never done, whatever the fence.
        assert!(runs.done(u64::MAX).is_empty());
        runs.tag(a, 5);
        assert!(runs.done(4).is_empty());
        assert_eq!(runs.done(5), [(a, STEP)]);
        // Not sent after all: dirty again, and never cut.
        runs.unstart(b);
        assert_eq!(runs.dirty.get(&b), Some(&(2 * STEP)));
        assert_eq!(runs.filling_bytes, STEP);
        assert!(runs.done(u64::MAX) == [(a, STEP)]);
        let free = runs.free_bytes;
        while let Some(at) = runs.cut(STEP) {
            assert!(at >= b + 2 * STEP, "cut {at} from a run not free");
        }
        assert_eq!(runs.free_bytes, 0);
        assert!(free > 0);
        // Every tagged fill is done once the fence is past all (a removed device).
        let (rest, _) = runs.start(1, STEP)[0];
        runs.tag(rest, 7);
        assert_eq!(runs.done(u64::MAX).len(), 2);
        assert_eq!(runs.finish(a), STEP);
        assert_eq!(runs.cut(STEP), Some(a));
    }

    #[test]
    fn zero_fills_keep_to_the_caps() {
        const MIB: u64 = 1 << 20;
        let mut runs = Runs::new(16 << 20);
        // 20 dirty runs, a live 64 KiB between each: 2 MiB, 3 MiB, then 18 of 64 KiB.
        let mut given = Vec::new();
        for (i, len) in [2 * MIB, 3 * MIB].into_iter().chain([STEP; 18]).enumerate() {
            let at = runs.cut(len).unwrap();
            runs.cut(STEP).unwrap();
            given.push((i, at, len));
        }
        for &(_, at, len) in &given {
            runs.back(at, len);
        }
        assert_eq!(runs.dirty.len(), 20);
        let dirty = runs.dirty_bytes;
        let first = runs.start(8, 4 * MIB);
        // The 2 MiB, then 2 MiB of the 3 MiB, cut on a 64 KiB line.
        assert_eq!(first, [(given[0].1, 2 * MIB), (given[1].1, 2 * MIB)]);
        assert_eq!(runs.dirty_bytes, dirty - 4 * MIB);
        assert_eq!(runs.dirty.get(&(given[1].1 + 2 * MIB)), Some(&MIB));
        // Then the rest, eight runs at a time.
        let second = runs.start(8, 4 * MIB);
        assert_eq!(second.len(), 8);
        assert_eq!(second[0], (given[1].1 + 2 * MIB, MIB));
        assert_eq!(second.iter().map(|r| r.1).sum::<u64>(), MIB + 7 * STEP);
        assert_eq!(runs.start(8, 4 * MIB).len(), 8);
        assert_eq!(runs.start(8, 4 * MIB).len(), 3);
        assert!(runs.start(8, 4 * MIB).is_empty());
        assert_eq!(runs.dirty_bytes, 0);
        assert_eq!(runs.filling_bytes, dirty);
        // A budget under a step starts nothing.
        let mut other = Runs::new(16 << 20);
        let at = other.cut(MIB).unwrap();
        other.back(at, MIB);
        assert!(other.start(8, STEP - 1).is_empty());
        assert!(other.start(0, 4 * MIB).is_empty());
    }

    #[test]
    fn dirty_runs_merge_only_with_dirty() {
        let mut runs = Runs::new(16 << 20);
        let a = runs.cut(STEP).unwrap();
        let b = runs.cut(STEP).unwrap();
        let c = runs.cut(STEP).unwrap();
        // c back next to the free rest of the heap: dirty, not joined.
        runs.back(c, STEP);
        assert_eq!(runs.dirty.get(&c), Some(&STEP));
        assert_eq!(runs.free.get(&(c + STEP)), Some(&((16 << 20) - 3 * STEP)));
        // Adjacent backs merge.
        runs.back(b, STEP);
        assert_eq!(runs.dirty.len(), 1);
        assert_eq!(runs.dirty.get(&b), Some(&(2 * STEP)));
        // A join beside a dirty run leaves it alone.
        runs.join(a, STEP);
        assert_eq!(runs.free.get(&a), Some(&STEP));
        assert_eq!(runs.dirty.get(&b), Some(&(2 * STEP)));
        assert_eq!(runs.free.len(), 2);
        assert_eq!(runs.free_bytes + runs.dirty_bytes, 16 << 20);
    }

    #[test]
    fn release_rule() {
        const SIZE: u64 = 16 << 20;
        let empty = || Runs::new(SIZE);
        let live = || {
            let mut r = Runs::new(SIZE);
            r.cut(STEP).unwrap();
            r
        };
        let dead = || {
            let mut r = Runs::new(SIZE);
            let at = r.cut(STEP).unwrap();
            r.back(at, STEP);
            r
        };
        let filling = |tag| {
            let mut r = dead();
            let (at, _) = r.start(1, SIZE)[0];
            if tag != 0 {
                r.tag(at, tag);
            }
            r
        };
        assert!(empty().empty() && !empty().dead());
        assert!(dead().dead() && !live().dead() && !filling(3).dead());
        // A heap with a live piece never goes.
        assert!(let_go(&[Some(live()), Some(empty())], 0).is_empty());
        // Nor one with a fill in the air, sent or not.
        assert!(let_go(&[Some(filling(3)), Some(empty())], 0).is_empty());
        assert!(let_go(&[Some(filling(0)), Some(empty())], 0).is_empty());
        // A dead one goes only when another is empty.
        assert!(let_go(&[Some(dead()), Some(live())], 0).is_empty());
        assert!(let_go(&[Some(dead()), None, Some(dead())], 0).is_empty());
        assert_eq!(let_go(&[Some(dead()), Some(empty())], 0), [0]);
        // An empty one with another empty goes; alone it stays as the spare, and the
        // dead heaps go, but not one with a fill in the air.
        assert_eq!(let_go(&[Some(empty()), Some(empty())], 0), [0]);
        assert_eq!(let_go(&[Some(empty()), Some(live())], 0), Vec::<usize>::new());
        assert_eq!(
            let_go(&[Some(dead()), Some(empty()), Some(live()), Some(dead()), Some(filling(2)), None], 1),
            [0, 3]
        );
        // A heap released or out of range: nothing.
        assert!(let_go(&[None, Some(empty())], 0).is_empty());
        assert!(let_go::<Runs>(&[], 3).is_empty());
    }

    /// Only buffer objects' copies come back dirty: were they put back free,
    /// a piece taken again would hold its last buffer's bytes.
    #[test]
    fn only_copies_come_back_dirty() {
        let kinds = [Kind::Card, Kind::Upload, Kind::ReadBack, Kind::Shared, Kind::CardTilesFixed, Kind::Copies];
        assert_eq!(kinds.len(), KINDS);
        for kind in kinds {
            assert_eq!(comes_back_dirty(kind), kind == Kind::Copies, "kind {}", kind as usize);
        }
    }

    /// Fills across heaps keep to the caps together, heaps with live pieces
    /// first and dead heaps last.
    #[test]
    fn fills_across_heaps_keep_to_the_caps_live_heaps_first() {
        const MIB: u64 = 1 << 20;
        let heaps = || {
            // Dead: 2 MiB dirty, nothing live.
            let mut dead = Runs::new(16 << 20);
            let at = dead.cut(2 * MIB).unwrap();
            dead.back(at, 2 * MIB);
            // Live: 64 KiB live, then 3 MiB dirty.
            let mut live = Runs::new(16 << 20);
            live.cut(STEP).unwrap();
            let at = live.cut(3 * MIB).unwrap();
            live.back(at, 3 * MIB);
            // Neither: 64 KiB filling, 64 KiB dirty, nothing live.
            let mut neither = Runs::new(16 << 20);
            let a = neither.cut(STEP).unwrap();
            let b = neither.cut(STEP).unwrap();
            neither.back(a, STEP);
            assert_eq!(neither.start(1, STEP), [(a, STEP)]);
            neither.back(b, STEP);
            assert!(dead.dead() && live.live() > 0 && neither.live() == 0 && !neither.dead());
            vec![Some(dead), None, Some(live), Some(neither)]
        };
        let mut h = heaps();
        let started = start_across(&mut h, 8, 4 * MIB);
        // The live heap's 3 MiB, the other's 64 KiB, then what the bytes leave of the dead one's.
        assert_eq!(started, [(2, STEP, 3 * MIB), (3, STEP, STEP), (0, 0, MIB - STEP)]);
        assert_eq!(started.iter().map(|r| r.2).sum::<u64>(), 4 * MIB);
        let dead = h[0].as_ref().unwrap();
        assert_eq!((dead.dirty_bytes, dead.filling_bytes), (MIB + STEP, MIB - STEP));
        // The runs cap holds across heaps too: the dead heap waits.
        let mut h = heaps();
        assert_eq!(start_across(&mut h, 2, 16 * MIB), [(2, STEP, 3 * MIB), (3, STEP, STEP)]);
        assert_eq!(h[0].as_ref().unwrap().dirty_bytes, 2 * MIB);
        assert!(start_across(&mut h, 0, 16 * MIB).is_empty());
        assert!(start_across::<Runs>(&mut [], 8, 4 * MIB).is_empty());
    }

    #[test]
    fn every_kind_but_the_small_heaps_makes_one_heap_at_a_time() {
        for kind in ALL {
            let small = matches!(kind, Kind::CardTilesFixed | Kind::Copies);
            assert_eq!(single_flight(kind), !small, "kind {}", kind as usize);
            assert_eq!(ALL[kind as usize], kind);
        }
        // An ungated kind never waits, even with a heap being made.
        let (m, cv) = gate_model();
        m.lock().unwrap().flight.making = true;
        let (turn, waited) = wait_turn(&m, &cv, 0, false, |_: &mut Model| None::<()>);
        assert_eq!((turn, waited), (Turn::Ungated, None));
    }

    /// One kind's pool for [`wait_turn`] and [`Gate`]: `room` pieces left in
    /// its heaps.
    #[derive(Default)]
    struct Model {
        flight: Flight,
        room: u32,
        /// Heaps held, for the upload heaps' maker's turn ([`fill_ahead`]).
        held: usize,
    }

    impl Flights for Model {
        fn flight(&mut self, _: usize) -> &mut Flight {
            &mut self.flight
        }
    }

    fn gate_model() -> (Mutex<Model>, Condvar) {
        (Mutex::new(Model::default()), Condvar::new())
    }

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    /// A take short of room ([`take`]) on the model, without the driver: a
    /// piece if there is room, else its turn at the gate. Its maker takes
    /// `making` to make a heap of `serves` pieces (the first its own) and
    /// installs it, or with `refuse` refuses the kind, and counts the makers
    /// at once in `owners` and the heaps made in `made`.
    fn take_model(
        m: &Mutex<Model>,
        cv: &Condvar,
        making: Duration,
        serves: u32,
        refuse: bool,
        owners: &AtomicU32,
        made: &AtomicU32,
    ) -> (Turn<()>, Option<Duration>) {
        let (turn, waited) = wait_turn(m, cv, 0, true, |m: &mut Model| (m.room > 0).then(|| m.room -= 1));
        if turn == Turn::Owner {
            let mut gate = Gate::new(m, cv, 0);
            assert_eq!(owners.fetch_add(1, Ordering::SeqCst), 0, "two makers at once");
            std::thread::sleep(making);
            owners.fetch_sub(1, Ordering::SeqCst);
            let mut s = m.lock().unwrap();
            if refuse {
                s.flight.refused = true;
            } else {
                made.fetch_add(1, Ordering::SeqCst);
                s.room += serves - 1;
            }
            gate.open(&mut s);
            drop(s);
            cv.notify_all();
        }
        (turn, waited)
    }

    /// `n` takes at once on a new model.
    fn takes(n: usize, making: Duration, serves: u32, refuse: bool) -> (Vec<(Turn<()>, Option<Duration>)>, u32, Model) {
        let (m, cv) = gate_model();
        let (owners, made) = (AtomicU32::new(0), AtomicU32::new(0));
        let got = std::thread::scope(|s| {
            let takes: Vec<_> =
                (0..n).map(|_| s.spawn(|| take_model(&m, &cv, making, serves, refuse, &owners, &made))).collect();
            takes.into_iter().map(|t| t.join().unwrap()).collect()
        });
        (got, made.load(Ordering::SeqCst), m.into_inner().unwrap())
    }

    #[test]
    fn one_take_makes_a_heap_while_the_others_wait_to_cut_from_it() {
        let (got, made, model) = takes(8, ms(30), 4, false);
        assert_eq!(got.len(), 8);
        assert!(got.iter().all(|(t, _)| matches!(t, Turn::Room(()) | Turn::Owner)), "{got:?}");
        // Eight takes, four to a heap: two heaps, not eight.
        assert_eq!(made, 2);
        assert_eq!(got.iter().filter(|(t, _)| *t == Turn::Owner).count(), 2);
        assert_eq!(model.room, 0);
        assert!(!model.flight.making && model.flight.made == 2);
    }

    #[test]
    fn a_wait_lasts_while_heaps_are_being_made() {
        // Four rounds of makings of 200 ms each: a waiter sees one made
        // within HEAP_WAIT_MS every round, though it waits longer in all.
        assert!(200 * 2 > HEAP_WAIT_MS && 200 < HEAP_WAIT_MS && 4 * 200 < HEAP_WAIT_CAP_MS);
        let (got, made, model) = takes(16, ms(200), 4, false);
        assert!(got.iter().all(|(t, _)| matches!(t, Turn::Room(()) | Turn::Owner)), "{got:?}");
        assert_eq!(made, 4);
        assert_eq!(model.room, 0);
        let longest = got.iter().filter_map(|&(_, w)| w).max().unwrap();
        assert!(longest > ms(HEAP_WAIT_MS), "{longest:?}");
    }

    #[test]
    fn a_wait_ends_when_no_heap_is_made_for_a_while() {
        // A maker that never finishes.
        let (m, cv) = gate_model();
        m.lock().unwrap().flight.making = true;
        let got: Vec<_> = std::thread::scope(|s| {
            let waits: Vec<_> = (0..3)
                .map(|_| s.spawn(|| wait_turn(&m, &cv, 0, true, |m: &mut Model| (m.room > 0).then(|| m.room -= 1))))
                .collect();
            waits.into_iter().map(|w| w.join().unwrap()).collect()
        });
        for (turn, waited) in got {
            assert_eq!(turn, Turn::Quiet);
            let waited = waited.unwrap();
            assert!(waited >= ms(HEAP_WAIT_MS) && waited < ms(HEAP_WAIT_MS + 200), "{waited:?}");
        }
    }

    #[test]
    fn a_wait_ends_at_the_cap_though_heaps_are_made() {
        // Heaps made every 200 ms past the gate, their room taken at once.
        let (m, cv) = gate_model();
        m.lock().unwrap().flight.making = true;
        let stop = AtomicBool::new(false);
        let (turn, waited) = std::thread::scope(|s| {
            s.spawn(|| {
                while !stop.load(Ordering::SeqCst) {
                    std::thread::sleep(ms(200));
                    m.lock().unwrap().flight.made += 1;
                    cv.notify_all();
                }
            });
            let got = wait_turn(&m, &cv, 0, true, |m: &mut Model| (m.room > 0).then(|| m.room -= 1));
            stop.store(true, Ordering::SeqCst);
            got
        });
        assert_eq!(turn, Turn::Capped);
        let waited = waited.unwrap();
        assert!(waited >= ms(HEAP_WAIT_CAP_MS) && waited < ms(HEAP_WAIT_CAP_MS + 300), "{waited:?}");
    }

    #[test]
    fn a_refusal_wakes_every_waiter_at_once() {
        let (got, made, model) = takes(5, ms(30), 4, true);
        assert_eq!(made, 0);
        assert_eq!(got.iter().filter(|(t, _)| *t == Turn::Owner).count(), 1);
        for (turn, waited) in &got {
            assert!(matches!(turn, Turn::Owner | Turn::Refused), "{turn:?}");
            // Woken by the refusal, long before a wait would end.
            assert!(waited.is_none_or(|w| w < ms(HEAP_WAIT_MS - 50)), "{waited:?}");
        }
        assert!(model.flight.refused && !model.flight.making && model.flight.made == 1);
    }

    #[test]
    fn a_waiter_cuts_from_a_heap_installed_though_the_kind_is_refused_since() {
        let (m, cv) = gate_model();
        m.lock().unwrap().flight.making = true;
        let (turn, waited) = std::thread::scope(|s| {
            let w = s.spawn(|| wait_turn(&m, &cv, 0, true, |m: &mut Model| (m.room > 0).then(|| m.room -= 1)));
            std::thread::sleep(ms(50));
            {
                let mut s = m.lock().unwrap();
                s.room += 1;
                s.flight.open();
                // A take past the gate refused meanwhile.
                s.flight.refused = true;
            }
            cv.notify_all();
            w.join().unwrap()
        });
        assert_eq!(turn, Turn::Room(()));
        assert!(waited.is_some_and(|w| w < ms(HEAP_WAIT_MS)));
    }

    #[test]
    fn a_gate_left_shut_opens_on_its_drop_but_never_twice() {
        let (m, cv) = gate_model();
        let made = |m: &Mutex<Model>| {
            let s = m.lock().unwrap();
            assert!(!s.flight.making);
            s.flight.made
        };
        // An early return before the install.
        m.lock().unwrap().flight.making = true;
        drop(Gate::new(&m, &cv, 0));
        assert_eq!(made(&m), 1);
        // An unwind before the install.
        m.lock().unwrap().flight.making = true;
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _gate = Gate::new(&m, &cv, 0);
            panic!("before the install");
        }));
        assert!(unwound.is_err());
        assert_eq!(made(&m), 2);
        // Opened under the lock guard and dropped while it is held: the drop
        // takes no lock, or this thread would wait for itself here.
        m.lock().unwrap().flight.making = true;
        let mut gate = Gate::new(&m, &cv, 0);
        let mut s = m.lock().unwrap();
        gate.open(&mut s);
        drop(gate);
        assert!(!s.flight.making && s.flight.made == 3);
        drop(s);
        assert_eq!(made(&m), 3);
    }

    #[test]
    fn a_waiter_whose_room_was_taken_makes_the_next_heap() {
        let (m, cv) = gate_model();
        m.lock().unwrap().flight.making = true;
        let (turn, waited) = std::thread::scope(|s| {
            let w = s.spawn(|| wait_turn(&m, &cv, 0, true, |m: &mut Model| (m.room > 0).then(|| m.room -= 1)));
            std::thread::sleep(ms(50));
            // A heap installed, its room taken by others before the waiter wakes.
            m.lock().unwrap().flight.open();
            cv.notify_all();
            w.join().unwrap()
        });
        assert_eq!(turn, Turn::Owner);
        assert!(waited.is_some_and(|w| w < ms(HEAP_WAIT_MS)), "{waited:?}");
        assert!(m.lock().unwrap().flight.making);
    }

    #[test]
    fn upload_heaps_are_made_ahead_only_short_of_the_keep_with_memory_to_spare() {
        for held in 0..UPLOAD_KEEP {
            for avail in [None, Some(SOME_RAM), Some(16 * GIB)] {
                assert!(more_ahead(held, false, avail), "{held} {avail:?}");
            }
            assert!(!more_ahead(held, true, None));
            assert!(!more_ahead(held, false, Some(SOME_RAM - 1)));
            assert!(!more_ahead(held, false, Some(GIB)));
        }
        assert!(!more_ahead(UPLOAD_KEEP, false, None));
        assert!(!more_ahead(UPLOAD_KEEP + 3, false, Some(16 * GIB)));
    }

    /// The upload heaps' maker's turn on the model ([`fill_ahead`]).
    fn ahead_turn(m: &Mutex<Model>, cv: &Condvar) -> (Turn<()>, Option<Duration>) {
        wait_turn(m, cv, 0, true, |m: &mut Model| ahead_room(m.held))
    }

    #[test]
    fn the_maker_ahead_makes_only_as_the_gates_maker_below_the_keep() {
        assert!(ahead_makes(&Turn::<()>::Owner));
        for turn in [Turn::Room(()), Turn::Refused, Turn::Ungated, Turn::Quiet, Turn::Capped] {
            assert!(!ahead_makes(&turn), "{turn:?}");
        }
        for held in 0..UPLOAD_KEEP {
            assert_eq!(ahead_room(held), None, "{held}");
        }
        assert_eq!(ahead_room(UPLOAD_KEEP), Some(()));
        assert_eq!(ahead_room(UPLOAD_KEEP + 2), Some(()));
    }

    #[test]
    fn the_maker_ahead_stops_when_enough_are_held_and_makes_when_the_gate_is_open() {
        let (m, cv) = gate_model();
        m.lock().unwrap().held = UPLOAD_KEEP;
        assert_eq!(ahead_turn(&m, &cv), (Turn::Room(()), None));
        assert!(!m.lock().unwrap().flight.making);
        m.lock().unwrap().held = UPLOAD_KEEP - 1;
        assert_eq!(ahead_turn(&m, &cv), (Turn::Owner, None));
        assert!(m.lock().unwrap().flight.making);
    }

    #[test]
    fn the_maker_ahead_waits_for_a_takes_heap_and_then_has_enough() {
        let (m, cv) = gate_model();
        {
            let mut s = m.lock().unwrap();
            s.held = UPLOAD_KEEP - 1;
            s.flight.making = true;
        }
        let (turn, waited) = std::thread::scope(|s| {
            let w = s.spawn(|| ahead_turn(&m, &cv));
            std::thread::sleep(ms(50));
            {
                // The take installs its heap.
                let mut s = m.lock().unwrap();
                s.held += 1;
                s.flight.open();
            }
            cv.notify_all();
            w.join().unwrap()
        });
        assert_eq!(turn, Turn::Room(()));
        assert!(waited.is_some_and(|w| w >= ms(40) && w < ms(HEAP_WAIT_MS)), "{waited:?}");
        assert!(!m.lock().unwrap().flight.making);
    }

    #[test]
    fn a_maker_ahead_that_makes_no_heap_leaves_the_gate_to_the_takes_unrefused() {
        let (m, cv) = gate_model();
        // Alone: the gate open again, a heap counted made, the kind not refused.
        assert_eq!(ahead_turn(&m, &cv).0, Turn::Owner);
        drop(Gate::new(&m, &cv, 0));
        {
            let s = m.lock().unwrap();
            assert!(!s.flight.making && s.flight.made == 1 && !s.flight.refused);
        }
        // With a take waiting: it becomes the maker.
        assert_eq!(ahead_turn(&m, &cv).0, Turn::Owner);
        let gate = Gate::new(&m, &cv, 0);
        let (turn, waited) = std::thread::scope(|s| {
            // A take short of room waits at the gate the maker shut.
            let t = s.spawn(|| wait_turn(&m, &cv, 0, true, |m: &mut Model| (m.room > 0).then(|| m.room -= 1)));
            std::thread::sleep(ms(50));
            // The driver made none: the maker returns and its gate drops.
            drop(gate);
            t.join().unwrap()
        });
        assert_eq!(turn, Turn::Owner);
        assert!(waited.is_some_and(|w| w < ms(HEAP_WAIT_MS)), "{waited:?}");
        let s = m.lock().unwrap();
        assert!(!s.flight.refused && s.flight.made == 2 && s.flight.making);
    }
}

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer: private data of the buffer, a minimal COM object (its first
/// field the table of `IUnknown`'s three methods). Its bytes are counted in
/// `pool` (`crate::hostmem`) while it is taken.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Piece::query, add_ref: Piece::add_ref, release: Piece::release };

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `buffer`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            crate::hostmem::piece_back(piece.pool, piece.kind.place(), piece.len);
            give(piece.kind, piece.heap, piece.at, piece.len);
        }
        left
    }
}

/// A buffer of `size` bytes of `kind` for `pool`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed, except for [`Kind::Copies`], whose pieces are
/// zero when taken (module comment).
#[track_caller]
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    let len = size.max(1).next_multiple_of(STEP);
    if len > most_of(kind) {
        return None;
    }
    let (heap, number, at) = take(device, kind, len)?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = unsafe { device.CreatePlacedResource(&heap, at, &desc, state, None, &mut made) };
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        // Free again, not dirty: nothing was placed there, so nothing wrote it.
        put_back(kind, number, at, len);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?placed.err(),
                size,
                kind = kind as usize,
                "a buffer could not be placed in a heap of ours: committed instead (said once)"
            );
        });
        return None;
    };
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        kind,
        heap: number,
        at,
        len,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // SAFETY: a plain call on a live buffer; the host takes a reference of
    // its own, and releases it when it destroys the buffer.
    if unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) }.is_err() {
        // The piece is given back when `unknown` goes, right here: keep it
        // out of the heap instead, so that nothing else is placed in it
        // while this buffer lives.
        std::mem::forget(unknown);
        COUNT[2].fetch_add(1, Ordering::Relaxed);
    }
    // Counted while taken; a lost piece stays counted, as it stays taken.
    crate::hostmem::piece(pool, kind.place(), len);
    COUNT[0].fetch_add(1, Ordering::Relaxed);
    Some(buffer)
}

/// A piece of a heap of ours with no buffer placed in it: memory that tiles of a reserved
/// resource are mapped to (`crate::sparse`). Counted in its pool (`crate::hostmem`) while it is
/// held, and given back when it is dropped: its holder drops it only once no tile is mapped to
/// it and no submission that may use it is running, so a piece is never another buffer's while
/// the card may reach it through a mapping.
/// A piece that was one buffer's is another's only in a later submission: D3D12 needs no
/// aliasing barrier there ("the synchronization definition of ExecuteCommandLists is equivalent
/// to an aliasing barrier", `CreatePlacedResource`), and a buffer needs no initialization.
pub(crate) struct Tiles {
    heap: ID3D12Heap,
    number: usize,
    at: u64,
    len: u64,
    kind: Kind,
    pool: crate::hostmem::Pool,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Tiles {}
// SAFETY: as above.
unsafe impl Sync for Tiles {}

impl Tiles {
    /// The heap it lies in.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// Its offset in the heap, in bytes (on 64 KiB, a tile's size).
    pub(crate) fn at(&self) -> u64 {
        self.at
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        crate::hostmem::piece_back(self.pool, self.kind.place(), self.len);
        put_back(self.kind, self.number, self.at, self.len);
    }
}

/// A piece of `len` bytes (whole 64 KiB tiles, at most the largest piece a buffer is cut from)
/// of a heap of `kind` for `pool`, with no buffer in it; `None` where it is larger or no heap
/// has room and none can be made.
pub(crate) fn tiles(device: &ID3D12Device, kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Option<Tiles> {
    if len == 0 || !len.is_multiple_of(STEP) || len > MOST {
        return None;
    }
    let kind = fixed_kind(kind, pool, len);
    // A [`Tiles`] is put back free ([`put_back`]): never one of the kind
    // whose free bytes must be zero.
    debug_assert!(kind != Kind::Copies);
    if len > most_of(kind) {
        return None;
    }
    let (heap, number, at) = take(device, kind, len)?;
    crate::hostmem::piece(pool, kind.place(), len);
    Some(Tiles { heap, number, at, len, kind, pool })
}

/// The kind a chunk of `len` bytes for `pool` asked of `kind` is taken from: the card's
/// chunks of ray tracing (the structures' and positions' pool's, `crate::sparse`, which never
/// move) go to heaps of their own of [`FIXED_TILE_HEAP`] (LarpCity #5692, `15e0c686`); the
/// rest as asked.
fn fixed_kind(kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Kind {
    match kind {
        Kind::Card if matches!(pool, crate::hostmem::Pool::RayTracing) && len <= FIXED_TILE_HEAP => {
            Kind::CardTilesFixed
        }
        kind => kind,
    }
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, pieces lost, heaps held, heaps released since the start.
pub(crate) fn counts() -> [u64; 5] {
    let heaps = pools().iter().map(|p| p.heaps.iter().flatten().count() as u64).sum();
    [
        COUNT[0].load(Ordering::Relaxed),
        COUNT[1].load(Ordering::Relaxed),
        COUNT[2].load(Ordering::Relaxed),
        heaps,
        COUNT[3].load(Ordering::Relaxed),
    ]
}

/// For the card's memory summary (`crate::cardmem`): the heaps of `kind`
/// held, their bytes, and the bytes free, dirty and filling in them.
pub(crate) fn kind_bytes(kind: Kind) -> (u64, u64, u64, u64, u64) {
    let pools = pools();
    pools[kind as usize].heaps.iter().flatten().fold((0, 0, 0, 0, 0), |(n, size, free, dirty, filling), h| {
        let r = &h.runs;
        (n + 1, size + r.size, free + r.free_bytes, dirty + r.dirty_bytes, filling + r.filling_bytes)
    })
}
