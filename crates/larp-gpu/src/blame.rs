//! Where a long translation of a recording spends its time: per thread,
//! the rare steps that can take milliseconds, timed where they happen and
//! said on the "thin list: a long translation" line (`crate::list::thin`).
//! Nothing here changes what the layer does, and nothing is said per frame.
//!
//! Each step is a [`Step`]: microseconds and a count, cleared when a
//! recording's translation begins ([`begin`]) and taken when it ends
//! ([`end`]). Only rare paths are timed (a heap pass, a copy or a buffer
//! made, a pipeline waited for, a lock found held): never a draw, a slot or
//! a call on the normal path. A thread that is not translating keeps adding
//! to its record; nothing reads it until its next translation clears it.
//!
//! Steps nest: a heap pass makes copies, a copy makes a buffer, a buffer
//! takes a piece of a heap of ours, which may wait at the heap gate and make
//! a heap. Each step's time is inclusive of what nests in it, and a step
//! nested in one of its own kind (a buffer made inside a buffer's making) is
//! counted once, by the outer. [`Blame::top_us`] sums only the outermost
//! steps, so `rest` (the translation less that) is time no step took:
//!
//! - `heap_wait` (the whole pass's lock) and `heap_pass` never nest in each
//!   other; `copy`, `buffer`, `gate`, `heap_made`, `table_lock` and
//!   `made_lock` happen inside `heap_pass` as well as outside it;
//! - `copy` holds `buffer` (the copy's own buffer, its first upload's
//!   memory), `gate` and `heap_made` (pieces of heaps of ours);
//! - `budget` holds `buffer`; `buffer` holds `gate` and `heap_made`;
//! - `texture` (a title texture's host copy made) may hold `buffer`, `gate`
//!   and `heap_made`;
//! - `pso_made` and `pso_wait` hold nothing of the others as far as read.

use std::cell::Cell;
use std::time::{Duration, Instant};

/// A step timed ([`time`], [`add`]): an index into [`Blame`].
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Step {
    /// The heap buffer-view pass's lock (`crate::draw` `heap_buffers`'
    /// `WHOLE_PASS`), waited for whether or not this thread then runs it.
    HeapWait,
    /// The heap buffer-view pass run on this thread.
    HeapPass,
    /// A host copy of title memory made (`crate::shadow`: a buffer's,
    /// a buffer object's, the fed heap's, a loose window's; with the upload
    /// memory of its first upload).
    Copy,
    /// A host buffer made (`Host::upload_buffer`, `shared_buffer`,
    /// `uav_buffer`, `card_mapped_buffer_as`, `object_buffer`): placed in a
    /// heap of ours or committed.
    Buffer,
    /// A list's indirect-work budget made at its first use (`HostList::budget`).
    Budget,
    /// The wait at a heap kind's gate (`crate::heaps` `take`).
    Gate,
    /// A heap made by the driver (`CreateHeap`).
    HeapMade,
    /// A pipeline made on this thread because a draw or dispatch needed it.
    PsoMade,
    /// A wait for a pipeline another thread makes.
    PsoWait,
    /// The descriptor slots' `made` lock, when it was held by another.
    MadeLock,
    /// The table of title buffers' lock (`crate::shadow`), when held by
    /// another.
    TableLock,
    /// A title texture's host copy made (`crate::resource` `hosted`),
    /// with the wait for its texture's making lock.
    Texture,
}

const STEPS: usize = 12;

/// One thread's record.
struct Blame {
    us: [Cell<u64>; STEPS],
    count: [Cell<u64>; STEPS],
    /// The outermost steps' microseconds: what `rest` leaves out.
    top_us: Cell<u64>,
    /// The steps under way on this thread, a bit each.
    open: Cell<u32>,
}

thread_local! {
    static BLAME: Blame = const {
        Blame {
            us: [const { Cell::new(0) }; STEPS],
            count: [const { Cell::new(0) }; STEPS],
            top_us: Cell::new(0),
            open: Cell::new(0),
        }
    };
}

/// A step under way ([`time`]): added when dropped. Dropped in the reverse
/// of the order made (each is a scope's), so `open` goes back as it was.
pub(crate) struct Timed {
    step: Step,
    /// The steps under way when this one began.
    open: u32,
    started: Instant,
}

impl Drop for Timed {
    fn drop(&mut self) {
        let _ = BLAME.try_with(|b| {
            b.open.set(self.open);
            note(b, self.step, self.open, self.started.elapsed());
        });
    }
}

/// `took` of `step`, begun with the steps `open` under way: to the step
/// unless one of its kind holds it, to the top unless any step does.
fn note(b: &Blame, step: Step, open: u32, took: Duration) {
    let us = took.as_micros() as u64;
    if open & (1 << step as usize) == 0 {
        let i = step as usize;
        b.us[i].set(b.us[i].get() + us);
        b.count[i].set(b.count[i].get() + 1);
    }
    if open == 0 {
        b.top_us.set(b.top_us.get() + us);
    }
}

/// Times `step` from now until the result is dropped.
pub(crate) fn time(step: Step) -> Timed {
    let open = BLAME
        .try_with(|b| {
            let open = b.open.get();
            b.open.set(open | 1 << step as usize);
            open
        })
        .unwrap_or(0);
    Timed { step, open, started: Instant::now() }
}

/// Times `step` around `f`.
pub(crate) fn timed<T>(step: Step, f: impl FnOnce() -> T) -> T {
    let _timed = time(step);
    f()
}

/// Adds `took`, measured by the caller, to `step`: for a step with nothing
/// timed inside it.
pub(crate) fn add(step: Step, took: Duration) {
    let _ = BLAME.try_with(|b| note(b, step, b.open.get(), took));
}

/// What a translation's record replaced ([`begin`]).
pub(crate) struct Outer {
    us: [u64; STEPS],
    count: [u64; STEPS],
    top_us: u64,
    open: u32,
}

/// A recording's translation begins: the record cleared, what it held kept
/// for [`end`] (a translation inside another's step adds to it).
pub(crate) fn begin() -> Outer {
    BLAME.with(|b| Outer {
        us: std::array::from_fn(|i| b.us[i].replace(0)),
        count: std::array::from_fn(|i| b.count[i].replace(0)),
        top_us: b.top_us.replace(0),
        open: b.open.replace(0),
    })
}

/// What one translation's steps took ([`end`]).
pub(crate) struct Said {
    us: [u64; STEPS],
    count: [u64; STEPS],
    top_us: u64,
}

/// A recording's translation ends: its record, and the outer one put back
/// with this one added.
pub(crate) fn end(outer: Outer) -> Said {
    BLAME.with(|b| {
        let said = Said {
            us: std::array::from_fn(|i| b.us[i].get()),
            count: std::array::from_fn(|i| b.count[i].get()),
            top_us: b.top_us.get(),
        };
        for i in 0..STEPS {
            b.us[i].set(outer.us[i] + said.us[i]);
            b.count[i].set(outer.count[i] + said.count[i]);
        }
        b.top_us.set(outer.top_us + said.top_us);
        b.open.set(outer.open);
        said
    })
}

impl Said {
    /// The milliseconds of `step`.
    pub(crate) fn ms(&self, step: Step) -> f64 {
        self.us[step as usize] as f64 / 1e3
    }

    /// How many times `step` happened (counted by the outermost of its kind).
    pub(crate) fn n(&self, step: Step) -> u64 {
        self.count[step as usize]
    }

    /// The milliseconds of `elapsed` that no outermost step took.
    pub(crate) fn rest_ms(&self, elapsed: Duration) -> f64 {
        (elapsed.as_micros() as u64).saturating_sub(self.top_us) as f64 / 1e3
    }
}
