//! Frame pacing: the title sets a frame interval and waits for each frame
//! to begin. Ours is a clock started by the first interval set, ticking
//! once per interval; the token is the frame number. Each event kind
//! (origin, vblank, flip) happens once per tick, so two waits for the same
//! kind never end on the same tick: the title polls the origin
//! with "token on time-out" (starting its next frame at once) and is paced
//! by a blocking wait for the flip before each present.
//!
//! shortcut: event offsets are ignored (every event is at the tick); tie
//! the clock to presentation if a title paces by them.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
/// Make the frame's token even if the wait times out (the title starts the
/// frame early).
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);
/// Final spin-wait margin before a frame-wait deadline (`1.5 ms`), absorbing
/// Windows `sleep()` timer overshoot (~0.5–1.5 ms) for smooth 30/40/60 FPS cap
/// frame pacing.
const SPIN_MARGIN: Duration = Duration::from_micros(1500);

/// Splits a wait duration into `(coarse_sleep, spin_tail)`: sleeps up to
/// [`SPIN_MARGIN`] before the deadline and spins the remaining tail.
fn sleep_spin_split(wait: Duration) -> (Duration, Duration) {
    if wait.is_zero() {
        return (Duration::ZERO, Duration::ZERO);
    }
    if wait > SPIN_MARGIN {
        (wait - SPIN_MARGIN, SPIN_MARGIN)
    } else {
        (Duration::ZERO, wait)
    }
}

/// Hybrid sleep + `SPIN_MARGIN` spin tail wait; returns immediately when
/// `wait` is zero.
fn sleep_then_spin(wait: Duration) {
    if wait.is_zero() {
        return;
    }
    let Some(deadline) = Instant::now().checked_add(wait) else {
        return;
    };
    let (coarse, _) = sleep_spin_split(wait);
    if !coarse.is_zero() {
        std::thread::sleep(coarse);
    }
    while Instant::now() < deadline {
        std::hint::spin_loop();
    }
}

struct Clock {
    start: Instant,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);
static FRAME: AtomicU64 = AtomicU64::new(0);
/// Live `frame_rate` override from F10 (`larp_hle::settings::asking`, issue #219):
/// `(interval_us, until_frame)`. When the title commits a live `frame_rate` change,
/// its `frame_settings_apply_display_q` reads the previous value and calls
/// `SetFrameIntervalX` with the stale interval right before committing the new
/// block. Applying the new interval immediately and correcting any stale
/// `SetFrameIntervalX` during that commit window eliminates the 1-change lag.
static LIVE_OVERRIDE_US: AtomicU64 = AtomicU64::new(0);
static LIVE_OVERRIDE_UNTIL: AtomicU64 = AtomicU64::new(0);

/// The initial title setting may never reach SetFrameIntervalX. An opt-in
/// clock floor also applies to the first frame, before the title asks.
const PACE_ENV: &str = "VODKA_BASE_PACE_FPS";
const PACE_FPS_RANGE: std::ops::RangeInclusive<u32> = 10..=240;
static TITLE_US: AtomicU64 = AtomicU64::new(16_667);

/// A frame rate's interval in microseconds, to the nearest.
fn fps_us(fps: u32) -> u64 {
    (1_000_000u64 + u64::from(fps) / 2) / u64::from(fps)
}

/// [`PACE_ENV`]'s value as frames a second, if it turns base pacing on.
fn parse_pace_fps(value: Option<&str>) -> Option<u32> {
    value?.trim().parse::<u32>().ok().filter(|f| PACE_FPS_RANGE.contains(f))
}

fn base_pace() -> Option<&'static AtomicU64> {
    static PACE: OnceLock<Option<AtomicU64>> = OnceLock::new();
    PACE.get_or_init(|| {
        let value = std::env::var(PACE_ENV).ok()?;
        let Some(fps) = parse_pace_fps(Some(&value)) else {
            tracing::warn!(value, "ignoring invalid {PACE_ENV}, expected 10 to 240 fps");
            return None;
        };
        tracing::info!(fps, interval_us = fps_us(fps), "frame interval: base pacing on");
        Some(AtomicU64::new(fps_us(fps)))
    }).as_ref()
}

fn pace_us() -> u64 {
    base_pace().map_or(0, |pace| pace.load(Ordering::Relaxed))
}

/// `interval` held to at least `floor_us` (0: unchanged).
fn paced(interval: Duration, floor_us: u64) -> Duration {
    interval.max(Duration::from_micros(floor_us))
}

/// Applies a live `frame_rate` cap from the layer's F10 settings menu immediately
/// and shields the clock against the title's stale `SetFrameIntervalX` calls
/// emitted during the same settings commit (#219).
pub fn apply_live_fps(fps: Option<u32>) {
    let fps = fps.filter(|&f| f > 0);
    if let Some(pace) = base_pace() {
        pace.store(fps.map_or(0, fps_us), Ordering::Relaxed);
        if fps.is_none() {
            set_clock_interval(Duration::from_micros(TITLE_US.load(Ordering::Relaxed)));
        }
    }
    let Some(fps) = fps else {
        LIVE_OVERRIDE_US.store(0, Ordering::Relaxed);
        LIVE_OVERRIDE_UNTIL.store(0, Ordering::Relaxed);
        return;
    };
    let us = fps_us(fps);
    let until = FRAME.load(Ordering::Relaxed).saturating_add(4);
    LIVE_OVERRIDE_US.store(us, Ordering::Relaxed);
    LIVE_OVERRIDE_UNTIL.store(until, Ordering::Release);
    let interval = Duration::from_micros(us);
    tracing::info!(fps, ?interval, "frame interval: applied live frame_rate setting");
    set_clock_interval(interval);
}

fn set_clock_interval(interval: Duration) {
    // A new interval starts from now, after the last tick handed out.
    let first = LAST
        .iter()
        .map(|t| t.load(Ordering::Relaxed))
        .max()
        .unwrap_or(0);
    *clock() = Some(Clock {
        start: Instant::now(),
        interval,
        first,
    });
}

fn effective_interval_us(asked_us: u32) -> Duration {
    let override_us = LIVE_OVERRIDE_US.load(Ordering::Relaxed);
    if override_us != 0 && FRAME.load(Ordering::Relaxed) <= LIVE_OVERRIDE_UNTIL.load(Ordering::Acquire) {
        return Duration::from_micros(override_us);
    }
    if override_us != 0 {
        LIVE_OVERRIDE_US.store(0, Ordering::Relaxed);
    }
    match asked_us {
        0 => SIXTIETH,
        us => Duration::from_micros(u64::from(us)),
    }
}

fn clock() -> std::sync::MutexGuard<'static, Option<Clock>> {
    CLOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method: a frame every `length` microseconds. The period is how
/// many intervals a frame may take to reach the display (pipeline depth),
/// not part of the rate.
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    TITLE_US.store(if length == 0 { 16_667 } else { u64::from(length) }, Ordering::Relaxed);
    let interval = paced(effective_interval_us(length), pace_us());
    tracing::info!(?interval, asked_us = length, "frame interval: asked by the title");
    set_clock_interval(interval);
    S_OK
}

/// Device method: events are scheduled at every tick.
pub(crate) extern "system" fn schedule(
    _: This,
    _kind: u32,
    _offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    S_OK
}

/// Frames begun so far (frame waits that ended).
pub fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

/// Per event kind (origin, vblank, flip and later kinds): the last tick a
/// wait for it ended on.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn last(kind: u32) -> &'static AtomicU64 {
    &LAST[(kind as usize).min(LAST.len() - 1)]
}

/// Resolve the wait and any clock restart together so a concurrent
/// interval change cannot be overwritten by a late frame.
fn next_tick(kind: u32, limit: Duration) -> (u64, Duration, bool) {
    let floor_us = pace_us();
    let mut clock = clock();
    let c = clock.get_or_insert_with(|| Clock {
        start: Instant::now(),
        interval: paced(SIXTIETH, floor_us),
        first: 0,
    });
    let last_tick = last(kind).load(Ordering::Relaxed);
    let now = Instant::now();
    let (tick, wait) = tick_after(c.first, (now - c.start).as_nanos(), c.interval.as_nanos(), last_tick);
    let poll = limit < c.interval;
    let Some(passed) = passed_tick(tick, wait, limit, last_tick) else {
        return (tick, wait, poll);
    };
    // The title polls origin for a token. Only a late blocking wait
    // can restart the schedule, once per tick across all event kinds.
    if restart(floor_us, kind, poll, passed, c.first) {
        c.start = now;
        c.first = passed;
    }
    (passed, Duration::ZERO, poll)
}

fn restart(floor_us: u64, kind: u32, poll: bool, passed: u64, first: u64) -> bool {
    floor_us != 0 && kind != ORIGIN && !poll && passed > first
}

/// Next absolute tick, strictly after the one already delivered for this event.
fn tick_after(first: u64, elapsed_ns: u128, interval_ns: u128, last: u64) -> (u64, Duration) {
    let interval = interval_ns.max(1);
    let tick = (first + (elapsed_ns / interval + 1) as u64).max(last + 1);
    let at = u128::from(tick - first) * interval;
    (
        tick,
        Duration::from_nanos(at.saturating_sub(elapsed_ns) as u64),
    )
}

/// For a blocking wait (its time-out reaches `wait`) whose next tick is
/// `tick`: the tick that passed since the last wait for the event ended on
/// `last` (a frame took longer than a tick), which the wait ends on at once.
/// `None` for polls and for waits on time.
fn passed_tick(tick: u64, wait: Duration, limit: Duration, last: u64) -> Option<u64> {
    (limit >= wait && tick > last + 1).then(|| tick - 1)
}

/// Device method: blocks until the next tick (or the time-out); an origin
/// wait then hands out the new frame's token. Other events keep the token
/// the title passes. Ticks are absolute (start plus whole intervals), so
/// lateness never accumulates.
pub(crate) extern "system" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    larp_tracy::title_thread_name("title: waits for frame events");
    let _zones = crate::submitzones::enter(crate::submitzones::Place::FrameWait);
    let origin = kind == ORIGIN;
    let limit = Duration::from_millis(u64::from(timeout_ms));
    let (tick, wait, poll) = next_tick(kind, limit);
    let _timed = crate::framewaits::call(if poll {
        crate::framewaits::Call::EventPoll
    } else {
        crate::framewaits::Call::EventWait
    });
    let wait_us = wait.min(limit).as_micros() as u64;
    crate::framewaits::slept(wait_us);
    crate::host::note_hitch_us(crate::host::HITCH_FRAME_WAIT, wait_us);
    let hr = if wait > limit {
        sleep_then_spin(limit);
        TIMEOUT
    } else {
        sleep_then_spin(wait);
        last(kind).fetch_max(tick, Ordering::Relaxed);
        S_OK
    };
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::PaceWaits, 1);
        add(C::PaceUs, wait.min(limit).as_micros() as u64);
    }
    // A frame begun on a time-out takes no tick: its flip still does.
    if origin && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0) {
        // Tokens count frames (consecutive), not ticks.
        let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
        // The title's frame as it begins one: the origin event's new token.
        larp_tracy::frame_mark_named!("title frame (origin event)");
        crate::host::tick();
        crate::cardmem::pressure_tick(frame);
        crate::stall::start();
        crate::reflex::submit_begin();
        if !token.is_null() {
            // SAFETY: checked non-null; the title passes its token.
            unsafe { token.write(frame) };
        }
    }
    #[cfg(feature = "diagnostics")]
    tracing::trace!(
        kind,
        timeout_ms,
        flags,
        hr,
        tick,
        wait_us = wait.as_micros() as u64,
        frame = current(),
        "frame wait: returned"
    );
    hr
}

/// Device method: no statistics are kept, so none are returned.
pub(crate) extern "system" fn statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sleep_spin_split_keeps_zero_overhead_and_caps_spin_tail_at_1500us() {
        assert_eq!(sleep_spin_split(Duration::ZERO), (Duration::ZERO, Duration::ZERO));
        assert_eq!(
            sleep_spin_split(Duration::from_micros(500)),
            (Duration::ZERO, Duration::from_micros(500))
        );
        assert_eq!(
            sleep_spin_split(Duration::from_micros(1500)),
            (Duration::ZERO, Duration::from_micros(1500))
        );
        assert_eq!(
            sleep_spin_split(Duration::from_micros(1501)),
            (Duration::from_micros(1), Duration::from_micros(1500))
        );
        assert_eq!(
            sleep_spin_split(SIXTIETH),
            (Duration::from_micros(16_667 - 1500), Duration::from_micros(1500))
        );

        let t0 = Instant::now();
        sleep_then_spin(Duration::ZERO);
        assert!(t0.elapsed() < Duration::from_millis(5));

        sleep_then_spin(Duration::MAX);
    }

    #[test]
    fn live_fps_override_absorbs_stale_title_set_interval_during_commit() {
        let saved_frame = FRAME.load(Ordering::Relaxed);
        FRAME.store(100, Ordering::Relaxed);

        // Live 30 -> 60 change: stale 33.333ms from the title during commit is overridden to 16.667ms.
        apply_live_fps(Some(60));
        assert_eq!(effective_interval_us(33_333), Duration::from_micros(16_667));
        // Live 60 -> 30 change: stale 16.667ms is overridden to 33.333ms.
        apply_live_fps(Some(30));
        assert_eq!(effective_interval_us(16_667), Duration::from_micros(33_333));
        // Once the commit window passes, the title's own SetFrameIntervalX takes effect normally.
        FRAME.store(105, Ordering::Relaxed);
        assert_eq!(effective_interval_us(25_000), Duration::from_micros(25_000));

        apply_live_fps(None);
        FRAME.store(saved_frame, Ordering::Relaxed);
    }

    #[test]
    fn base_pace_reads_whole_frame_rates_in_range_only() {
        assert_eq!(parse_pace_fps(None), None);
        assert_eq!(parse_pace_fps(Some("")), None);
        assert_eq!(parse_pace_fps(Some("abc")), None);
        assert_eq!(parse_pace_fps(Some("40.5")), None);
        assert_eq!(parse_pace_fps(Some("-40")), None);
        assert_eq!(parse_pace_fps(Some("0")), None);
        assert_eq!(parse_pace_fps(Some("9")), None);
        assert_eq!(parse_pace_fps(Some("241")), None);
        assert_eq!(parse_pace_fps(Some("10")), Some(10));
        assert_eq!(parse_pace_fps(Some(" 40\r\n")), Some(40));
        assert_eq!(parse_pace_fps(Some("240")), Some(240));
        assert_eq!(fps_us(40), 25_000);
        assert_eq!(fps_us(60), 16_667);
        assert_eq!(fps_us(30), 33_333);
    }

    #[test]
    fn base_pace_is_a_floor_and_off_leaves_the_interval_alone() {
        let forty = Duration::from_micros(25_000);
        // Off (0): the title's interval as it is.
        assert_eq!(paced(SIXTIETH, 0), SIXTIETH);
        assert_eq!(paced(Duration::from_micros(33_333), 0), Duration::from_micros(33_333));
        // On: a shorter interval is raised, a longer one (a lower cap) kept.
        assert_eq!(paced(SIXTIETH, 25_000), forty);
        assert_eq!(paced(Duration::from_micros(33_333), 25_000), Duration::from_micros(33_333));
    }

    #[test]
    fn only_late_blocking_non_origin_events_restart_a_paced_clock() {
        assert!(restart(25_000, 2, false, 11, 10));
        assert!(!restart(25_000, ORIGIN, false, 11, 10));
        assert!(!restart(25_000, 2, true, 11, 10));
        assert!(!restart(25_000, 2, false, 11, 11));
        assert!(!restart(0, 2, false, 11, 10));
    }

    #[test]
    fn tick_arithmetic_and_the_passed_tick_rule() {
        let iv = 25_000_000u128;
        // On a fresh clock the next tick is a whole interval away.
        assert_eq!(tick_after(7, 0, iv, 0), (8, Duration::from_millis(25)));
        // Part way through a tick: the rest of it.
        assert_eq!(tick_after(7, 10_000_000, iv, 7), (8, Duration::from_millis(15)));
        // A wait already ended on tick 8: never the same tick again.
        assert_eq!(tick_after(7, 10_000_000, iv, 8), (9, Duration::from_millis(40)));
        let forever = Duration::from_secs(1);
        // On time: no passed tick.
        assert_eq!(passed_tick(8, Duration::from_millis(15), forever, 7), None);
        // A tick passed since the last wait: end at once on it.
        assert_eq!(passed_tick(10, Duration::from_millis(5), forever, 7), Some(9));
        // A poll (time-out short of the wait) is answered as before.
        assert_eq!(passed_tick(10, Duration::from_millis(5), Duration::from_millis(1), 7), None);
    }

    /// The flip wait before each present, in nanoseconds, by the rules of
    /// [`wait`]: present times for frames that take `work_ms` each.
    fn presents(work_ms: &[u64], interval_ms: u64, base_pacing: bool) -> Vec<u64> {
        let ms = 1_000_000u128;
        let interval = u128::from(interval_ms) * ms;
        let limit = Duration::from_secs(1);
        let (mut start, mut first, mut last, mut now) = (0u128, 0u64, 0u64, 0u128);
        let mut out = Vec::new();
        for &work in work_ms {
            now += u128::from(work) * ms;
            let (mut tick, mut wait) = tick_after(first, now - start, interval, last);
            if let Some(passed) = passed_tick(tick, wait, limit, last) {
                tick = passed;
                wait = Duration::ZERO;
                if restart(if base_pacing { interval_ms * 1000 } else { 0 }, 2, false, passed, first) {
                    start = now;
                    first = passed.max(last);
                }
            }
            // One wait a frame, never longer than an interval.
            assert!(wait.as_nanos() <= interval);
            now += wait.as_nanos();
            last = last.max(tick);
            out.push((now / ms) as u64);
        }
        out
    }

    fn intervals(at: &[u64]) -> Vec<u64> {
        std::iter::once(at[0]).chain(at.windows(2).map(|w| w[1] - w[0])).collect()
    }

    #[test]
    fn base_pacing_gives_whole_intervals_after_a_missed_tick_and_never_drifts() {
        // A 60 ms hitch and a 27 ms frame among 10 ms frames, at 40 fps.
        let work = [10, 10, 10, 60, 10, 10, 27, 10, 10];
        // Default: after a late frame the next present comes on the old
        // grid (15 ms and 23 ms catch-up frames); unchanged.
        let default = presents(&work, 25, false);
        assert_eq!(intervals(&default), [25, 25, 25, 60, 15, 25, 27, 23, 25]);
        // Base pacing: every frame takes max(interval, its work): no short
        // frame after a hitch, no wait added to a late one.
        let paced = presents(&work, 25, true);
        let want: Vec<u64> = work.iter().map(|&w| w.max(25)).collect();
        assert_eq!(intervals(&paced), want);
        // Frames on time stay on exact whole intervals: no drift over a run.
        let steady = presents(&[10; 400], 25, true);
        assert_eq!(steady.last(), Some(&(400 * 25)));
        assert!(intervals(&steady).iter().all(|&i| i == 25));
    }

    #[test]
    fn base_pacing_does_not_slow_frames_slower_than_the_pace() {
        // Frames that take longer than the interval present as soon as
        // they are done, as by default: the pace never adds to them.
        let work = [30, 31, 45, 33, 26];
        assert_eq!(intervals(&presents(&work, 25, true)), work);
        assert_eq!(intervals(&presents(&work, 25, false)), work);
    }
}
