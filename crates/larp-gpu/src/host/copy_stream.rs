//! Bypass the copy-span planner when uploads are already disjoint.

use super::{CopySpan, copy_spans};

pub(super) struct Upload {
    pub(super) to: usize,
    pub(super) from: usize,
    pub(super) at: u64,
    pub(super) offset: u64,
    pub(super) len: u64,
    pub(super) class: usize,
}

pub(super) enum Plan {
    Direct(usize),
    Spans(Vec<CopySpan>),
}

/// The common case is grouped by destination, with increasing offsets.
fn linear(n: usize, upload: &impl Fn(usize) -> Upload) -> bool {
    let mut previous = None;
    for index in 0..n {
        let c = upload(index);
        let Some(end) = c.at.checked_add(c.len) else { return false };
        if c.len == 0 || previous.is_some_and(|(to, end)| c.to < to || (c.to == to && c.at < end)) {
            return false;
        }
        previous = Some((c.to, end));
    }
    true
}

/// Also accept interleaved uploads when each destination is ordered on its
/// own. Keep the number of comparisons per upload bounded.
fn interleaved(n: usize, upload: &impl Fn(usize) -> Upload) -> bool {
    let mut ends = [(0usize, 0u64); 8];
    let mut used = 0;
    for index in 0..n {
        let c = upload(index);
        let Some(end) = c.at.checked_add(c.len) else { return false };
        if c.len == 0 {
            return false;
        }
        if let Some((_, last)) = ends[..used].iter_mut().find(|(to, _)| *to == c.to) {
            if c.at < *last {
                return false;
            }
            *last = end;
        } else {
            if used == ends.len() {
                return false;
            }
            ends[used] = (c.to, end);
            used += 1;
        }
    }
    true
}

pub(super) fn prepare(n: usize, upload: impl Fn(usize) -> Upload) -> Plan {
    if linear(n, &upload) || (n >= 16 && interleaved(n, &upload)) {
        Plan::Direct(n)
    } else {
        Plan::Spans(copy_spans((0..n).map(|i| {
            let c = upload(i);
            (c.to, c.at, c.len)
        })))
    }
}

impl Plan {
    pub(super) fn is_empty(&self) -> bool {
        match self {
            Self::Direct(n) => *n == 0,
            Self::Spans(spans) => spans.is_empty(),
        }
    }

    /// Emit (upload index, destination offset, source offset, length).
    pub(super) fn emit(
        &self,
        upload: impl Fn(usize) -> Upload,
        copy: impl FnMut(usize, u64, u64, u64),
    ) {
        match self {
            Self::Direct(n) => emit(
                (0..*n).map(|i| (i, upload(i))),
                copy,
            ),
            Self::Spans(spans) => emit(
                spans.iter().map(|span| {
                    let mut c = upload(span.copy);
                    c.offset += span.from - c.at;
                    c.at = span.from;
                    c.len = span.to - span.from;
                    (span.copy, c)
                }),
                copy,
            ),
        }
    }
}

fn emit(
    mut uploads: impl Iterator<Item = (usize, Upload)>,
    mut copy: impl FnMut(usize, u64, u64, u64),
) {
    let Some((mut first, mut current)) = uploads.next() else { return };
    for (index, next) in uploads {
        if (current.to, current.from, current.class) == (next.to, next.from, next.class)
            && current.at.checked_add(current.len) == Some(next.at)
            && current.offset.checked_add(current.len) == Some(next.offset)
            && let Some(length) = current.len.checked_add(next.len)
        {
            current.len = length;
        } else {
            copy(first, current.at, current.offset, current.len);
            first = index;
            current = next;
        }
    }
    copy(first, current.at, current.offset, current.len);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_uploads_fold_only_matching_adjacent_ranges() {
        let info = |index| Upload {
            to: 0,
            from: 1,
            at: (index * 4) as u64,
            offset: (index * 4) as u64,
            len: 4,
            class: usize::from(index == 2),
        };
        let plan = prepare(3, info);
        assert!(matches!(plan, Plan::Direct(3)));
        let mut sent = Vec::new();
        plan.emit(info, |index, at, offset, len| sent.push((index, at, offset, len)));
        assert_eq!(sent, [(0, 0, 0, 8), (2, 8, 8, 4)]);
    }

    #[test]
    fn interleaved_uploads_need_disjoint_preordered_destinations() {
        let info = |index: usize| Upload {
            to: index % 2,
            from: 2,
            at: (index / 2 * 4) as u64,
            offset: (index * 4) as u64,
            len: 4,
            class: 0,
        };
        assert!(matches!(prepare(16, info), Plan::Direct(16)));
        let overlapping = |index| {
            let mut c = info(index);
            if index == 14 {
                c.at -= 2;
            }
            c
        };
        let plan = prepare(16, overlapping);
        assert!(matches!(plan, Plan::Spans(_)));
        let mut sent = Vec::new();
        plan.emit(overlapping, |index, at, offset, len| {
            if index == 12 || index == 14 {
                sent.push((index, at, offset, len));
            }
        });
        assert_eq!(sent, [(12, 24, 48, 2), (14, 26, 56, 4)]);
    }

    /// Unzeroed buffer objects' copies (`crate::shadow`'s `OwnedSend::zeros`):
    /// each send's title bytes then zeros over the rest of the same buffer, a
    /// send with no title bytes (no upload memory) and a later close's upload
    /// over it. Every byte ends as the uploads applied in order leave it, and
    /// no copy of no bytes is emitted.
    #[test]
    fn title_bytes_then_zeros_land_in_order() {
        const WIDTH: u64 = 16;
        const STAGING: usize = 100;
        const ZEROS: usize = 200;
        // (destination, source, at, source offset, len)
        let uploads = [
            (0, STAGING, 0, 0, 5),
            (0, ZEROS, 5, 0, WIDTH - 5),
            (1, STAGING, 0, 5, 0),
            (1, ZEROS, 0, 0, WIDTH),
            (2, STAGING, 0, 5, WIDTH),
            (1, STAGING, 0, 21, 7),
        ];
        let info = |index: usize| {
            let (to, from, at, offset, len) = uploads[index];
            Upload { to, from, at, offset, len, class: 1 }
        };
        let mut expected = [[None; WIDTH as usize]; 3];
        for &(to, from, at, offset, len) in &uploads {
            for i in 0..len {
                expected[to][(at + i) as usize] = Some((from, offset + i));
            }
        }
        let plan = prepare(uploads.len(), info);
        let mut actual = [[None; WIDTH as usize]; 3];
        plan.emit(info, |index, at, offset, len| {
            assert_ne!(len, 0);
            let (to, from, ..) = uploads[index];
            for i in 0..len {
                actual[to][(at + i) as usize] = Some((from, offset + i));
            }
        });
        assert_eq!(actual, expected);
        assert!(actual.iter().flatten().all(Option::is_some));
    }
}
