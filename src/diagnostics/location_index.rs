//! Compact random-access checkpoints for a source file's byte coordinates.

use super::{Location, LocationTracker};
use std::collections::TryReserveError;

const STRIDE: usize = 4 * 1024;
const ORIGIN: Location = Location { line: 1, column: 1 };

/// Stores at most one position per 4 KiB of source bytes, excluding the
/// implicit origin. Short sources need no allocation. A query scans at most
/// one stride plus a UTF-8 character, even if the source has a very long line.
#[derive(Debug, Clone)]
pub(crate) struct LocationIndex {
    // Each checkpoint is at or immediately after its stride boundary.
    checkpoints: Vec<(usize, Location)>,
}

impl LocationIndex {
    pub(crate) fn new(source: &str) -> Result<Self, TryReserveError> {
        let count = source.len() / STRIDE;
        let mut checkpoints = Vec::new();
        checkpoints.try_reserve_exact(count)?;
        let mut tracker = LocationTracker::new(source);
        for index in 1..=count {
            let mut offset = index * STRIDE;
            while !source.is_char_boundary(offset) {
                offset += 1;
            }
            checkpoints.push((offset, tracker.at(offset)));
        }
        Ok(Self { checkpoints })
    }

    pub(super) fn should_seek(&self, current: usize, next: usize) -> bool {
        next < current || (!self.checkpoints.is_empty() && next - current >= STRIDE)
    }

    pub(super) fn anchor(&self, offset: usize) -> (usize, Location) {
        self.checkpoints
            .partition_point(|&(byte, _)| byte <= offset)
            .checked_sub(1)
            .map_or((0, ORIGIN), |index| self.checkpoints[index])
    }

    /// The caller must supply this index's original source and a UTF-8 boundary.
    pub(crate) fn at(&self, source: &str, offset: usize) -> Location {
        let (start, position) = self.anchor(offset);
        super::advance(position, &source[start..offset])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnostics::location;

    #[test]
    fn checkpoints_round_forward_from_utf8_continuations_and_cover_eof() {
        for text in [
            "x".repeat(STRIDE * 3),
            format!(
                "{}🪷\r\n{}न\r\nlast",
                "a".repeat(STRIDE - 2),
                "b".repeat(STRIDE - 2)
            ),
            "\r\n".repeat(STRIDE + 5),
            String::new(),
            "one\rtwo\n".to_string(),
        ] {
            let index = LocationIndex::new(&text).unwrap();
            assert_eq!(index.checkpoints.len(), text.len() / STRIDE);
            for &(offset, position) in &index.checkpoints {
                assert!(text.is_char_boundary(offset));
                assert_eq!(position, location(&text, offset));
            }
            // Nonmonotonic queries around both sides of every stride boundary.
            for center in (0..=text.len() / STRIDE).rev().map(|i| i * STRIDE) {
                for offset in center.saturating_sub(6)..=(center + 6).min(text.len()) {
                    if text.is_char_boundary(offset) {
                        assert_eq!(index.at(&text, offset), location(&text, offset));
                    }
                }
            }
            assert_eq!(index.at(&text, text.len()), location(&text, text.len()));
        }
    }

    #[test]
    fn indexed_tracker_mixes_ordered_overlaps_backward_requests_and_long_jumps() {
        use crate::diagnostics::Span;
        let text = format!(
            "{}🪷\r\n{}न\r\n{}\n",
            "a".repeat(STRIDE - 2),
            "😀λλ\r".repeat(STRIDE),
            "z".repeat(STRIDE * 3)
        );
        let index = LocationIndex::new(&text).unwrap();
        let mut tracker = LocationTracker::with_index(&text, &index);
        // Out-of-range and scalar-continuation points clamp identically to
        // the existing public converter. Spans deliberately overlap.
        let points = [
            (0, STRIDE + 7),
            (3, STRIDE + 33),
            (STRIDE - 1, STRIDE - 1),
            (STRIDE + 1, STRIDE * 2 - 3),
            (1, STRIDE * 4),
            (text.len() - 1, text.len() + 1),
            (STRIDE * 2 - 1, STRIDE * 3 + 1),
            (text.len() + 8, text.len() + 8),
        ];
        for (start, end) in points {
            let expected = (location(&text, start), location(&text, end));
            assert_eq!(tracker.span_positions(Span::new(start, end)), expected);
            assert_eq!(tracker.at(start), expected.0);
        }
    }

    #[test]
    fn fast_source_continuation_counts_preserve_scalar_and_lf_rules() {
        for prefix in [
            "ascii".repeat(200),
            "a語é😀".repeat(260),
            "\r".repeat(400),
            "a\r\nन😀".repeat(300),
        ] {
            let text = format!("before\n{prefix}\r\nλ😀tail");
            let index = LocationIndex::new(&text).unwrap();
            let mut indexed = LocationTracker::with_index(&text, &index);
            let mut sequential = LocationTracker::new(&text);
            for byte in [
                0,
                1,
                10,
                50,
                150,
                500,
                text.len() / 2,
                text.len(),
                5,
                text.len() + 5,
            ] {
                let expected = location(&text, byte);
                assert_eq!(indexed.at(byte), expected);
                assert_eq!(sequential.at(byte), expected);
            }
        }
    }
}
