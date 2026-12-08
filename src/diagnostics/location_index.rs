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

    /// The caller must supply this index's original source and a UTF-8 boundary.
    pub(crate) fn at(&self, source: &str, offset: usize) -> Location {
        let next = self
            .checkpoints
            .partition_point(|&(byte, _)| byte <= offset);
        let (start, position) = next
            .checked_sub(1)
            .map_or((0, ORIGIN), |index| self.checkpoints[index]);
        super::advance(position, source, start, offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnostics::location;

    #[test]
    fn a_checkpoint_between_crlf_bytes_preserves_the_boundary_convention() {
        // The first checkpoint is between the CR and LF; the next follows
        // a bare CR as the final byte of its preceding stride.
        let source = format!(
            "{}\r\n{}\r🌅",
            "x".repeat(STRIDE - 1),
            "y".repeat(STRIDE - 2)
        );
        let index = LocationIndex::new(&source).unwrap();
        for (offset, line, column) in [
            (STRIDE - 1, 1, STRIDE),
            (STRIDE, 1, STRIDE + 1),
            (STRIDE + 1, 2, 1),
            (STRIDE * 2 - 1, 2, STRIDE - 1),
            (STRIDE * 2, 3, 1),
            (STRIDE * 2 + 4, 3, 2),
        ] {
            assert_eq!(index.at(&source, offset), Location { line, column });
        }
    }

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
}
