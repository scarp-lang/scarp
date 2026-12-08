//! Budgeted byte-level two-way substring matching using constant scratch.
//!
//! The critical factorization splits the nonempty needle into a left and right
//! half. A failed right probe rules out the starts up to that mismatch. After
//! a complete match of the right half, the critical period supplies the next
//! safe shift and, for periodic needles, tells how much matched data to reuse.

use crate::{
    diagnostics::{Diagnostic, Span},
    limits::Budget,
};
use std::cmp::Ordering;

#[derive(Clone, Copy)]
struct Bytes<'a> {
    bytes: &'a [u8],
    reversed: bool,
}

impl Bytes<'_> {
    fn len(self) -> usize {
        self.bytes.len()
    }

    fn at(self, i: usize) -> u8 {
        self.bytes[if self.reversed { self.len() - 1 - i } else { i }]
    }
}

pub(super) struct TextMatcher<'a> {
    needle: Bytes<'a>,
    cut: usize,
    shift: usize,
    retained: usize,
}

impl<'a> TextMatcher<'a> {
    pub(super) fn new(
        pattern: &'a str,
        reversed: bool,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        let needle = Bytes {
            bytes: pattern.as_bytes(),
            reversed,
        };
        debug_assert!(needle.len() > 0);
        // Both maximal suffix passes and the periodic-prefix check are
        // linear in the needle and use only index counters.
        budget.charge((needle.len() as u64).saturating_mul(8), span)?;
        let increasing = maximal_suffix(needle, Ordering::Less);
        let decreasing = maximal_suffix(needle, Ordering::Greater);
        let (cut, period) = if increasing.0 > decreasing.0 {
            increasing
        } else {
            decreasing
        };
        let periodic =
            period <= needle.len() - cut && (0..cut).all(|i| needle.at(i) == needle.at(i + period));
        let (shift, retained) = if periodic {
            (period, needle.len() - period)
        } else {
            (cut.saturating_sub(1).max(needle.len() - cut) + 1, 0)
        };
        Ok(Self {
            needle,
            cut,
            shift,
            retained,
        })
    }

    fn search(
        &self,
        haystack: Bytes<'_>,
        mut at: usize,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Option<usize>, Diagnostic> {
        let n = self.needle.len();
        let Some(last) = haystack.len().checked_sub(n) else {
            return Ok(None);
        };
        if n == 1 {
            if at > last {
                return Ok(None);
            }
            let needle = self.needle.at(0);
            // Dense count/replacement restarts at every hit. Keep an
            // affordable immediate match out of the out-of-line scanner.
            if budget.remaining_steps() >= 2 && haystack.at(at) == needle {
                budget.charge(2, span)?;
                return Ok(Some(at));
            }
            return search_single_byte(haystack, at, needle, budget, span);
        }
        let mut memory = 0;
        while at <= last {
            budget.charge(1, span)?;
            let mut right = self.cut.max(memory);
            while right < n {
                budget.charge(1, span)?;
                if self.needle.at(right) != haystack.at(at + right) {
                    break;
                }
                right += 1;
            }
            if right < n {
                at += right - self.cut + 1;
                memory = 0;
                continue;
            }
            let mut left = self.cut;
            while left > memory {
                budget.charge(1, span)?;
                if self.needle.at(left - 1) != haystack.at(at + left - 1) {
                    break;
                }
                left -= 1;
            }
            if left <= memory {
                return Ok(Some(at));
            }
            at += self.shift;
            memory = self.retained;
        }
        Ok(None)
    }

    pub(super) fn find(
        &self,
        text: &str,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Option<usize>, Diagnostic> {
        let reversed = self.needle.reversed;
        let haystack = Bytes {
            bytes: text.as_bytes(),
            reversed,
        };
        self.search(haystack, 0, budget, span).map(|candidate| {
            candidate.map(|at| {
                if reversed {
                    text.len() - at - self.needle.len()
                } else {
                    at
                }
            })
        })
    }

    pub(super) fn each_match(
        &self,
        text: &str,
        budget: &mut Budget,
        span: Span,
        mut visit: impl FnMut(usize),
    ) -> Result<(), Diagnostic> {
        debug_assert!(!self.needle.reversed);
        // A nonempty UTF-8 pattern starts with a non-continuation byte. Any
        // matching byte sequence therefore starts and ends at scalar boundaries.
        let haystack = Bytes {
            bytes: text.as_bytes(),
            reversed: false,
        };
        let mut start = 0;
        while let Some(at) = self.search(haystack, start, budget, span)? {
            visit(at);
            start = at + self.needle.len();
        }
        Ok(())
    }
}

/// One-byte patterns have no critical prefix, and each selected candidate
/// always costs one probe and one comparison. Scan only candidates the
/// meter could fully pay for and retain the old separate failing charges.
// Keep the separate word scan out of the general Two-Way kernel.
#[inline(never)]
fn search_single_byte(
    haystack: Bytes<'_>,
    at: usize,
    needle: u8,
    budget: &mut Budget,
    span: Span,
) -> Result<Option<usize>, Diagnostic> {
    let available = haystack.len() - at;
    let affordable = (budget.remaining_steps() / 2).min(available as u64) as usize;
    let matched = if haystack.reversed {
        let end = haystack.len() - at;
        byte_position_reverse(&haystack.bytes[end - affordable..end], needle)
    } else {
        byte_position(&haystack.bytes[at..at + affordable], needle)
    };
    let visited = matched.map_or(affordable, |offset| offset + 1);
    budget.charge(2 * visited as u64, span)?;
    if matched.is_none() && affordable < available {
        // When one step remains the old loop spent it selecting the
        // candidate, then failed before inspecting its comparison byte.
        budget.charge(1, span)?;
        budget.charge(1, span)?;
        unreachable!("at most one step remained")
    }
    Ok(matched.map(|offset| at + offset))
}

/// This word test only answers whether some lane matched. Borrow can
/// propagate to other lanes, so actual position is resolved byte by byte.
fn word_matches(word: &[u8], needles: u64) -> bool {
    const LOW: u64 = 0x0101_0101_0101_0101;
    const HIGH: u64 = 0x8080_8080_8080_8080;
    let lanes = u64::from_ne_bytes(word.try_into().expect("eight input bytes")) ^ needles;
    lanes.wrapping_sub(LOW) & !lanes & HIGH != 0
}

fn byte_position(bytes: &[u8], needle: u8) -> Option<usize> {
    // Immediate hits are common on dense replacements. Avoid word assembly
    // and the matching-word rescan for the first byte in that workload.
    if bytes.first() == Some(&needle) {
        return Some(0);
    }
    let needles = u64::from_ne_bytes([needle; 8]);
    let mut words = bytes.chunks_exact(8);
    for (index, word) in words.by_ref().enumerate() {
        if word_matches(word, needles) {
            return word
                .iter()
                .position(|&byte| byte == needle)
                .map(|at| index * 8 + at);
        }
    }
    let tail = words.remainder();
    tail.iter()
        .position(|&byte| byte == needle)
        .map(|at| bytes.len() - tail.len() + at)
}

fn byte_position_reverse(bytes: &[u8], needle: u8) -> Option<usize> {
    if bytes.last() == Some(&needle) {
        return Some(0);
    }
    let needles = u64::from_ne_bytes([needle; 8]);
    let mut words = bytes.rchunks_exact(8);
    for (index, word) in words.by_ref().enumerate() {
        if word_matches(word, needles) {
            return word
                .iter()
                .rev()
                .position(|&byte| byte == needle)
                .map(|at| index * 8 + at);
        }
    }
    let tail = words.remainder();
    tail.iter()
        .rev()
        .position(|&byte| byte == needle)
        .map(|at| bytes.len() - tail.len() + at)
}

// Maximal suffix under either byte ordering, with its candidate period.
// The cut stores suffix-index + 1 to avoid a signed sentinel.
fn maximal_suffix(needle: Bytes<'_>, advance: Ordering) -> (usize, usize) {
    let (mut cut, mut candidate, mut tested, mut period) = (0, 0, 1, 1);
    while candidate + tested < needle.len() {
        let comparison = needle
            .at(candidate + tested)
            .cmp(&needle.at(cut + tested - 1));
        if comparison == advance {
            candidate += tested;
            tested = 1;
            period = candidate + 1 - cut;
        } else if comparison == Ordering::Equal {
            if tested == period {
                candidate += period;
                tested = 1;
            } else {
                tested += 1;
            }
        } else {
            cut = candidate + 1;
            candidate = cut;
            tested = 1;
            period = 1;
        }
    }
    (cut, period)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(
        bytes: &[u8],
        reversed: bool,
        start: usize,
        match_byte: u8,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Option<usize>, Diagnostic> {
        for offset in start..bytes.len() {
            budget.charge(1, span)?;
            budget.charge(1, span)?;
            let physical = if reversed {
                bytes.len() - offset - 1
            } else {
                offset
            };
            if bytes[physical] == match_byte {
                return Ok(Some(offset));
            }
        }
        Ok(None)
    }

    #[test]
    fn single_byte_skip_matches_incremental_results_and_partial_budget_charges() {
        let mut state = 0x147a_ca03_u32;
        let span = Span { start: 12, end: 27 };
        for len in [1, 7, 8, 9, 16, 31, 32, 63, 64, 65, 4095, 4096, 4097] {
            let mut data: Vec<_> = (0..len)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    (state % 255 + 1) as u8
                })
                .collect();
            for hit in [0, 1, len / 2, len - 1, len] {
                if let Some(byte) = data.get_mut(hit) {
                    *byte = 0;
                }
                for reversed in [false, true] {
                    for start in [0, 1, 7, 8, 9, len - 1, len] {
                        if start > len {
                            continue;
                        }
                        let text = Bytes {
                            bytes: &data,
                            reversed,
                        };
                        let full = 2 * (len - start) as u64;
                        let logical_hit = if reversed && hit < len {
                            len - hit - 1
                        } else {
                            hit
                        };
                        let hit_work = (logical_hit.saturating_sub(start) as u64 + 1) * 2;
                        for capacity in [
                            0,
                            1,
                            2,
                            3,
                            15,
                            16,
                            17,
                            full / 2,
                            full.saturating_sub(1),
                            full,
                            full + 1,
                            hit_work.saturating_sub(1),
                            hit_work,
                            hit_work + 1,
                        ] {
                            let (mut new, mut old) = (Budget::new(capacity), Budget::new(capacity));
                            assert_eq!(
                                search_single_byte(text, start, 0, &mut new, span),
                                reference(&data, reversed, start, 0, &mut old, span),
                                "len {len}, hit {hit}, direction {reversed}, start {start}, cap {capacity}"
                            );
                            assert_eq!(new.usage(), old.usage());
                        }
                    }
                }
                if let Some(byte) = data.get_mut(hit) {
                    *byte = 255;
                }
            }
        }
    }
}
