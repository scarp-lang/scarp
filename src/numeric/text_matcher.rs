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
