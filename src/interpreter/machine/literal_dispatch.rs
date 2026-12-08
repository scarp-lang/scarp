//! Optional indexes for repeated literal matches. Lookup order does not
//! affect source arm order, default selection, or the linear logical meter.

use crate::{ast::MatchLiteral, types::MAX_VARIANT_CASES, value::Value};
use std::cmp::Ordering;

const MIN_INDEXED_CASES: usize = 16;
const SITES: usize = 4;
const MAX_WIDTH: usize = 64;
// Limit unmetered build work and bound how many subject bytes a lookup can
// inspect. Longer cold or hot plans keep the existing linear interpreter.
const MAX_INDEXED_TEXT_BYTES: usize = 16 * 1024;
type Cases = [(MatchLiteral, usize)];

struct Dense {
    first_value: i64,
    // Zero means no source arm; every actual ordinal is stored plus one.
    ordinals: [u8; MAX_WIDTH],
}

impl Dense {
    fn build(cases: &Cases) -> Option<Self> {
        let (mut first, mut last) = (i64::MAX, i64::MIN);
        for (literal, _) in cases {
            let MatchLiteral::Integer(value) = literal else {
                return None;
            };
            first = first.min(*value);
            last = last.max(*value);
        }
        let width = usize::try_from(last.checked_sub(first)?)
            .ok()?
            .checked_add(1)?;
        if width > MAX_WIDTH || width > 2 * cases.len() {
            return None;
        }
        let mut ordinals = [0; MAX_WIDTH];
        for (index, (literal, _)) in cases.iter().enumerate() {
            let MatchLiteral::Integer(value) = literal else {
                return None;
            };
            let position = usize::try_from(value.checked_sub(first)?).ok()?;
            let slot = ordinals.get_mut(position)?;
            if *slot != 0 {
                return None;
            }
            *slot = u8::try_from(index + 1).ok()?;
        }
        Some(Self {
            first_value: first,
            ordinals,
        })
    }

    fn ordinal(&self, value: i64) -> Option<usize> {
        let index = usize::try_from(value.checked_sub(self.first_value)?).ok()?;
        usize::from(*self.ordinals.get(index)?).checked_sub(1)
    }
}

fn compare_text(left: &str, right: &str) -> Ordering {
    // Order first by byte length. A disproportionately large input never
    // scans an oversized subject prefix against a short stored literal.
    left.len().cmp(&right.len()).then_with(|| left.cmp(right))
}

pub(super) fn comparison_cost(literal: &MatchLiteral) -> u64 {
    match literal {
        MatchLiteral::Integer(_) => 1,
        MatchLiteral::Text(text) => {
            1_u64.saturating_add((text.len() as u64).saturating_add(63) / 64)
        }
    }
}

struct Ranked {
    // Only the first cases.len() entries are initialized or searched.
    ordinals: [u8; MAX_VARIANT_CASES],
}

impl Ranked {
    fn build(cases: &Cases, compare: impl Fn(&MatchLiteral, &MatchLiteral) -> Ordering) -> Self {
        let mut ordinals = std::array::from_fn(|index| index as u8);
        ordinals[..cases.len()].sort_unstable_by(|&left, &right| {
            compare(&cases[usize::from(left)].0, &cases[usize::from(right)].0)
        });
        Self { ordinals }
    }

    fn ordinal(&self, cases: &Cases, compare: impl Fn(&MatchLiteral) -> Ordering) -> usize {
        // A hot early source arm stays cheap even after the site is indexed.
        if compare(&cases[0].0) == Ordering::Equal {
            return 0;
        }
        let sorted = &self.ordinals[..cases.len()];
        sorted
            .binary_search_by(|&ordinal| compare(&cases[usize::from(ordinal)].0))
            .map_or(cases.len(), |index| usize::from(sorted[index]))
    }
}

fn integer(literal: &MatchLiteral) -> i64 {
    match literal {
        MatchLiteral::Integer(key) => *key,
        _ => unreachable!("checked integer literal match"),
    }
}

fn text(literal: &MatchLiteral) -> &str {
    match literal {
        MatchLiteral::Text(key) => key,
        _ => unreachable!("checked text literal match"),
    }
}

struct TextIndex {
    ranked: Ranked,
    // Entry zero represents an empty prefix. Later entries represent the
    // work through exactly that many arms in ORIGINAL source order.
    prefix: [u16; MAX_VARIANT_CASES + 1],
}

impl TextIndex {
    fn build(cases: &Cases, work_left: u64) -> Option<Self> {
        let mut prefix = [0u16; MAX_VARIANT_CASES + 1];
        let mut total_bytes = 0usize;
        for (index, (literal, _)) in cases.iter().enumerate() {
            total_bytes = total_bytes.checked_add(text(literal).len())?;
            if total_bytes > MAX_INDEXED_TEXT_BYTES {
                return None;
            }
            let work = u16::try_from(comparison_cost(literal)).ok()?;
            prefix[index + 1] = prefix[index].checked_add(work)?;
        }
        if u64::from(prefix[cases.len()]) > work_left {
            // The budget only falls during this execution. Do not rescan
            // arm lengths on every subsequent visit to this site.
            return None;
        }
        let ranked = Ranked::build(cases, |left, right| compare_text(text(left), text(right)));
        Some(Self { ranked, prefix })
    }
}

enum Layout {
    Seen,
    Unsupported,
    Dense(Dense),
    Sparse(Ranked),
    Text(TextIndex),
}

impl Layout {
    fn build(cases: &Cases, actual: &Value, work_left: u64) -> Self {
        match actual {
            Value::Integer(_) => Dense::build(cases).map_or_else(
                || {
                    Self::Sparse(Ranked::build(cases, |left, right| {
                        integer(left).cmp(&integer(right))
                    }))
                },
                Self::Dense,
            ),
            Value::String(_) => {
                TextIndex::build(cases, work_left).map_or(Self::Unsupported, Self::Text)
            }
            _ => Self::Unsupported,
        }
    }

    fn evaluate(&self, cases: &Cases, actual: &Value) -> Option<(usize, u64)> {
        let ordinal = match (self, actual) {
            (Self::Dense(table), Value::Integer(key)) => table.ordinal(*key).unwrap_or(cases.len()),
            (Self::Sparse(table), Value::Integer(key)) => {
                table.ordinal(cases, |literal| integer(literal).cmp(key))
            }
            (Self::Text(index), Value::String(key)) => {
                let ordinal = index
                    .ranked
                    .ordinal(cases, |literal| compare_text(text(literal), key));
                let cost = index.prefix[(ordinal + 1).min(cases.len())];
                return Some((ordinal, u64::from(cost)));
            }
            _ => return None,
        };
        Some((ordinal, (ordinal + 1).min(cases.len()) as u64))
    }
}

struct Site<'a> {
    // The plan owns this immutable list throughout execution. Borrow both the
    // address and length so reused allocations cannot become stale keys.
    cases: &'a Cases,
    layout: Layout,
}

#[derive(Default)]
pub(super) struct LiteralDispatch<'a> {
    sites: [Option<Site<'a>>; SITES],
}

impl<'a> LiteralDispatch<'a> {
    pub(super) fn lookup(
        &mut self,
        cases: &'a Cases,
        actual: &Value,
        work_left: u64,
    ) -> Option<(usize, u64)> {
        if !(MIN_INDEXED_CASES..=MAX_VARIANT_CASES).contains(&cases.len()) {
            return None;
        }
        let address = cases.as_ptr() as usize >> 4;
        let slot = &mut self.sites[address & (SITES - 1)];
        if !slot
            .as_ref()
            .is_some_and(|site| std::ptr::eq(site.cases, cases))
        {
            // Avoid preparing a table for a single-use site.
            *slot = Some(Site {
                cases,
                layout: Layout::Seen,
            });
            return None;
        }
        let site = slot.as_mut().expect("existing literal match site");
        if matches!(site.layout, Layout::Seen) && work_left >= cases.len() as u64 {
            site.layout = Layout::build(cases, actual, work_left);
        }
        let (ordinal, work) = site.layout.evaluate(cases, actual)?;
        // On failure the linear path must still spend the affordable prefix
        // and report the first rejected step at the original match span.
        (work <= work_left).then_some((ordinal, work))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn int(value: i64) -> Value {
        Value::Integer(value)
    }

    #[test]
    fn dense_signed_tables_keep_source_ordinals_holes_and_immutable_site_identity() {
        let left: Vec<_> = (i64::MIN..i64::MIN + 32)
            .rev()
            .map(|key| (MatchLiteral::Integer(key), 10))
            .collect();
        let right: Vec<_> = (i64::MIN..i64::MIN + 32)
            .map(|key| (MatchLiteral::Integer(key), 20))
            .collect();
        let mut dispatch = LiteralDispatch::default();
        assert_eq!(dispatch.lookup(&left, &int(i64::MIN), 32), None);
        assert_eq!(dispatch.lookup(&left, &int(i64::MIN), 31), None);
        assert_eq!(dispatch.lookup(&left, &int(i64::MIN), 32), Some((31, 32)));
        assert_eq!(dispatch.lookup(&left, &int(i64::MIN + 31), 1), Some((0, 1)));
        assert_eq!(dispatch.lookup(&left, &int(i64::MAX), 32), Some((32, 32)));
        assert_eq!(dispatch.lookup(&right, &int(i64::MIN), 32), None);
        assert_eq!(dispatch.lookup(&right, &int(i64::MIN), 32), Some((0, 1)));

        let holes: Vec<_> = (0..32)
            .map(|key| (MatchLiteral::Integer(key * 2), 30))
            .collect();
        assert_eq!(dispatch.lookup(&holes, &int(15), 32), None);
        assert_eq!(dispatch.lookup(&holes, &int(15), 32), Some((32, 32)));
        assert_eq!(dispatch.lookup(&holes, &int(16), 9), Some((8, 9)));
        assert_eq!(dispatch.lookup(&holes, &int(16), 8), None);
    }

    #[test]
    fn sparse_extreme_ranges_index_both_ends_without_overflow() {
        let cases: Vec<_> = std::iter::once(i64::MIN)
            .chain(0..30)
            .chain([i64::MAX])
            .map(|key| (MatchLiteral::Integer(key), 0))
            .collect();
        let mut dispatch = LiteralDispatch::default();
        assert_eq!(dispatch.lookup(&cases, &int(i64::MAX), 99), None);
        assert_eq!(dispatch.lookup(&cases, &int(i64::MAX), 99), Some((31, 32)));
        assert_eq!(dispatch.lookup(&cases, &int(i64::MIN), 99), Some((0, 1)));
        assert_eq!(dispatch.lookup(&cases, &int(-1), 99), Some((32, 32)));
        assert_eq!(dispatch.lookup(&cases, &int(30), 31), None);
    }

    fn text_cases(keys: &[String]) -> Vec<(MatchLiteral, usize)> {
        keys.iter()
            .enumerate()
            .map(|(ordinal, key)| (MatchLiteral::Text(key.clone()), 100 + ordinal))
            .collect()
    }

    fn text_expected(cases: &Cases, key: &str) -> (usize, u64) {
        let mut work = 0;
        for (ordinal, (literal, _)) in cases.iter().enumerate() {
            work += comparison_cost(literal);
            if text(literal) == key {
                return (ordinal, work);
            }
        }
        (cases.len(), work)
    }

    #[test]
    fn text_index_distinguishes_unicode_and_pays_original_prefix_ordinals() {
        let mut keys: Vec<_> = (0..28).rev().map(|i| "a".repeat(i * 7)).collect();
        keys.extend(["é", "e\u{301}", "Γ", "🌷"].into_iter().map(String::from));
        let cases = text_cases(&keys);
        let total = text_expected(&cases, "absent").1;
        let mut dispatch = LiteralDispatch::default();
        let missing = Value::from("absent");
        assert_eq!(dispatch.lookup(&cases, &missing, total), None);
        assert_eq!(dispatch.lookup(&cases, &missing, total), Some((32, total)));

        let long = "a".repeat(MAX_INDEXED_TEXT_BYTES + 1);
        for key in keys
            .iter()
            .map(String::as_str)
            .chain(["absent", "🌻", "ας", "aaaaaa", "aaaaaaaa", "\0", &long])
        {
            let (ordinal, work) = text_expected(&cases, key);
            let actual = Value::from(key);
            assert_eq!(
                dispatch.lookup(&cases, &actual, work),
                Some((ordinal, work)),
                "ordinal: {ordinal}"
            );
            assert_eq!(
                dispatch.lookup(&cases, &actual, work - 1),
                None,
                "ordinal: {ordinal}"
            );
        }
    }

    #[test]
    fn budget_shortfall_at_setup_leaves_site_on_linear_path() {
        let keys = (0..16)
            .map(|i| format!("{i:02}{}", "x".repeat(100)))
            .collect::<Vec<_>>();
        let cases = text_cases(&keys);
        let missing = Value::from("?");
        let total = text_expected(&cases, "?").1;
        let mut dispatch = LiteralDispatch::default();
        assert_eq!(dispatch.lookup(&cases, &missing, total), None);
        assert_eq!(dispatch.lookup(&cases, &missing, total - 1), None);
        let slot = (cases.as_ptr() as usize >> 4) & (SITES - 1);
        assert!(matches!(
            dispatch.sites[slot].as_ref().unwrap().layout,
            Layout::Unsupported
        ));
        // On a tight budget the existing linear loop still meters the prefix.
        for work in (0..total - 1).rev() {
            assert_eq!(dispatch.lookup(&cases, &missing, work), None);
        }
    }

    #[test]
    fn text_setup_can_use_its_exact_byte_ceiling_but_refuses_larger_plans() {
        let keys = (0..16)
            .map(|i| format!("{i:02}{}", "x".repeat(1022)))
            .collect::<Vec<_>>();
        let boundary = text_cases(&keys);
        assert_eq!(
            keys.iter().map(String::len).sum::<usize>(),
            MAX_INDEXED_TEXT_BYTES
        );
        let mut wider = keys.clone();
        wider[0].push('!');
        let too_large = text_cases(&wider);
        let mut dispatch = LiteralDispatch::default();
        for (cases, eligible) in [(&boundary, true), (&too_large, false)] {
            let missing = Value::from("?");
            let work = text_expected(cases, "?").1;
            assert_eq!(dispatch.lookup(cases, &missing, work), None);
            for _ in 0..3 {
                assert_eq!(
                    dispatch.lookup(cases, &missing, work),
                    eligible.then_some((16, work))
                );
            }
        }
    }

    #[test]
    fn adjacent_cached_slices_cannot_share_a_stale_layout() {
        let keys: Vec<_> = (0..32).map(|i| format!("repeated{i:02}")).collect();
        let all = text_cases(&keys);
        let longer = &all[..];
        let shorter = &all[..16];
        assert_eq!(longer.as_ptr(), shorter.as_ptr());
        let value = Value::from("repeated31");
        let mut dispatch = LiteralDispatch::default();
        for _ in 0..3 {
            for cases in [longer, shorter] {
                let wanted = text_expected(cases, "repeated31");
                assert_eq!(dispatch.lookup(cases, &value, wanted.1), None);
                assert_eq!(dispatch.lookup(cases, &value, wanted.1), Some(wanted));
            }
        }
    }
}
