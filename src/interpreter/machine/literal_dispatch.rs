//! Optional bounded integer dispatch for repeated literal matches. Store a
//! source ordinal, not a reordered cost: the logical meter remains linear.

use crate::ast::MatchLiteral;

pub(super) const MIN_DENSE_CASES: usize = 16;
const SITES: usize = 4;
const MAX_WIDTH: usize = 64;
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

enum Layout {
    Seen,
    Unsupported,
    Dense(Dense),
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
        actual: i64,
        work_left: u64,
    ) -> Option<(usize, u64)> {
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
            site.layout = Dense::build(cases).map_or(Layout::Unsupported, Layout::Dense);
        }
        let Layout::Dense(table) = &site.layout else {
            return None;
        };
        let ordinal = table.ordinal(actual).unwrap_or(cases.len());
        let work = (ordinal + 1).min(cases.len()) as u64;
        // On failure the linear path must still spend the affordable prefix
        // and report the first rejected step at the original match span.
        (work <= work_left).then_some((ordinal, work))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(dispatch.lookup(&left, i64::MIN, 32), None);
        assert_eq!(dispatch.lookup(&left, i64::MIN, 31), None);
        assert_eq!(dispatch.lookup(&left, i64::MIN, 32), Some((31, 32)));
        assert_eq!(dispatch.lookup(&left, i64::MIN + 31, 1), Some((0, 1)));
        assert_eq!(dispatch.lookup(&left, i64::MAX, 32), Some((32, 32)));
        assert_eq!(dispatch.lookup(&right, i64::MIN, 32), None);
        assert_eq!(dispatch.lookup(&right, i64::MIN, 32), Some((0, 1)));

        let holes: Vec<_> = (0..32)
            .map(|key| (MatchLiteral::Integer(key * 2), 30))
            .collect();
        assert_eq!(dispatch.lookup(&holes, 15, 32), None);
        assert_eq!(dispatch.lookup(&holes, 15, 32), Some((32, 32)));
        assert_eq!(dispatch.lookup(&holes, 16, 9), Some((8, 9)));
        assert_eq!(dispatch.lookup(&holes, 16, 8), None);
    }

    #[test]
    fn sparse_extreme_ranges_never_build_dense_tables() {
        let cases: Vec<_> = std::iter::once(i64::MIN)
            .chain(0..30)
            .chain([i64::MAX])
            .map(|key| (MatchLiteral::Integer(key), 0))
            .collect();
        let mut dispatch = LiteralDispatch::default();
        assert_eq!(dispatch.lookup(&cases, i64::MAX, 99), None);
        assert_eq!(dispatch.lookup(&cases, i64::MAX, 99), None);
        assert_eq!(dispatch.lookup(&cases, i64::MIN, 99), None);
    }
}
