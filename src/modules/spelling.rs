//! Best-effort ASCII identifier repair with a fixed matching work bound.

/// At most 256 source-ordered eligible candidates, each at most 64 bytes.
/// The caller controls visibility. Equal distances use lexical order rather
/// than hash-map iteration; long names retain the ordinary repair guidance.
pub(super) fn spelling_hint<'a>(
    name: &str,
    candidates: impl Iterator<Item = &'a str>,
) -> Option<&'a str> {
    if name.len() > 64 {
        return None;
    }
    let mut best: Option<(usize, &str)> = None;
    for candidate in candidates
        .filter(|c| c.len() <= 64 && c.len().abs_diff(name.len()) <= 2)
        .take(256)
    {
        let limit = best.map_or(2, |(distance, _)| distance);
        if let Some(distance) = bounded_distance(name.as_bytes(), candidate.as_bytes(), limit) {
            if best.map_or(true, |old| (distance, candidate) < old) {
                best = Some((distance, candidate));
            }
        }
    }
    best.map(|(_, name)| name)
}

// No path with <= limit edits can leave |row - col| <= limit: the
// difference itself is a lower bound on insertions and deletions.
// Keep only that band live, resetting its adjacent sentinels on reuse.
fn bounded_distance(left: &[u8], right: &[u8], limit: usize) -> Option<usize> {
    if left.len().abs_diff(right.len()) > limit {
        return None;
    }
    if limit == 0 {
        return (left == right).then_some(0);
    }

    // Equal boundary bytes can be matched at no cost in an optimal edit
    // script. Remove only the common prefix first so the suffix cannot
    // overlap it. Matching still counts bytes, even for host-supplied UTF-8.
    let prefix = left.iter().zip(right).take_while(|(a, b)| a == b).count();
    let (left, right) = (&left[prefix..], &right[prefix..]);
    let suffix = left
        .iter()
        .rev()
        .zip(right.iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    let (left, right) = (&left[..left.len() - suffix], &right[..right.len() - suffix]);
    if left.is_empty() || right.is_empty() {
        // Trimming cannot change the length difference checked above.
        return Some(left.len().abs_diff(right.len()));
    }

    let rejected = (limit + 1) as u8;
    let mut previous = [rejected; 65];
    let mut next = [rejected; 65];
    for (col, cell) in previous[..=limit.min(right.len())].iter_mut().enumerate() {
        *cell = col as u8;
    }
    for (offset, &byte) in left.iter().enumerate() {
        let row = offset + 1;
        let start = row.saturating_sub(limit);
        let end = (row + limit).min(right.len());
        if start > 0 {
            next[start - 1] = rejected;
        } else {
            next[0] = row as u8;
        }
        if end < right.len() {
            next[end + 1] = rejected;
        }
        let mut reachable = start == 0;
        for col in start.max(1)..=end {
            let distance = (next[col - 1] + 1)
                .min(previous[col] + 1)
                .min(previous[col - 1] + u8::from(byte != right[col - 1]))
                .min(rejected);
            next[col] = distance;
            reachable |= distance < rejected;
        }
        if !reachable {
            return None;
        }
        std::mem::swap(&mut previous, &mut next);
    }
    let distance = usize::from(previous[right.len()]);
    (distance <= limit).then_some(distance)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full_distance(left: &[u8], right: &[u8]) -> usize {
        let mut table = vec![vec![0; right.len() + 1]; left.len() + 1];
        for (i, row) in table.iter_mut().enumerate() {
            row[0] = i;
        }
        for (j, cell) in table[0].iter_mut().enumerate() {
            *cell = j;
        }
        for (i, a) in left.iter().enumerate() {
            for (j, b) in right.iter().enumerate() {
                table[i + 1][j + 1] = (table[i][j] + usize::from(a != b))
                    .min(table[i][j + 1] + 1)
                    .min(table[i + 1][j] + 1);
            }
        }
        table[left.len()][right.len()]
    }

    fn compare_limits(left: &[u8], right: &[u8]) {
        let expected = full_distance(left, right);
        for limit in 0..=2 {
            assert_eq!(
                bounded_distance(left, right, limit),
                (expected <= limit).then_some(expected),
                "{left:?} vs {right:?} at cutoff {limit}",
            );
        }
    }

    #[test]
    fn band_matches_full_matrix_exhaustively_on_small_identifiers() {
        let names = (0..=5)
            .flat_map(|len| {
                (0..1 << len).map(move |pattern| {
                    (0..len)
                        .map(|i| if pattern & (1 << i) == 0 { b'a' } else { b'b' })
                        .collect::<Vec<_>>()
                })
            })
            .collect::<Vec<_>>();
        for a in &names {
            for b in &names {
                compare_limits(a, b);
            }
        }
    }

    #[test]
    fn band_edges_and_early_rejections_match_at_maximum_name_length() {
        let original: Vec<u8> = (0..64).map(|i| b'a' + (i % 7) as u8).collect();
        for i in 0..64 {
            let mut changed = original.clone();
            changed[i] = b'z';
            compare_limits(&original, &changed);
            changed.remove(i);
            compare_limits(&original, &changed);
            changed.pop();
            compare_limits(&changed, &original);
            changed.insert(i.min(changed.len()), b'x');
            changed.insert(0, b'y');
            compare_limits(&original, &changed);
        }
        compare_limits(&[b'm'; 64], &[b'n'; 64]);
        compare_limits("préfix".as_bytes(), "préfas".as_bytes());
    }

    #[test]
    fn shared_boundaries_preserve_edits_and_ties() {
        let prefix = b"very_long_standard_library_identifier_";
        let suffix = b"_with_metadata";
        let cores: &[&[u8]] = &[
            b"",
            b"a",
            b"b",
            b"m0",
            b"m00",
            "é".as_bytes(),
            "ê".as_bytes(),
        ];
        let candidates: Vec<Vec<u8>> = cores
            .iter()
            .map(|core| [prefix.as_slice(), core, suffix].concat())
            .collect();
        for left in &candidates {
            for right in &candidates {
                compare_limits(left, right);
                compare_limits(&left[..prefix.len()], right);
            }
        }

        let query = "very_long_name_part_cist";
        assert_eq!(
            spelling_hint(
                query,
                ["very_long_name_part_cost", "very_long_name_part_cast"].into_iter()
            ),
            Some("very_long_name_part_cast")
        );
        assert_eq!(
            spelling_hint(
                query,
                [query, "very_long_name_part_cast", query].into_iter()
            ),
            Some(query)
        );
    }

    #[test]
    fn hint_respects_original_candidate_frontier_and_lexical_ties() {
        let frontier = (0..256).map(|_| "zzzz").chain(["cost", "cast"]);
        assert_eq!(spelling_hint("cist", frontier), None);
        let ties = (0..256).map(|_| "longfiltered").chain(["cost", "cast"]);
        assert_eq!(spelling_hint("cist", ties), Some("cast"));
        assert_eq!(
            spelling_hint("cist", ["cost", "cist", "cast"].into_iter()),
            Some("cist")
        );
    }
}
