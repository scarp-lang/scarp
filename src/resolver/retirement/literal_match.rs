//! Exact scalar match selection for optional liveness analysis only.
//! The interpreter still executes the expression, checks each candidate in
//! source order and charges all normal runtime work.

use crate::{
    ast::{ExpressionKind, MatchLiteral},
    parser::MAX_EXPRESSION_DEPTH,
    resolver::ResolvedExpression,
};

enum Literal<'a> {
    Integer(i64),
    Text(&'a str),
}

/// A successful probe returns the selected destination, or `None` for a
/// nonliteral subject. The outer `None` means the optional budget ran out;
/// the caller must discard the partial plan, never assume a branch.
pub(in crate::resolver) fn known_target(
    value: &ResolvedExpression,
    cases: &[(MatchLiteral, usize)],
    otherwise: usize,
    mut charge: impl FnMut(usize) -> Option<()>,
) -> Option<Option<usize>> {
    let mut index = value.syntax.root();
    let mut literal = None;
    // Follow only source groups in postorder. Never run an operator, read
    // a binding, or speculate about an expression that might fail.
    for _ in 0..=MAX_EXPRESSION_DEPTH {
        charge(1)?;
        match value.syntax.nodes().get(index).map(|node| &node.kind) {
            Some(ExpressionKind::Integer(integer)) => {
                literal = Some(Literal::Integer(*integer));
                break;
            }
            Some(ExpressionKind::String(text)) => {
                literal = Some(Literal::Text(text));
                break;
            }
            Some(ExpressionKind::Group { expression }) if *expression < index => {
                index = *expression;
            }
            _ => return Some(None),
        }
    }
    let Some(literal) = literal else {
        return Some(None);
    };
    for (pattern, target) in cases {
        // Charge before comparing bytes, not only per arm. A wide table of
        // equal-prefix strings must not bypass the optional analysis limit.
        charge(1)?;
        let matches = match (&literal, pattern) {
            (Literal::Integer(value), MatchLiteral::Integer(pattern)) => value == pattern,
            (Literal::Text(value), MatchLiteral::Text(pattern)) => {
                charge(value.len().min(pattern.len()).div_ceil(64))?;
                *value == pattern.as_str()
            }
            _ => false,
        };
        if matches {
            return Some(Some(*target));
        }
    }
    Some(Some(otherwise))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::ResolvedStatement;

    fn with_dispatch<R>(
        source: &str,
        test: impl FnOnce(&ResolvedExpression, &[(MatchLiteral, usize)], usize) -> R,
    ) -> R {
        let program = crate::compile(source).unwrap();
        let (value, cases, otherwise) = program
            .statements
            .iter()
            .find_map(|op| match &op.kind {
                ResolvedStatement::MatchLiteral {
                    value,
                    cases,
                    otherwise,
                } => Some((value, cases, *otherwise)),
                _ => None,
            })
            .unwrap();
        test(value, cases, otherwise)
    }

    #[test]
    fn known_text_comparisons_are_precharged_in_source_order() {
        let first = format!("{}a", "é".repeat(65));
        let second = format!("{}b", "é".repeat(65));
        let source = format!(
            "match on ((\"{second}\")) {{ case \"{first}\" {{}} case \"{second}\" {{}} case _ {{}} }}"
        );
        with_dispatch(&source, |value, cases, otherwise| {
            let pay = |available: usize| {
                let mut remaining = available;
                let planned = known_target(value, cases, otherwise, |work| {
                    remaining = remaining.checked_sub(work)?;
                    Some(())
                });
                (planned, remaining)
            };
            // Three expression nodes, then two cases at 1 + ceil(131/64).
            assert_eq!(pay(11), (Some(Some(cases[1].1)), 0));
            assert_eq!(pay(10).0, None);
        });
    }

    #[test]
    fn known_integer_case_and_wildcard_are_distinct_from_dynamic_dispatch() {
        for (source, result) in [
            ("match on ((7)) { case 7 {} case _ {} }", Some(true)),
            ("match on 8 { case 7 {} case _ {} }", Some(false)),
            ("bind n = 7; match on n { case 7 {} case _ {} }", None),
            ("match on 6 + 1 { case 7 {} case _ {} }", None),
        ] {
            with_dispatch(source, |value, cases, otherwise| {
                assert_eq!(
                    known_target(value, cases, otherwise, |_| Some(())),
                    Some(result.map(|matched| if matched { cases[0].1 } else { otherwise })),
                    "{source}"
                );
            });
        }
    }
}
