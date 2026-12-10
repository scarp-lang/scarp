//! Type checking and dispatch planning for source variants.
use super::*;
use crate::ast::{
    compare_match_integers, MatchArm, MatchLiteral, MatchStatement, VariantConstructor,
};
use crate::types::MAX_VARIANT_CASES;

pub(super) fn case_error(span: Span, message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::VariantCase, span, message)
}

fn coverage_error(span: Span, message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::MatchCoverage, span, message)
}

pub(super) fn constructor(
    kind: SourceType,
    constructor: &VariantConstructor,
    types: &[SourceType],
    syntax: &Expression,
) -> Result<(SourceType, NodeMetadata), Diagnostic> {
    let variant = kind.as_variant().expect("variant lookup");
    let (tag, (_, expected)) = variant
        .cases()
        .iter()
        .enumerate()
        .find(|(_, (case, _))| case == &constructor.tag)
        .ok_or_else(|| {
            case_error(
                constructor.tag_span,
                format!("{} has no case {:?}", variant.name(), constructor.tag),
            )
        })?;
    match (expected, constructor.payload) {
        (Some(expected), Some(payload)) => {
            require_type(&types[payload], expected, syntax.nodes()[payload].span)?
        }
        (None, None) => {}
        (Some(_), None) => {
            return Err(case_error(
                constructor.tag_span,
                "this case requires a payload",
            ))
        }
        (None, Some(_)) => {
            return Err(case_error(constructor.tag_span, "this case has no payload"))
        }
    }
    Ok((
        kind.clone(),
        NodeMetadata::Variant {
            kind,
            tag: tag as u8,
        },
    ))
}

fn literal_match_subject(kind: &SourceType) -> bool {
    kind.as_primitive().is_some_and(|kind| {
        matches!(kind, ValueType::String | ValueType::Decimal) || kind.is_bitwise()
    })
}

fn validate_integer_point(
    kind: ValueType,
    (negative, magnitude): (bool, u128),
    span: Span,
) -> Result<(), Diagnostic> {
    const ORDINARY_LIMIT: u128 = 1 << 63;
    let ordinary = kind == ValueType::Integer;
    let valid = if ordinary {
        magnitude < ORDINARY_LIMIT || (negative && magnitude == ORDINARY_LIMIT)
    } else {
        crate::value::fixed_integer::literal_fits(kind, negative, magnitude)
    };
    if valid {
        return Ok(());
    }
    let message = if ordinary {
        "match literal is outside the signed 64-bit integer range".to_owned()
    } else {
        format!("match literal is outside the range of {kind}")
    };
    Err(Diagnostic::new(
        DiagnosticKind::InvalidInteger,
        span,
        message,
    ))
}

fn reversed_range(lower: Span, upper: Span) -> Diagnostic {
    coverage_error(
        upper,
        "range upper endpoint must not be below its lower endpoint",
    )
    .with_related(lower, "the lower endpoint is here")
}

fn validate_literal(
    expected: &SourceType,
    literal: &MatchLiteral,
    span: Span,
) -> Result<(), Diagnostic> {
    let kind = expected.as_primitive().expect("scalar literal subject");
    if kind.is_bitwise() {
        if let MatchLiteral::IntegerRange(range) = literal {
            validate_integer_point(kind, range.lower.parts(), range.lower.span)?;
            validate_integer_point(kind, range.upper.parts(), range.upper.span)?;
            if compare_match_integers(range.lower.parts(), range.upper.parts()).is_gt() {
                return Err(reversed_range(range.lower.span, range.upper.span));
            }
            return Ok(());
        }
        if let Some(point) = literal.integer_parts() {
            return validate_integer_point(kind, point, span);
        }
    } else if kind == ValueType::Decimal {
        match literal {
            MatchLiteral::Decimal(_) => return Ok(()),
            MatchLiteral::DecimalRange(range) => {
                if range.lower.0 > range.upper.0 {
                    return Err(reversed_range(range.lower.1, range.upper.1));
                }
                return Ok(());
            }
            _ => {}
        }
    } else if matches!(literal, MatchLiteral::Text(_)) && kind == ValueType::String {
        return Ok(());
    }
    Err(Diagnostic::new(
        DiagnosticKind::TypeMismatch,
        span,
        format!("literal case does not match subject type {expected}"),
    ))
}

type IntegerPoint = (bool, u128);

fn integer_interval(literal: &MatchLiteral) -> Option<(IntegerPoint, IntegerPoint)> {
    match literal {
        MatchLiteral::IntegerRange(range) => Some((range.lower.parts(), range.upper.parts())),
        literal => literal.integer_parts().map(|point| (point, point)),
    }
}

// Call only after the literal planner checks the endpoints, order, and absence
// of overlaps. Offset signed values into an exact monotone u128 domain; this
// keeps both i128::MIN and u128::MAX representable without sentinel arithmetic.
fn first_integer_gap(kind: ValueType, literals: &[(&MatchLiteral, Span)]) -> Option<String> {
    let (width, signed) = kind.fixed_integer_width().unwrap_or((64, true));
    let midpoint = if signed { 1_u128 << (width - 1) } else { 0 };
    let last = u128::MAX >> (128 - width);
    let offset = |(negative, magnitude)| {
        if negative {
            midpoint - magnitude
        } else {
            midpoint + magnitude
        }
    };
    let mut intervals: Vec<_> = literals
        .iter()
        .map(|(literal, _)| {
            let (lower, upper) = integer_interval(literal).expect("validated integer case");
            (offset(lower), offset(upper))
        })
        .collect();
    intervals.sort_unstable_by_key(|&(lower, _)| lower);

    let mut next = 0;
    for (lower, upper) in intervals {
        if lower != next {
            break;
        }
        if upper == last {
            return None;
        }
        next = upper + 1;
    }
    Some(if next < midpoint {
        format!("-{}", midpoint - next)
    } else {
        (next - midpoint).to_string()
    })
}

fn cases_overlap(left: &MatchLiteral, right: &MatchLiteral) -> bool {
    let decimals = |literal: &MatchLiteral| match literal {
        MatchLiteral::Decimal(value) => Some((*value, *value)),
        MatchLiteral::DecimalRange(range) => Some((range.lower.0, range.upper.0)),
        _ => None,
    };
    if let (Some((low_a, high_a)), Some((low_b, high_b))) = (decimals(left), decimals(right)) {
        return low_a <= high_b && low_b <= high_a;
    }
    match (integer_interval(left), integer_interval(right)) {
        (Some((low_a, high_a)), Some((low_b, high_b))) => {
            !compare_match_integers(low_a, high_b).is_gt()
                && !compare_match_integers(low_b, high_a).is_gt()
        }
        _ => left == right,
    }
}

#[derive(Debug, Clone)]
pub(crate) struct MatchTarget {
    pub instruction: usize,
    pub payload: Option<MatchPayload>,
}

#[derive(Debug, Clone)]
pub(crate) struct MatchPayload {
    pub steps: Box<[DestructureStep]>,
    pub span: Span,
}

impl Resolver<'_> {
    #[inline(never)]
    fn plan_match(
        &mut self,
        subject: Expression,
        arms: &[MatchArm],
        span: Span,
    ) -> Result<(usize, SourceType, Vec<Option<usize>>), Diagnostic> {
        let subject = self.expression(subject)?;
        if subject.kind == ValueType::Boolean {
            return self.plan_boolean_match(subject, arms, span);
        }
        if literal_match_subject(&subject.kind) {
            return self.plan_literal_match(subject, arms, span);
        }
        let subject_span = subject.syntax.nodes()[subject.syntax.root()].span;
        let layout = subject.kind.as_variant().ok_or_else(|| {
            case_error(
                subject_span,
                format!("match needs a variant value, found {}", subject.kind),
            )
        })?;
        let cases = layout.cases();
        let mut covered = vec![None; cases.len()];
        let mut tags = Vec::new();
        if arms.is_empty() || arms.len() > MAX_VARIANT_CASES + 1 {
            return Err(coverage_error(span, "match requires 1 to 33 case arms"));
        }
        let mut wildcard = None;
        for arm in arms {
            if arm.literal.is_some() {
                return Err(case_error(
                    arm.tag_span,
                    "literal patterns require an integer, decimal, or string subject",
                ));
            }
            if let Some(span) = wildcard {
                return Err(
                    coverage_error(arm.tag_span, "case is unreachable after the wildcard")
                        .with_related(span, "the wildcard is here"),
                );
            }
            if arm.tag == "_" {
                if arm.payload.is_some() {
                    return Err(case_error(
                        arm.tag_span,
                        "the wildcard cannot bind a payload",
                    ));
                }
                if covered.iter().all(Option::is_some) {
                    return Err(coverage_error(
                        arm.tag_span,
                        "wildcard is unreachable after all named cases",
                    ));
                }
                wildcard = Some(arm.tag_span);
                tags.push(None);
                continue;
            }
            let (tag, (_, payload)) = cases
                .iter()
                .enumerate()
                .find(|(_, (name, _))| name == &arm.tag)
                .ok_or_else(|| {
                    case_error(
                        arm.tag_span,
                        format!("{} has no case {:?}", layout.name(), arm.tag),
                    )
                })?;
            if let Some(first) = covered[tag].replace(arm.tag_span) {
                return Err(
                    coverage_error(arm.tag_span, format!("duplicate case {:?}", arm.tag))
                        .with_related(first, "the first arm is here"),
                );
            }
            if payload.is_some() != arm.payload.is_some() {
                return Err(case_error(
                    arm.tag_span,
                    if payload.is_some() {
                        "use a payload binding or explicit discard, for example Case(_)"
                    } else {
                        "this case has no payload"
                    },
                ));
            }
            tags.push(Some(tag));
        }
        if wildcard.is_none() {
            let missing = cases
                .iter()
                .zip(&covered)
                .filter(|(_, span)| span.is_none())
                .map(|((tag, _), _)| tag.as_str())
                .collect::<Vec<_>>();
            if !missing.is_empty() {
                return Err(coverage_error(
                    span,
                    format!("non-exhaustive match, missing {}", missing.join(", ")),
                )
                .with_related(layout.declaration_span(), "variant declared here"));
            }
        }

        let kind = subject.kind.clone();
        let b = self.emit(
            ResolvedStatement::Match {
                value: subject,
                dispatch: Box::new([]),
            },
            span,
        );
        Ok((b, kind, tags))
    }

    // A small refutable-pattern slice: booleans are a finite two-element
    // domain, so exhaustiveness and redundant-arm checks are exact without
    // expanding an unbounded decision tree. Variant matches retain their
    // existing nominal, typed payload and wildcard rules.
    #[inline(never)]
    fn plan_boolean_match(
        &mut self,
        subject: ResolvedExpression,
        arms: &[MatchArm],
        span: Span,
    ) -> Result<(usize, SourceType, Vec<Option<usize>>), Diagnostic> {
        if arms.is_empty() || arms.len() > 3 {
            return Err(coverage_error(span, "boolean match requires 1 to 3 arms"));
        }
        let names = ["false", "true"];
        let mut covered: [Option<Span>; 2] = [None, None];
        let mut tags = Vec::with_capacity(arms.len());
        let mut wildcard = None;
        for arm in arms {
            if arm.literal.is_some() {
                return Err(case_error(
                    arm.tag_span,
                    "boolean match cases must be true, false or _",
                ));
            }
            if let Some(previous) = wildcard {
                return Err(
                    coverage_error(arm.tag_span, "case is unreachable after the wildcard")
                        .with_related(previous, "the wildcard is here"),
                );
            }
            if arm.payload.is_some() {
                return Err(case_error(
                    arm.tag_span,
                    "boolean literal patterns cannot bind a payload",
                ));
            }
            let tag = match arm.tag.as_str() {
                "false" => Some(0),
                "true" => Some(1),
                "_" => None,
                _ => {
                    return Err(case_error(
                        arm.tag_span,
                        format!("boolean match has no literal case {:?}", arm.tag),
                    ))
                }
            };
            match tag {
                Some(index) => {
                    if let Some(first) = covered[index].replace(arm.tag_span) {
                        return Err(coverage_error(
                            arm.tag_span,
                            format!("duplicate case {:?}", arm.tag),
                        )
                        .with_related(first, "the first arm is here"));
                    }
                }
                None => {
                    if covered.iter().all(Option::is_some) {
                        return Err(coverage_error(
                            arm.tag_span,
                            "wildcard is unreachable after all boolean cases",
                        ));
                    }
                    wildcard = Some(arm.tag_span);
                }
            }
            tags.push(tag);
        }
        if wildcard.is_none() {
            let missing = names
                .iter()
                .zip(&covered)
                .filter_map(|(name, covered)| covered.is_none().then_some(*name))
                .collect::<Vec<_>>();
            if !missing.is_empty() {
                return Err(coverage_error(
                    span,
                    format!(
                        "non-exhaustive boolean match, missing {}",
                        missing.join(", ")
                    ),
                ));
            }
        }
        let instruction = self.emit(
            ResolvedStatement::Match {
                value: subject,
                dispatch: Box::new([]),
            },
            span,
        );
        Ok((instruction, ValueType::Boolean.into(), tags))
    }

    // Forbid overlapping cases, including differently spelled radix values and
    // escaped strings. Check integer exhaustiveness by interval, not enumeration.
    // The 33-arm parser bound also
    // bounds the linear dispatch plan and its compiler/runtime costs.
    #[inline(never)]
    fn plan_literal_match(
        &mut self,
        subject: ResolvedExpression,
        arms: &[MatchArm],
        span: Span,
    ) -> Result<(usize, SourceType, Vec<Option<usize>>), Diagnostic> {
        if arms.is_empty() || arms.len() > MAX_VARIANT_CASES + 1 {
            return Err(coverage_error(
                span,
                "scalar match requires 1 to 33 case arms",
            ));
        }
        let expected = subject.kind.clone();
        let mut literals: Vec<(&MatchLiteral, Span)> = Vec::new();
        let mut tags = Vec::with_capacity(arms.len());
        let mut wildcard = None;
        for arm in arms {
            if let Some(first) = wildcard {
                return Err(
                    coverage_error(arm.tag_span, "case is unreachable after the wildcard")
                        .with_related(first, "the wildcard is here"),
                );
            }
            if arm.payload.is_some() {
                return Err(case_error(
                    arm.tag_span,
                    "scalar literal cases cannot bind a payload",
                ));
            }
            if arm.literal.is_none() && arm.tag == "_" {
                wildcard = Some(arm.tag_span);
                tags.push(None);
                continue;
            }
            let literal = arm.literal.as_ref().ok_or_else(|| {
                case_error(
                    arm.tag_span,
                    "scalar match requires an exact literal case or _",
                )
            })?;
            validate_literal(&expected, literal, arm.tag_span)?;
            if let Some((existing, first)) = literals
                .iter()
                .find(|(existing, _)| cases_overlap(existing, literal))
            {
                let (message, related) = if literal.is_range() || existing.is_range() {
                    (
                        "scalar case overlaps an earlier case",
                        "the first overlapping case is here",
                    )
                } else {
                    ("duplicate scalar literal case", "the first literal is here")
                };
                return Err(coverage_error(arm.tag_span, message).with_related(*first, related));
            }
            tags.push(Some(literals.len()));
            literals.push((literal, arm.tag_span));
        }
        if wildcard.is_none() {
            let primitive = expected.as_primitive().expect("scalar literal subject");
            if !primitive.is_bitwise() {
                return Err(coverage_error(
                    span,
                    "non-exhaustive scalar match: an exact literal match requires case _",
                ));
            }
            if let Some(gap) = first_integer_gap(primitive, &literals) {
                return Err(coverage_error(
                    span,
                    format!("non-exhaustive {primitive} match: {gap} is not covered"),
                )
                .with_help("cover the missing values or add a final case _"));
            }
        }
        let instruction = self.emit(
            ResolvedStatement::MatchLiteral {
                value: subject,
                cases: Box::new([]),
                otherwise: 0,
            },
            span,
        );
        Ok((instruction, expected, tags))
    }

    #[inline(never)]
    fn begin_match_arm(
        &mut self,
        arm: &MatchArm,
        tag: Option<usize>,
        layout: &crate::types::VariantType,
    ) -> Result<MatchTarget, Diagnostic> {
        let instruction = self.statements.len();
        self.enter_scope(arm.span)?;
        let payload = arm
            .payload
            .as_ref()
            .map(|pattern| {
                let kind = layout.cases()[tag.expect("named payload arm")]
                    .1
                    .as_ref()
                    .expect("checked payload case");
                self.compile_pattern(pattern, kind, false)
                    .map(|steps| MatchPayload {
                        steps: steps.into_boxed_slice(),
                        span: pattern.nodes()[0].span,
                    })
            })
            .transpose()?;
        Ok(MatchTarget {
            instruction,
            payload,
        })
    }

    #[inline(never)]
    pub(super) fn resolve_match(&mut self, statement: MatchStatement) -> Result<(), Diagnostic> {
        let (instruction, kind, tags) =
            self.plan_match(statement.subject, &statement.arms, statement.span)?;
        let layout = kind.as_variant();
        let scalar_literals = literal_match_subject(&kind);
        let mut dispatch = vec![
            None;
            if scalar_literals {
                0
            } else {
                layout.map_or(2, |variant| variant.cases().len())
            }
        ];
        let mut literal_cases = Vec::new();
        let mut fallback = None;
        let mut exits = Vec::new();
        for (arm, tag) in statement.arms.into_iter().zip(tags) {
            let target = if let Some(layout) = layout {
                self.begin_match_arm(&arm, tag, layout)?
            } else {
                // The scalar planner established exact type/coverage and
                // excluded payload patterns before source lowering.
                self.enter_scope(arm.span)?;
                MatchTarget {
                    instruction: self.statements.len(),
                    payload: None,
                }
            };
            if scalar_literals {
                if let Some(literal) = arm.literal {
                    literal_cases.push((literal, target.instruction));
                } else {
                    fallback = Some(target.instruction);
                }
            } else if let Some(tag) = tag {
                dispatch[tag] = Some(target);
            } else {
                for entry in &mut dispatch {
                    entry.get_or_insert_with(|| target.clone());
                }
            }
            self.statement_list(arm.statements)?;
            self.retire_scope(arm.span);
            self.scopes.pop();
            exits.push(self.emit(ResolvedStatement::Jump { target: 0 }, arm.span));
        }
        let end = self.statements.len();
        for exit in exits {
            self.statements[exit].kind = ResolvedStatement::Jump { target: end };
        }
        if scalar_literals {
            if let ResolvedStatement::MatchLiteral {
                cases, otherwise, ..
            } = &mut self.statements[instruction].kind
            {
                // Total integer matches have no semantic fallback. Reuse an
                // existing target so the execution/retirement plans do not
                // gain a fictitious path past a definitely-returning match.
                *otherwise = fallback.unwrap_or_else(|| literal_cases[0].1);
                *cases = literal_cases.into_boxed_slice();
            }
        } else if let ResolvedStatement::Match { dispatch: plan, .. } =
            &mut self.statements[instruction].kind
        {
            *plan = dispatch.into_iter().map(Option::unwrap).collect();
        }
        Ok(())
    }
}
