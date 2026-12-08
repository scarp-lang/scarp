//! Type checking and dispatch planning for source variants.
use super::*;
use crate::ast::{MatchArm, MatchLiteral, MatchStatement, VariantConstructor};
use crate::types::MAX_VARIANT_CASES;

pub(super) fn case_error(span: Span, message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::VariantCase, span, message)
}

fn coverage_error(span: Span, message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::MatchCoverage, span, message)
}

/// Exact integer and text patterns identify a unique scalar subject type.
/// Named tags are not evidence: they may refer to a nominal variant whose
/// identity must originate from the subject, not from case spelling.
fn scalar_subject_context(arms: &[MatchArm]) -> Option<SourceType> {
    if arms.len() > MAX_VARIANT_CASES + 1 {
        return None;
    }
    let mut expected = None;
    for arm in arms {
        if arm.payload.is_some() {
            return None;
        }
        let kind = match &arm.literal {
            Some(MatchLiteral::Integer(_)) => ValueType::Integer,
            Some(MatchLiteral::Text(_)) => ValueType::String,
            None if arm.tag == "_" => continue,
            None => return None,
        };
        if expected.is_some_and(|previous| previous != kind) {
            return None;
        }
        expected = Some(kind);
    }
    expected.map(SourceType::from)
}

fn forbidden_arm_payload(arm: &MatchArm, message: &str) -> Option<Diagnostic> {
    let pattern = arm.payload.as_ref()?;
    let Some(root) = pattern.nodes().first() else {
        return Some(case_error(arm.tag_span, message));
    };
    Some(case_error(root.span, message).with_related(arm.tag_span, "case written here"))
}

pub(super) fn constructor(
    kind: SourceType,
    constructor: &VariantConstructor,
    types: &[SourceType],
    syntax: &Expression,
) -> Result<(SourceType, NodeMetadata), Diagnostic> {
    let variant = kind.as_variant().expect("variant lookup");
    let tag = variant.case_offset(&constructor.tag).ok_or_else(|| {
        case_error(
            constructor.tag_span,
            format!("{} has no case {:?}", variant.name(), constructor.tag),
        )
    })?;
    match (&variant.cases()[tag].1, constructor.payload) {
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
        let expected = scalar_subject_context(arms);
        let subject = self.expression_with_expected(subject, expected.as_ref())?;
        if subject.kind == ValueType::Boolean {
            return self.plan_boolean_match(subject, arms, span);
        }
        if subject.kind == ValueType::Integer || subject.kind == ValueType::String {
            return self.plan_literal_match(subject, arms, span);
        }
        let subject_span = subject.syntax.nodes()[subject.syntax.root()].span;
        let layout = subject.kind.as_variant().ok_or_else(|| {
            case_error(
                subject_span,
                format!(
                    "match needs a variant, boolean, integer, or string subject; found {}",
                    subject.kind
                ),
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
                    "integer/text literal patterns require an integer or string subject",
                ));
            }
            if let Some(span) = wildcard {
                return Err(
                    coverage_error(arm.tag_span, "case is unreachable after the wildcard")
                        .with_related(span, "the wildcard is here"),
                );
            }
            if arm.tag == "_" {
                if let Some(error) =
                    forbidden_arm_payload(arm, "the wildcard cannot bind a payload")
                {
                    return Err(error);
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
            let tag = layout.case_offset(&arm.tag).ok_or_else(|| {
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
            let has_payload = cases[tag].1.is_some();
            if has_payload {
                if arm.payload.is_none() {
                    return Err(case_error(
                        arm.tag_span,
                        "use a payload binding or explicit discard, for example Case(_)",
                    ));
                }
            } else if let Some(error) = forbidden_arm_payload(arm, "this case has no payload") {
                return Err(error);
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
            if let Some(error) =
                forbidden_arm_payload(arm, "boolean literal patterns cannot bind a payload")
            {
                return Err(error);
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

    // Integer and text have open-ended value domains. Require an explicit
    // wildcard and forbid overlapping equal-value cases, including differently
    // spelled radix values and escaped strings. The 33-arm parser bound also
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
            if let Some(error) =
                forbidden_arm_payload(arm, "scalar literal cases cannot bind a payload")
            {
                return Err(error);
            }
            if arm.literal.is_none() && arm.tag == "_" {
                wildcard = Some(arm.tag_span);
                tags.push(None);
                continue;
            }
            let literal = arm.literal.as_ref().ok_or_else(|| {
                case_error(
                    arm.tag_span,
                    "integer or string match requires an exact literal case or _",
                )
            })?;
            let valid = matches!(
                (&expected, literal),
                (kind, MatchLiteral::Integer(_)) if *kind == ValueType::Integer
            ) || matches!(
                (&expected, literal),
                (kind, MatchLiteral::Text(_)) if *kind == ValueType::String
            );
            if !valid {
                return Err(Diagnostic::new(
                    DiagnosticKind::TypeMismatch,
                    arm.tag_span,
                    format!("literal case does not match subject type {expected}"),
                ));
            }
            if let Some((_, first)) = literals.iter().find(|(existing, _)| *existing == literal) {
                return Err(
                    coverage_error(arm.tag_span, "duplicate scalar literal case")
                        .with_related(*first, "the first literal is here"),
                );
            }
            tags.push(Some(literals.len()));
            literals.push((literal, arm.tag_span));
        }
        if wildcard.is_none() {
            return Err(coverage_error(
                span,
                "non-exhaustive scalar match: an integer or string match requires case _",
            ));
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
        let scalar_literals = kind == ValueType::Integer || kind == ValueType::String;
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
                *cases = literal_cases.into_boxed_slice();
                *otherwise = fallback.expect("scalar match coverage requires a wildcard");
            }
        } else if let ResolvedStatement::Match { dispatch: plan, .. } =
            &mut self.statements[instruction].kind
        {
            *plan = dispatch.into_iter().map(Option::unwrap).collect();
        }
        Ok(())
    }
}
