//! Extract reads, definitions, and edge writes from resolved statements.

use super::{literal_condition, AnalysisBudget};
use crate::resolver::{DestructureStep, ResolvedArgument, ResolvedExpression, ResolvedStatement};

#[derive(Debug)]
pub(super) struct FlowEdge<'a> {
    pub(super) target: usize,
    pub(super) payload: &'a [DestructureStep],
}

#[derive(Default)]
pub(super) struct Flow<'a> {
    pub(super) reads: Vec<usize>,
    pub(super) definitions: Vec<usize>,
    pub(super) retired: &'a [usize],
    pub(super) edges: Vec<FlowEdge<'a>>,
}

pub(super) fn for_pattern_slot(steps: &[DestructureStep], mut use_slot: impl FnMut(usize)) {
    for step in steps {
        if let DestructureStep::Bind(slot) = *step {
            use_slot(slot);
        }
    }
}

// A grouped literal left operand can make this entire logical expression
// read-free. The evaluator still walks the original expression and the resolver
// still validates both operands. Only this optional liveness pass skips reads.
fn read_free_short_circuit(
    expression: &ResolvedExpression,
    budget: &mut AnalysisBudget,
) -> Option<bool> {
    use crate::ast::{ExpressionKind, LogicalOperator};

    let root = expression.syntax.root();
    let nodes = expression.syntax.nodes();
    if !matches!(
        nodes.get(root)?.kind,
        ExpressionKind::Group { .. } | ExpressionKind::Logical { .. }
    ) {
        return Some(false);
    }

    fn ungroup<'a>(
        nodes: &'a [crate::ast::ExpressionNode],
        mut index: usize,
        budget: &mut AnalysisBudget,
    ) -> Option<&'a ExpressionKind> {
        loop {
            budget.consume(1)?;
            match &nodes.get(index)?.kind {
                // Postorder edges decrease, including in generated syntax.
                ExpressionKind::Group { expression } if *expression < index => {
                    index = *expression;
                }
                kind => return Some(kind),
            }
        }
    }

    let ExpressionKind::Logical { left, operator, .. } = ungroup(nodes, root, budget)? else {
        return Some(false);
    };
    Some(matches!(
        (operator, ungroup(nodes, *left, budget)?),
        (LogicalOperator::And, ExpressionKind::Boolean(false))
            | (LogicalOperator::Or, ExpressionKind::Boolean(true))
    ))
}

impl<'a> Flow<'a> {
    pub(super) fn build(
        statement: &'a ResolvedStatement,
        pc: usize,
        budget: &mut AnalysisBudget,
    ) -> Option<Self> {
        use ResolvedStatement::*;
        let mut flow = Self::default();
        let next = pc + 1;
        match statement {
            Return { value } => {
                if let Some(value) = value {
                    flow.expression(value, budget)?;
                }
                return Some(flow);
            }
            Jump { target } => {
                flow.edge(*target, &[]);
                return Some(flow);
            }
            LoopControl { target, retire } => {
                flow.retired = retire;
                flow.edge(*target, &[]);
                return Some(flow);
            }
            Match { value, dispatch } => {
                flow.expression(value, budget)?;
                budget.consume(dispatch.len())?;
                for target in dispatch.iter() {
                    flow.edge(
                        target.instruction,
                        target
                            .payload
                            .as_ref()
                            .map_or(&[], |payload| &payload.steps),
                    );
                }
                return Some(flow);
            }
            MatchLiteral {
                value,
                cases,
                otherwise,
            } => {
                flow.expression(value, budget)?;
                let target =
                    super::literal_match::known_target(value, cases, *otherwise, |work| {
                        budget.consume(work)
                    })?;
                if let Some(target) = target {
                    flow.edge(target, &[]);
                    return Some(flow);
                }
                budget.consume(cases.len())?;
                for (_, target) in cases.iter() {
                    flow.edge(*target, &[]);
                }
                flow.edge(*otherwise, &[]);
                return Some(flow);
            }
            Call { expression }
            | Assert {
                condition: expression,
                ..
            } => {
                flow.expression(expression, budget)?;
            }
            JumpIfFalse { condition, target } => {
                flow.expression(condition, budget)?;
                // Charge for traversing groups separately from collecting reads.
                let (literal, inspected) = literal_condition(condition);
                budget.consume(inspected)?;
                match literal {
                    Some(true) => flow.edge(next, &[]),
                    Some(false) => flow.edge(*target, &[]),
                    None => {
                        flow.edge(*target, &[]);
                        flow.edge(next, &[]);
                    }
                }
                return Some(flow);
            }
            Store { slot, value } | Propagate { slot, value, .. } => {
                flow.expression(value, budget)?;
                flow.definitions.push(*slot);
            }
            Update { slot, value, .. } | TupleSet { slot, value, .. } => {
                flow.expression(value, budget)?;
                flow.reads.push(*slot);
                flow.definitions.push(*slot);
            }
            Destructure { steps, value } => {
                flow.expression(value, budget)?;
                budget.consume(steps.len())?;
                for_pattern_slot(steps, |slot| flow.definitions.push(slot));
            }
            RepeatInit {
                count,
                count_slot,
                index_slot,
            } => {
                flow.expression(count, budget)?;
                flow.definitions.extend([*count_slot, *index_slot]);
            }
            RepeatGuard {
                count_slot,
                index_slot,
                target,
            } => {
                flow.reads.extend([*count_slot, *index_slot]);
                flow.edge(*target, &[]);
            }
            RepeatNext { index_slot } => {
                flow.reads.push(*index_slot);
                flow.definitions.push(*index_slot);
            }
            Retire { slots } => flow.retired = slots,
            Output { arguments, .. } => {
                budget.consume(arguments.len())?;
                for argument in arguments {
                    if let ResolvedArgument::Expression(expression) = argument {
                        flow.expression(expression, budget)?;
                    }
                }
            }
        }
        flow.edge(next, &[]);
        Some(flow)
    }

    /// Normalize successors once. The backward fixed point and the final
    /// retirement emitter can then share the same ordered edges.
    pub(super) fn normalize_edges(&mut self, budget: &mut AnalysisBudget) -> Option<()> {
        let count = self.edges.len();
        if count < 2 {
            return Some(());
        }
        budget.consume(count)?;
        if self
            .edges
            .windows(2)
            .any(|pair| pair[0].target > pair[1].target)
        {
            // Bound even the sort of a wide dispatch in the optional pass.
            budget.consume(
                count.saturating_mul(usize::BITS as usize - (count - 1).leading_zeros() as usize),
            )?;
            self.edges.sort_unstable_by_key(|edge| edge.target);
        }
        if self.edges.iter().all(|edge| edge.payload.is_empty()) {
            self.edges.dedup_by_key(|edge| edge.target);
        }
        Some(())
    }

    /// Ordered unique destinations and their incoming case-specific writes.
    pub(super) fn destinations(&self) -> impl Iterator<Item = (usize, &[FlowEdge<'a>])> {
        let mut rest = self.edges.as_slice();
        std::iter::from_fn(move || {
            let target = rest.first()?.target;
            let end = rest
                .iter()
                .position(|edge| edge.target != target)
                .unwrap_or(rest.len());
            let (group, following) = rest.split_at(end);
            rest = following;
            Some((target, group))
        })
    }

    fn expression(
        &mut self,
        expression: &ResolvedExpression,
        budget: &mut AnalysisBudget,
    ) -> Option<()> {
        if read_free_short_circuit(expression, budget)? {
            return Some(());
        }
        // The evaluator's ordinary reads and all captured autodiff inputs
        // come from names annotated in the original expression slot table.
        budget.consume(expression.slots.len())?;
        self.reads
            .extend(expression.slots.iter().flatten().copied());
        Some(())
    }

    fn edge(&mut self, target: usize, payload: &'a [DestructureStep]) {
        self.edges.push(FlowEdge { target, payload });
    }
}
