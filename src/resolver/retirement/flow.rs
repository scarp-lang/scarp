//! Extract reads, definitions, and edge writes from resolved statements.

use super::AnalysisBudget;
use crate::resolver::{DestructureStep, ResolvedArgument, ResolvedExpression, ResolvedStatement};

#[derive(Debug, Clone, Copy)]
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
                flow.edge(*target, &[]);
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

    fn expression(
        &mut self,
        expression: &ResolvedExpression,
        budget: &mut AnalysisBudget,
    ) -> Option<()> {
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
