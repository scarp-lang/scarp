//! Compile-time audit of the private storage-retirement schedule.
//!
//! The analysis computes which slots are definitely initialized at every
//! reachable operation. Successors join by intersection: a read is permitted
//! only if the binding survived *every* incoming control-flow path.
//!
//! This is deliberately a test/debug audit rather than runtime tracing, and
//! never influences the program's memory semantics or execution budget.

use super::{
    retirement::RetirementPlan, DestructureStep, ResolvedArgument, ResolvedContract,
    ResolvedExpression, ResolvedOperation, ResolvedProgram, ResolvedStatement,
};
use std::collections::VecDeque;

fn read_slots(expression: &ResolvedExpression, initialized: &[bool]) -> Result<(), String> {
    for slot in expression.slots.iter().flatten() {
        if !initialized.get(*slot).copied().unwrap_or(false) {
            return Err(format!("read from uninitialized or retired slot {slot}"));
        }
    }
    Ok(())
}

/// Verify abstract storage safety of all reachable operations in a frame.
/// Frame arguments/defaults are checked before the body executes, so all
/// declared parameters are initialized when the first body operation starts.
fn audit_frame(
    operations: &[ResolvedOperation],
    slot_count: usize,
    parameter_count: usize,
) -> Result<(), String> {
    let required = (0..parameter_count).collect::<Vec<_>>();
    audit_edges(
        operations,
        slot_count,
        parameter_count,
        &required,
        &[],
        &[],
        None,
    )
}

pub(super) fn audit_edges(
    operations: &[ResolvedOperation],
    slot_count: usize,
    parameter_count: usize,
    required: &[usize],
    defaults: &[Option<ResolvedExpression>],
    contracts: &[ResolvedContract],
    schedule: Option<&RetirementPlan>,
) -> Result<(), String> {
    if parameter_count > slot_count {
        return Err("parameter slots exceed frame slot count".into());
    }
    let mut entry = vec![false; slot_count];
    if let Some(schedule) = schedule {
        if defaults.len() != parameter_count {
            return Err("default count does not match parameter slots".into());
        }
        for (index, default) in defaults.iter().enumerate() {
            if let Some(default) = default {
                read_slots(default, &entry)?;
            }
            entry[index] = true;
            for slot in schedule.after_default(index) {
                let alive = entry
                    .get_mut(slot)
                    .ok_or_else(|| format!("default retirement outside frame: slot {slot}"))?;
                *alive = false;
            }
        }
        retire(&mut entry, schedule.on_entry())?;
        for (index, contract) in contracts.iter().enumerate() {
            if !contract.postcondition {
                read_slots(&contract.expression, &entry)?;
                for slot in schedule.after_contract(index) {
                    let alive = entry
                        .get_mut(slot)
                        .ok_or_else(|| format!("contract retirement outside frame: slot {slot}"))?;
                    *alive = false;
                }
            }
        }
    } else {
        entry[..parameter_count].fill(true);
    }
    let mut at: Vec<Option<Vec<bool>>> = vec![None; operations.len() + 1];
    at[0] = Some(entry);
    let mut pending = VecDeque::from([0_usize]);

    while let Some(pc) = pending.pop_front() {
        if pc == operations.len() {
            require_parameters(at[pc].as_ref().unwrap(), required)?;
            continue;
        }
        let state = at[pc].as_ref().unwrap().clone();
        let op = &operations[pc].kind;
        let mut state_out = state.clone();
        let mut successors: Vec<usize> = Vec::with_capacity(2);
        let mut match_targets = &[][..];

        match op {
            ResolvedStatement::Return { value } => {
                require_parameters(&state, required)?;
                if let Some(value) = value {
                    read_slots(value, &state)?;
                }
            }
            ResolvedStatement::Call { expression }
            | ResolvedStatement::Assert {
                condition: expression,
                ..
            } => {
                read_slots(expression, &state)?;
                successors.push(pc + 1);
            }
            ResolvedStatement::RepeatInit {
                count,
                count_slot,
                index_slot,
            } => {
                read_slots(count, &state)?;
                for slot in [*count_slot, *index_slot] {
                    let target = state_out
                        .get_mut(slot)
                        .ok_or_else(|| format!("repeat initializes out-of-range slot {slot}"))?;
                    *target = true;
                }
                successors.push(pc + 1);
            }
            ResolvedStatement::RepeatGuard {
                count_slot,
                index_slot,
                target,
            } => {
                for slot in [*count_slot, *index_slot] {
                    if !state.get(slot).copied().unwrap_or(false) {
                        return Err(format!("repeat reads uninitialized slot {slot}"));
                    }
                }
                successors.extend([*target, pc + 1]);
            }
            ResolvedStatement::RepeatNext { index_slot } => {
                if !state.get(*index_slot).copied().unwrap_or(false) {
                    return Err(format!("repeat advances retired index {index_slot}"));
                }
                successors.push(pc + 1);
            }
            ResolvedStatement::LoopControl { target, retire } => {
                for slot in retire {
                    *state_out
                        .get_mut(*slot)
                        .ok_or_else(|| format!("control retires out-of-range slot {slot}"))? =
                        false;
                }
                successors.push(*target);
            }
            ResolvedStatement::Retire { slots } => {
                for slot in slots {
                    *state_out
                        .get_mut(*slot)
                        .ok_or_else(|| format!("retirement targets out-of-range slot {slot}"))? =
                        false;
                }
                successors.push(pc + 1);
            }
            ResolvedStatement::Jump { target } => successors.push(*target),
            ResolvedStatement::JumpIfFalse { condition, target } => {
                read_slots(condition, &state)?;
                successors.extend([*target, pc + 1]);
            }
            ResolvedStatement::Store { slot, value } => {
                read_slots(value, &state)?;
                *state_out
                    .get_mut(*slot)
                    .ok_or_else(|| format!("store targets out-of-range slot {slot}"))? = true;
                successors.push(pc + 1);
            }
            ResolvedStatement::Propagate { slot, value, .. } => {
                require_parameters(&state, required)?;
                read_slots(value, &state)?;
                // Only the successful path continues to the next operation.
                *state_out
                    .get_mut(*slot)
                    .ok_or_else(|| format!("propagation targets out-of-range slot {slot}"))? = true;
                successors.push(pc + 1);
            }
            ResolvedStatement::Match { value, dispatch } => {
                read_slots(value, &state)?;
                match_targets = dispatch;
            }
            ResolvedStatement::MatchLiteral {
                value,
                cases,
                otherwise,
            } => {
                read_slots(value, &state)?;
                // The wildcard is required by the resolver, but the audit
                // conservatively checks every exact-case branch as reachable.
                successors.extend(cases.iter().map(|(_, target)| *target));
                successors.push(*otherwise);
            }
            ResolvedStatement::Destructure { steps, value } => {
                read_slots(value, &state)?;
                initialize_pattern(&mut state_out, steps)?;
                successors.push(pc + 1);
            }
            ResolvedStatement::Update { slot, value, .. }
            | ResolvedStatement::TupleSet { slot, value, .. } => {
                if !state.get(*slot).copied().unwrap_or(false) {
                    return Err(format!("update reads uninitialized or retired slot {slot}"));
                }
                read_slots(value, &state)?;
                successors.push(pc + 1);
            }
            ResolvedStatement::Output { arguments, .. } => {
                for argument in arguments {
                    if let ResolvedArgument::Expression(expression) = argument {
                        read_slots(expression, &state)?;
                    }
                }
                successors.push(pc + 1);
            }
        }

        for (next, payload) in successors.into_iter().map(|next| (next, None)).chain(
            match_targets
                .iter()
                .map(|target| (target.instruction, target.payload.as_ref())),
        ) {
            let release = schedule.map_or(&[][..], |schedule| schedule.on_edge(pc, next));
            let mut branch;
            let incoming = if payload.is_some() || !release.is_empty() {
                branch = state_out.clone();
                if let Some(payload) = payload {
                    initialize_pattern(&mut branch, &payload.steps)?;
                }
                retire(&mut branch, release)?;
                &branch
            } else {
                &state_out
            };
            let previous = at
                .get_mut(next)
                .ok_or_else(|| format!("control flow jumps outside operation stream to {next}"))?;
            let changed = match previous {
                Some(existing) => {
                    let mut changed = false;
                    for (bit, next_bit) in existing.iter_mut().zip(incoming) {
                        if *bit && !*next_bit {
                            *bit = false;
                            changed = true;
                        }
                    }
                    changed
                }
                None => {
                    *previous = Some(incoming.clone());
                    true
                }
            };
            if changed {
                pending.push_back(next);
            }
        }
    }
    Ok(())
}

fn initialize_pattern(state: &mut [bool], steps: &[DestructureStep]) -> Result<(), String> {
    for step in steps {
        if let DestructureStep::Bind(slot) = step {
            *state
                .get_mut(*slot)
                .ok_or_else(|| format!("pattern initializes out-of-range slot {slot}"))? = true;
        }
    }
    Ok(())
}

fn retire(state: &mut [bool], slots: &[usize]) -> Result<(), String> {
    for &slot in slots {
        *state
            .get_mut(slot)
            .ok_or_else(|| format!("retirement targets out-of-range slot {slot}"))? = false;
    }
    Ok(())
}

fn require_parameters(state: &[bool], required: &[usize]) -> Result<(), String> {
    if required
        .iter()
        .any(|&slot| !state.get(slot).copied().unwrap_or(false))
    {
        return Err("function completion retires parameters needed by postconditions".into());
    }
    Ok(())
}

/// Test-only checker for the resolver's entire compiled storage plan.
/// Rejects malformed control-flow and stale reads before running any source.
pub(super) fn audit(program: &ResolvedProgram) -> Result<(), String> {
    audit_frame(&program.statements, program.binding_count(), 0)
        .map_err(|error| format!("main: {error}"))?;
    for (index, function) in program.functions.iter().enumerate() {
        let parameter_count = program.metadata[index].parameters.len();
        let function_name = &program.metadata[index].name;
        if function.defaults.len() != parameter_count || parameter_count > function.slots {
            return Err(format!("function {function_name}: invalid parameter slots"));
        }
        if function
            .result_slot
            .is_some_and(|slot| slot >= function.slots || slot < parameter_count)
        {
            return Err(format!("function {function_name}: invalid result slot"));
        }
        let mut available = vec![false; function.slots];
        // Defaults run in order. A default can only see earlier parameters;
        // required or supplied parameters are initialized before proceeding.
        for (slot, default) in function.defaults.iter().enumerate() {
            if let Some(expression) = default {
                read_slots(expression, &available)
                    .map_err(|error| format!("function {function_name} default {slot}: {error}"))?;
            }
            available[slot] = true;
        }
        // Preconditions can inspect all parameters, and postconditions may
        // inspect the returned result in its dedicated slot.
        for contract in &function.contracts {
            let mut contract_state = available.clone();
            if contract.postcondition {
                if let Some(slot) = function.result_slot {
                    contract_state[slot] = true;
                }
            }
            read_slots(&contract.expression, &contract_state)
                .map_err(|error| format!("function {function_name} contract: {error}"))?;
        }
        audit_frame(&function.statements, function.slots, parameter_count)
            .map_err(|error| format!("function {function_name}: {error}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_valid_branch_loops_and_early_returns() {
        let cases = [
            "var a = [1.0]; if true { bind b = [2.0]; print(b); } else { bind c = [3.0]; print(c); } print(a);",
            "var i = 0; while i < 3 { var local = [2.0]; if i == 1 { i += 1; continue; } if i == 2 { break; } i += len(local); }",
            "repeat 3 as i { bind outer = [1.0]; repeat 4 as j { if j == 1 { continue; } if j == 2 { break; } print(outer); } print(i); }",
            "pure funcra f(v: vector) -> vector ensures len(result) == len(v); { bind x = scale(v, 2.0); if len(v) == 0 { return v; } return x; } print(f([1.0]));",
            "funcra recur(n: integer) -> integer { if n <= 0 { return 0; } return recur(n - 1) + 1; } print(recur(3));",
        ];
        for source in cases {
            let program = crate::compile(source).unwrap();
            assert!(audit(&program).is_ok(), "{source}: {:?}", audit(&program));
        }
    }

    #[test]
    fn audits_default_parameters_and_result_contract_dependencies() {
        let program = crate::compile(
            "funcra f(x: integer, y: integer = x) -> integer ensures result >= x; { return y; } print(f(1));",
        )
        .unwrap();
        audit(&program).unwrap();
        // The caller cannot construct a default that reads the future result.
        let mut invalid = program.clone();
        let result_reference = invalid.functions[0].contracts[0].expression.clone();
        invalid.functions[0].defaults[1] = Some(result_reference);
        assert!(audit(&invalid)
            .unwrap_err()
            .contains("default 1: read from uninitialized"));
        // A precondition cannot observe the result before body evaluation.
        let mut invalid = program;
        invalid.functions[0].contracts[0].postcondition = false;
        assert!(audit(&invalid)
            .unwrap_err()
            .contains("contract: read from uninitialized"));
    }

    #[test]
    fn detects_a_read_of_a_deliberately_retired_live_slot() {
        let mut program = crate::compile("bind a = [1.0]; print(a);").unwrap();
        program.statements.insert(
            1,
            ResolvedOperation {
                kind: ResolvedStatement::Retire { slots: vec![0] },
                span: crate::diagnostics::Span::default(),
            },
        );
        assert!(audit(&program).unwrap_err().contains("retired slot 0"));
    }

    #[test]
    fn detects_bad_forward_transfer_and_out_of_range_retirement() {
        let mut program = crate::compile("print(1);").unwrap();
        program.statements[0].kind = ResolvedStatement::Jump { target: 99 };
        assert!(audit(&program)
            .unwrap_err()
            .contains("outside operation stream"));
        program.statements[0].kind = ResolvedStatement::Retire { slots: vec![99] };
        assert!(audit(&program).unwrap_err().contains("out-of-range"));
    }

    #[test]
    fn match_payload_slot_is_initialized_only_on_the_tag_edge() {
        let mut program = crate::compile(
            "variant V { Empty, Found(integer) }
             match on new V::Found(3) { case Empty {} case Found(n) { print(n); } }",
        )
        .unwrap();
        let ResolvedStatement::Match { dispatch, .. } = &mut program.statements[0].kind else {
            panic!("expected dispatch")
        };
        assert!(dispatch[0].payload.is_none());
        assert!(dispatch[1].payload.take().is_some());
        assert!(audit(&program).unwrap_err().contains("uninitialized"));
    }

    #[test]
    fn each_nested_match_binding_must_be_initialized_by_its_edge() {
        let mut program = crate::compile(
            "record Item { coordinates: tuple<integer, integer> }
             variant V { Empty, Found(record Item) }
             match on new V::Empty() {
                 case Empty {}
                 case Found({coordinates: (left, right)}) { print(left, right); }
             }",
        )
        .unwrap();
        let ResolvedStatement::Match { dispatch, .. } = &mut program.statements[0].kind else {
            panic!("expected dispatch")
        };
        let plan = dispatch[1].payload.as_mut().unwrap();
        let removed = plan.steps.last_mut().unwrap();
        assert!(matches!(removed, DestructureStep::Bind(_)));
        *removed = DestructureStep::Discard;
        assert!(audit(&program).unwrap_err().contains("uninitialized"));
    }

    #[test]
    fn detects_branch_that_joins_with_a_retired_binding() {
        let mut program = crate::compile("bind a = 1; if true { print(a); } print(a);").unwrap();
        let position = program
            .statements
            .iter()
            .position(|op| matches!(op.kind, ResolvedStatement::Output { .. }))
            .unwrap();
        program.statements.insert(
            position,
            ResolvedOperation {
                kind: ResolvedStatement::Retire { slots: vec![0] },
                span: crate::diagnostics::Span::default(),
            },
        );
        assert!(audit(&program).is_err());
    }

    #[test]
    fn completion_must_preserve_parameters_and_validate_result_slot() {
        let mut program =
            crate::compile("funcra f(v: vector) -> vector ensures result == v; { return []; }")
                .unwrap();
        program.functions[0].statements.insert(
            0,
            ResolvedOperation {
                kind: ResolvedStatement::Retire { slots: vec![0] },
                span: crate::diagnostics::Span::default(),
            },
        );
        assert!(audit(&program)
            .unwrap_err()
            .contains("parameters needed by postconditions"));
        program.functions[0].result_slot = Some(usize::MAX);
        assert!(audit(&program).unwrap_err().contains("invalid result slot"));
    }

    #[test]
    fn invalid_loop_reads_and_stores_are_rejected() {
        let program = crate::compile("bind v = [1.0]; print(v);").unwrap();
        let mut invalid = program.clone();
        invalid.statements[0].kind = ResolvedStatement::RepeatNext { index_slot: 0 };
        assert!(audit(&invalid).unwrap_err().contains("retired index"));
        let mut invalid = program.clone();
        if let ResolvedStatement::Store { slot, .. } = &mut invalid.statements[0].kind {
            *slot = usize::MAX;
        }
        assert!(audit(&invalid).unwrap_err().contains("out-of-range"));
        let mut invalid = program;
        if let ResolvedStatement::Output { arguments, .. } = &mut invalid.statements[1].kind {
            if let ResolvedArgument::Expression(expression) = &mut arguments[0] {
                for slot in expression.slots.iter_mut().flatten() {
                    *slot = usize::MAX;
                }
            }
        }
        assert!(audit(&invalid)
            .unwrap_err()
            .contains("uninitialized or retired"));
    }
}
