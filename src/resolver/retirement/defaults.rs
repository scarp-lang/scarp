//! Optional retirement of owned parameters while evaluating default arguments.

use super::{super::ResolvedContract, super::ResolvedExpression, AnalysisBudget};

pub(super) fn plan(
    entry: &[usize],
    defaults: &[Option<ResolvedExpression>],
    contracts: &[ResolvedContract],
    budget: &mut AnalysisBudget,
) -> Option<Box<[(usize, usize)]>> {
    if entry.is_empty() || defaults.len() < 2 || budget.retained == 0 {
        return None;
    }

    // Do not scan the slots of an unaffordable expression. Charge actual
    // preflight traversal even when no schedule can eventually be retained.
    let preflight = defaults
        .len()
        .checked_mul(2)?
        .checked_add(contracts.len())?;
    budget.consume(preflight)?;
    let last_default = defaults.iter().rposition(Option::is_some)?;
    if entry[0] >= last_default {
        return None;
    }
    let eligible = entry.partition_point(|&slot| slot < last_default);
    let retained = eligible.checked_mul(2)?;
    if retained > budget.retained {
        return None;
    }
    // Search and sorting are bounded by log(eligible), plus the initial
    // traversal, initialization, and filtering. The vector has one pair
    // per candidate and no frame-execution allocation is introduced.
    let log = eligible.ilog2() as usize + 2;
    let mut work = defaults
        .len()
        .checked_add(contracts.len())?
        .checked_add(eligible.checked_mul(log + 4)?)?;
    if work > budget.work {
        return None;
    }
    let referenced = defaults.iter().filter_map(Option::as_ref).chain(
        contracts
            .iter()
            .filter(|contract| !contract.postcondition)
            .map(|contract| &contract.expression),
    );
    for expression in referenced {
        work = work.checked_add(expression.slots.len().checked_mul(log)?)?;
        if work > budget.work {
            return None;
        }
    }
    budget.consume(work)?;

    let slots = &entry[..eligible];
    // Even if a parameter has no readers, do not release it before its
    // own default has potentially written it. A supplied parameter simply
    // reaches the same point by skipping its default.
    let mut schedule: Vec<_> = slots.iter().map(|&slot| (slot + 1, slot)).collect();
    for (i, expression) in defaults
        .iter()
        .enumerate()
        .filter_map(|(i, v)| v.as_ref().map(|expression| (i, expression)))
    {
        for slot in expression.slots.iter().flatten() {
            if let Ok(position) = slots.binary_search(slot) {
                schedule[position].0 = schedule[position].0.max(i + 1);
            }
        }
    }
    for contract in contracts.iter().filter(|contract| !contract.postcondition) {
        for slot in contract.expression.slots.iter().flatten() {
            if let Ok(position) = slots.binary_search(slot) {
                schedule[position].0 = usize::MAX;
            }
        }
    }
    // Do not retain redundant metadata: existing post-default schedules or
    // body entry already drop these values once all defaults have finished.
    schedule.retain(|&(next, _)| next <= last_default);
    schedule.sort_unstable();
    budget.retained -= 2 * schedule.len();
    Some(schedule.into_boxed_slice())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCE: &str = r#"
        pure funcra f(dead: string, source: string, needed: string,
                      alias: string = source, scratch: string = "unused",
                      body: string = "body", post: string = "post",
                      final_value: integer = text_len(alias))
            -> string
            needs text_len(needed) > 0;
            ensures text_len(post) > 0;
            { return body; }
    "#;

    #[test]
    fn early_default_plan_retains_dependencies_and_keeps_only_useful_rows() {
        let program = crate::compile(SOURCE).unwrap();
        let function = &program.functions[0];
        let retirement = function.retirement.as_ref().unwrap();
        assert_eq!(retirement.before_default(0).collect::<Vec<_>>(), []);
        assert_eq!(retirement.before_default(1).collect::<Vec<_>>(), [0]);
        assert_eq!(retirement.before_default(2).collect::<Vec<_>>(), []);
        assert_eq!(retirement.before_default(3).collect::<Vec<_>>(), []);
        assert_eq!(retirement.before_default(4).collect::<Vec<_>>(), [1]);
        assert_eq!(retirement.before_default(5).collect::<Vec<_>>(), [4]);
        // Alias is read by the final default; the needed parameter survives until needs.
        assert!(retirement.before_default(8).next().is_none());
        assert_eq!(retirement.before_need(1).collect::<Vec<_>>(), [2]);
    }

    #[test]
    fn early_default_fallback_consumes_bounded_preflight_without_retained_metadata() {
        let program = crate::compile(SOURCE).unwrap();
        let function = &program.functions[0];
        let entry = function.retirement.as_ref().unwrap().on_entry();
        let scan = 2 * function.defaults.len() + function.contracts.len();
        let mut limited = AnalysisBudget {
            work: scan,
            retained: 100,
        };
        assert!(plan(entry, &function.defaults, &function.contracts, &mut limited).is_none());
        assert_eq!((limited.work, limited.retained), (0, 100));
        let mut limited = AnalysisBudget {
            work: 1_000,
            retained: 1,
        };
        assert!(plan(entry, &function.defaults, &function.contracts, &mut limited).is_none());
        assert_eq!((limited.work, limited.retained), (1_000 - scan, 1));
        let mut ample = AnalysisBudget {
            work: 10_000,
            retained: 100,
        };
        let result = plan(entry, &function.defaults, &function.contracts, &mut ample).unwrap();
        assert_eq!(&*result, &[(1, 0), (4, 1), (5, 4)]);
        assert_eq!(ample.retained, 94);
    }
}
