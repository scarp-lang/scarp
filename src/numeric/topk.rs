//! Deterministic, bounded Top-K decoding for finite model scores.
//!
//! Partial selection uses a worst-first heap of K indices. Singleton and
//! full rankings bypass heap maintenance. Ties use the
//! original zero-based index, not host sort implementation details; signed
//! zero compares equal, and the retained float keeps its original bits.

use super::*;
use std::cmp::Ordering;

fn better(scores: &[FiniteFloat], candidate: i64, incumbent: i64) -> bool {
    let candidate_value = scores[candidate as usize].get();
    let incumbent_value = scores[incumbent as usize].get();
    candidate_value > incumbent_value
        || (candidate_value == incumbent_value && candidate < incumbent)
}

fn worse(scores: &[FiniteFloat], candidate: i64, incumbent: i64) -> bool {
    better(scores, incumbent, candidate)
}

// Hold the displaced candidate in a local, moving each child only once.
fn sift_down(heap: &mut [i64], scores: &[FiniteFloat], mut parent: usize) {
    let candidate = heap[parent];
    loop {
        let left = parent * 2 + 1;
        if left >= heap.len() {
            break;
        }
        let right = left + 1;
        let worst = if right < heap.len() && worse(scores, heap[right], heap[left]) {
            right
        } else {
            left
        };
        if !worse(scores, heap[worst], candidate) {
            break;
        }
        heap[parent] = heap[worst];
        parent = worst;
    }
    heap[parent] = candidate;
}

fn winner(scores: &[FiniteFloat]) -> i64 {
    debug_assert!(!scores.is_empty());
    let mut best = 0;
    for index in 1..scores.len() as i64 {
        if better(scores, index, best) {
            best = index;
        }
    }
    best
}

fn rank_indices(scores: &[FiniteFloat], indices: &mut Vec<i64>, count: usize) {
    debug_assert!(indices.is_empty() && indices.capacity() >= count);
    debug_assert!(count <= scores.len());
    if count == 0 {
        return;
    }
    if count == 1 {
        indices.push(winner(scores));
        return;
    }
    indices.extend(0..count as i64);
    if count < scores.len() {
        // Bottom-up construction of the initial heap visits only internal
        // nodes, and takes O(count) regardless of the scores' input order.
        for parent in (0..count / 2).rev() {
            sift_down(indices, scores, parent);
        }
        for index in count as i64..scores.len() as i64 {
            if better(scores, index, indices[0]) {
                indices[0] = index;
                sift_down(indices, scores, 0);
            }
        }
    }
    // A full ranking already has its complete index set. No heap needed.
    indices.sort_unstable_by(|&left, &right| {
        scores[right as usize]
            .get()
            .partial_cmp(&scores[left as usize].get())
            .unwrap_or(Ordering::Equal)
            .then_with(|| left.cmp(&right))
    });
}

fn count_error(span: Span, count: i64, length: usize) -> Diagnostic {
    Diagnostic::new(
        DiagnosticKind::VectorIndex,
        span,
        format!("topk count {count} is outside 0..={length}"),
    )
    .with_help("choose a nonnegative count no greater than the visible vector length")
}

/// Both operations share the same stable ranking order, including original
/// signed-zero payloads. No intermediate full-length ranking array is built.
pub(super) fn evaluate(
    function: Builtin,
    args: &[Value],
    budget: &mut Budget,
    span: Span,
    argument_span: impl Fn(usize) -> Span,
) -> Result<Value, Diagnostic> {
    let input = args[0].require_vector(argument_span(0))?;
    let requested = args[1].require_integer(argument_span(1))?;
    let count = usize::try_from(requested)
        .ok()
        .filter(|count| *count <= input.len())
        .ok_or_else(|| count_error(argument_span(1), requested, input.len()))?;
    let scores = input.as_slice();

    // Bounded abstract cost for the O(n log(k+1) + k log(k+1))
    // comparison/heap algorithm, independent of the actual data or ties.
    // A zero result requires neither a scan nor numerical element storage.
    let levels = u64::from(usize::BITS - count.leading_zeros());
    let work = (input.len() as u64 + count as u64) * levels;
    budget.charge(work, span)?;

    // Preserve the precharged work for every count so existing step
    // ceilings do not depend on which ranking route gets selected.
    if count == 1 && matches!(function, Builtin::TopKValues) {
        // No heap or temporary index vector for a single score.
        let mut values = buffer::<FiniteFloat>(1, budget, span)?;
        values.push(scores[winner(scores) as usize]);
        return vector(values, span);
    }

    // This is the only index buffer. TopK reuses it as the final result.
    let mut heap = buffer::<i64>(count, budget, span)?;
    rank_indices(scores, &mut heap, count);

    match function {
        Builtin::TopK => crate::value::IntegerVector::from_values(heap)
            .map(Value::Integers)
            .ok_or_else(|| length_error(span)),
        Builtin::TopKValues => {
            let mut values = buffer::<FiniteFloat>(count, budget, span)?;
            for index in heap {
                values.push(scores[index as usize]);
            }
            vector(values, span)
        }
        _ => unreachable!("topk dispatch accepts only the two Top-K built-ins"),
    }
}
