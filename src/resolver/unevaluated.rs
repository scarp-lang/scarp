//! Keep ordinary type/call metadata, but do not pin runtime slots just for a
//! statically inspected operand.
use super::{Expression, ExpressionKind, ResolvedCall};

pub(super) fn runtime_reads(
    syntax: &Expression,
    slots: &[Option<usize>],
    calls: &[Option<ResolvedCall>],
) -> Box<[usize]> {
    // Child nodes precede every parent. Walk backwards from the executable
    // root; keep ordinary branches and graph inputs conservatively, skipping
    // only resolved intrinsic operands, not calls to shadowing user functions.
    let mut needed = vec![false; syntax.nodes().len()];
    needed[syntax.root()] = true;
    for (index, node) in syntax.nodes().iter().enumerate().rev() {
        if !needed[index] || matches!(calls[index], Some(ResolvedCall::TypeOf { .. })) {
            continue;
        }
        let mut visit = |child| needed[child] = true;
        use ExpressionKind::*;
        match &node.kind {
            Variant(case) => case.payload.into_iter().for_each(&mut visit),
            Record { fields, .. }
            | UserCall {
                arguments: fields, ..
            } => {
                fields.iter().for_each(|field| visit(field.expression));
            }
            Field { receiver, .. } => visit(*receiver),
            Conditional {
                branches,
                otherwise,
            } => {
                for branch in branches {
                    visit(branch.condition);
                    visit(branch.result);
                }
                visit(*otherwise);
            }
            Tuple { elements }
            | Array { elements, .. }
            | List { elements, .. }
            | Tensor { elements, .. }
            | Integers { elements }
            | Vector { elements } => elements.iter().copied().for_each(&mut visit),
            Map { entries, .. } => {
                for &(key, value) in entries {
                    visit(key);
                    visit(value);
                }
            }
            Index {
                vector: left,
                index: right,
                ..
            }
            | Binary { left, right, .. }
            | Logical { left, right, .. } => {
                visit(*left);
                visit(*right);
            }
            Negate { operand, .. }
            | Not { operand, .. }
            | BitNot { operand, .. }
            | Group {
                expression: operand,
            } => visit(*operand),
            Integer(_) | Float(_) | Decimal(_) | Boolean(_) | String(_) | Name(_) => {}
        }
    }
    slots
        .iter()
        .zip(needed)
        .filter_map(|(slot, keep)| if keep { *slot } else { None })
        .collect()
}
