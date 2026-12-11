//! Experimental bounded scalar reverse-mode automatic differentiation.
//! Graph construction is append-only; each evaluation is an isolated tape.
//! The source compiler builds immutable graphs over the same engine.

use super::{buffer, domain};
use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    value::{finite_number, FiniteFloat, MAX_VECTOR_LENGTH},
};
use std::sync::Arc;

/// An opaque graph-local node handle. A handle retains its identity token,
/// preventing a stale handle from being accepted by a later graph.
#[derive(Debug, Clone)]
pub struct NodeId {
    owner: Arc<()>,
    index: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unary {
    Negate,
    Square,
    Exp,
    Log,
    Relu,
    Sigmoid,
    Tanh,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Binary {
    Add,
    Subtract,
    Multiply,
    Divide,
}

#[derive(Debug, Clone, Copy)]
enum Node {
    Input(usize),
    Constant(FiniteFloat),
    Unary(Unary, usize),
    Binary(Binary, usize, usize),
}

/// A bounded append-only graph. Edges always reference earlier nodes.
/// The graph is reusable with new input values; it owns no evaluation tape.
#[derive(Debug)]
pub struct Graph {
    owner: Arc<()>,
    nodes: Vec<Node>,
    max_nodes: usize,
    inputs: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphLimits {
    pub max_steps: u64,
    pub max_vector_bytes: usize,
}

/// Evaluation snapshot. Unreachable nodes have a zero gradient and no value.
/// Later graph edits cannot change a snapshot or make new nodes visible in it.
#[derive(Debug)]
pub struct Evaluation {
    owner: Arc<()>,
    output: usize,
    values: Vec<FiniteFloat>,
    gradients: Vec<FiniteFloat>,
    reachable: Vec<bool>,
}

fn span() -> Span {
    Span::default()
}

fn invalid_node() -> Diagnostic {
    Diagnostic::new(
        DiagnosticKind::VectorIndex,
        span(),
        "node does not belong to this computation graph",
    )
}

fn node_limit() -> Diagnostic {
    Diagnostic::new(
        DiagnosticKind::VectorLength,
        span(),
        "computation graph node capacity exceeded",
    )
}

fn checked(value: f64) -> Result<FiniteFloat, Diagnostic> {
    finite_number(value, span())
}

mod exp_tail;

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

pub(crate) fn unary_value(op: Unary, x: f64) -> Result<FiniteFloat, Diagnostic> {
    let y = match op {
        Unary::Negate => -x,
        Unary::Square => x * x,
        Unary::Exp => x.exp(),
        Unary::Log => {
            if x <= 0.0 {
                return Err(domain(span(), "graph log requires a positive input"));
            }
            x.ln()
        }
        Unary::Relu => {
            if x > 0.0 {
                x
            } else {
                0.0
            }
        }
        Unary::Sigmoid => sigmoid(x),
        Unary::Tanh => x.tanh(),
    };
    checked(y)
}

fn binary_value(op: Binary, a: f64, b: f64) -> Result<FiniteFloat, Diagnostic> {
    let value = match op {
        Binary::Add => a + b,
        Binary::Subtract => a - b,
        Binary::Multiply => a * b,
        Binary::Divide => {
            if b == 0.0 {
                return Err(domain(span(), "graph division by zero"));
            }
            a / b
        }
    };
    checked(value)
}

fn unary_vjp(op: Unary, x: f64, y: f64, g: f64) -> Result<FiniteFloat, Diagnostic> {
    let value = match op {
        Unary::Negate => -g,
        // The forward square already passed its finite check, so doubling x
        // is exact and finite. Rounding g*x first could lose a subnormal VJP.
        Unary::Square => g * (2.0 * x),
        Unary::Exp => g * y,
        Unary::Log => g / x,
        Unary::Relu => {
            if x > 0.0 {
                g
            } else {
                0.0
            }
        }
        Unary::Sigmoid => {
            let e = (-x.abs()).exp();
            let d = 1.0 + e;
            g * (e / (d * d))
        }
        Unary::Tanh => {
            let exponent = -2.0 * x.abs();
            let d = 1.0 + exponent.exp();
            g * ((exponent + 2.0 * std::f64::consts::LN_2).exp() / (d * d))
        }
    };
    checked(value)
}

// x = significand * 2^exponent, with a 53-bit significand even for
// subnormal inputs. The caller supplies only finite nonzero operands.
fn binary_parts(x: f64) -> (u128, i32) {
    let bits = x.abs().to_bits();
    let fraction = bits & ((1_u64 << 52) - 1);
    let encoded_exponent = (bits >> 52) as i32;
    if encoded_exponent == 0 {
        let shift = fraction.leading_zeros() - 11;
        (u128::from(fraction << shift), -1074 - shift as i32)
    } else {
        (
            u128::from(fraction | (1_u64 << 52)),
            encoded_exponent - 1075,
        )
    }
}

// Compute the denominator partial -g*a/b² without independently rounding
// the two quotients. Only the tiny-quotient path calls this. Thus the exact
// product of the two quotients has magnitude less than four: at least one
// rounded below MIN_POSITIVE and the other rounded to a finite number.
fn tiny_division_right(a: f64, b: f64, g: f64) -> f64 {
    let sign = u64::from(a.is_sign_negative() == g.is_sign_negative()) << 63;
    let (a, ea) = binary_parts(a);
    let (b, eb) = binary_parts(b);
    let (g, eg) = binary_parts(g);
    let (mut numerator, mut denominator) = (a * g, b * b);
    let mut exponent = ea + eg - 2 * eb;
    // The products of 53-bit integers fit in 106 bits. Their ratio
    // starts in (1/4, 4); normalization takes at most two shifts.
    while numerator < denominator {
        numerator <<= 1;
        exponent -= 1;
    }
    while numerator >= denominator << 1 {
        denominator <<= 1;
        exponent += 1;
    }
    debug_assert!(exponent <= 1);
    let fraction_bits = match exponent {
        ..=-1076 => return f64::from_bits(sign),
        -1075 => return f64::from_bits(sign | u64::from(numerator != denominator)),
        -1074..=-1023 => (exponent + 1074) as u32,
        _ => 52,
    };
    // Digit-by-digit exact division. Each remainder is less than the
    // denominator; doubling it fits comfortably within u128. Round once
    // from the exact remainder, including subnormals and even ties.
    let mut whole = 1_u64;
    let mut remainder = numerator - denominator;
    for _ in 0..fraction_bits {
        whole <<= 1;
        remainder <<= 1;
        if remainder >= denominator {
            whole |= 1;
            remainder -= denominator;
        }
    }
    let twice = remainder << 1;
    if twice > denominator || (twice == denominator && whole & 1 != 0) {
        whole += 1;
    }
    let bits = if exponent >= -1022 {
        (((exponent + 1023) as u64) << 52) + whole - (1_u64 << 52)
    } else {
        // A carry can naturally round up to the least normal.
        whole
    };
    f64::from_bits(sign | bits)
}

fn binary_vjp(
    op: Binary,
    a: f64,
    b: f64,
    y: f64,
    g: f64,
    budget: &mut Budget,
) -> Result<(FiniteFloat, FiniteFloat), Diagnostic> {
    let (da, db) = match op {
        Binary::Add => (g, g),
        Binary::Subtract => (g, -g),
        Binary::Multiply => (g * b, g * a),
        Binary::Divide => {
            let left = checked(g / b)?.get();
            let right = if a != 0.0 && g != 0.0 && (!left.is_normal() || !y.is_normal()) {
                // Up to 52 quotient bits plus bounded exact normalization
                // and rounding. Ordinary nodes keep their original charge.
                budget.charge(64, span())?;
                tiny_division_right(a, b, g)
            } else {
                -left * y
            };
            (left, right)
        }
    };
    Ok((checked(da)?, checked(db)?))
}

fn add_gradient(
    gradients: &mut [FiniteFloat],
    index: usize,
    contribution: FiniteFloat,
) -> Result<(), Diagnostic> {
    gradients[index] = checked(gradients[index].get() + contribution.get())?;
    Ok(())
}

impl Graph {
    /// Reserve graph metadata up front, capped at 65,536 nodes.
    /// This construction limit is separate from evaluation payload budgets.
    pub fn new(max_nodes: usize) -> Result<Self, Diagnostic> {
        if max_nodes > MAX_VECTOR_LENGTH {
            return Err(node_limit());
        }
        let mut nodes = Vec::new();
        nodes.try_reserve_exact(max_nodes).map_err(|_| {
            Diagnostic::new(
                DiagnosticKind::VectorAllocation,
                span(),
                "cannot reserve computation graph metadata",
            )
        })?;
        Ok(Self {
            owner: Arc::new(()),
            nodes,
            max_nodes,
            inputs: 0,
        })
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn input_count(&self) -> usize {
        self.inputs
    }

    fn index(&self, node: &NodeId) -> Result<usize, Diagnostic> {
        if Arc::ptr_eq(&self.owner, &node.owner) && node.index < self.nodes.len() {
            Ok(node.index)
        } else {
            Err(invalid_node())
        }
    }

    fn append(&mut self, node: Node) -> Result<NodeId, Diagnostic> {
        if self.nodes.len() == self.max_nodes {
            return Err(node_limit());
        }
        let index = self.nodes.len();
        self.nodes.push(node);
        Ok(NodeId {
            owner: Arc::clone(&self.owner),
            index,
        })
    }

    /// Inputs are supplied in their creation order, even if disconnected.
    pub fn input(&mut self) -> Result<NodeId, Diagnostic> {
        let node = self.append(Node::Input(self.inputs))?;
        self.inputs += 1;
        Ok(node)
    }

    pub fn constant(&mut self, value: f64) -> Result<NodeId, Diagnostic> {
        self.append(Node::Constant(checked(value)?))
    }

    pub fn unary(&mut self, op: Unary, x: &NodeId) -> Result<NodeId, Diagnostic> {
        let x = self.index(x)?;
        self.append(Node::Unary(op, x))
    }

    pub fn binary(&mut self, op: Binary, a: &NodeId, b: &NodeId) -> Result<NodeId, Diagnostic> {
        let a = self.index(a)?;
        let b = self.index(b)?;
        self.append(Node::Binary(op, a, b))
    }

    /// Evaluate one scalar output and its reverse-mode derivatives.
    /// Only ancestors of the output execute; disconnected operations do not.
    /// Base work is prepaid as 16 units per graph node plus one per input.
    /// Each denominator derivative needing the exact tiny-quotient fallback
    /// prepays another 64 units before the fallback runs.
    /// Numerical tape payload is 17 logical bytes per node: two finite
    /// scalar buffers and one reachability byte. Metadata is separately bounded.
    pub fn evaluate(
        &self,
        output: &NodeId,
        inputs: &[f64],
        seed: f64,
        limits: GraphLimits,
    ) -> Result<Evaluation, Diagnostic> {
        let mut budget = Budget::new(limits.max_steps).with_vector_bytes(limits.max_vector_bytes);
        self.evaluate_with_budget(output, inputs, seed, &mut budget)
    }

    pub(crate) fn evaluate_with_budget(
        &self,
        output: &NodeId,
        inputs: &[f64],
        seed: f64,
        budget: &mut Budget,
    ) -> Result<Evaluation, Diagnostic> {
        let output = self.index(output)?;
        if inputs.len() != self.inputs {
            return Err(Diagnostic::new(
                DiagnosticKind::CallArguments,
                span(),
                "computation graph input count mismatch",
            ));
        }
        let seed = checked(seed)?;
        let n = self.nodes.len();
        budget.charge(16 * n as u64 + inputs.len() as u64, span())?;
        for &input in inputs {
            checked(input)?;
        }
        let zero = checked(0.0)?;
        let mut reachable = buffer(n, budget, span())?;
        let mut values = buffer(n, budget, span())?;
        let mut gradients = buffer(n, budget, span())?;
        reachable.resize(n, false);
        values.resize(n, zero);
        gradients.resize(n, zero);
        reachable[output] = true;

        // Reverse topological reachability pass, no recursion or edge stack.
        for index in (0..=output).rev() {
            if !reachable[index] {
                continue;
            }
            match self.nodes[index] {
                Node::Unary(_, x) => reachable[x] = true,
                Node::Binary(_, a, b) => {
                    reachable[a] = true;
                    reachable[b] = true;
                }
                Node::Input(_) | Node::Constant(_) => {}
            }
        }
        for (index, &node) in self.nodes.iter().enumerate().take(output + 1) {
            if !reachable[index] {
                continue;
            }
            values[index] = match node {
                Node::Input(slot) => checked(inputs[slot])?,
                Node::Constant(value) => value,
                Node::Unary(op, x) => unary_value(op, values[x].get())?,
                Node::Binary(op, a, b) => binary_value(op, values[a].get(), values[b].get())?,
            };
        }
        gradients[output] = seed;
        for index in (0..=output).rev() {
            if !reachable[index] {
                continue;
            }
            let g = gradients[index].get();
            if g != 0.0 && values[index].get() < f64::MIN_POSITIVE {
                if let Node::Unary(Unary::Exp, x) = self.nodes[index] {
                    // Forward was already validated. Preserve its stored
                    // value, but do not first round the local adjoint.
                    budget.charge(7, span())?;
                    let contribution = checked(exp_tail::weight(
                        values[x].get(),
                        g,
                        values[index].get(),
                        budget,
                    )?)?;
                    add_gradient(&mut gradients, x, contribution)?;
                    continue;
                }
            }
            // A zero cotangent contributes nothing; avoid unnecessary local
            // derivatives that would overflow despite a zero contribution.
            if g == 0.0 {
                continue;
            }
            let y = values[index].get();
            match self.nodes[index] {
                // Forward evaluation has already checked the operands and
                // the division domain. Identical operands have one net zero
                // contribution; evaluating or accumulating opposite partials
                // separately can overflow or erase an existing gradient.
                Node::Binary(Binary::Subtract | Binary::Divide, a, b) if a == b => {}
                Node::Unary(op, x) => {
                    let contribution = unary_vjp(op, values[x].get(), y, g)?;
                    add_gradient(&mut gradients, x, contribution)?;
                }
                Node::Binary(op, a, b) => {
                    let (da, db) = binary_vjp(op, values[a].get(), values[b].get(), y, g, budget)?;
                    // A repeated edge contributes twice, not once.
                    add_gradient(&mut gradients, a, da)?;
                    add_gradient(&mut gradients, b, db)?;
                }
                Node::Input(_) | Node::Constant(_) => {}
            }
        }
        Ok(Evaluation {
            owner: Arc::clone(&self.owner),
            output,
            values,
            gradients,
            reachable,
        })
    }
}

impl Evaluation {
    fn index(&self, node: &NodeId) -> Option<usize> {
        (Arc::ptr_eq(&self.owner, &node.owner) && node.index < self.values.len())
            .then_some(node.index)
    }

    pub fn output(&self) -> f64 {
        self.values[self.output].get()
    }

    /// None for a foreign, later-added or unreachable node.
    pub fn value(&self, node: &NodeId) -> Option<f64> {
        let index = self.index(node)?;
        self.reachable[index].then(|| self.values[index].get())
    }

    /// Returns zero for a disconnected node in this evaluation snapshot.
    /// Constants also have cotangents, even though they are not parameters.
    pub fn gradient(&self, node: &NodeId) -> Option<f64> {
        self.index(node).map(|index| self.gradients[index].get())
    }
}
