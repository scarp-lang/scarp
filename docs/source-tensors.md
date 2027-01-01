# Source tensors and differentiation

A tensor is an immutable row-major array of finite binary64 values. Its type
includes the exact shape. Each extent is a decimal literal from 0 through
65536, rank is at most eight, and the shape product is at most 65536 cells.
Rank zero has one scalar cell. A shape with a zero axis has zero cells.

```scarp
bind a: tensor<float, 2, 2> = [[1.0, 2.0], [3.0, 4.0]];
bind b = [tensor: <float, 2, 1> [[5.0], [6.0]]];
bind product = matmul(a, b);
bind row = product[1];
print(product, row[0]); // tensor<float, 2, 1> [17.0, 39.0] 39.0
```

An annotated binding can use a bare nested literal as its complete
initializer. The tagged form works in other expression positions, including
returns, assignments and call arguments. Use `[tensor: <float> 2.0]` for a
rank-zero tensor or `[tensor: <float, 2, 0> []]` for empty storage. Array
levels must have the specified lengths, and each cell expression has type
`float`. Indexing checks one leading axis at a time. Rank-one indexing gives
a float. Use `tensor_item` to extract a rank-zero cell.

Tensors work in function signatures, module exports, record fields,
composites and unconstrained generic functions. Module constant initializers
remain scalar. Tensor equality requires the same exact shape and compares
the visible cells. Reassigning a `var` preserves existing snapshots.

| Operation | Source |
| --- | --- |
| Elementwise arithmetic | `a + b`, `a - b`, `a * b`, `a / b` |
| Matrix or batched matrix product | `matmul(a, b)` |
| Immutable zero-copy reshape | `tensor_reshape(a, dim0, dim1, ...)` |
| Explicit broadcast | `tensor_broadcast(a, dim0, dim1, ...)` |
| Swap the final two axes | `tensor_transpose(a)` |
| Join two tensors along one axis | `tensor_concat(a, b, axis)` |
| Sum all cells to a float | `tensor_sum(a)` |
| Sum and drop one axis | `tensor_sum_axis(a, axis)` |
| Elementwise activations | `tensor_neg`, `tensor_square`, `tensor_exp`, `tensor_log`, `tensor_relu`, `tensor_sigmoid`, `tensor_tanh`, `tensor_softplus` |

Broadcasting aligns trailing axes. Equal axes combine directly and a singleton
can expand, including to length zero. Matrix multiplication uses the final two
axes and broadcasts the leading axes. Shape arguments and reduction axes are
nonnegative integer literals. Division by zero, an invalid logarithm and
nonfinite intermediates fail at the source operation.

Concatenation requires equal ranks and equal lengths on every axis except
the selected one. The result type adds the two lengths on that axis. An
empty input can share the other input's storage. Concatenating two nonempty
inputs charges one work unit and eight bytes of new buffer payload per
copied cell.

## Scalar and tensor gradients

```scarp
bind x = 3.0;
bind b = 2.0;
print(value_grad(x, scalar_square(x) + x * b)); // (15.0, 8.0)

bind w: tensor<float, 2> = [2.0, 3.0];
bind result = tensor_value_grad(w, tensor_sum(tensor_square(w)));
bind next = tensor_sgd(w, result[1], 0.1);
print(result[0], next); // 13.0 tensor<float, 2> [1.6, 2.4]
```

The scalar form selects one named float binding and returns the loss and its
derivative. Its graph accepts float literals, arithmetic, negation and the
`scalar_square`, `scalar_exp`, `scalar_log`, `scalar_relu`,
`scalar_sigmoid` and `scalar_tanh` calls. The limit is 4095 expression nodes
plus the parameter.

Pass a tuple of up to 32 distinct named tensor bindings to
`tensor_value_grad` to compute several gradients in one forward and reverse
pass. The second member of the result is then a tuple of input-shaped
gradients in selection order. The single-binding form returns a tensor in
that position. A selected binding disconnected from the output gets a
zero tensor of its original shape.

```scarp
bind w: tensor<float, 2> = [2.0, 3.0];
bind b = [tensor: <float> 1.0];
bind (loss, (dw, db)) = tensor_value_grad((w, b), tensor_sum(tensor_square(w + b)));
print(loss, dw, db); // 25.0 tensor<float, 2> [6.0, 8.0] tensor<float> [14.0]
```

For a tensor output, `tensor_vjp(parameters, expression, upstream)`
returns the forward tensor and the vector–Jacobian product for each
selected input. The upstream tensor must exactly match the output shape.
Scarp evaluates the upstream argument once before running the graph and
uses its cells as fixed weights for the reverse pass.

```scarp
bind w: tensor<float, 2> = [2.0, 3.0];
bind upstream: tensor<float, 2> = [1.0, -2.0];
bind (value, dw) = tensor_vjp(w, tensor_square(w), upstream);
print(value, dw); // tensor<float, 2> [4.0, 9.0] tensor<float, 2> [4.0, -12.0]
```

Tensor graphs accept named tensors, arithmetic, matmul, activations,
reshape, broadcast, transpose, concatenation and axis sums. Bind tensor
literals and values from custom calls before using them in a graph. Write
the operations to differentiate inside the graph expression. The expression
and selected parameters share a limit of 1024 nodes. Each call captures
current binding values and accumulates repeated edges in deterministic
order. The graph checks both local adjoints of each active binary
operation, including the adjoint for an inactive operand.

Explicit tensor adjoints are also available. Use `tensor_add_backward`,
`tensor_sub_backward`, `tensor_mul_backward`, `tensor_div_backward` or
`tensor_matmul_backward` with `(left, right, upstream)` to get the two
input-shaped gradients. Unary builtins accept the suffix `_backward` and
take `(input, upstream)`. `tensor_sum_axis_backward(input, axis, upstream)`
restores the reduced shape.
`tensor_concat_backward(left, right, axis, upstream)` splits a joined
gradient back into its two input shapes. Contiguous slices share the
upstream buffer. Other splits charge one work unit and eight bytes of
new buffer payload per copied cell.

## Optimizers and resource limits

`tensor_sgd(weights, gradient, rate)` returns updated weights with the
same shape. `tensor_adam_init(weights, beta1, beta2, epsilon)` returns a
checkpoint tuple of two moment tensors, the completed step count and the
three configuration values. `tensor_adam(weights, gradient, state, rate)`
and `tensor_adamw(weights, gradient, state, rate, decay)` return
`(updated_weights, updated_state)`. Checkpoints are validated on each use.
Resume a run with the original configuration to preserve its bias correction.

Run `scarp exec examples/tensor_or_network.srp` to train a two-layer
network on the four inputs of Boolean OR. The example concatenates two
feature batches, derives all four weight and bias gradients from a single
pass through the loss graph each iteration, then applies the SGD updates.

Numerical operations, tape scratch and output snapshots use the ordinary
Scarp execution budgets. Tensor reshapes and slices share immutable cell
storage. A view's storage stays alive through its last reference. New
materializations charge the cumulative numerical byte budget, and optimizer
checkpoints and gradients use the cumulative tuple budget for their tuple
storage. Native code generation currently supports a separate scalar subset.

Run the checked end-to-end example with
`scarp exec examples/tensor_learning.srp`.

## Norm reductions and gradient clipping

The following pure source functions accept finite `tensor<float, ...>` values.
The axis is a statically known zero-based integer. Reduction outputs remove
the selected dimension; a rank-one input reduces to a rank-zero tensor.
Use `tensor_item` to extract its float.

| Forward | Explicit backward (same input and axis, plus upstream tensor) |
| --- | --- |
| `tensor_max_axis(input, axis)` | `tensor_max_axis_backward(input, axis, upstream)` |
| `tensor_min_axis(input, axis)` | `tensor_min_axis_backward(input, axis, upstream)` |
| `tensor_l1_norm_axis(input, axis)` | `tensor_l1_norm_axis_backward(input, axis, upstream)` |
| `tensor_l2_norm_axis(input, axis)` | `tensor_l2_norm_axis_backward(input, axis, upstream)` |

For extrema, ties select the first occurrence on the reduced axis. L1 uses a
zero subgradient at zero and L2 uses a zero gradient for an all-zero slice.
The reduced axis must be nonempty when a reduction has at least one output
cell. The upstream shape must exactly match the reduction output shape.

Global norms return a single float rather than a rank-zero tensor:
`tensor_l1_norm(input)`, `tensor_l2_norm(input)`, and
`tensor_inf_norm(input)`. They compute respectively the sum of absolute
values, Euclidean norm, and largest absolute value. An empty tensor has global
norm zero. Norms use scale-normalized accumulation and report a diagnostic
when the final norm is not representable as a finite float.

Gradient clipping preserves the shape and relative directions of the input.
It scales values only when the corresponding norm exceeds a finite,
nonnegative maximum. A zero maximum maps nonzero values to signed zeros;
a bound above the norm leaves the input unchanged.

| Whole tensor | Independent slices along one axis |
| --- | --- |
| `tensor_clip_l1_norm(input, maximum)` | `tensor_clip_l1_norm_axis(input, axis, maximum)` |
| `tensor_clip_l2_norm(input, maximum)` | `tensor_clip_l2_norm_axis(input, axis, maximum)` |
| `tensor_clip_inf_norm(input, maximum)` | `tensor_clip_inf_norm_axis(input, axis, maximum)` |

The maximum must be a float but may be computed at runtime. Infinity-norm
clipping scales the entire vector or slice by a common factor; it is not
elementwise clamping. Clipping does not require the unscaled norm to be
representable. The implementation retains a binary exponent separately
when the clipping factor would underflow, preserving representable small
results. Floating-point rounding can introduce a last-bit difference from
an exact real-number clipping bound. Signed zeros are preserved.

```scarp
bind gradient: tensor<float, 2, 2> = [[3.0, 4.0], [0.6, -0.8]];
bind clipped = tensor_clip_l2_norm_axis(gradient, 1, 2.5);
print(clipped[0][0], clipped[0][1]); // 1.5 2.0
print(clipped[1][0], clipped[1][1]); // 0.6 -0.8
```

These functions are explicit operations for use with manually computed
gradients and optimizers. The automatic gradient graph supports the four axis reduction families, the first difference and moving mean, static index selection, diagonal selection and trace. Global scalar norms and clipping are explicit operations outside the graph.

## Finite differences and moving means

`tensor_diff_axis(input, axis)` computes the adjacent difference
`next - current` along an axis. Other dimensions are unchanged, and the
selected dimension becomes `max(length - 1, 0)`.
`tensor_moving_mean_axis(input, axis, window)` computes complete stride-one
windows (no padding). The window must be a positive, statically known integer.
The selected dimension becomes `max(length - window + 1, 0)`. Window size
one is the identity. Both operations accept empty inputs and preserve other
dimensions.

```scarp
bind samples: tensor<float, 4> = [2.0, 4.0, 6.0, 8.0];
bind differences: tensor<float, 3> = tensor_diff_axis(samples, 0);
bind means: tensor<float, 3> = tensor_moving_mean_axis(samples, 0, 2);
print(differences[0], differences[1], differences[2]); // 2.0 2.0 2.0
print(means[0], means[1], means[2]); // 3.0 5.0 7.0
```

The explicit backwards accept the original input and the exact forward output
shape for upstream, returning input-shaped gradients:

- `tensor_diff_axis_backward(input, axis, upstream)`.
- `tensor_moving_mean_axis_backward(input, axis, window, upstream)`.

Differences deposit a negative gradient at each window start and a positive
gradient at its end. Moving means divide the upstream gradient by the full
window size and sum overlapping contributions. An oversized window gives an
empty forward axis and an all-zero input gradient. Moving means use compensated
summation, with scale-normalized and divided accumulation fallbacks for large
values. The algorithm uses O(output cells * window) arithmetic, conservatively
charged to the execution budget; it does not allocate a transposed tensor or
intermediate window arrays.

## Static index selection and diagonal operations

`tensor_take_axis(input, axis, index0, index1, ...)` selects positions in
the specified order along one axis. Indices are zero-based, statically
known nonnegative integers. The operation permits repeated indices and
an empty selection (no index arguments); the output axis length is the
number of requested indices. Its explicit counterpart,
`tensor_take_axis_backward(input, axis, index0, index1, ..., upstream)`,
scatters incoming gradients and adds contributions for repeated selections.

`tensor_diagonal(input, offset)` selects a diagonal of the last two
dimensions. The static signed offset is zero on the main diagonal,
positive toward larger column indices, and negative toward larger row
indices. Leading batch dimensions remain in order. The last two dimensions
are replaced by one diagonal-length dimension.
`tensor_trace(input, offset)` sums the same diagonal and removes both
matrix dimensions; it returns a scalar tensor for a rank-two input.
Offsets outside the matrix give empty diagonals and zero traces.
`tensor_diagonal_backward(input, offset, upstream)` and
`tensor_trace_backward(input, offset, upstream)` scatter gradients only
onto the selected diagonal. The upstream tensor must have the exact
forward shape.

```scarp
bind matrix: tensor<float, 2, 3> = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
bind reorder = tensor_take_axis(matrix, 1, 2, 0, 2);
print(reorder[0][0], reorder[0][1], reorder[0][2]); // 3.0 1.0 3.0
bind diagonal = tensor_diagonal(matrix, 1);
print(diagonal[0], diagonal[1]); // 2.0 6.0
print(tensor_item(tensor_trace(matrix, 1))); // 8.0
```
