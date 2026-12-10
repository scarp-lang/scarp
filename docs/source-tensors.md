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

### Affine rank-two normalization (development)

`tensor_batch_norm(x, scale, bias, epsilon)` normalizes each feature down
the rows of a rank-two `tensor<float,R,F>`. `tensor_layer_norm` normalizes
across the features of each row. Both use population variance, add the
finite positive `float` epsilon before the square root, then apply the
feature-specific affine parameters. `scale` and `bias` must both have
shape `[F]`; forward results retain shape `[R,F]`.

The explicit `tensor_batch_norm_backward(x, scale, bias, epsilon, seed)`
and `tensor_layer_norm_backward(...)` operations return a tuple containing
the input, scale and bias adjoints, in that order. `seed` must be a
tensor of shape `[R,F]`, and the gradient types are
`(tensor<float,R,F>, tensor<float,F>, tensor<float,F>)`.
A zero-row layer batch and a zero-feature batch normalization are allowed;
a group that would be normalized with no values is rejected. These calls
are pure and budgeted by the same kernel and tuple limits as other source
tensors. A nonpositive epsilon is a domain error.

### Typed Rust inspection of named kernels

An embedder can inspect an already-checked named tensor kernel, optimizer or
scalar activation through `ResolvedProgram::typed_expressions()`. The
`TypedNode::call_signature` identifies a pure function in the same type
registry, with the exact shapes, argument order and result type established by
the compiler. Equal signatures are shared even when operation names differ;
distinct signatures count toward the embedding compiler's semantic type
limits. Tensor operator syntax and graph capture constructs such as
`tensor_value_grad` are not ordinary calls and do not acquire call signatures.
This metadata does not expose native entries or add source-level callable values.

### Axis gather, matrix diagonals and traces

`tensor_take_axis(input, axis, indices)` gathers a fixed integer array's indices
along the given nonnegative literal axis. Index values may be computed at runtime;
they must lie in the selected axis's original range. Repeated indices are allowed.
The result's selected axis length is the array's declared length. Its explicit
adjoint, `tensor_take_axis_backward(input, axis, indices, upstream)`,
scatter-adds repeated indices into the original shape in selection order.
The kernels borrow the typed index array rather than copying it.

`tensor_diagonal(input, offset)` selects the indicated diagonal of the last two
axes; other axes remain batch axes. A positive signed literal offset starts
to the right of the main diagonal, and a negative offset starts below it.
An out-of-range diagonal is empty. `tensor_trace(input, offset)` sums the same
diagonal for each batch, with an empty sum equal to zero.
`tensor_diagonal_backward(input, offset, upstream)` and
`tensor_trace_backward(input, offset, upstream)` require the respective exact
forward output shapes and scatter their seeds back to the original shape.
These are explicit Scarp adjoints; automatic tape integration is separate.
