# Bounded dense linear algebra

Scarp's tensor source operations use finite `float` cells and share the
program's work and memory limits. They are intended for checked, small or
medium dense matrices. They do not call an external numerical library.

```scarp
bind a: tensor<float, 2, 2> = [[2.0, 0.0], [0.0, 4.0]];
bind b: tensor<float, 2> = [4.0, 8.0];
print(tensor_solve(a, b));
print(tensor_determinant(a));
print(tensor_inverse(a));
```

- `tensor_solve(a, b)` solves `a * x = b`; `a` must be square. A right hand
  side `[n]` yields a vector and `[n, columns]` solves those columns together.
- `tensor_determinant(a)` yields a scalar `float`. The determinant of the
  empty square tensor is one.
- `tensor_inverse(a)` returns an `[n, n]` tensor.
- `tensor_solve_backward(a, b, upstream)` returns `(matrix_gradient,
  rhs_gradient)` with the original input shapes. Its upstream tensor must
  match `b`.
- `tensor_inverse_backward(a, upstream)` gives the matrix gradient for
  an `[n, n]` upstream tensor. It implements the transpose-inverse
  product rule.

Both solve and inverse support `tensor_value_grad` and `tensor_vjp`.
The tape reuses the evaluated solution or inverse, rather than repeating
the forward factorization. The determinant is a scalar operation and
does not currently participate in this tensor graph.

Shape errors are checked before execution. A singular solve or inverse
reports a domain error without publishing queued output. The factorization
can retry an exceptional range error using an exactly reversible binary
scale. It still rejects results outside the finite float range, and does
not promise recovery for every ill-conditioned system.

## Rectangular diagonals

`tensor_diagonal(matrix, offset)` returns the selected diagonal as a vector.
The integer literal offset is zero for the main diagonal, positive above it
and negative below it. Rectangular matrices are supported. An offset entirely
outside the shape selects an empty vector without reading cells.

`tensor_diagonal_embed(vector, rows, columns, offset)` places a vector on
that diagonal of an explicitly typed rectangle, with positive zero elsewhere.
The input length must equal the exact diagonal length. The two operations are
adjoints of one another and work inside both tensor gradient forms. Explicit
axis padding also participates in the tape when its fill is a float literal
or a named float binding; reverse mode crops the upstream tensor and treats
the fill as configuration, not as a tensor parameter.

## Wide determinant results

- `tensor_determinant_scaled(a)` returns `(sign, mantissa, exponent)`.
  For nonzero determinants the finite mantissa is in [1, 2), the sign is
  either -1 or +1, and the magnitude is mantissa × 2^exponent. A singular
  matrix returns `(0, 0.0, 0)`.
- `tensor_slogdet(a)` returns the sign and natural logarithm of the absolute
  determinant. It reports a domain error for a singular matrix instead of
  making a non-finite float. Both forms retain wide binary scaling without
  building a determinant that might overflow or underflow.
- `tensor_slogdet_backward(a, upstream)` differentiates the log magnitude.
  Its scalar upstream weight is used directly in the transposed solve, so a
  finite derivative can survive even where the unweighted inverse overflows.

These forms use the same pivoted factorization and exact row-scale retry as
the ordinary determinant. They change representation, not conditioning.
