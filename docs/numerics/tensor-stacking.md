# Stack two tensors along a new axis

`tensor_stack(left, right, axis)` requires equal input shapes and inserts
an axis of length two. Its first position is the left input, and its second
position is the right input. The axis is an integer literal from zero to
the input rank, inclusive. Stacking two scalar tensors gives a vector.

```scarp
bind a: tensor<float, 2> = [1.0, 2.0];
bind b: tensor<float, 2> = [3.0, 4.0];
print(tensor_stack(a, b, 1));
```

`tensor_stack_backward(left, right, axis, upstream)` splits the upstream
tensor along the inserted axis and returns two tensors shaped like the
inputs. The operation also supports `tensor_vjp` and
`tensor_value_grad`. This differs from concatenation, which extends an
existing axis without changing rank.
