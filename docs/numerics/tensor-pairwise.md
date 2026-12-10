# Pairwise tensor row metrics

Two rank-two tensors with the same feature width can be compared row by
row. The result is a tensor of shape `[left_rows, right_rows]`.

- `tensor_pairwise_sq_l2(left, right)` returns squared Euclidean distances.
- `tensor_pairwise_l2(left, right)` returns Euclidean distances.
- `tensor_pairwise_cosine(left, right)` returns cosine similarities. A
  zero row has no direction and is reported as a domain error.

Each operation works inside `tensor_vjp` and `tensor_value_grad`. For
explicit reverse calls, append `_backward` and pass the upstream tensor as
the third argument; the returned pair has the two original input shapes.
The same binding can appear in both positions; the tape adds its two
gradient contributions. Euclidean distance uses a zero gradient at a
coincident row.

```scarp
bind left: tensor<float, 2, 2> = [[0.0, 0.0], [3.0, 4.0]];
bind right: tensor<float, 1, 2> = [[0.0, 4.0]];
print(tensor_pairwise_sq_l2(left, right));
```
