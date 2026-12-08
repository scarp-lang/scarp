# Masked final-axis softmax

`tensor_masked_softmax(input, mask)` normalizes only enabled cells along
each final-axis row. A fixed Boolean array of that axis width is shared
across all rows. Disabled coordinates produce positive zero. A nonempty
row must have at least one enabled cell; empty tensors stay empty.

```scarp
bind scores: tensor<float, 3> = [0.0, 100.0, 0.0];
bind mask: array<boolean, 3> = [array: true, false, true];
print(tensor_masked_softmax(scores, mask));
```

`tensor_masked_softmax_backward(input, mask, upstream)` returns an
input-shaped derivative. Gradients of disabled cells are zero regardless
of the upstream values there. Inside `tensor_vjp` or `tensor_value_grad`,
give the mask a named binding; the tape reuses the forward probabilities.
