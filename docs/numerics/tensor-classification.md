# Per-row classification loss

`tensor_softmax_cross_entropy(logits, labels, smoothing)` accepts a
rank-two tensor `[batch, classes]`, an integer vector containing a
zero-based class index for each row, and a float in `[0, 1)`.
It returns a tensor of one loss per row. An empty batch is valid;
nonempty rows need at least one class.

```scarp
bind logits: tensor<float, 2, 3> = [[2.0, 1.0, -1.0], [-1.0, 0.0, 3.0]];
bind labels = [integer: 0, 2];
bind loss = tensor_softmax_cross_entropy(logits, labels, 0.1);
print(loss);
```

The kernel uses a maximum-shifted log partition, avoiding a materialized
probability tensor. Smoothing mixes each target with a uniform class prior.
Use `tensor_softmax_cross_entropy_backward(logits, labels, smoothing, upstream)`
for an explicit derivative. The upstream tensor has shape `[batch]`;
the result has the logits shape. Integer labels are checked without copying
them into a second working array.

For `tensor_value_grad` or `tensor_vjp`, assign the label vector to a named
binding first. Smoothing in a tape can be a float literal or a named float
binding. Both are configuration, not differentiated inputs.
