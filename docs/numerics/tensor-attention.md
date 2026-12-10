# Checked scaled dot-product attention

`tensor_attention(query, key, value, causal)` accepts three finite rank-two
tensors and a Boolean. Shapes are `[queries, depth]`, `[keys, depth]`, and
`[keys, width]`; the output is `[queries, width]`. Positive depth and at
least one key are required when queries are nonempty. Causal mode requires
equal query and key row counts and masks all later keys in each row.

Scores are divided by the square root of the depth. Softmax subtracts the
maximum score and reuses a single key-length scratch row. It does not
allocate a full score matrix.

`tensor_attention_backward(query, key, value, causal, upstream)` returns
`(d_query, d_key, d_value)` with the three input shapes. The upstream tensor
must match the forward output. Use this explicit backward call when you
need to apply an explicit upstream gradient.

```scarp
bind query: tensor<float, 1, 1> = [[0.0]];
bind key: tensor<float, 2, 1> = [[0.0], [0.0]];
bind value: tensor<float, 2, 1> = [[2.0], [6.0]];
print(tensor_attention(query, key, value, false));
// Prints: tensor<float, 1, 1> [4.0]
```

Inside `tensor_value_grad` and `tensor_vjp`, the forward operation can be
differentiated automatically. The mask in a graph is a Boolean literal or
a named Boolean binding; it is not a tensor parameter. If query, key or
value refer to the same tensor binding, their reverse contributions are added.

The three inputs may instead all be rank three, with a common leading batch
axis: `[batch, queries, depth]`, `[batch, keys, depth]`, and
`[batch, keys, width]`. The result is `[batch, queries, width]`. No batch
broadcasting is implicit. Each batch has independent scores, masking and
gradients; only the same bounded scratch row is reused.

The tape computes only roles that can reach selected tensor parameters. For
example, a value-only VJP does not form the query/key score derivatives or
reserve their scratch buffers. Explicit backward always computes all roles
and can fail if any requested derivative is non-finite.
