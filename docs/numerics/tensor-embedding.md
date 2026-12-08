# Gather immutable embedding rows

`tensor_embedding_lookup(table, indices)` selects along a table’s first
axis. The fixed-size integer array `indices` sets the first dimension of
the result, and every trailing table dimension stays unchanged. Indices are
zero-based, can repeat, and retain their original order.

```scarp
bind table: tensor<float, 3, 2> = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
bind indices: array<integer, 3> = [array: 2, 0, 2];
print(tensor_embedding_lookup(table, indices));
```

`tensor_embedding_lookup_backward(table, indices, upstream)` returns a
tensor shaped like the table. Repeated index contributions are summed in
selection order. Unselected rows have zero gradient. The operation checks
every index before publishing output, and never changes the table or the
index array. To use it inside a tensor gradient expression, give the index
array a named binding; the indices themselves are not differentiated.
