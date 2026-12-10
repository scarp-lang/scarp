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

Consecutive increasing rows can share an immutable storage window instead
of allocating a new buffer. Small slices are copied rather than retaining
a disproportionately larger backing buffer. Selection order and ordinary
work charges do not depend on this storage choice.

## Grouped reductions

`tensor_embedding_bag_sum(table, indices, offsets)` and
`tensor_embedding_bag_mean(table, indices, offsets)` reduce groups of
selected rows. Offsets are a fixed integer array: start with zero, end
with the index count, and allow equal neighboring offsets for empty
groups. The leading result dimension is the number of offsets minus one.
Empty groups produce zeros. Append `_backward` and give the upstream
tensor to obtain a table-shaped adjoint, or give both arrays named
bindings to use the same kernel from the tape.
