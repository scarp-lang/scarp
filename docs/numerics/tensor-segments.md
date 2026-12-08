# Segment reductions over tensor rows

`tensor_segment_sum(input, ids, groups)`, `tensor_segment_mean`, and
`tensor_segment_max` reduce rows with the same ID along the leading axis.
The fixed integer array of IDs has one entry per input row; the static
group count determines the leading output dimension. IDs are zero-based,
and the groups need not be contiguous in the input.

Sum and mean return zero for empty output groups. Maximum instead requires
every group to have at least one row, and its gradient goes to the first
highest row in the original order on exact ties.

Append `_backward` and add the upstream tensor after the group count to
get explicit input gradients. Inside `tensor_value_grad` and `tensor_vjp`,
give IDs a named binding. They are immutably read and never differentiated.
