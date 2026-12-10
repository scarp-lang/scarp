# Differentiate a transposed 1-D convolution

`tensor_conv_transpose1d(input, kernel, output_length, stride, dilation,
pad_left, pad_right)` is the transpose of the corresponding ordinary
convolution with respect to its signal. The leading axes are independent
batches and the rank-one kernel is shared. Geometry values are static
integer literals; the requested output length must map back to the input
length under ordinary convolution.

Append `_backward` and pass an upstream tensor matching the transposed
output shape. The result is `(input_gradient, kernel_gradient)`.
The input gradient is ordinary convolution of the upstream signal,
and the kernel gradient reuses the same deterministic contraction with
the original and upstream roles swapped. The forward operation also
supports `tensor_value_grad` and `tensor_vjp`; no padded matrix is built.
