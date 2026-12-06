# Range-aware population variance on tensor axes

The variance and its explicit reverse pass operate per existing row-major
axis group, without transposing or retaining intermediate group buffers.

For exclusively nonnegative or nonpositive samples, shift by the endpoint
nearest zero before computing a scaled mean. For a mixed-sign group, use
zero so an individual subtraction cannot overflow. Population variance is
`S * (S * mean((d/S - mean(d/S))²))`, where `d = x - origin` and `S` is
the largest absolute offset. This ordering avoids squaring `S` as an
intermediate, and centering no longer first rounds the physical mean.

For the reverse pass, fuse `n*d - sum(d)` before applying `2/n²` and the
upstream value. If the physical sum or numerator overflows, do the same
calculation in scale-normalized coordinates and combine the remaining
floating-point exponents before rounding the gradient. A subnormal
intermediate can then contribute to a normal gradient when the upstream
value is large. The forward operation still reports E0031 if the final
physical variance overflows. An explicit VJP can return finite gradients in
such a case, but reverse-mode differentiation of an overflowing primal does
not waive the primal error.

The kernels enforce the original shape and payload limits and charge for
the additional scans and exponent handling. The arithmetic remains
approximate binary64; it is not a correctly rounded variance theorem.
