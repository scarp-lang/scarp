# Linear and bilinear tensor resizing

- `tensor_resize_linear(input, width, align_corners)` resizes the final axis.
- `tensor_resize_bilinear(input, height, width, align_corners)` resizes the
  two trailing axes. Other axes are independent batches.

Extents are integer literals. Pass a Boolean for the coordinate rule:
`true` aligns corners, and `false` uses clamped half-pixel centers. A
size-one output selects the first source coordinate. An output with any
zero extent performs no interpolation.

Append `_backward` and pass the upstream tensor after the Boolean to get
an input-shaped derivative. The tensor tape also supports both methods;
use a Boolean literal or named Boolean binding for its coordinate flag.
An empty seed produces only zeros with the exact input shape.
