# Stable temperature-controlled softmax

> **Published in Scarp `v0.0.6-alpha.3`.** Download the verified
> [GitHub prerelease](https://github.com/scarp-lang/scarp/releases/tag/v0.0.6-alpha.3)
> for Windows, Linux and macOS. These functions are absent from earlier
> `v0.0.6-alpha.2` binaries.

Two pure, fully typed built-ins extend Scarp's finite numerical vector support
for model inference and log-probability evaluation:

| Built-in | Signature | Meaning |
| --- | --- | --- |
| `softmax_temp(scores, temperature)` | `vector, float -> vector` | Probabilities proportional to `exp(score / temperature)` |
| `logsoftmax_temp(scores, temperature)` | `vector, float -> vector` | Natural-log probabilities for the same distribution |

`temperature` is a finite **strictly positive float**. At `1.0`, these
correspond to existing `softmax` and `logsoftmax`. Smaller positive values
concentrate probability on higher scores; larger values flatten the
distribution. These are deterministic transformations, **not** RNG sampling,
nucleus/top-p decoding or a model runtime.

A separate [Top-P nucleus selection](nucleus-selection.md) development API
accepts normalized probabilities produced by this kernel, returning a stable
candidate prefix without random sampling. It is not part of alpha.4.

## Runnable example

```scarp
print(softmax_temp([2.0, 2.0], 0.5)); // [0.5, 0.5]
print(logsoftmax_temp([5.0], 2.0)); // [0.0]

bind logits = [1.0, 4.0, 4.0, 2.0];
print(topk(softmax_temp(logits, 0.5), 3)); // [integer: 1, 2, 3]
```

The complete [example](../examples/temperature_softmax.srp) is included
in both Unix and Windows compiler checks. It composes naturally with
[deterministic Top-K ranking](topk-selection.md).

## Numerical stability and diagnostics

The implementation subtracts the greatest original score **before**
temperature scaling, and uses compensated accumulation for the exponential
normalizer. When subtraction of opposite-sign binary64 extremes would overflow,
it instead scales the finite operands before subtracting them. This can recover
representable differences for large temperatures and avoids treating a
legitimate finite probability as zero.

Only representable finite values are stored. Very low temperatures can
legitimately underflow some *probabilities* to zero; if a corresponding
log-probability cannot be represented as finite binary64, `logsoftmax_temp`
returns **E0031** instead of storing infinity. Empty score vectors and
nonpositive temperatures return **E0034**, with invalid temperatures attributed
to the source's temperature argument. Type mismatches return **E0015** and
incorrect arity returns **E0024**.

Each invocation prepays **4 × vector length** numerical work steps
(E0017 if exceeded), and allocates exactly **8 × length bytes** for a new
immutable result vector (cumulative vector budget E0036 if exceeded).
In `softmax_temp` and ordinary `softmax`, a nonzero subnormal exponential
with a normalizer greater than one prepays four extra steps. Factoring the
exponential into two normal factors on that path avoids prematurely rounding
its weight. Truly unrepresentable probabilities can still round to zero, and
the log kernels do not use this retry.
Input vectors are never modified; immutable visible windows work without
copying their backing storage. All output remains transactional on failure.

No new dependencies, public native compilation API, package-release tag or
language-syntax changes are part of this development feature.
