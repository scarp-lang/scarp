# Source training: scalar gradients, schedules and Adamax

These operations apply to the checked Scarp interpreter. Native code generation
continues to use its existing explicit capability checks; none of the new
operations silently falls back to a different execution mode.

## Scalar gradients

`value_grad(parameter, expression)` retains its existing pair of floats.
`value_grad_many(p1, p2, ..., expression)` accepts one to 64 distinct named
float bindings and returns `(float, vector)`. The vector has one partial
derivative per listed parameter, in source order. The expression is evaluated
on a single bounded reverse tape, so all partial derivatives correspond to the
same old parameter values. Unlisted float bindings are held fixed; listed
bindings disconnected from the expression receive zero.

```scarp
var x = 2.0;
var y = 3.0;
bind result = value_grad_many(x, y, x*x + x*y + y*y);
print(result[0]);              // loss: 19.0
print(result[1]);              // derivatives: [7.0, 8.0]
x = x - 0.1 * result[1][0];
y = y - 0.1 * result[1][1];
```

The same arithmetic and scalar activation restrictions as `value_grad` apply.
Parameter arguments must be names, not arbitrary expressions, and repeated
parameters are rejected. Gradient graphs, result vectors and work are charged
against the same evaluation limits. Result vectors are immutable snapshots.

New scalar calls, usable both directly and in differentiation:

| Function | Domain and derivative |
|---|---|
| `scalar_abs(x)` | All finite x; sign derivative with zero subgradient at 0 |
| `scalar_sqrt(x)` | x >= 0; derivative 1/(2 sqrt(x)), undefined at zero for nonzero cotangent |
| `scalar_log1p(x)` | x > -1; derivative 1/(1+x) |
| `scalar_expm1(x)` | Finite representable exp(x)-1; derivative exp(x) |
| `scalar_softplus(x)` | Stable max(x,0)+log1p(exp(-abs(x))); derivative sigmoid |
| `scalar_softsign(x)` | x/(1+abs(x)); derivative 1/(1+abs(x))² |
| `scalar_sin(x)` | Radians; derivative cos(x) |
| `scalar_cos(x)` | Radians; derivative -sin(x) |
| `scalar_stop_gradient(x)` | Identity forward value; zero derivative across this branch |

A zero cotangent does not require evaluating a singular derivative. Domain
errors and nonfinite results are diagnosed before output is published.

## Learning-rate schedules

Each function returns a float and takes a nonnegative integer step as the
final argument (step zero is the initial rate). Schedule parameters are checked
by the same host implementation used by optimizer schedules. Step counts,
intervals and restart periods must be positive where applicable; rates must
be finite and nonnegative. Decay multipliers gamma lie in [0,1].

| Call | Behavior |
|---|---|
| `lr_constant(rate, step)` | Same rate at all steps |
| `lr_linear_warmup(start, end, steps, step)` | Linear interpolation then hold |
| `lr_exponential(initial, gamma, step)` | initial × gamma^step |
| `lr_inverse_time(initial, decay, step)` | initial/(1+decay×step) |
| `lr_step_decay(initial, gamma, interval, step)` | Multiply by gamma each complete interval |
| `lr_cosine(initial, minimum, steps, step)` | Cosine decay clamped to minimum |
| `lr_polynomial(initial, end, steps, power, step)` | Polynomial decay clamped to end |
| `lr_cosine_restarts(initial, minimum, first_period, multiplier, step)` | Cosine cycles, with integer growing periods |
| `lr_warmup_cosine(start, peak, minimum, warmup_steps, total_steps, step)` | Linear warmup, then cosine decay |

A schedule is computed from the supplied step rather than hidden mutable
state, so resumed training can use the absolute checkpoint step. Very large
exponential decay and inverse-time parameters use a scaled computation when
a naive intermediate would overflow or underflow.

## Adamax

`tensor_adamax_init(weights, beta1, beta2, epsilon)` creates the state
`(momentum, infinity_norm, step, beta1, beta2, epsilon)`. Both tensor state
buffers match the weights' static shape, initially zero.

`tensor_adamax(weights, gradients, state, rate)` returns a pair of newly
updated weights and state. Shape mismatches are rejected at compile time;
malformed checkpoint moments, invalid parameters and exhausted counters are
diagnosed. The caller is responsible for checkpoint provenance: state tuples
from other optimizers should not be exchanged.

Each step uses the classical Adamax recurrence:
- m = beta1 * m + (1-beta1) * gradient
- u = max(beta2 * u, abs(gradient))
- weights = weights - rate * (m/(u+epsilon)) / (1-beta1^step)

Adamax does not need to square gradients, allowing some extreme finite inputs
that would overflow a squared-moment optimizer. A zero learning rate still
updates the moments and step counter.

See [scalar_scheduled_training.srp](../examples/scalar_scheduled_training.srp)
for multi-parameter scalar training and
[adamax_training.srp](../examples/adamax_training.srp) for tensor gradients
with an absolute-step learning-rate schedule.