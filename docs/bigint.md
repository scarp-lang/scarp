# Exact, bounded BigInt integers

BigInt first shipped in [Scarp v0.0.6-alpha.9](https://github.com/scarp-lang/scarp/releases/tag/v0.0.6-alpha.9).
See the [design](proposals/bounded-bigint.md) and [Hindi guide](tutorials/bigint-hi.md).

`integer` remains signed 64-bit, and `float` remains finite binary64. The separate
`bigint` type stores exact signed whole numbers. Its capacity is controlled by
explicit digit, allocation and work limits; it is not unlimited computation.

```scarp
bind number: bigint = bigint("999999999999999999999");
bind next = number + bigint_from_integer(1);
print(next); // 1000000000000000000000
```

| API | Exact signature | Behavior |
| --- | --- | --- |
| `bigint` | `(string) -> bigint` | Parse `[+-]?[0-9]+`; optional sign and ASCII decimal digits only |
| `bigint_from_integer` | `(integer) -> bigint` | Exact conversion of every signed i64, including its minimum |
| `bigint_to_integer` | `(bigint) -> integer` | Exact conversion; E0044 outside the signed i64 range |
| `bigint_abs` | `(bigint) -> bigint` | Nonnegative value sharing immutable magnitude storage |

Leading zeros are accepted. `-000` and `+0` become the same zero. Empty strings,
whitespace, underscores, radix prefixes, Unicode digits, decimal points and
exponents produce E0051. Numeric literals are still checked i64/finite float
literals; no BigInt suffix or oversized implicit literal is introduced.

## Operators and types

Two BigInt operands support `+`, `-`, `*`, `/`, `%`, equality and ordering.
Unary `-` is exact. Quotients truncate toward zero. Remainders have the dividend's
sign (or canonical zero), so `a == (a/b)*b + a%b` for nonzero `b`.

```scarp
bind a = bigint("-100000000000000000001");
bind b = bigint("3");
print(a / b); // -33333333333333333333
print(a % b); // -2
print(bigint_abs(a) > b); // true
```

BigInt never implicitly mixes with `integer` or `float`. Use the explicit
constructors/conversion above; `to_float` and `to_integer` retain their existing
signatures. Bitwise operations and shifts remain i64-only. BigInt-to-float,
decimal arithmetic, arbitrary exponentiation and dedicated BigInt vectors are
not implemented.

`bind`, `var`, same-type assignment, `+=`, `-=`, `*=`, `/=`, `%=` work. Copies
are immutable values: updating one binding cannot change another or a captured
output value. Annotations, function parameters/results, defaults, contracts,
branches and loops use existing syntax and resolution.

```scarp
pure funcra twice(n: bigint) -> bigint {
    return n * bigint_from_integer(2);
}
var n: bigint = bigint("12345678901234567890");
n += bigint("1");
print(twice(n));
```

Exported pure functions may construct/return BigInts across modules. Calls in
module constant initializers remain forbidden: `pub bind n=bigint("123");`
is E0037. Put construction in an exported function. BigInt constant folding
requires a separate compiler-budget design; a `bind` in an entry script is a
runtime binding, not a folded library constant.

## Advanced operations in development

| Built-in | Result and domain |
| --- | --- |
| `bigint_pow(x, exponent)` | Exact power. The integer exponent must be nonnegative. `0^0` yields `1`. |
| `bigint_pow_big(x, exponent)` | Exact power with a nonnegative BigInt exponent. Returns a resource diagnostic if expansion exceeds the available budget. |
| `bigint_gcd(a, b)` / `bigint_lcm(a, b)` | Nonnegative results for signed inputs. `gcd(0,0)` and `lcm(0,x)` yield zero. |
| `bigint_sqrt(x)` | Largest integer whose square is at most `x`. Requires a nonnegative input. |
| `bigint_bit_length(x)` | Bit width of the magnitude, with zero returning `0`. |
| `bigint_to_text(x)` | Canonical signed decimal text. |
| `bigint_from_radix(text, base)` / `bigint_to_radix(x, base)` | Exact signed conversion for integer bases 2 through 36. Input accepts ASCII digits and letters in either case. Output uses lowercase. |
| `bigint_and(a,b)`, `bigint_or(a,b)`, `bigint_xor(a,b)`, `bigint_not(x)` | Signed infinite two’s-complement semantics. |
| `bigint_shl(x,n)` / `bigint_shr(x,n)` | Exact left shift and sign-extending right shift. Shift counts are nonnegative integers. |
| `bigint_pow_mod(x, exponent, modulus)` | Nonnegative residue for a nonnegative integer exponent and strictly positive BigInt modulus. Uses variable-time arithmetic. |
| `bigint_pow_mod_big(x, exponent, modulus)` | Nonnegative residue for a nonnegative BigInt exponent and strictly positive BigInt modulus. Uses variable-time arithmetic. |
| `bigint_divmod(a,b)` | `tuple<bigint,bigint>` with truncating quotient and dividend-signed remainder. Divisor must be nonzero. |
| `bigint_floor_divmod(a,b)` | `tuple<bigint,bigint>` with floor quotient and divisor-signed nonzero remainder. Divisor must be nonzero. |
| `bigint_extended_gcd(a,b)` | `tuple<bigint,bigint,bigint>` holding `(g,x,y)` with `g >= 0` and `a*x+b*y == g`. Both zero returns `(0,0,0)`. |
| `bigint_crt(a,m,b,n)` | `tuple<bigint,bigint>` holding the least nonnegative value congruent to `a` modulo `m` and to `b` modulo `n`, and the positive period `lcm(m,n)`. Moduli must be positive, and inconsistent pairs report a numeric domain diagnostic. |

Radix parsing checks both the original digit count and the result’s decimal
digit count against `--max-bigint-digits`. Radix formatting pays text allocation
and work quotas. Modular multiplication intermediates pay the ordinary BigInt
limits. Run [`examples/bigint_exact.srp`](../examples/bigint_exact.srp) with the
development compiler.

### Floor division (development)

`bigint_floor_divmod(a,b)` returns the exact pair `(q,r)` with
`a = q*b + r`, where `q = floor(a/b)`, `abs(r) < abs(b)`, and a
nonzero `r` has the divisor's sign. For example, `-15` divided by
`4` returns `(-4,1)`, while `15` divided by `-4` returns `(-4,-1)`.

The ordinary `bigint_divmod`, `/`, and `%` still truncate toward
zero with a dividend-signed remainder. A zero divisor is an error for
both forms.

### Jacobi symbol (development)

`bigint_jacobi(a, n) -> integer` takes a signed BigInt numerator and a
positive odd BigInt denominator. It returns `-1`, `0`, or `1`.
The result for `n = 1` is `1`, including when `a = 0`.
For example, `bigint_jacobi(bigint("2"), bigint("15"))` returns `1`.

The algorithm uses quadratic reciprocity and bounded remainder operations,
not factorization. For an odd prime denominator it gives the Legendre symbol.
For a composite denominator, a result of `1` alone does **not** establish
that the numerator is a quadratic residue. The operation is variable-time.

### Kronecker symbol (development)

`bigint_kronecker(a, n) -> integer` extends Jacobi to all signed BigInt
denominators. It returns `-1`, `0`, or `1`. For `n = 0`, the result is
`1` exactly for `a = ±1`, and `0` otherwise. A negative denominator adds
a factor of `-1` only when the numerator is negative. An even denominator
uses the numerator modulo 8 for its factor of 2, and gives zero if both
operands are even. For example, `bigint_kronecker(bigint("3"), bigint("-10"))`
returns `1`.

This operation strips powers of two from the denominator, then uses the
bounded Jacobi algorithm on the odd part. It does not factor the odd part
and is variable-time. Like Jacobi, a result of `1` for a composite
denominator is not by itself proof of a quadratic residue.

### Catalan numbers (development)

`bigint_catalan(n) -> bigint` gives the standard Catalan sequence,
including `bigint_catalan(0) = 1` and `bigint_catalan(9) = 4862`.
It accepts nonnegative `integer` indices, and returns an exact BigInt.

The cancelled recurrence divides before multiplying. It does not expand
the generally larger central binomial coefficient, so the configured
digit limit can equal the Catalan result's exact size. Work and mutable
limb allocations are charged under the normal BigInt limits.

### Permutations with fixed points (development)

`bigint_derangements(n) -> bigint` counts permutations of `n` distinct
items that leave no item in its original position. It returns `1` for
`n = 0` (the empty permutation), `0` for `n = 1`, and `9` for `n = 4`.

`bigint_fixed_point_permutations(n, fixed) -> bigint` counts permutations
with **exactly** `fixed` items in their original positions. Its `integer`
arguments must satisfy `0 <= fixed <= n`. For example, there are six
permutations of four items with exactly two fixed points, but none with
exactly three. The calculation chooses the fixed positions and deranges
only the remaining positions; it never enumerates permutations or forms
`n!`. Both operations obey the normal BigInt digit, allocation, and work
limits, and support pure functions.

### Multinomial counts (development)

`bigint_multinomial(counts: integers) -> bigint` counts distinct
orders of symbols with the listed multiplicities. For example,
`bigint_multinomial([integer: 2, 1, 1])` returns `12`. Empty and
all-zero counts return `1`. Counts must be nonnegative and their
sum must fit a signed `integer`.

The implementation multiplies successive binomial factors in one
bounded decimal-limb buffer, cancelling each exact divisor before
multiplication. It never constructs factorials or materializes any
ordering. The largest group is taken first to minimize the number
of binomial recurrence steps.

### Unordered integer partitions (development)

`bigint_partitions(n) -> bigint` counts the unordered sums of positive
integers that equal the nonnegative `integer` argument. For instance
`bigint_partitions(5)` is `7`: the parts can be `5`, `4+1`, `3+2`,
`3+1+1`, `2+2+1`, `2+1+1+1` or `1+1+1+1+1`. There is one empty
partition of zero. This is not the number of subsets, compositions (where
order matters), or set partitions.

Euler's generalized pentagonal recurrence evaluates about O(sqrt(n)) pairs
per row, counting finite-width limb operations separately. The kernel does
not enumerate the partitions. It pairs positive terms with no-larger
negative terms so intermediate counts stay within the final decimal digit
limit. History metadata counts against the vector allocation budget;
its decimal limbs count against the cumulative BigInt allocation budget.

### Set partitions (development)

`bigint_bell(n) -> bigint` counts the ways to partition `n` distinct
elements into any number of nonempty, unlabeled blocks. For example, its
values for `n = 0, 1, 2, 3, 4` are `1, 1, 2, 5, 15`. Unlike
`bigint_partitions`, which partitions an integer into unordered parts,
`bigint_bell` partitions a labeled set. Its argument must be a nonnegative
`integer`. A rolling Bell triangle recycles the decimal buffers already
present in the preceding row. The algorithm does not enumerate set
partitions; work, row metadata, and decimal-limb buffers are limited
by the execution budgets.

### Set partitions into internally ordered blocks (development)

`bigint_lah(n, k) -> bigint` counts ways to partition `n` distinct items
into exactly `k` unlabeled lists. The order within each list matters; the
order of the lists does not. For example, `bigint_lah(3, 2)` is `6`.
The empty set has one partition into zero lists, while a nonempty set
has none. Arguments must satisfy `0 <= k <= n`. The implementation
cancels the list-order factorial symbolically and updates one bounded
decimal buffer; it does not enumerate partitions or form `n!`.

### Prime factors of a binomial coefficient (development)

`bigint_binomial_prime_valuation(n, k, p) -> integer` returns the exponent
of prime `p` in the exact binomial coefficient `C(n, k)`. The two
`bigint` inputs must satisfy `0 <= k <= n`. The `integer` input `p`
must be prime, checked deterministically. For example, `C(32, 1) = 32`
has valuation `5` at `p = 2`. The value is `0` for `k = 0` or
`k = n`, but the radix is still validated.

Kummer's theorem reduces the computation to the number of base-`p` borrows
in `n - k`. The implementation processes word-sized digit blocks with
explicit work and scratch charges. Neither a factorial nor the potentially
enormous binomial coefficient is constructed.

### Prime factors of a factorial (development)

`bigint_factorial_prime_valuation(n, p) -> bigint` gives the exponent
of the prime `p` in `n!`. The index is a nonnegative `bigint`, and
`p` is a prime `integer`, checked deterministically. For example,
`bigint_factorial_prime_valuation(bigint("10"), 2)` returns the BigInt
`8`. A prime greater than the index gives zero.

The calculation uses Legendre's formula without expanding the factorial.
Its output can exceed the `integer` range, and large calculations use a
single metered limb buffer for base conversion and the final result.

### Stirling numbers of the second kind (development)

`bigint_stirling_second(n,k) -> bigint` counts partitions of an
`n`-element set into exactly `k` nonempty blocks. Its `integer` inputs
require `0 <= k <= n`. There is one empty partition of the empty set.
For example, `bigint_stirling_second(4,2)` returns `7`.

The implementation follows one row of the recurrence, using at most
`min(k,n-k)+1` slots and retaining only states that can contribute.
The work and BigInt limb limits apply; row metadata also counts under
the vector storage limit. The edge cases and the first subdiagonal do
not need a row.

### Powers with BigInt exponents

```scarp
bind exponent = bigint("340282366920938463463374607431768211456");
print(bigint_pow_big(bigint("-1"), exponent)); // 1
print(bigint_pow_mod_big(bigint("-12345678901234567890987654321"),
                        exponent, bigint("4294967291"))); // 3252763948
```

The `integer` exponent APIs still accept signed 64-bit arguments and reject
negative values. The `_big` APIs take a `bigint` exponent. Exact expansion
treats `0^0` as `1` and handles `0`, `1` and `-1` without expanding the exponent.
Power `1` shares the original limbs. For a nontrivial base with `d` decimal
digits and leading digit `p`, the bounded engine checks
`floor(e * (10 * (d - 1) + floor(log10(p^10))) / 10) + 1` as a lower bound on
output digits, using checked integer arithmetic throughout. It checks the
corresponding minimum limb bytes before squaring and continues to charge
all actual intermediate sizes and work. For powers of ten the digit estimate
is exact and the engine constructs the final decimal limbs directly.

The modular API reduces after every product. It handles exponents beyond
`u128` by scanning the existing decimal limbs from most significant to least
significant, updating the residue by `r^(10^9) * x^limb mod modulus` at each step.
This computes the residue without constructing the expanded power or a second
binary exponent. A modulus of `1` gives `0`, including for `0^0`. The ordinary
digit, allocation and work limits still apply to modular intermediates.
Run [the wide exponent example](../examples/bigint_wide_exponents.srp).

## Extended integer utilities (development)

| Built-in | Signature | Contract |
| --- | --- | --- |
| `bigint_digits(n)` | bigint → integer | Decimal magnitude digits; zero has one digit. |
| `bigint_digit_sum(n)` | bigint → integer | Sum of decimal magnitude digits. |
| `bigint_trailing_zeros(n)` | bigint → integer | Decimal trailing zeros of a nonzero magnitude. |
| `bigint_sign(n)` | bigint → integer | -1, 0 or 1. |
| `bigint_is_even(n)`, `bigint_is_odd(n)` | bigint → boolean | Parity, including negative values and zero. |
| `bigint_is_zero(n)`, `bigint_is_positive(n)`, `bigint_is_negative(n)` | bigint → boolean | Canonical signed predicates. |
| `bigint_log2(n)` | bigint → integer | Floor of log2 of the nonzero magnitude. |
| `bigint_factorial(n)` | integer → bigint | Exact factorial for nonnegative integer n; 0! = 1. |
| `bigint_root(n,k)` | bigint, integer → bigint | Floor of the nonnegative kth root; k must be positive. |
| `bigint_is_prime(n)` | bigint → boolean | Exact on successful return; values less than 2 are false. |
| `bigint_is_probable_prime(n)` | bigint → boolean | Deterministic on unsigned 64-bit values; fixed-base strong probable-prime screen above that range. |

```scarp
bind n = bigint_pow(bigint("250"), 1000);
print(bigint_digits(n)); // 2398
print(bigint_factorial(20)); // 2432902008176640000
print(bigint_root(bigint("1000000"), 3)); // 100
print(bigint_is_prime(bigint("97"))); // true
```

Primality up to 2^64-1 uses deterministic Miller–Rabin with seven
established witnesses. Above this bound, exact primality first uses
the probable-prime screen and then performs budgeted trial division if
necessary. A true probable-prime result above the unsigned 64-bit range
is not a primality proof or a cryptographic assurance; bases are fixed,
not randomly selected. Exact primality may report a resource diagnostic
rather than completing a very large proof. All intermediate products,
scratch and work obey existing quotas. These algorithms are not
constant-time.

Factorial uses a balanced product tree. The nth root uses binary search
with bounded exponentiation comparisons and the existing square-root
kernel for degree two. Zero is outside the domain of log2 and trailing
zeros; negative radicands are rejected. Digit count and sign/parity
predicates do not format a string. Digit sum is linear in decimal digits.

```sh
cargo test --locked --offline --test bigint_utilities
```

## Sequences, combinatorics and additional number theory (development)

| Built-in | Signature | Contract |
| --- | --- | --- |
| `bigint_fibonacci(n)` | integer → bigint | F(0)=0, F(1)=1; nonnegative index. |
| `bigint_fibonacci_mod(n, m)` | integer, bigint → bigint | Exact F(n) modulo positive m; 0 ≤ result < m. |
| `bigint_binomial(n,k)` | integer, integer → bigint | Exact combinations for 0 <= k <= n. |
| `bigint_permutation(n,k)` | integer, integer → bigint | Ordered selections for 0 <= k <= n. |
| `bigint_next_prime(n)` | bigint → bigint | Smallest proven prime strictly greater than n. |
| `bigint_is_perfect_square(n)` | bigint → boolean | True for zero and nonnegative perfect squares; false for negatives. |
| `bigint_is_power_of_two(n)` | bigint → boolean | True only for positive integer powers of two, including 1. |
| `bigint_reverse(n)` | bigint → bigint | Reverse magnitude digits; preserve sign and normalize leading zeros. |
| `bigint_is_palindrome(n)` | bigint → boolean | Nonnegative canonical decimal palindrome; negatives are false. |
| `bigint_min(a,b)`, `bigint_max(a,b)` | bigint, bigint → bigint | Signed ordering, returning a shared immutable operand. |
| `bigint_mod_inverse(a,m)` | bigint, bigint → bigint | Least nonnegative inverse; m > 1 and gcd(a,m)=1 required. |
| `bigint_ratio_cmp(a,b,c,d)` | bigint, bigint, bigint, bigint → integer | Exact ordering of `a/b` and `c/d` as -1, 0 or 1. Denominators may be negative but not zero. The continued-fraction comparison never forms a cross product. |

```scarp
print(bigint_fibonacci(100)); // 354224848179261915075
print(bigint_fibonacci_mod(9223372036854775807, bigint("17"))); // 13
print(bigint_binomial(10, 3)); // 120
print(bigint_permutation(10, 3)); // 720
print(bigint_next_prime(bigint("100"))); // 101
print(bigint_mod_inverse(bigint("3"), bigint("11"))); // 4
```

Fibonacci uses fast doubling, combinations cancel common factors before
multiplication, and permutations use a balanced product tree. Prime search
uses exact primality rather than silently accepting probable primes. Decimal
reversal works directly on limbs without materializing a string. Modular
inverse uses extended Euclid; this variable-time routine is not a
constant-time cryptographic primitive. All operations remain subject to
work, digit and cumulative allocation quotas, including intermediates.
For very large prime candidates, a resource diagnostic is possible.

```sh
cargo test --locked --offline --test bigint_sequences_extended
```

## Resource limits

| Resource | Default | Contract |
| --- | --- | --- |
| `--max-bigint-digits` / `ExecutionOptions.max_bigint_digits` | 10,000 | Raw input digits including leading zeros and normalized result digits; sign excluded, zero needs one digit |
| Implementation digit ceiling | 1,000,000,000 on 64-bit; 10,000,000 otherwise | CLI rejects larger requested limits; embedding limits are clamped to the platform ceiling |
| `--max-bigint-bytes` / `ExecutionOptions.max_bigint_bytes` | 8,388,608 | Cumulative newly reserved u32 limb payload, including scratch; four bytes per reserved limb |
| `--max-steps` | 1,000,000 | Shared deterministic dispatch, arithmetic and formatting work |
| `--max-capture-bytes` | 16,777,216 | Each output snapshot charges 64 plus max(limb bytes, printed digit/sign bytes) |

Input strings also obey the existing per-string/cumulative text limits and source
module caps. Parsing one million digits is permitted only with suitable limits;
default work/digit limits are intentionally smaller. Zero limits are allowed;
a zero digit limit prevents BigInt construction. Reusing a shared value or
changing its sign does not reserve another magnitude. Retirement does not refund
cumulative allocations. Quotas cover logical payload reservations, not Arc/Vec
metadata, allocator rounding, compiler memory or total RSS. `try_reserve_exact`
handles limb reservation failure, but process-wide allocator failure for small
metadata allocations is not recoverable, consistent with other Scarp values.

```sh
scarp exec --max-bigint-digits 1000000 --max-bigint-bytes 8388608 --max-steps 10000000 large.srp
scarp check --max-bigint-digits 1000000 --max-steps 10000000 large.srp
```

`exec`/`run` execute and print. `check` executes selected paths silently with the
same resource/error semantics. `verify` checks syntax/names/types statically;
it neither validates decimal constructor contents nor accepts runtime budget
flags. Arithmetic, conversion, malformed input and quota failures leave both
program output streams empty. Later I/O failures retain the existing writer
contract and cannot roll back completed writes.

## Algorithms and costs

Let `n`, `m` be base-10^9 limb counts and `d` raw input/printed decimal digits.
The magnitude uses canonical little-endian u32 limbs with a separate sign.
The algorithms use dependency-free safe Rust with checked buffer-byte
calculations. Large balanced multiplication uses size-decreasing recursion;
individual schoolbook and division kernels do not allocate inside their loops.

| Operation | Algorithm / complexity | Prepaid kernel work (excluding dispatch) |
| --- | --- | --- |
| Parse | Decimal chunks, O(d) | max(d, 1) |
| i64 construction | At most three limbs | 3 |
| Add/subtract | Carry/borrow, O(max(n,m)) | 3*max(n,m)+1 |
| Multiply | Schoolbook for small/unbalanced products; Karatsuba for balanced products with at least 64 limbs per operand; low zero limbs factored out | Schoolbook n*m+n+m+1; larger products also prepay scanning, recursive work and linear recombination |
| General divide/remainder | Binary search per quotient digit, O((n-m+1)*m*log2(10^9)) | max(n,m), then 64*(n-m+1)*m+4*n |
| One-limb divisor | High-to-low long division, O(n) | max(n,m), then n |
| Compare | Signed lexicographic magnitude, O(max(n,m)) worst case | max(n,m,1) |
| Print | Direct decimal chunks, O(d), no conversion buffer | d |

For a one-limb divisor, `/` reserves only the quotient buffer and `%` reserves
one result limb for a nonzero remainder. General division also reserves two
scratch buffers for the current remainder and trial product. Both operators
prepay the same work. Capacity charges can
exceed the normalized result's payload (for example an addition's carry limb).
Actual result digits are checked after normalization. Work counts
are deterministic implementation costs, not CPU instruction counts or timing
guarantees. Large operations may be refused even when values fit the digit cap. Balanced
multiplication uses Karatsuba's three recursive products (approximately
O(n^1.585) for comparable dense operands); low zero limbs are removed before
multiplication and restored in a budgeted buffer. Division remains quadratic.
No claim is made about practical million-digit general multiplication or division.

## Larger exact powers

The default limits are unchanged. The opt-in ceiling is one billion decimal digits on 64-bit targets and ten million on smaller address-space targets. To calculate a 23,980-digit result, put
`print(bigint_pow(bigint("250"),10000));` in `large.srp` and run:

```sh
scarp exec --max-bigint-digits 100000 --max-bigint-bytes 67108864 --max-steps 100000000 large.srp
```

Powers of ten use direct decimal-limb construction rather than repeated
multiplication, including negative bases whose magnitude is a power of ten.
For an opt-in ten-million-digit result, use `bigint_pow(bigint("10"),9999999)`
and print the BigInt directly:

```sh
scarp exec --max-bigint-digits 10000000 --max-bigint-bytes 67108864 --max-steps 100000000 large.srp
```

The default capture budget permits a single ten-million-digit output, but
`bigint_to_text` still obeys the separate one-MiB per-string limit. This is not
a guarantee for arbitrary dense ten-million-digit powers. The integration
suite includes a 100,000-digit decimal power, a result beyond the former
one-million-digit ceiling, independent exact-power reference comparisons and
opt-in million- and ten-million-digit output cases:

```sh
cargo test --locked --offline --test bigint_scalable
cargo test --locked --offline --test bigint_scalable million_digit_decimal_power_is_exact -- --ignored
cargo test --locked --offline --test bigint_scalable ten_million_digit_decimal_power_is_exact -- --ignored
```

### Billion-digit experimental stress case (64-bit only)

For `bigint_pow(bigint("10"),999999999)`, the direct decimal construction
requires 111,111,112 u32 limbs (444,444,448 bytes, approximately 424 MiB),
plus process overhead. Printed output is one billion decimal bytes plus a
newline. Do not render this in an interactive terminal; use a file or a
counting writer. Ensure adequate RAM and disk space first.

```sh
scarp exec --max-bigint-digits 1000000000 --max-bigint-bytes 536870912 --max-steps 2000000000 --max-capture-bytes 1100000000 large.srp > large.txt
```

The default output capture quota is too small for this case. Large zero runs
are emitted in fixed-size chunks without constructing a billion-byte string.
The separate one-MiB string cap still applies to `bigint_to_text`. The opt-in
test checks each output byte with a counting writer, rather than storing a
second billion-byte copy. It is intentionally ignored in ordinary CI:

```sh
cargo test --release --locked --offline --test bigint_scalable billion_digit_decimal_power_streams_exact_output -- --ignored
```

The ceiling is not a performance guarantee for arbitrary dense products,
division, bitwise conversion or powers. Work and cumulative allocation limits
continue to apply. The billion-digit test requires explicit high-memory
validation before advertising actual runtime capacity.

## Rust embedding and validation

Use `numeric::evaluate_with_options` for standalone typed built-ins with the
same work, text, vector and BigInt quotas. Existing `numeric::evaluate` keeps its
historical work-only policy for older kernels; new BigInt calls use the default
BigInt digit/byte limits. `Value::as_bigint()` exposes an immutable `BigInt`
with exact `to_integer`, digit/sign/zero and logical payload inspection.

Existing primitive type IDs are preserved by appending the new type. Rust hosts
with exhaustive `Value`/`PrimitiveType` matches need a BigInt arm, and exhaustive
`ExecutionOptions` literals need the two new fields or `..Default::default()`.
`ExecutionLimits { max_steps, max_prints }` stays unchanged. Native C11 and ELF64
backends reject BigInt with E0049 instead of narrowing it.

```sh
cargo test --locked --offline --test bigints --test bigint_modules_cli
cargo build --locked --offline
python3 scripts/test_bigint.py target/debug/scarp
python3 scripts/test_bigint.py target/debug/scarp --large
cargo bench --locked --offline --bench bigint -- --quick
cargo bench --locked --offline --bench bigint -- --large
```

The seeded Python oracle independently checks signed arithmetic/comparisons.
`--large` runs controlled linear-operation fixtures through one million digits;
it is opt-in and explicitly adjusts Python's own conversion safeguard. Ordinary
CI does not perform million-digit stress tests. Benchmarks compile once and
measure real interpreter execution including constructors; they do not pretend
to isolate arithmetic-only cost or physical peak memory. Further multiplication optimization, faster division and detailed allocator/RSS
profiling remain later optimization work.

Runnable examples: [arithmetic](../examples/bigint_arithmetic.srp),
[Fibonacci/factorial](../examples/bigint_sequences.srp), and
[module functions](../examples/bigint_module.srp), each with exact stdout fixtures.

### Permutations with an exact inversion count

`bigint_inversion_count(n, k) -> bigint` counts permutations of `n` distinct
items with exactly `k` inverted pairs (a larger item before a smaller one).
For example, the counts for three items at indices 0 through 3 are 1, 2, 2, 1.
Both arguments must be nonnegative; indices above the maximum count return
zero. At size zero, the empty permutation has no inversions.

The bounded algorithm exploits reversal symmetry and computes only reachable
coefficients in two reusable rows. Inserting the next largest item gives a
sliding window of inversion counts; it does not enumerate permutations.
