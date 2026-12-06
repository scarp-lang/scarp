# Modular Fibonacci

`bigint_fibonacci_mod(n, m)` evaluates F(n) modulo m exactly for a
nonnegative signed-64-bit index and a strictly positive BigInt modulus.
It works for composite and even moduli. The result is nonnegative and
strictly less than m, including zero for m = 1. Invalid indices and
moduli point to the affected argument.

The loop reads the bits of n from most significant to least significant,
maintaining the two residues for the index prefix k. Doubling uses
F(2k) = F(k)(2F(k+1)−F(k)) and F(2k+1) = F(k)²+F(k+1)². Setting the
next bit advances the pair once. Each operation reduces its result
before the next step. This makes the number of doubling steps
logarithmic in n; it does not make arbitrary-precision multiplication
or reduction constant cost.

For moduli at most 2⁶⁴−1, individual products use exact u128 arithmetic
and reduce each square before summing. This route allocates limbs only
for the result beyond the pre-existing modulus. The wide path uses
charged BigInt products; those products can need up to roughly twice
the modulus digits and are subject to configured digit, cumulative limb
and work limits. This is not a constant-time cryptographic primitive.
