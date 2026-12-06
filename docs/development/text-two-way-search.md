# Metered substring matching

Exact substring queries and replacement share a byte-level two-way matcher.
The two maximal-suffix passes form a critical split and period for the
nonempty needle. Right-side mismatches skip provably impossible starts,
and periodic shifts reuse an already matched prefix. Reverse-find uses a
reverse index over the original bytes; it does not allocate a reversed
string. A full UTF-8 pattern cannot match mid-scalar, so reported byte
locations convert safely to the existing Unicode-scalar indices.

Factorization is prepaid in proportion to the needle. Search charges
candidate probes and byte comparisons individually; first/last index
also charges conversion of the matched prefix to a scalar count. Count
and replacement advance past each full match; reverse-find still sees
overlapping matches. Empty-pattern conventions are unchanged.

Replacement first counts matches to bound the exact result, then runs the
same matcher to write into a charged output buffer. It does not collect
match locations or allocate a separate needle table. The exact metered
cost changes from the older conservative length-product estimate. This
does not assert a wall-time speedup over the host string implementation.
