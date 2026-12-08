# Tagged variants and exhaustive matches

A variant names mutually exclusive cases. Each case has zero or one payload. A record or
tuple can carry several pieces of data in one payload.

```scarp
variant Lookup { Missing, Found(string) }

pure funcra describe(value: variant Lookup) -> string {
    match on value {
        case Missing { return "No result"; }
        case Found(text) { return text; }
    }
}

print(describe(new Lookup::Found("Scarp")));
```

The compiler checks the subject once and validates every arm. A tagged arm matches that
case. `case Found(_)` explicitly discards its payload. [Structured patterns](source-patterns.md) can unpack tuple, fixed-array, and record payloads. `case _ { ... }` handles remaining
cases and must be last. Duplicate arms, unreachable wildcards, and missing cases produce
diagnostics. A payload binding is immutable and local to its arm. When every arm returns,
the match can satisfy a function's return requirement.

Use `pub variant` to export a type, `variant module.Lookup` in annotations, and
`new module.Lookup::Found("Scarp")` to construct it. A public variant can use public
nominal payload types. Source records, variants, tuples, and fixed arrays share the
existing bounds for acyclic composite layouts. A variant has up to 32 cases. Values
compare by nominal type, case, and payload. A payload is shared when its variant is
copied. The `--max-tuple-bytes` allowance covers tuple, record, and variant allocations.

Run the typed submission example with `scarp exec examples/variant_validation.srp`.
The interpreter supports matching and construction. The scalar native backends report
E0049 for these operations. Module inventory JSON uses schema 5 when the graph contains
variant declarations.

[Concrete Option and Result](../option-result.md) use the same checked case
tables. Expression matches, nested variant tests, guards, and native aggregate
lowering remain future work.

## Exact fixed-width integer cases

A fixed-width integer subject can use the same literal cases as an ordinary
`integer`. The subject type determines the permitted range; case literals do
not introduce implicit conversions elsewhere and can use decimal, binary, or
hexadecimal spelling.

```scarp
bind flags = to_u64(bigint("18446744073709551615"));
match on flags {
    case 0 { print("none"); }
    case 0xffffffffffffffff { print("all"); }
    case _ { print("partial"); }
}
```

The full `i128` and `u128` ranges are supported. All arms are range-checked at
compile time, even if the subject is a constant. Different spellings of the
same number are duplicates, including `-0` and `0`. A wildcard must be last
when present. The interpreter retains source-order dispatch and a bounded
work charge per tested literal. This does not add native fixed-width dispatch.

A closed integral interval uses the contextual word `through`. Both endpoints
are required and included:

```scarp
match on to_i8(-2) {
    case -128 through -1 { print("negative"); }
    case 0 { print("zero"); }
    case 1 through 127 { print("positive"); }
}
```

Endpoints are checked against the subject type. A reversed interval or an
overlap with any previous literal or interval is a compile-time error, with
the earlier selection indicated in the diagnostic. Distinct adjacent
intervals may appear in any order. For ordinary `integer` and explicitly sized
integers, omit `case _` only when the literals and intervals cover the entire
type. If coverage is incomplete, the diagnostic names the first uncovered
value. Coverage checks compare interval boundaries without expanding values,
even for `i128` and `u128`. Each interval still consumes two work units when
tested in source order. This is for the interpreter, not native code.

## Exact decimal cases

A `decimal` subject supports exact suffixed cases and closed intervals.
`case -0.25d through 0.75d` includes both bounds, without passing through a
binary float. Both bounds must have the decimal suffix; the bare integer
`0` and binary float `0.0` are not interchangeable with `0.0d`.

Different decimal spellings of the same number (including trailing zeros and
negative zero) are duplicates. Intervals and literal cases may not overlap.
Precision and scale limits also apply to unselected endpoints. Use a final
`case _` to cover remaining values. This interpreter feature does not add
native decimal dispatch.
