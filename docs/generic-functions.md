# Generic functions

A file-level `funcra` can declare up to 64 type parameters in angle brackets.
Each parameter names one exact Scarp value type for an invocation. Type
parameters are visible in the signature, defaults, contracts, and body. Function
result types are still declared with `->`.

```scarp
pure funcra identity<T>(value: T) -> T {
    return value;
}

pure funcra pair<A, B>(first: A, second: B) -> tuple<A, B> {
    return (first, second);
}

pure funcra square<T: Numeric>(value: T) -> T {
    return value * value;
}

print(identity(100), identity("Scarp"), identity(true), identity(3.14));
print(pair::<integer, string>(100, "Scarp"));
print(square(0.1d));
```

Use the existing type names, such as `integer` and `string`, and Scarp's
`tuple<A, B>` annotation. Explicit type arguments use `::<...>` after the
function name. This keeps a call distinct from comparisons such as
`low < high` and uses the same angle-delimiter handling as nested collection
types. Imported functions use `alias.name::<...>(...)`.

## How inference works

Scarp matches explicit value arguments against the declared parameter types.
It can infer through tuples, fixed arrays, lists and maps. A generic map key
must declare the MapKey constraint. Both the key and value types then
participate in inference. Array lengths, tuple arity and concrete map keys
must agree. Repeated uses of a type parameter must infer the same type.
Numerical types preserve their own precision and overflow behavior.

A declared binding type, assignment target, return type or parameter default
can supply remaining type arguments from the expected result. A function
parameter whose type is independent of the callee's type parameters can guide
an argument call. Record fields and variant case payloads also supply their
declared types, including the payloads of Option and Result. The expected type
passes through grouping, conditional result branches, and corresponding
collection elements when the surrounding type is known. In a tuple, array,
list, or map argument, a known component can guide a nested call even if a
sibling component still needs to infer a type. Unknown components are not
guessed: the complete argument shape and every inferred constraint must still
match. Omitted value arguments are evaluated as usual after the concrete type
is selected.

```scarp
pure funcra empty<T>() -> list<T> {
    return [list: <T>];
}

bind names: list<string> = empty();
bind counts = empty::<integer>();

record Names { values: list<string> }
bind initial = new Names { values: empty() };
```

After explicit type arguments determine a call's declared return type, that
type can guide an unresolved sibling. A statically known record field or
collection element can supply the same kind of evidence. An ordinary concrete
sibling (such as a literal or a named binding) still supplies its established
context even when an explicit result or projection conflicts with it. The
conflicting expression is still rejected by the usual type check. If no
ordinary concrete type is known, explicit-result and projection hints must
agree before they can guide an unresolved sibling. Tuple projection
requires a nonnegative integer literal in range, exactly as in an ordinary
tuple expression. These hints determine types only: arguments, indices,
constructors, constraints and purity are checked normally; no value is
evaluated to find a type.

```scarp
pure funcra size<T>(items: list<T>, example: T) -> integer {
    return list_len(items);
}

record Sample { value: boolean }
bind sample = new Sample { value: true };
bind values = [array: "red", "blue"];

print(size(empty(), identity::<integer>(7)));
print(size(empty(), sample->value));
print(size(empty(), values[0]));
```

The same evidence can guide checked collection fallbacks. For example,
`array_get_or(identity::<array<option<integer>, 0>>([array: <option<integer>>]),
0, missing())` can determine the type of `missing()` if it returns
`option<T>`. Unknown result types are still not guessed by executing or
speculatively specializing the receiver.

Use an explicit type argument for a call such as `print(empty());`, where
neither a value argument nor an expected result determines `T`. Supply either
all type arguments or none. Scarp resolves input expressions from the inside
out. If the outer call cannot supply the required type for an inner call,
use an explicit argument such as `outer(empty::<integer>())`.

## Constraints

| Constraint | Accepted types | Operations |
| --- | --- | --- |
| Omitted | Any non-unit value type | Forwarding, equality, storage, and composition with compatible types |
| `Numeric` | `integer`, fixed-width integers, `float`, `decimal`, `bigint` | Addition, subtraction, multiplication, division, unary negation where the type supports it, and ordering |
| `Comparable` | Numeric types and tuples whose members are recursively comparable | Ordering, including the existing lexicographic tuple ordering |
| `Integral` | `integer`, fixed-width integers, and `bigint` | Numeric operations and remainder (`%`, `%=`) |
| `Bitwise` | `integer` and fixed-width integers | Integral operations, `~`, `&`, `\|`, `^`, `<<`, `>>`, and their assignment forms |

The `MapKey` constraint accepts `integer`, `boolean`, and `string`;
development builds additionally accept `bigint`.
It is independent of numeric, ordering, integral, and bitwise constraints;
canonical map ordering does not grant generic source ordering operations.

The body is checked against its declared constraints, including when it is
unused. A `Comparable` parameter can be ordered but cannot be multiplied.
`Bitwise` satisfies `Integral`, which satisfies `Numeric`, which satisfies
`Comparable`. A shift count has type `integer`. After specialization,
the operators use the concrete type's existing overflow, division-by-zero
and shift-range rules. Purity, argument order, defaults, contracts and lexical
scopes follow ordinary [`funcra` rules](functions.md).

```scarp
pure funcra residue<T: Integral>(value: T, modulus: T) -> T {
    return value % modulus;
}
pure funcra low_bits<T: Bitwise>(value: T, mask: T) -> T {
    return (value >> 1) & mask;
}
print(residue(bigint("10000000000017"), bigint("5")));
print(low_bits(to_u8(86), to_u8(15)));
```

Explicit type arguments on an outer call can also determine the types
of its arguments. For example, `size::<integer>(empty())` can infer the
element type of `empty()` when `size` takes a `list<T>`. The expected
result can guide any parameter type it fully determines. Other type arguments
can still be inferred from supplied values.

## Option and Result payloads

Generic functions can construct and accept `option<T>` and `result<T, E>`.
Type inference descends into their payload types, including nested applications.
Use the existing `new` and `match on` forms.

```scarp
pure funcra present<T>(value: T) -> option<T> {
    return new option<T>::Some(value);
}

pure funcra unpack<T>(value: option<T>, fallback: T) -> T {
    match on value {
        case Some(item) { return item; }
        case None { return fallback; }
    }
}

print(unpack(present("Scarp"), "missing"));
```

The specialized type has the same case layout and semantic identity as the
equivalent concrete Option or Result type. The usual exhaustiveness and result
propagation rules apply. A Result propagated with `?` requires an identical
error type.

## Compilation and execution

The resolver validates each generic body with distinct type parameter identities.
It then lowers the concrete instances requested by entry code and ordinary
functions. One instance is retained per declaration and canonical list of
type arguments. Direct and mutual recursion reuse a previously requested
instance. Type-changing recursion is allowed within the same specialization
and type-shape budgets. The compiler reports a diagnostic when expansion
exceeds 256 distinct instances, 4 MiB of expanded source, 250,000 expanded
plan nodes, or existing type and shape limits.

Each instance uses normal interpreter frames and
[Lifetime](memory-lifetimes.md). Returned strings, lists and other immutable
values keep their existing shared backing storage. The concrete plans use the
same runtime budgets and diagnostics as ordinary functions. Tooling can inspect
source signatures and count retained instances with
`ResolvedProgram::generic_specialization_count()`.

Generic source calls run in the interpreter. The experimental Linux x86-64
ELF64 entry emitter can also lower pure, nonrecursive integer specializations
through an ordinary pure integer entry wrapper. It validates every eligible
concrete body against the existing scalar IR and native work and stack limits.
Rust embedding can invoke a concrete Scarp wrapper. User-defined generic
records, variants and aliases, callable values, user-defined constraints, and
native composite specializations remain future work. Concrete records and variants, including already concrete
`option<integer>` and `result<integer, string>`, can be passed as type arguments.
