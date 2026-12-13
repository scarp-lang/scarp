# Static type introspection: type_of

Development feature (interpreter path; not a published release).

`type_of(expression)` returns a string describing the expression's resolved
static source type, using the compiler's existing type display format.

```scarp
bind number = 10;
print(type_of(number));      // integer
print(type_of(0.25d));       // decimal
print(type_of((10, "text"))); // tuple<integer, string>

pure funcra describe<T>(value: T) -> string {
    return type_of(value);
}
print(describe(true));       // boolean
```

- Exactly one positional value expression; unit operands and explicit type
  arguments are not accepted.
- The operand must pass ordinary name resolution, type checking, generic
  inference and effect restrictions. It is not evaluated: for example,
  `type_of(1 / 0)` produces `"integer"` without executing division.
- Concrete generic specializations use their substituted type. Typed expression
  metadata exposes the interned pure operand-type-to-string signature.
- Static analysis still traverses the operand; effect restrictions and conservative
  call-graph metadata are retained even when evaluation is skipped.
- Structural types use the compiler's existing display spelling, not a new
  type serialization format or stable reflection ABI.
- Like other builtins, a user-defined function with the same name takes priority.
- The interpreter accounts for output text allocation through its usual limits.
- The existing native scalar subset and module-constant restrictions are
  unchanged. Native emission of this builtin is not supported.

See the [executable example](../examples/type_introspection.srp) and its
[expected output](../examples/type_introspection.stdout). The regression suite
also checks imported generic functions, defaults, contracts, unevaluated input,
and cumulative text payload accounting. This feature does not change the
existing purity rules or introduce general compile-time execution.

### Input is not consumed

For the built-in form, an input expression only contributes its type. The
following program prints the word `string` and then the **first** input line:

```scarp
print(type_of(read_line()));
print(read_line());
```

Whether input comes from the terminal or from a file, only the second line
uses an input read. For file input, save the program as `first_line.srp` and run
`scarp exec --max-input-reads 1 --input-file input.txt first_line.srp`.

Focused regression tests: `cargo test --locked --test type_introspection`.
