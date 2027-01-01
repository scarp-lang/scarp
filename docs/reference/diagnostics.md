# Diagnostic reference

## Source locations and formats (alpha.9 development)

Human diagnostics can show the first two and last affected source lines of
a multiline span, with omitted lines indicated between them. Tabs expand
to four-cell tab stops in the excerpt. Terminal cell widths are an
approximation; the reported line and column are still measured independently
of the terminal font. Filenames and source excerpts escape terminal control
characters.

The existing JSON schema is unchanged: one object per diagnostic line
on stderr, with `schema_version`, `severity`, `code`, `message`,
`primary`, `related`, and `help`. Source positions are 1-based Unicode
scalar columns and spans are half-open UTF-8 byte ranges. Missing or invalid
locations are null, not fabricated; JSON omits highlighted source excerpts.
The Rust diagnostic registry adds category and severity metadata without
renumbering the existing codes or adding new warnings to compiler output.

Use the error code to identify the class of failure, then use the source location
and help to repair it. Codes `E0001` through `E0009` exist in v0.0.1; the remaining
codes through `E0015` are available in v0.0.2. Beta.1 adds `E0016` through
`E0019`; published beta.2 retains those assignments and adds contextual
declaration/assignment repair help. E0020–E0029 cover functions, E0030–E0036
cover numerical values/budgets, and published 0.0.5-alpha.1 adds
E0037 through E0043 for modules. Published alpha.2/alpha.3 add scalar/text,
integer-bit, semantic-type and text-allocation codes E0044 through E0048.
E0049 identifies the experimental C11 embedding subset published in alpha.5.
E0050 applies to the unreleased, opt-in symbol navigation index. Existing code
assignments are preserved. `scarp explain E####` prints general repairs without
loading source; see [developer tooling](../module-json.md).

## Opt-in syntax diagnostics for Rust tools

The ordinary `parse`, `compile`, and execution APIs still reject a source
file at its first diagnostic. Rust editor and inspection clients that need
several independent syntax errors can use the bounded
`scarp::parser::diagnose` API:

```rust
let report = scarp::parser::diagnose("bind x = ; var y = ;");
assert_eq!(report.diagnostics.len(), 2);
assert!(report.complete);
for diagnostic in report.diagnostics {
    println!("{}: {}", diagnostic.kind.code(), diagnostic.message);
}
```

The scan reports at most `scarp::parser::MAX_SYNTAX_DIAGNOSTICS` (32)
diagnostics in source order. The `complete` flag is false when scanning
stops at the limit before reaching the end. Each diagnostic has the same
half-open UTF-8 spans and related locations as the usual compiler output.

If lexing reports any error, the scan collects lexical errors only rather
than parsing an incomplete token stream. It recovers at safe lexical
boundaries, including the end of a malformed string. If lexing succeeds,
syntax recovery skips failed top-level statements (including their nested
bodies) and resumes at the next plausible boundary. An unmatched block
may consume the remaining source; fix the outer error and scan again.
This is deliberately conservative recovery, not a guarantee of identifying
every nested error in a broken statement.

The report does not contain a partial AST, does not resolve imports or
names, and does not evaluate a program. A syntax-clean report is not
proof that compilation or execution will succeed. Use the existing compile
or check APIs for semantic validation.

Unexpected-token messages show a bounded preview of a long token while
retaining its complete source span.

## Codes and first repairs

| Code | Cause | First repair to try |
| --- | --- | --- |
| `E0001` | Invalid source character | Remove unsupported punctuation or a character outside a valid token |
| `E0002` | Unterminated string | Close the quote; use `\n` instead of a physical line break |
| `E0003` | Unsupported escape | Use `\\`, `\"`, `\n`, `\t`, or `\r` in v0.0.3 |
| `E0004` | Unexpected token or missing syntax | Add the named punctuation or correct the statement form |
| `E0005` | Unknown statement or legacy declaration | Use a supported statement; migrate `let` to `bind` and `let mut` to `var` |
| `E0006` | Integer literal outside the range | Use a representable signed 64-bit value |
| `E0007` | Arithmetic overflow | Keep every intermediate integer result within range |
| `E0008` | Division by zero | Make the divisor evaluate to a nonzero integer |
| `E0009` | Expression nesting exceeds 64 groups | Remove unnecessary nested parentheses |
| `E0010` | Unknown variable | Declare it before use in a visible scope |
| `E0011` | Duplicate declaration in one scope | Rename it, or use a deliberate nested scope |
| `E0012` | Reserved variable name | Avoid statement words, boolean literals, and logical operator words |
| `E0013` | Assignment to an immutable binding | Declare the intended target with `var` |
| `E0014` | Block nesting exceeds 64 levels | Flatten unnecessary statement blocks |
| `E0015` | Primitive type mismatch | Keep assignment types fixed; numeric operands use matching types and logic uses booleans |
| `E0016` | Loop control outside a loop | Place break/continue in the while/repeat body it should control |
| `E0017` | Execution work budget exhausted | Check loop progress or raise the explicit budget |
| `E0018` | Selected print count exhausted | Reduce prints or raise the explicit print budget |
| `E0019` | Negative repeat count | Supply zero to skip the loop or a positive integer count |
| `E0020` | Invalid or conflicting function definition | Check signature, duplicate names, and binding collisions |
| `E0021` | Invalid return or unit value use | Match the declared result; use unit calls as statements |
| `E0022` | Missing return path | Cover every branch or add a final return after loops |
| `E0023` | Unknown or non-callable function | Declare a funcra with that exact name |
| `E0024` | Invalid argument mapping | Check labels, duplicates, required values, and positional order |
| `E0025` | Purity violation | Keep output and impure calls outside pure functions/contracts/defaults |
| `E0026` | Contract failure | Satisfy needs/ensures and inspect the bounded call trace |
| `E0027` | Function resource limit | Check the named CLI flag or ExecutionOptions field and recursion/frame size |
| `E0028` | Unsupported function form | Use file-level named functions without captures |
| `E0029` | Output snapshot limit | Reduce selected output or change max_capture_bytes |
| `E0030` | Malformed or nonfinite float literal (alpha) | Use complete finite decimal/scientific spelling |
| `E0031` | Nonfinite float result (alpha) | Reduce intermediate magnitude; operands/results must remain finite |
| `E0032` | Invalid/excessive vector length or mismatched kernel shapes | Use equal lengths within 0..65536 |
| `E0033` | Vector index outside bounds | Use an integer from zero through length minus one |
| `E0034` | Numerical domain error | Supply nonempty input where required and ordered clamp bounds |
| `E0035` | Vector buffer reservation failed | The bounded payload could not be reserved |
| `E0036` | Cumulative numerical payload quota | Reduce new vector/tile buffers or raise max_vector_bytes |
| `E0037` | Invalid module syntax/declaration or missing loader API | Use file-level imports/declarations and an explicit module compiler |
| `E0038` | Module loading/UTF-8 failure | Check the importing file's relative path and save UTF-8 |
| `E0039` | Import or constant dependency cycle | Remove a cyclic dependency; local constants reference earlier constants |
| `E0040` | Module resource limit | Reduce graph/source/expansion size or choose explicit host limits |
| `E0041` | Private imported member | Expose the intended declaration with pub or call a public wrapper |
| `E0042` | Unknown module alias/member or wrong symbol kind | Check spelling and whether the member is a function or constant |
| `E0043` | Invalid module path | Use a relative /-separated .srp path inside the trusted root |
| `E0044` | Inexact or out-of-range numeric conversion | Supply an exactly representable integer or integral in-range float |
| `E0045` | Invalid text scalar index | Use a nonnegative index below text_len; count Unicode scalars rather than bytes |
| `E0046` | Invalid signed-integer shift count | Use a count from 0 through 63 |
| `E0047` | Semantic type registry limit | Reduce type complexity or adjust host type limits |
| `E0048` | Invalid or excessive constructed text | Reduce text payload or increase the bounded allowance |
| `E0049` | Unrepresentable experimental C11 native subset | Use the interpreter or restrict operations to supported scalar forms; see [Proposal 0035](../proposals/0035-native-scalar-c11.md) |
| `E0050` | Opt-in symbol index limit exceeded; reduce metadata or adjust Rust `IndexLimits` independently from compiler/runtime budgets |

Run/check file-read and UTF-8 failures use E0038; imported-file failures also
identify the import location. Tokens file-read failures and output I/O failures
remain process errors without source codes. They use stderr and exit code `1`. Invalid
command-line usage uses exit code `2`; see the [CLI reference](cli.md).

## Read the location

Module diagnostics own their sources. Each related location, including an
imported parameter or runtime call site, names its own file. See
[module repairs](../modules.md#diagnose-an-import) and the exact
[`tests/fixtures/modules`](../../tests/fixtures/modules/) source/stderr pairs.

The arrow identifies a filename and one-based line/column. The caret points at
the unexpected token, the responsible operator, or an empty position at EOF
where punctuation is missing. It can identify where something belongs rather
than a character that must be deleted.

Internal spans are half-open UTF-8 byte ranges. Columns count Unicode scalar
values. Multibyte text, combining marks, wide glyphs, and tabs can therefore make
byte offsets, columns, and terminal cells differ. Error excerpts expand tabs to
four spaces and escape control characters.

Duplicate bindings, immutable writes, and assignment type errors can include a
related source location. Read that declaration as well as the primary caret:
the declaration determines which variable, mutability, or type the later use has.

## Worked repairs

### Unknown name: E0010

```scarp-invalid
print(answer);
bind answer = 42;
```

Move the declaration before the use. A later declaration does not make a name
visible earlier. A declaration inside a completed block is also invisible outside.

### Duplicate declaration: E0011

```scarp-invalid
bind answer = 40;
bind answer = 42;
```

If the value should change, declare one mutable binding and assign to it. If a
separate local is intended, introduce a nested scope. Do not remove the first
declaration without checking uses between the two locations.

### Immutable write: E0013

```scarp-invalid
bind answer = 40;
answer += 2;
```

For intended mutation, change the declaration to `var answer = 40;`. If an
inner declaration shadows an outer mutable binding, the inner declaration
controls the write; resolution does not skip it.

### Assignment type mismatch: E0015

```scarp-invalid
var label = "Scarp";
label = 42;
```

Keep the string binding and introduce a separate integer binding, or assign
another string. `var` permits replacement, not a change of primitive type.
There are no implicit conversions.

### Arithmetic type mismatch: E0015

```scarp-invalid
bind label = "Scarp";
print(label + 1);
```

Use `print(label, 1);` to display separate values on one line. String concatenation with `+` requires two strings; repetition with `*` requires a string followed by an integer.

### Incomplete variable statements: E0004

```scarp-invalid
bind total = ;
```

Supply an initializer after `=` and finish with a semicolon, for example
`bind total = 0;`. A missing name or terminator receives different repair help.

```scarp-invalid
var total = 0;
total += ;
```

Supply the assignment's right-hand expression, such as `total += 2;`.
More specific failures retain their original code: an out-of-range integer is
E0006, while a division by zero is E0008 after static checks succeed.

### Negative repeat count: E0019

```scarp-invalid
repeat -1 as index { print(index); }
```

Use zero to skip the loop or a positive integer count. Repeat evaluates its
count once; the immutable index ranges from zero through count minus one.

## Why a later error can appear first

The pipeline validates the complete file in phases: lexing, parsing, name/type
resolution, then checked evaluation. The first failure in a phase prevents later
phases. This example reports `E0010` rather than first evaluating the division:

```scarp-invalid
print(1 / 0);
print(missing);
```

After correcting the name, the division error can become the next diagnostic.
Scarp reports one diagnostic at a time and does not write partial program output
for a source or semantic failure.

## Report a useful bug

Include the smallest source file, exact command, complete stderr, exit code,
Scarp version, and operating system. For source builds, include the commit and
`rustc --version`. Avoid relying on an exact file-error sentence: those messages
can differ between operating systems.

If the caret or code appears wrong, preserve the original file's UTF-8 contents
and line endings when reporting it. See [testing](../testing.md) for turning a
reproduction into a focused regression test.

## BigInt diagnostics

The alpha.9 [BigInt implementation](../bigint.md) adds E0051 for malformed decimal
constructor text, E0052 for digit/cumulative limb-payload quota exhaustion, and
E0053 for fallible limb-buffer reservation failure. Existing E0008 diagnoses a
zero divisor, E0044 rejects out-of-range `bigint_to_integer`, and E0017 enforces
shared arithmetic/comparison/formatting work. Constructor/conversion diagnostics
point at arguments. Arithmetic failures point at operators.
