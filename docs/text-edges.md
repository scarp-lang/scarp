# One-sided text edits

These compiler-branch intrinsics are interpreter operations. They do not imply
availability in an already published release or the experimental native
backends.

| Intrinsic | Signature | Effect |
| --- | --- | --- |
| `text_trim_start` | `(string) -> string` | Remove only leading Unicode White_Space scalars |
| `text_trim_end` | `(string) -> string` | Remove only trailing Unicode White_Space scalars |
| `text_strip_prefix` | `(string, string) -> string` | Remove one matching literal prefix |
| `text_strip_suffix` | `(string, string) -> string` | Remove one matching literal suffix |

Trimming uses the same Unicode whitespace rules as `text_trim`, but never
removes interior whitespace or whitespace from the opposite end. BOM (U+FEFF)
and zero-width space (U+200B) are not White_Space. If all scalars are whitespace,
either one-sided trim yields the empty string.

An affix compares exact UTF-8 bytes. Matching is case-sensitive and does not
normalize combining sequences. A literal affix may contain controls or
combining marks; the operation is not a grapheme-cluster boundary check.
Removing a prefix or suffix operates once, not repeatedly. A missing or empty
affix leaves the original value unchanged. A whole-string match yields the empty
string.

```scarp
pure funcra filename(line: string) -> string {
    bind no_indent = text_trim_start(line);
    bind no_line_end = text_trim_end(no_indent);
    bind no_label = text_strip_prefix(no_line_end, "file:");
    return text_strip_suffix(no_label, ".txt");
}
print(filename("　file:🌍🌍.txt\t"));
```

This prints `🌍🌍` followed by LF.

## Exact interpreter work and text allocation

A one-sided trim charges `max(1, input UTF-8 bytes)` before inspecting the text.
An affix longer than its input charges one work unit and returns the original;
otherwise the comparison charges `max(1, affix UTF-8 bytes)` before matching.
No-op edits share the original string with no new text allocation. A changed
result adds its exact byte count to the cumulative text quota and adds
`max(1, result UTF-8 bytes)` work units. Empty changed results still pay the
one-unit minimum. These are intrinsic charges; caller work, source literals,
input, and captured output retain their original independent charges.

They are available to interpreted functions, runtime calls inside modules, and
Rust host evaluation. Arity and argument types are checked before evaluation.
Work exhaustion and text construction use existing diagnostics; staged ordinary
output is discarded on either failure. The experimental C11 and ELF64 routes
reject these calls rather than providing an interpreter fallback.
