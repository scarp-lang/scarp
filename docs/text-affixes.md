# Directional text trimming and exact affixes

Four fixed-signature string operations complement `text_trim`.
They do not mutate their input or combine repeated matching prefixes/suffixes.

| Intrinsic | Signature | Meaning |
| --- | --- | --- |
| `text_trim_start` | (string) -> string | Remove leading Unicode White_Space scalars |
| `text_trim_end` | (string) -> string | Remove trailing Unicode White_Space scalars |
| `text_remove_prefix` | (string, string) -> string | Remove one exact matching prefix |
| `text_remove_suffix` | (string, string) -> string | Remove one exact matching suffix |

Trimming preserves interior whitespace, and the opposite side of nonempty text
is unchanged. The whitespace set is Unicode White_Space, as with
`text_trim`: it includes ordinary spaces, tabs, newlines, nonbreaking spaces
and em spaces, but excludes the zero-width space and byte-order mark.

Affix comparison is case-sensitive and exact over UTF-8 bytes. It neither
normalizes Unicode nor performs locale-specific matching. An empty affix, a
longer-than-input affix, or a nonmatching affix returns the original text.
Matching the entire nonempty input produces an empty string.

## Example

```scarp
bind raw = "  item.txt  ";
bind left = text_trim_start(raw);
bind right = text_trim_end(raw);
bind item = text_remove_suffix(text_trim(raw), ".txt");
print(text_remove_prefix("@@user", "@"));
print(left == "item.txt  ", right == "  item.txt", item);
```

Output:

```text
@user
true true item
```

## Resource and execution contracts

A directional trim charges logical work equal to max(1, input UTF-8 byte
length) before scanning. Affix removal charges max(1, affix UTF-8 byte length)
before attempting a comparison, even for an empty or nonmatching affix.
An unchanged result shares the input string and consumes no additional text
payload. A changed result charges max(1, result UTF-8 byte length) more work
and reserves exactly its result bytes against the existing per-value and
cumulative text limits. A changed empty result has zero payload but still
charges one materialization work unit. Resource exhaustion uses the existing
E0017 (work) or E0048 (text construction) diagnostics.

All four functions are available through the interpreter and runtime source
modules, including typed functions, defaults and contracts. Their signatures
are checked by verify without performing the operations; constant evaluation
continues to reject intrinsic calls. The experimental C11 and ELF64 backends
report E0049 for these operations rather than falling back to interpretation.
