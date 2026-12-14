# Typed x86-64 branch relaxation experiment

This standalone Rust prototype explores shrinking near JMP/Jcc encodings while
keeping logical targets and rebasing rel32 calls. It starts with every eligible
branch short and widens candidates that cannot reach. Under fixed instruction
ordering, without alignment or unmodeled references, widening cannot bring an
out-of-range candidate back into range.

Run from the repository root with Rust 1.74 or newer:

```sh
rustc --edition=2021 --test experiments/typed-branch-relaxation/standalone.rs -o relax-tests
./relax-tests
```

The tests cover signed rel8 endpoints, branch cascades, rebased calls,
comparison against exhaustive subsets for small layouts, and rejection of
duplicate fixup resolution without modifying the existing target.

This experiment is not invoked by the Scarp compiler or Cargo. It is not an
ELF rewriter, and the typed metadata must come from an emitter. Its standalone
tests are not evidence of compiler integration or actual Linux ELF execution.
No runtime, default emission, object output, or firmware paths are changed.
