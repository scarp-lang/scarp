# Native immediate encoding research tools

This directory preserves the 33 Python, C, assembly, and shell files from the
compact native immediate engineering handoff. The tools model and test x86-64
instruction sequences independently of Scarp. They are not used by Cargo or
by a normal compiler build, and their timings are not Scarp benchmarks.

From this directory on Linux x86-64, with Bash, Python 3.10+, a C compiler
with UndefinedBehaviorSanitizer, and GNU binutils:

```sh
bash tools/run_evidence.sh --quick
bash tools/run_native_benchmarks.sh
```

Use `--full` instead of `--quick` for the full seeded data. The assembler
cross-check is `bash tools/verify_assembler.sh` (GCC and Clang required).
The separate long stress driver is deliberately not part of the smoke run.
The generators overwrite their own reports; use a fresh checkout for replay.

Generated logs, vectors, build products, and binary specimens are not
versioned. Package/report tools that summarize the original handoff require
the original handoff layout or their generated inputs and are retained for
reproducibility, not as part of the compiler build. For the actual compiler
encoder and executable regressions, see [native ELF64](../../docs/native-elf64.md).
