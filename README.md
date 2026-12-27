# Scarp

**A statically typed programming language for numerical computing, built in Rust.**

Start with a `print` statement. When your program grows, add typed functions,
split it into modules, or work with tensors and gradients. The compiler and
interpreter have no third-party Rust dependencies.

[Download a prerelease](https://github.com/scarp-lang/scarp/releases) ·
[Try the Playground](https://scarp-lang.github.io/scarp-playground/) ·
[English docs](https://scarp-lang.github.io/scarp-docs/) ·
[हिन्दी दस्तावेज़](https://scarp-lang.github.io/scarp-docs/hi/)

[![Rust checks](https://github.com/scarp-lang/scarp/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/scarp-lang/scarp/actions/workflows/ci.yml)

> **Alpha software.** Syntax, APIs, and supported native features can change.
> Check the release notes for the version you install; `main` may be ahead.

## Quick start

1. From [GitHub Releases](https://github.com/scarp-lang/scarp/releases), download
   and extract the archive for your machine: Windows x64, Linux x64, or
   macOS Apple Silicon. Check the archive against its SHA-256 checksum.
2. In the extracted folder, save this as `hello.srp`:

   ```scarp
   print("Hello from Scarp!");
   ```

3. Run it. Use the command for your shell:

   | Windows PowerShell | Linux or macOS |
   | --- | --- |
   | `.\scarp.exe exec hello.srp` | `./scarp exec hello.srp` |

   ```text
   Hello from Scarp!
   ```

If `scarp` is already on your PATH, run `scarp exec hello.srp` from any folder
containing the file.

## Beyond hello

Save as `subtotal.srp` and run it the same way:

```scarp
pure funcra subtotal(price: integer, quantity: integer) -> integer {
    return price * quantity;
}

bind total = subtotal(14, 3);
print(total);
```

This prints `42`. `funcra` declares a function; `bind` creates an immutable
binding whose type can be inferred.

| I want to… | Start here |
| --- | --- |
| Learn the language | [Practical workbook](https://scarp-lang.github.io/scarp-docs/tutorials/practical-workbook) · [language reference](docs/language.md) |
| Run and test a multi-file program | [Calculator example](examples/projects/calculator/README.md) · [project workflow](docs/project-workflow.md) |
| Work with tensors, gradients, or exact arithmetic | [Source tensors](docs/source-tensors.md) · [BigInt](docs/bigint.md) |
| Check code without running it | `scarp verify hello.srp` · [CLI reference](docs/reference/cli.md) |
| Inspect a module graph or embed Scarp in Rust | [Module inspection](docs/module-inspection.md) · [embedding guide](docs/embedding.md) |

Scarp can also emit native executables for a **restricted subset** on
[Linux x86-64](docs/native-linux-executable.md) and Windows x86-64. Native
output does not yet cover every feature available through `scarp exec`.

## Build from source

Install [Rust and Cargo](https://rustup.rs/). On Windows, use the MSVC toolchain
with the C++ build tools if prompted. Then run:

```sh
git clone https://github.com/scarp-lang/scarp.git
cd scarp
cargo run --locked --offline -- exec examples/hello.srp
cargo test --locked --offline
```

The compiler requires Rust 1.74 or newer. See the
[contributor guide](CONTRIBUTING.md) for the full check sequence and
the [compiler documentation index](docs/README.md) for architecture,
design notes, and compatibility details.

## Releases, license, and support

- [Changelog](CHANGELOG.md) · [prereleases and checksums](https://github.com/scarp-lang/scarp/releases) · [release verification](docs/releasing.md)
- Scarp is open source under the [Apache License 2.0](LICENSE).
- Support development on [GitHub Sponsors](https://github.com/sponsors/sanskarIN) or [Buy Me a Coffee](https://buymeacoffee.com/sanskarIN).
