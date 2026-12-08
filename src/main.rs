mod bigint_cli;
mod json;
mod object_cli;
mod project;
mod project_info;
mod project_manifest;
mod project_tests;

use std::{
    env,
    ffi::{OsStr, OsString},
    fs,
    io::{self, BufReader, BufWriter, IsTerminal, Read, Write},
    path::Path,
    process::ExitCode,
};

use scarp::{
    diagnostics::{Diagnostic, LocationTracker},
    lexer,
    modules::{self, FileSourceLoader, ModuleLimits, ModuleRunError, SourceLoader},
    ExecutionOptions, InputLimits,
};

const HELP: &str = "Scarp — Build Beyond Boundaries.

Usage:
  scarp <command> [options]

Commands:
  inspect symbols|references [--json] <file.srp|project-directory>  Source navigation
  exec [file.srp|project-directory]  Execute current project or selected source
  verify [file.srp|directory]      Perform static source or project validation
  inspect tokens <file.srp|project-directory>  Inspect tokens and source locations
  create <directory>               Create a new scarp.project app (same as init)
  init <directory>                 Initialize a new scarp.project app
  project info [options] [directory] Display validated project metadata
  launch <directory>               Execute a Scarp project entrypoint
  run [directory|file.srp]          Run a project or legacy source file
  test [--json|--json=v2] [--list] [--require-tests] [--filter SUBSTRING] [directory]  Project tests
  bigint add|sub|mul|div|div-wide [options] <left> <right> <new-output>  Calculate with decimal files
  bigint encode|decode [options] <input> <new-output>  Convert a BigInt file
  native-exe <target> ... -o <file>  Emit bounded x86-64 Linux, UEFI or kernel images
  native-object [--json] <target> <mode> ... -o <file>  Emit an experimental relocatable object
  inspect ast <file.srp|project-directory>     Show parsed syntax (development)
  inspect modules [--why=ID] [--json] <file.srp|directory>  Inspect statically checked modules
  explain E####                   Explain a real diagnostic code
  guide [command]                 Show contextual CLI guidance
  diagnose [--json]               Report actual compiler/host capabilities
  version                         Show the prototype version

Options:
  -h, --help                      Show this help
  -V, --version                   Show the prototype version

Examples:
  scarp exec                         # Run the current project or default main.srp
  scarp exec examples/hello.srp
  scarp create demo
  scarp init modern-demo
  scarp project info --json modern-demo
  scarp run modern-demo
  scarp test modern-demo
  scarp test --json modern-demo
  scarp test --list modern-demo
  scarp test --require-tests modern-demo
  scarp test --filter math modern-demo
  scarp launch demo
  scarp verify examples/hello.srp
  scarp inspect tokens examples/hello.srp
  scarp inspect ast examples/hello.srp
  scarp inspect modules --json examples/module_inspection.srp
  scarp guide exec
  scarp diagnose --json

The original run, check, tokens and modules commands remain available during
migration. The old check command evaluates selected paths; it is not static-only
verification. Experimental native-exe targets Linux and UEFI x86-64. Package management is unavailable.
";

const VERIFY_HELP: &str =
    "Usage: scarp verify [--diagnostic-format=json|text] [--] [file.srp|project-directory]

Statically validate the selected source file or a Scarp project. With no
arguments, validate the current directory if it contains a project manifest.
Project mode validates scarp.project or legacy Scarp.project and resolves its
contained entrypoint using the same safety checks as launch.
The real compiler loads imports, resolves names/types and checks constants
without executing runtime statements or writing artifacts.
Runtime arithmetic, contracts, dynamic paths and budgets are not evaluated.
--diagnostic-format=json is supported for errors; --strict is not.

";

const INSPECT_HELP: &str = "Usage:
  scarp inspect symbols [--json] <file.srp|project-directory>
  scarp inspect references [--json] <file.srp|project-directory>
  scarp inspect tokens [--] <file.srp|project-directory>
  scarp inspect ast [--] <file.srp|project-directory>
  scarp inspect modules [--why=ID] [--json] [--] <file.srp|project-directory>

Read-only frontend or module inspection. Tokens only lexes the entry file; AST
parses it without loading imports, resolving names or executing code. Modules
performs static loading and linking, including scalar constants.
Use inspect modules --why=ID with a source ID from the module inventory.
";

const INSPECT_TOKENS_HELP: &str = "Usage: scarp inspect tokens [--] <file.srp|project-directory>

List lexer tokens and UTF-8 source locations without parsing or executing code.
A project directory selects only the manifest entry; imports are not loaded.
Runtime execution-limit options and --json are not accepted.
--diagnostic-format=json reports manifest, source-read and lexer errors.
";

const SYMBOLS_HELP: &str = "Usage: scarp inspect symbols [--json] [--diagnostic-format=json] [--] <file.srp|project-directory>

Compile a complete source graph and inspect source-ordered definitions without
executing statements, defaults or contracts. Compile-time constants are checked.
--json emits schema-v1 scarp.symbols metadata; compiler errors use the existing
diagnostic format. Limits are bounded independently from runtime budgets.
Use inspect references for use sites, including calls, writes and named labels.
";
const REFERENCES_HELP: &str = "Usage: scarp inspect references [--json] [--diagnostic-format=json] [--] <file.srp|project-directory>

Build the same static navigation snapshot as inspect symbols and include every
resolved reference with its target symbol ID and file-local UTF-8 byte span.
--json emits schema-v1 scarp.references metadata, including the symbol table.
IDs belong to one snapshot. Invalid graphs fail before any inventory is written.
";

const INSPECT_AST_HELP: &str =
    "Usage: scarp inspect ast [--diagnostic-format=json|text] [--] <file.srp|project-directory>

Parse one source file and print its actual syntax tree in development debug
format. A project directory selects only the manifest entry. This does not
resolve imported modules, type-check or execute code. The debug layout is
not a stable machine-readable interface. --json is unsupported for successful
AST output; --diagnostic-format=json reports errors with the existing schema.
";

const INSPECT_MODULES_HELP: &str =
    "Usage: scarp inspect modules [--why=ID] [--json] [--] <file.srp|project-directory>

Statically check the source module graph and list real imports, dependencies,
declarations and typed signatures without executing runtime statements.
An explicit project directory resolves scarp.project or legacy Scarp.project.
--why=ID explains how a source ID is reached from the entry, using a shortest
route. IDs are local to the loaded graph. With --why, --json emits schema-v1
scarp.import-route; otherwise the module inventory is unchanged.
--diagnostic-format=json selects JSON stderr only for actual errors.
";

const EXEC_HELP: &str = "Usage: scarp exec [budget options] [--] [file.srp|project-directory]

Run the current project or a selected source file with the interpreter.
Without a path, use the current scarp.project/Scarp.project entrypoint, then
src/main.srp, then main.srp. An invalid preferred candidate is reported
instead of running another source. No parent-directory or arbitrary-file search.
Explicit source paths and project directories remain supported. An explicit
directory must contain a valid project manifest; it is not searched for main.srp.
Terminal prompts and typed input work by default; no --interactive needed.
A selected input call can wait for user input. Use Ctrl+C to cancel.
--diagnostic-format=json is available for real compiler errors.
Execution-limit options: --max-steps, --max-prints, --max-call-depth, --max-calls,
--max-live-slots, --max-capture-bytes, --max-vector-bytes, --max-text-bytes,
--max-tuple-bytes, --max-array-bytes, --max-bigint-digits, --max-bigint-bytes,
--max-input-line-bytes, --max-input-bytes, --max-input-reads.
--input-file PATH uses an explicit regular file instead of stdin for program input.
--interactive is accepted for compatibility but not required for exec.
Prompts are flushed before reading stdin or --input-file.
Options precede the source path. -- permits filenames beginning with a dash.
Program-argument forwarding is not supported.
read_line reads redirected UTF-8 stdin, terminal input or --input-file PATH.
Legacy run and library execution retain their explicit interactive-mode contract.
Input-file paths are relative to the working directory and are read under input quotas.
Input defaults: 65536 raw bytes per line, 1048576 total bytes, 4096 reads.
CR/LF count toward input/text quotas. Input cannot be rolled back; output stays buffered.
try_read_line() returns (false, \"\") only at ordinary EOF. The flush_stdout()
and flush_stderr() calls publish the selected stream immediately with
--interactive. Otherwise, output and flushes replay after successful evaluation.
";

const CREATE_HELP: &str = "Usage: scarp create [--diagnostic-format=text|json] [--] <new-directory>

Create one new project with the lowercase scarp.project v2 manifest.
Equivalent to init: scaffold src/main.srp, tests/, examples/, README.md and .gitignore.
Reject existing directories (even empty ones); never overwrite existing files.
No network access, package installation, or native build occurs.
--diagnostic-format=json emits structured errors on stderr.
";

const INIT_HELP: &str = "Usage: scarp init [--diagnostic-format=text|json] [--] <new-directory>

Initialize a new standalone application using the declarative scarp.project
manifest, src/main.srp, README.md, .gitignore, tests/ and examples/.
Reject existing paths and do not install packages or run any source.
Use scarp verify DIRECTORY and scarp run DIRECTORY afterwards.
--diagnostic-format=json emits structured errors on stderr.
";

const TEST_HELP: &str =
    "Usage: scarp test [--json|--json=v2] [--diagnostic-format=json|text] [--list] [--require-tests] [--filter SUBSTRING | --case tests/NAME.srp] [--] [project-directory]

Run the immediate tests/*.srp files, or list them without source execution.
Without a directory argument, use the current project directory.
--json emits one schema-version-1 test report on stdout; failed test diagnostics
are bounded and embedded in the JSON rather than printed separately.
--json=v2 opts into structured per-test diagnostics with codes, source spans,
and failure phases. Choose at most one JSON flag.
--list reports discovered tests without compiling or running them; combine
--json --list to obtain a machine-readable discovery report.
--require-tests returns exit status 1 when no selected test files are discovered,
even for --list/--json; the zero-test report remains visible for CI tooling.
--filter SUBSTRING selects filenames containing a case-sensitive UTF-8 substring.
It does not support regex/globs; use 1..128 bytes, no leading dash, separators,
colon or control characters. An empty filter reports zero tests.
--case tests/NAME.srp reruns or lists one exact report path (case-sensitive).
A missing case is an error; --case cannot be combined with --filter.
Files are sorted lexicographically, limited to 64, and checked for symlinks.
An absent tests/ directory counts as an empty suite.
Optional sibling NAME.stdin, NAME.stdout and NAME.stderr fixtures supply
bounded per-test input and compare expected output using exact UTF-8 bytes.
Tests run only trusted Scarp code with existing deterministic default budgets.
Interactive stdin and ordinary program stdout are not forwarded.
A suite with no tests succeeds by default and reports an explicit zero-test result.
Project/CLI errors go to stderr and do not output successful-report JSON.
--diagnostic-format=json formats setup and usage errors on stderr; it does
not change stdout or the selected schema for per-test failures.
No dependency installation, per-test timeout, or custom budgets are supported.
";

const PROJECT_HELP: &str = "Usage:
  scarp project info [--json] [--diagnostic-format=text|json] [--] [project-directory]

Display validated local project metadata without executing Scarp source.
The default directory is the current working directory. The parser checks
manifest syntax and the entrypoint's canonical containment, existence and
file type, but does not compile the source graph.
--json prints schema-version-1 JSON with name, version, type, entry,
manifest and format. Legacy Scarp.project reports a null version.
No dependencies, lockfiles or network operations are involved.
Errors go to stderr and do not emit partial successful JSON output.
--diagnostic-format=json emits schema-version-1 diagnostics on stderr;
it does not affect stdout or the metadata schema.
";

const LAUNCH_HELP: &str = "Usage: scarp launch [--diagnostic-format=json|text] [budget options] [--] <project-directory>

Load scarp.project or legacy Scarp.project from an explicit project directory, validate its entrypoint
and execute the .srp file through the existing interpreter. The entrypoint
must stay inside the project. Runtime budgets and diagnostic formats are
identical to scarp exec. Accepts --interactive and --input-file PATH.
No implicit ancestor search or artifact generation.
";

const GUIDE_HELP: &str = "Usage: scarp guide [command [subcommand]]

Show help for a supported Scarp command. For example: scarp guide exec,
scarp guide inspect tokens, scarp guide inspect modules.
";

const DIAGNOSE_HELP: &str = "Usage: scarp diagnose [--json]

Report the version of this running Scarp compiler, the actual host operating
system and architecture, and known available compiler/CLI capabilities.
--json emits one schema-version-1 JSON object. This command performs no
network requests and does not test external package registries or targets.
It does not claim unsupported native compilation or package tools are installed.
";

fn diagnose(output: &mut impl Write, errors: &mut impl Write, json: bool) -> u8 {
    let version = env!("CARGO_PKG_VERSION");
    let os = env::consts::OS;
    let arch = env::consts::ARCH;
    if json {
        write_output(
            writeln!(
                output,
                r#"{{"schema_version":1,"version":"{}","host_os":"{}","host_arch":"{}","execution":"interpreter","static_verify":true,"module_inspection":true,"project_workflow":true,"native_executable":true,"package_manager":false}}"#,
                version, os, arch
            ),
            errors,
        )
    } else {
        write_output(
            writeln!(
                output,
                "Scarp compiler: {version}\nHost: {os}/{arch}\nExecution: interpreter\nStatic verification: available\nModule inspection: available\nProject create/launch: available\nNative executable emission: experimental (Linux x86-64)\nPackage management: unavailable"
            ),
            errors,
        )
    }
}

const VERSION_HELP: &str = "Usage: scarp version

Print the actual compiler package version.
";

const RUN_HELP: &str =
    "Usage: scarp run [--diagnostic-format=json|text] [budget options] [--] <file.srp>

Execute checked source, preparing every selected output statement before writing either stream.
while guards are boolean; repeat count as index saves one nonnegative integer count.
break; exits the nearest loop; continue; rechecks while or advances repeat.
Defaults: --max-steps 1000000 and --max-prints 100000. Options precede the path.
Function defaults: --max-call-depth 256, --max-calls 100000,
--max-live-slots 1000000, --max-capture-bytes 16777216,
--max-vector-bytes 8388608 (cumulative numerical element payload).
Vector and tile buffers share this cumulative quota; retirement does not refund it.
--max-text-bytes 8388608 limits cumulative new UTF-8 payload (1048576 bytes per string).
--max-tuple-bytes 8388608 limits cumulative immutable tuple, record and variant payload.
--max-bigint-digits 10000 (ceiling 1000000000 on 64-bit, 10000000 otherwise), --max-bigint-bytes 8388608 (limbs and scratch).
--max-array-bytes 8388608 limits cumulative immutable fixed-array member/type payload.
String sharing and direct literal output do not allocate text payload; retirement gives no refund.
Snapshot bytes are a logical storage cap, not an exact process-memory limit.
Counts are unsigned decimal digits, zero is valid, and each option may occur once.
Example: scarp run --max-steps 2000000 --max-prints 10 examples/repeat.srp
Use scarp check with the same options to evaluate without printing.
read_line requires redirected UTF-8 stdin or --input-file PATH by default.
--interactive enables terminal input and visible ask/ask_or prompts, and works
with --input-file for repeatable interactive-program tests.
--max-input-line-bytes 65536, --max-input-bytes 1048576, --max-input-reads 4096.
Raw input counts CR/LF and uses the text/work budgets. Output stays buffered.
--diagnostic-format=json writes schema-1 errors to stderr, with local UTF-8 byte spans
and one-based Unicode scalar columns. Program output and error status stay unchanged.
Imports use an explicit alias and resolve relative to each file within the entry directory.
";

const CHECK_HELP: &str =
    "Usage: scarp check [--diagnostic-format=json|text] [budget options] [--] <file.srp>

Check syntax, names, and types, then evaluate the selected path without printing.
Loops and arithmetic execute with fresh storage and the same limits as run.
This evaluates code; it is not a static-only check. All bodies are type-checked.
Defaults: --max-steps 1000000 and --max-prints 100000. Options precede the path.
Function defaults: --max-call-depth 256, --max-calls 100000,
--max-live-slots 1000000, --max-capture-bytes 16777216,
--max-vector-bytes 8388608 (cumulative numerical element payload).
Vector and tile buffers share this cumulative quota; retirement does not refund it.
--max-text-bytes 8388608 limits cumulative new UTF-8 payload (1048576 bytes per string).
--max-tuple-bytes 8388608 limits cumulative immutable tuple, record and variant payload.
--max-bigint-digits 10000 (ceiling 1000000000 on 64-bit, 10000000 otherwise), --max-bigint-bytes 8388608 (limbs and scratch).
--max-array-bytes 8388608 limits cumulative immutable fixed-array member/type payload.
String sharing and direct literal output do not allocate text payload; retirement gives no refund.
All resource options take unsigned decimal counts, allow zero, and may occur once.
Input-limit options are accepted, but check never reads stdin: a selected read_line
reports E0054. Use verify for static validation of input programs.
Snapshot bytes are a logical storage cap, including when check discards output.
Example: scarp check --max-steps 2000000 examples/repeat.srp
--diagnostic-format=json writes schema-1 errors to stderr; the default is text.
Use tokens for lexing without executing a program. No execution-limit flags on tokens.
All imported modules are loaded and checked before evaluation; see docs/modules.md.
";

const TOKENS_HELP: &str = "Usage: scarp tokens [--diagnostic-format=json|text] [--] <file.srp>

List tokens and UTF-8 byte/source locations without parsing or executing loops.
No execution-limit options are accepted. Use scarp check to evaluate source.
Import declarations are tokenized without loading their target files.
--diagnostic-format=json writes schema-1 errors to stderr; successful tokens stay unchanged.
";

const MODULES_HELP: &str =
    "Usage: scarp modules [--why=ID] [--json] [--diagnostic-format=json|text] [--] <file.srp>

Load and statically check the module graph, then list files, imports, dependencies
and public/private declarations with typed function signatures and source locations.
No runtime statements, defaults or contracts execute. Scalar module constants are
evaluated during compilation with separate work limits. No runtime-budget options.
Uses the same trusted source root and default module-loading limits as run/check.
Filenames are escaped; dependency labels use the loader's canonical paths.
--diagnostic-format=json writes schema-1 errors to stderr; --json controls successful metadata.
--why=ID shows a shortest entry-to-source import route by inventory ID.
With --why, --json emits schema-v1 scarp.import-route with file-local UTF-8 spans.
Example: scarp modules examples/module_inspection.srp
";

const EXPLAIN_HELP: &str = "Usage: scarp explain E####

Explain an exact diagnostic code and its repairs without opening source files.
Example: scarp explain E0044
";

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let stdout = io::stdout();
    let stderr = io::stderr();
    ExitCode::from(run_cli(args, stdout.lock(), stderr.lock()))
}

fn run_cli(args: Vec<OsString>, output: impl Write, mut errors: impl Write) -> u8 {
    let mut output = BufWriter::new(output);
    let mut json_diagnostics = false;
    // Output errors can occur after dispatch succeeds, when the buffer is
    // flushed. Use dispatch's actual parsed format instead of rescanning argv.
    let status = dispatch(args, &mut output, &mut errors, &mut json_diagnostics);
    if let Err(error) = output.flush() {
        return write_formatted_output(Err(error), &mut errors, json_diagnostics);
    }
    if let Err(error) = errors.flush() {
        return write_formatted_output(Err(error), &mut errors, json_diagnostics);
    }
    status
}

// A zero-argument exec runs the active project's declared source, with a
// predictable fallback for tiny standalone examples. Do not scan arbitrary
// files or parent directories: that could execute an unrelated program.
fn default_exec_target() -> Result<Option<&'static str>, String> {
    if project::has_manifest_candidate(Path::new(".")) {
        return Ok(Some("."));
    }
    for candidate in ["src/main.srp", "main.srp"] {
        let metadata = match fs::symlink_metadata(candidate) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(format!("could not inspect {candidate}: {error}")),
        };
        // A symlink was accepted before when it led to a regular source.
        // Check its destination separately so a dangling link is not absence.
        let metadata = if metadata.file_type().is_symlink() {
            fs::metadata(candidate)
                .map_err(|error| format!("could not resolve {candidate}: {error}"))?
        } else {
            metadata
        };
        if !metadata.is_file() {
            return Err(format!(
                "implicit entrypoint {candidate} must be a regular file"
            ));
        }
        return Ok(Some(candidate));
    }
    Ok(None)
}

fn dispatch(
    mut args: Vec<OsString>,
    output: &mut impl Write,
    errors: &mut impl Write,
    output_json_diagnostics: &mut bool,
) -> u8 {
    if args.is_empty() {
        return write_output(output.write_all(HELP.as_bytes()), errors);
    }
    if args[0] == "native-exe" {
        return object_cli::run_executable(&args[1..], output, errors);
    }
    if args[0] == "native-object" {
        return object_cli::run(&args[1..], output, errors);
    }
    if args[0] == "bigint" {
        return bigint_cli::run(&args[1..], output, errors);
    }
    // Canonical CLI routes reuse the existing Scarp library/lexer backends.
    // Existing entry points stay functional during an explicit migration window.
    match args.as_slice() {
        [command, flag] if command == "init" && (flag == "--help" || flag == "-h") => {
            return write_output(output.write_all(INIT_HELP.as_bytes()), errors);
        }
        [command, flag] if command == "create" && (flag == "--help" || flag == "-h") => {
            return write_output(output.write_all(CREATE_HELP.as_bytes()), errors);
        }
        [command, flag] if command == "launch" && (flag == "--help" || flag == "-h") => {
            return write_output(output.write_all(LAUNCH_HELP.as_bytes()), errors);
        }
        [command, flag] if command == "test" && (flag == "--help" || flag == "-h") => {
            return write_output(output.write_all(TEST_HELP.as_bytes()), errors);
        }
        [command, flag] if command == "project" && (flag == "--help" || flag == "-h") => {
            return write_output(output.write_all(PROJECT_HELP.as_bytes()), errors);
        }
        [command, topic, flag]
            if command == "project" && topic == "info" && (flag == "--help" || flag == "-h") =>
        {
            return write_output(output.write_all(PROJECT_HELP.as_bytes()), errors);
        }
        [command] if command == "guide" => {
            return write_output(output.write_all(HELP.as_bytes()), errors);
        }
        [command, flag] if command == "guide" && (flag == "--help" || flag == "-h") => {
            return write_output(output.write_all(GUIDE_HELP.as_bytes()), errors);
        }
        [command, target] if command == "guide" => {
            let page = match target.to_str() {
                Some("exec") => Some(EXEC_HELP),
                Some("bigint") => Some(bigint_cli::HELP),
                Some("native-exe") => Some(object_cli::EXECUTABLE_HELP),
                Some("native-object") => Some(object_cli::HELP),
                Some("inspect") => Some(INSPECT_HELP),
                Some("verify") => Some(VERIFY_HELP),
                Some("explain") => Some(EXPLAIN_HELP),
                Some("guide") => Some(GUIDE_HELP),
                Some("version") => Some(VERSION_HELP),
                Some("diagnose") => Some(DIAGNOSE_HELP),
                Some("create") => Some(CREATE_HELP),
                Some("init") => Some(INIT_HELP),
                Some("test") => Some(TEST_HELP),
                Some("project") => Some(PROJECT_HELP),
                Some("launch") => Some(LAUNCH_HELP),
                _ => None,
            };
            return match page {
                Some(page) => write_output(output.write_all(page.as_bytes()), errors),
                None => {
                    let _ = writeln!(
                        errors,
                        "error: unknown guide topic {:?}\n\n{GUIDE_HELP}",
                        target.to_string_lossy()
                    );
                    2
                }
            };
        }
        [command, group, topic] if command == "guide" && group == "inspect" => {
            let page = inspect_topic_help(topic);
            return match page {
                Some(page) => write_output(output.write_all(page.as_bytes()), errors),
                None => {
                    let _ = writeln!(
                        errors,
                        "error: unknown inspect topic {:?}\n\n{INSPECT_HELP}",
                        topic.to_string_lossy()
                    );
                    2
                }
            };
        }
        [command, ..] if command == "guide" => {
            let _ = writeln!(errors, "error: invalid guide arguments\n\n{GUIDE_HELP}");
            return 2;
        }
        [command] if command == "diagnose" => {
            return diagnose(output, errors, false);
        }
        [command, flag] if command == "diagnose" && (flag == "--help" || flag == "-h") => {
            return write_output(output.write_all(DIAGNOSE_HELP.as_bytes()), errors);
        }
        [command, flag] if command == "diagnose" && flag == "--json" => {
            return diagnose(output, errors, true);
        }
        [command, ..] if command == "diagnose" => {
            let _ = writeln!(
                errors,
                "error: invalid diagnose arguments\n\n{DIAGNOSE_HELP}"
            );
            return 2;
        }
        [command] if command == "version" => {
            return write_output(
                writeln!(output, "scarp {}", env!("CARGO_PKG_VERSION")),
                errors,
            );
        }
        [command, flag] if command == "version" && (flag == "--help" || flag == "-h") => {
            return write_output(output.write_all(VERSION_HELP.as_bytes()), errors);
        }
        [command, ..] if command == "version" => {
            let _ = writeln!(
                errors,
                "error: unexpected version arguments\n\n{VERSION_HELP}"
            );
            return 2;
        }
        [command] if command == "inspect" => {
            return write_output(output.write_all(INSPECT_HELP.as_bytes()), errors);
        }
        [command, flag] if command == "inspect" && (flag == "--help" || flag == "-h") => {
            return write_output(output.write_all(INSPECT_HELP.as_bytes()), errors);
        }
        [command, topic, flag] if command == "inspect" && (flag == "--help" || flag == "-h") => {
            let page = inspect_topic_help(topic);
            return match page {
                Some(page) => write_output(output.write_all(page.as_bytes()), errors),
                None => {
                    let _ = writeln!(
                        errors,
                        "error: unknown inspect topic {:?}\n\n{INSPECT_HELP}",
                        topic.to_string_lossy()
                    );
                    2
                }
            };
        }
        [command, flag] if command == "verify" && (flag == "--help" || flag == "-h") => {
            return write_output(output.write_all(VERIFY_HELP.as_bytes()), errors);
        }
        [command, flag] if command == "exec" && (flag == "--help" || flag == "-h") => {
            return write_output(output.write_all(EXEC_HELP.as_bytes()), errors);
        }
        _ => {}
    }
    if args.first().is_some_and(|command| command == "project") {
        if args.get(1).map_or(true, |topic| topic != "info") {
            let json_diagnostics = args
                .iter()
                .skip(1)
                .take_while(|arg| *arg != "--")
                .any(|arg| arg == "--diagnostic-format=json");
            *output_json_diagnostics = json_diagnostics;
            return file_usage_error(
                "expected 'project info'",
                PROJECT_HELP,
                errors,
                json_diagnostics,
            );
        }
        let mut json = false;
        let mut directory = None;
        let mut separator = false;
        let mut invalid = false;
        let mut diagnostic_format = ProjectDiagnosticFormat::default();
        let mut format_error = None;
        for arg in args.iter().skip(2) {
            if !separator && arg == "--" {
                separator = true;
            } else if !separator && diagnostic_format.read(arg, &mut format_error) {
                continue;
            } else if !separator && arg == "--json" {
                if json {
                    invalid = true;
                }
                json = true;
            } else if (!separator && arg.to_string_lossy().starts_with('-')) || directory.is_some()
            {
                invalid = true;
            } else {
                directory = Some(Path::new(arg));
            }
        }
        *output_json_diagnostics = diagnostic_format.json;
        if invalid || format_error.is_some() {
            return file_usage_error(
                format_error
                    .unwrap_or("expected at most one project directory and a single --json flag"),
                PROJECT_HELP,
                errors,
                diagnostic_format.json,
            );
        }
        let directory = directory.unwrap_or(Path::new("."));
        return match project::info(directory) {
            Ok(info) => write_formatted_output(
                project_info::write(&info, output, json),
                errors,
                diagnostic_format.json,
            ),
            Err(error) => error.report(errors, diagnostic_format.json),
        };
    }
    if args.first().is_some_and(|command| command == "test") {
        use project_tests::{JsonVersion, TestOptions};

        let mut json = None;
        let mut list_only = false;
        let mut require_tests = false;
        let mut filter = None;
        let mut case = None;
        let mut selection_error = None;
        let mut separator = false;
        let mut directory = None;
        let mut invalid = false;
        let mut diagnostic_format = ProjectDiagnosticFormat::default();
        let mut format_error = None;
        let mut arguments = args.iter().skip(1).peekable();
        while let Some(arg) = arguments.next() {
            if !separator && arg == "--" {
                separator = true;
            } else if !separator && diagnostic_format.read(arg, &mut format_error) {
                continue;
            } else if !separator && (arg == "--json" || arg == "--json=v2") {
                if json.is_some() {
                    invalid = true;
                }
                json = Some(if arg == "--json" {
                    JsonVersion::V1
                } else {
                    JsonVersion::V2
                });
            } else if !separator && arg == "--list" {
                if list_only {
                    invalid = true;
                }
                list_only = true;
            } else if !separator && arg == "--require-tests" {
                if require_tests {
                    invalid = true;
                }
                require_tests = true;
            } else if !separator && arg == "--filter" {
                if filter.is_some() {
                    selection_error.get_or_insert("--filter cannot be repeated");
                }
                // A valid filter never starts with a hyphen. Leave any later
                // option (including the diagnostic format or --) unconsumed.
                let value = arguments
                    .next_if(|arg| !arg.to_string_lossy().starts_with('-'))
                    .and_then(|value| value.to_str());
                match value {
                    Some(value) if project_tests::valid_filter(value) => filter = Some(value),
                    _ => {
                        selection_error
                            .get_or_insert("--filter requires a literal test filename substring");
                    }
                }
            } else if !separator && arg == "--case" {
                if case.is_some() {
                    selection_error.get_or_insert("--case cannot be repeated");
                }
                // A report label starts with tests/, so the next option
                // (notably --diagnostic-format) cannot be its value.
                let value = arguments
                    .next_if(|arg| !arg.to_string_lossy().starts_with('-'))
                    .and_then(|value| value.to_str());
                match value {
                    Some(value) if project_tests::valid_case_label(value) => case = Some(value),
                    _ => {
                        selection_error
                            .get_or_insert("--case requires an exact tests/NAME.srp report path");
                    }
                }
            } else if (!separator && arg.to_string_lossy().starts_with('-')) || directory.is_some()
            {
                invalid = true;
            } else {
                directory = Some(Path::new(arg));
            }
        }
        if case.is_some() && filter.is_some() {
            selection_error.get_or_insert("--case and --filter cannot be combined");
        }
        *output_json_diagnostics = diagnostic_format.json;
        let usage_error = format_error.or(selection_error);
        if invalid || usage_error.is_some() {
            return file_usage_error(
                usage_error
                    .unwrap_or("expected at most one project directory and optional test flags"),
                TEST_HELP,
                errors,
                diagnostic_format.json,
            );
        }
        return project_tests::run(
            directory.unwrap_or(Path::new(".")),
            output,
            errors,
            TestOptions {
                json,
                json_diagnostics: diagnostic_format.json,
                list_only,
                require_tests,
                filter,
                case,
            },
        );
    }
    if args
        .first()
        .is_some_and(|command| command == "create" || command == "init")
    {
        let modern = args[0] == "init";
        let command_help = if modern { INIT_HELP } else { CREATE_HELP };
        let mut destination = None;
        let mut separator = false;
        let mut invalid = false;
        let mut diagnostic_format = ProjectDiagnosticFormat::default();
        let mut format_error = None;
        for arg in args.iter().skip(1) {
            if !separator && arg == "--" {
                separator = true;
            } else if !separator && diagnostic_format.read(arg, &mut format_error) {
                continue;
            } else if (!separator && arg.to_string_lossy().starts_with('-'))
                || destination.is_some()
            {
                invalid = true;
            } else {
                destination = Some(Path::new(arg));
            }
        }
        *output_json_diagnostics = diagnostic_format.json;
        let destination = match (destination, invalid, format_error) {
            (Some(destination), false, None) => destination,
            _ => {
                return file_usage_error(
                    format_error.unwrap_or("expected a new project directory"),
                    command_help,
                    errors,
                    diagnostic_format.json,
                );
            }
        };
        let created = if modern {
            project::init(destination)
        } else {
            project::create(destination)
        };
        return match created {
            Ok(()) => write_formatted_output(
                writeln!(output, "Created Scarp project: {}", destination.display()),
                errors,
                diagnostic_format.json,
            ),
            Err(message) => {
                if diagnostic_format.json {
                    let _ = scarp::diagnostics::write_json_message(&message, None, errors);
                } else {
                    let _ = writeln!(errors, "error: {message}");
                }
                1
            }
        };
    }
    // Keep the user-facing topic while sharing the existing file parser.
    // In particular, AST is not a top-level command and navigation uses the
    // modules parser, but usage messages must still name the original topic.
    let mut inspect_help = None;
    let mut navigation = None;
    let mut inspect_ast = false;
    if args[0] == "inspect" {
        let Some((topic, help)) = args
            .get(1)
            .and_then(|topic| inspect_topic_help(topic).map(|help| (topic, help)))
        else {
            let json = diagnostic_format_hint(&args);
            *output_json_diagnostics = json;
            return file_usage_error(
                "expected inspect tokens, inspect ast, inspect modules, inspect symbols or inspect references",
                INSPECT_HELP,
                errors,
                json,
            );
        };
        inspect_help = Some(help);
        navigation = match topic.to_str() {
            Some("symbols") => Some(false),
            Some("references") => Some(true),
            _ => None,
        };
        inspect_ast = topic == "ast";
        args.remove(0);
        if navigation.is_some() {
            args[0] = OsString::from("modules");
        } else if inspect_ast {
            args[0] = OsString::from("tokens");
        }
    }
    let format_hint = diagnostic_format_hint(&args);
    if args.first().is_some_and(|command| command == "explain") {
        return match args.as_slice() {
            [_, flag] if flag == "--help" || flag == "-h" => {
                write_output(output.write_all(EXPLAIN_HELP.as_bytes()), errors)
            }
            [_, code] => match code
                .to_str()
                .and_then(scarp::diagnostics::DiagnosticKind::from_code)
            {
                Some(kind) => write_output(
                    writeln!(output, "{}: {}", kind.code(), kind.explanation()),
                    errors,
                ),
                None => {
                    let _ = writeln!(
                        errors,
                        "error: unknown diagnostic code {:?}\n\n{EXPLAIN_HELP}",
                        code.to_string_lossy()
                    );
                    2
                }
            },
            _ => {
                let _ = writeln!(
                    errors,
                    "error: expected one diagnostic code\n\n{EXPLAIN_HELP}"
                );
                2
            }
        };
    }
    match args.as_slice() {
        [flag] if flag == "--help" || flag == "-h" => {
            return write_output(output.write_all(HELP.as_bytes()), errors);
        }
        [command, flag] if file_command(command) && (flag == "--help" || flag == "-h") => {
            let help = match command.to_str() {
                Some("run") => RUN_HELP,
                Some("verify") => VERIFY_HELP,
                Some("check") => CHECK_HELP,
                Some("modules") => MODULES_HELP,
                _ => TOKENS_HELP,
            };
            return write_output(output.write_all(help.as_bytes()), errors);
        }
        [flag] if flag == "--version" || flag == "-V" => {
            return write_output(
                writeln!(output, "scarp {}", env!("CARGO_PKG_VERSION")),
                errors,
            );
        }
        _ => {}
    }
    let usage_help = inspect_help.unwrap_or_else(|| file_help(&args[0]));
    let Invocation {
        command,
        filename,
        options,
        input_limits,
        input_file,
        interactive,
        json,
        why,
        json_diagnostics,
    } = match invocation(&args) {
        Ok(invocation) => invocation,
        Err(message) => {
            *output_json_diagnostics = format_hint;
            return file_usage_error(message, usage_help, errors, format_hint);
        }
    };
    *output_json_diagnostics = json_diagnostics;
    let filename = match filename {
        Some(filename) => filename,
        None if command == "exec" => match default_exec_target() {
            Ok(Some(target)) => OsStr::new(target),
            Err(message) => {
                if json_diagnostics {
                    let _ = scarp::diagnostics::write_json_message(&message, None, errors);
                } else {
                    let _ = writeln!(errors, "error: {message}");
                }
                return 1;
            }
            Ok(None) => return file_usage_error(
                "no Scarp entrypoint found in the current directory; add scarp.project, src/main.srp or main.srp, or pass an explicit .srp path",
                EXEC_HELP,
                errors,
                json_diagnostics,
            ),
        },
        // Options have already been parsed. A missing positional target
        // still selects the current project when valid flags were supplied.
        None if (command == "run" || command == "verify")
            && project::has_manifest_candidate(Path::new(".")) => OsStr::new("."),
        None => return file_usage_error(
            "expected a command and a file path",
            usage_help,
            errors,
            json_diagnostics,
        ),
    };
    if why.is_some() && navigation.is_some() {
        return file_usage_error(
            "--why is available only for module inspection",
            if navigation == Some(true) {
                REFERENCES_HELP
            } else {
                SYMBOLS_HELP
            },
            errors,
            json_diagnostics,
        );
    }
    if !file_command(command) {
        let _ = writeln!(
            errors,
            "error: unknown command {:?}\n\n{HELP}",
            command.to_string_lossy()
        );
        return 2;
    }
    let path = Path::new(filename);
    // Resolve the parsed target once. In particular, an option operand is
    // never mistaken for a project path, and launch never reparses a manifest
    // entrypoint as a new command line.
    let use_manifest = match command.to_str() {
        Some("launch") => true,
        Some("exec" | "verify" | "modules") => path.is_dir(),
        Some("tokens") if inspect_help.is_some() => path.is_dir(),
        // Historical run treats a manifest-free directory as a source path.
        Some("run") => path.is_dir() && project::has_manifest_candidate(path),
        _ => false,
    };
    let project_source = if use_manifest {
        match project::info(path) {
            Ok(project) => Some(project),
            Err(error) => return error.report(errors, json_diagnostics),
        }
    } else {
        None
    };
    // A manifest selects the trust boundary as well as the entry. Explicit
    // source paths still use the standalone file's parent as their boundary.
    let limits = ModuleLimits::default();
    if let Some(references) = navigation {
        let index = modules::symbols::IndexLimits::default();
        let compiled = match project_source {
            Some(project) => modules::load_file_in_root(&project.entry_path, &project.root, limits)
                .and_then(|graph| modules::resolve_indexed(graph, index)),
            None => modules::compile_indexed_file(path, limits, index),
        };
        let indexed = match compiled {
            Ok(p) => p,
            Err(error) => return report_module_diagnostic(&error, errors, json_diagnostics),
        };
        return write_formatted_output(
            match (references, json) {
                (false, false) => indexed.index().write_symbols(output),
                (true, false) => indexed.index().write_references(output),
                (false, true) => indexed.index().write_symbols_json(output),
                (true, true) => indexed.index().write_references_json(output),
            },
            errors,
            json_diagnostics,
        );
    }
    if command != "tokens" {
        let compiled = match project_source {
            Some(project) => modules::load_file_in_root(&project.entry_path, &project.root, limits)
                .and_then(modules::resolve),
            None => modules::compile_file(path, limits),
        };
        let program = match compiled {
            Ok(program) => program,
            Err(error) => {
                return report_module_diagnostic(&error, errors, json_diagnostics);
            }
        };
        return if command == "modules" {
            if let Some(target) = why {
                let Some(route) = program.import_path(0, target) else {
                    let message = format!("source ID {target} is not in the loaded module graph");
                    if json_diagnostics {
                        let _ = scarp::diagnostics::write_json_message(&message, None, errors);
                    } else {
                        let _ = writeln!(errors, "error: {message}");
                    }
                    return 1;
                };
                return write_formatted_output(
                    if json {
                        route.write_json(output)
                    } else {
                        route.write_text(output)
                    },
                    errors,
                    json_diagnostics,
                );
            }
            write_formatted_output(
                if json {
                    program.write_inspection_json(output)
                } else {
                    program.write_inspection(output)
                },
                errors,
                json_diagnostics,
            )
        } else if command == "verify" {
            // The compiler loaded and resolved the entire source graph. Do not
            // evaluate runtime statements (legacy check does evaluate them).
            0
        } else if command == "check" {
            match program.check(options) {
                Ok(()) => 0,
                Err(error) => report_module_diagnostic(&error, errors, json_diagnostics),
            }
        } else {
            let stdin = io::stdin();
            let result = if let Some(input_path) = input_file {
                // Explicit file selection never touches ambient stdin. Open
                // only after source graph compilation and static checks pass.
                let file = match open_program_input_file(Path::new(input_path)) {
                    Ok(file) => file,
                    Err(error) => {
                        let message = format!(
                            "could not open input file '{}': {error}",
                            Path::new(input_path).display()
                        );
                        if json_diagnostics {
                            let _ = scarp::diagnostics::write_json_message(&message, None, errors);
                        } else {
                            let _ = writeln!(errors, "error: {message}");
                        }
                        return 1;
                    }
                };
                let mut reader = BufReader::new(file);
                if interactive {
                    program.execute_with_interactive_input(
                        &mut reader,
                        output,
                        errors,
                        options,
                        input_limits,
                    )
                } else {
                    program.execute_with_input(&mut reader, output, errors, options, input_limits)
                }
            } else if interactive {
                program.execute_with_interactive_input(
                    &mut stdin.lock(),
                    output,
                    errors,
                    options,
                    input_limits,
                )
            } else if stdin.is_terminal() {
                // Without explicit opt-in, terminal reads remain unavailable.
                program.execute(output, errors, options)
            } else {
                program.execute_with_input(&mut stdin.lock(), output, errors, options, input_limits)
            };
            match result {
                Ok(()) => 0,
                Err(ModuleRunError::Diagnostic(error)) => {
                    report_module_diagnostic(&error, errors, json_diagnostics)
                }
                Err(ModuleRunError::Output(error)) => {
                    write_formatted_output(Err(error), errors, json_diagnostics)
                }
            }
        };
    }
    let source_path = project_source
        .as_ref()
        .map_or(path, |project| project.entry_path.as_path());
    let source = match project_source.as_ref() {
        Some(project) => read_project_frontend_source(project, limits.max_file_bytes),
        None => read_frontend_source(path)
            .map_err(|error| format!("could not read '{}': {error}", path.display())),
    };
    let source = match source {
        Ok(source) => source,
        Err(message) => {
            if json_diagnostics {
                let _ = scarp::diagnostics::write_json_message(&message, None, errors);
            } else {
                let _ = writeln!(errors, "error: {message}");
            }
            return 1;
        }
    };
    if command == "tokens" && inspect_ast {
        // Parse-only frontend inspection: does not load imports, resolve names,
        // execute code, or create artifacts. Debug output is not a stable API.
        match scarp::parse(&source) {
            Ok(program) => {
                write_formatted_output(writeln!(output, "{program:#?}"), errors, json_diagnostics)
            }
            Err(error) => report_diagnostic(&error, source_path, &source, errors, json_diagnostics),
        }
    } else if command == "tokens" {
        match lexer::lex(&source) {
            Ok(tokens) => {
                let mut locations = LocationTracker::new(&source);
                for token in tokens {
                    let start = locations.at(token.span.start);
                    let end = locations.at(token.span.end);
                    if let Err(error) = writeln!(
                        output,
                        "{}:{}..{}:{}  {}  [{}..{}]",
                        start.line,
                        start.column,
                        end.line,
                        end.column,
                        token.kind,
                        token.span.start,
                        token.span.end,
                    ) {
                        return write_formatted_output(Err(error), errors, json_diagnostics);
                    }
                }
                0
            }
            Err(error) => report_diagnostic(&error, source_path, &source, errors, json_diagnostics),
        }
    } else {
        unreachable!("run/check handled by the module compiler")
    }
}

// Validate an explicit input path even if the program will not read it.
fn open_program_input_file(path: &Path) -> io::Result<fs::File> {
    fn require_regular(metadata: fs::Metadata) -> io::Result<()> {
        if metadata.is_file() {
            Ok(())
        } else {
            Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected a regular file (use redirected stdin for a stream)",
            ))
        }
    }

    // Check before opening so a directory or special file is not passed to
    // the runtime. Check the opened handle as well; preserve ordinary symlinks.
    require_regular(fs::metadata(path)?)?;
    let file = fs::File::open(path)?;
    require_regular(file.metadata()?)?;
    Ok(file)
}

fn read_project_frontend_source(
    project: &project::ProjectInfo,
    max_bytes: usize,
) -> Result<String, String> {
    // Use the same containment and checked-handle reads as the module loader,
    // but read exactly the entry rather than constructing a module graph.
    let loader = FileSourceLoader::new(&project.root)
        .map_err(|error| format!("could not open trusted project loader: {error}"))?;
    let identity = loader
        .resolve(None, &project.entry)
        .map_err(|error| error.to_string())?;
    loader
        .load(&identity, max_bytes)
        .map_err(|error| error.to_string())
}

fn read_frontend_source(path: &Path) -> io::Result<String> {
    // Reject a known non-regular path before opening it (for example a FIFO).
    // The opened handle is then independently checked before any read.
    if !fs::metadata(path)?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "not a regular file",
        ));
    }
    read_frontend_source_file(
        fs::File::open(path)?,
        ModuleLimits::default().max_file_bytes,
    )
}

fn read_frontend_source_file(file: fs::File, limit: usize) -> io::Result<String> {
    let too_large = || {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("source file exceeds {limit} bytes"),
        )
    };
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "not a regular file",
        ));
    }
    if metadata.len() > limit as u64 {
        return Err(too_large());
    }
    let mut source = String::new();
    // Enforce the cap during the read as well, in case the file grows.
    file.take((limit as u64).saturating_add(1))
        .read_to_string(&mut source)?;
    if source.len() > limit {
        return Err(too_large());
    }
    Ok(source)
}

fn file_command(command: &OsStr) -> bool {
    matches!(
        command.to_str(),
        Some("run" | "exec" | "launch" | "verify" | "tokens" | "check" | "modules")
    )
}

fn execution_command(command: &OsStr) -> bool {
    matches!(command.to_str(), Some("run" | "exec" | "launch"))
}

fn inspect_topic_help(topic: &OsStr) -> Option<&'static str> {
    match topic.to_str()? {
        "tokens" => Some(INSPECT_TOKENS_HELP),
        "ast" => Some(INSPECT_AST_HELP),
        "modules" => Some(INSPECT_MODULES_HELP),
        "symbols" => Some(SYMBOLS_HELP),
        "references" => Some(REFERENCES_HELP),
        _ => None,
    }
}

fn file_help(command: &OsStr) -> &'static str {
    match command.to_str() {
        Some("exec") => EXEC_HELP,
        Some("launch") => LAUNCH_HELP,
        _ => HELP,
    }
}

fn file_usage_error(message: &str, help: &str, errors: &mut impl Write, json: bool) -> u8 {
    if json {
        let _ = scarp::diagnostics::write_json_message(message, Some(help), errors);
    } else {
        let _ = writeln!(errors, "error: {message}\n\n{help}");
    }
    2
}

fn execution_limit_flag(flag: &str) -> bool {
    matches!(
        flag,
        "--max-steps"
            | "--max-prints"
            | "--max-call-depth"
            | "--max-calls"
            | "--max-live-slots"
            | "--max-capture-bytes"
            | "--max-vector-bytes"
            | "--max-text-bytes"
            | "--max-tuple-bytes"
            | "--max-bigint-digits"
            | "--max-bigint-bytes"
            | "--max-array-bytes"
            | "--max-input-line-bytes"
            | "--max-input-bytes"
            | "--max-input-reads"
    )
}

#[derive(Default)]
struct ProjectDiagnosticFormat {
    seen: bool,
    json: bool,
}

impl ProjectDiagnosticFormat {
    fn read(&mut self, arg: &OsStr, error: &mut Option<&'static str>) -> bool {
        let Some(value) = arg
            .to_str()
            .and_then(|arg| arg.strip_prefix("--diagnostic-format="))
        else {
            return false;
        };
        // Honor a valid JSON request even when another option causes usage
        // to fail, but never scan after an argument separator.
        self.json |= value == "json";
        if self.seen {
            error.get_or_insert("diagnostic format cannot be repeated");
        } else if !matches!(value, "json" | "text") {
            error.get_or_insert("diagnostic format must be json or text");
        }
        self.seen = true;
        true
    }
}

// Usage errors can occur before a complete invocation exists. Respect a JSON
// request only in the option prefix; filenames and arguments after -- are opaque.
fn diagnostic_format_hint(args: &[OsString]) -> bool {
    let mut args = args.iter().peekable();
    let first = args.next();
    // A nested inspection topic occupies one word. If it is missing, keep
    // the first option available so this usage error can still use JSON.
    if first.is_some_and(|command| command == "inspect") {
        args.next_if(|topic| !topic.to_string_lossy().starts_with('-'));
    }
    let mut json = false;
    while let Some(argument) = args.next().and_then(|arg| arg.to_str()) {
        if argument == "--" || argument == "-" || !argument.starts_with('-') {
            break;
        }
        if let Some(value) = argument.strip_prefix("--diagnostic-format=") {
            json |= value == "json";
        } else if argument == "--input-file" || execution_limit_flag(argument) {
            // An option's missing value must not swallow a following flag
            // (most importantly the requested diagnostics transport or --).
            // Native/single-dash input filenames still occupy the value slot.
            args.next_if(|value| !value.to_string_lossy().starts_with("--"));
        }
        // Unknown options still belong to the option prefix; their presence
        // does not make a later transport flag or separator into a filename.
    }
    json
}

struct Invocation<'a> {
    command: &'a OsStr,
    filename: Option<&'a OsStr>,
    options: ExecutionOptions,
    input_limits: InputLimits,
    input_file: Option<&'a OsStr>,
    interactive: bool,
    json: bool,
    why: Option<usize>,
    json_diagnostics: bool,
}

fn invocation(args: &[OsString]) -> Result<Invocation<'_>, &'static str> {
    let command = args.first().ok_or("expected a command and a file path")?;
    let mut options = ExecutionOptions::default();
    let mut input_limits = InputLimits::default();
    let mut input_file = None;
    let mut interactive = false;
    let mut index = 1;
    let mut seen = Vec::new();
    let mut separator = false;
    let mut json = false;
    let mut why = None;
    let mut json_diagnostics = false;
    let mut seen_format = false;
    while let Some(argument) = args.get(index) {
        if argument == "--" {
            separator = true;
            index += 1;
            break;
        }
        if let Some(value) = argument
            .to_str()
            .and_then(|arg| arg.strip_prefix("--diagnostic-format="))
        {
            if !file_command(command) {
                return Err("diagnostic format is available only for source-file commands");
            }
            if seen_format {
                return Err("diagnostic format cannot be repeated");
            }
            json_diagnostics = match value {
                "json" => true,
                "text" => false,
                _ => return Err("diagnostic format must be json or text"),
            };
            seen_format = true;
            index += 1;
            continue;
        }
        if let Some(value) = argument.to_str().and_then(|arg| arg.strip_prefix("--why=")) {
            if command != "modules" {
                return Err("--why is available only for module inspection");
            }
            if why.is_some() {
                return Err("--why cannot be repeated");
            }
            if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
                return Err("--why requires a decimal source ID");
            }
            why = Some(
                value
                    .parse()
                    .map_err(|_| "--why source ID exceeds the supported range")?,
            );
            index += 1;
            continue;
        }
        if command == "modules" && argument == "--json" {
            if json {
                return Err("--json cannot be repeated");
            }
            json = true;
            index += 1;
            continue;
        }
        if argument == "--interactive" {
            if !execution_command(command) {
                return Err("--interactive is available only for executable programs");
            }
            if interactive {
                return Err("--interactive cannot be repeated");
            }
            interactive = true;
            index += 1;
            continue;
        }
        if argument == "--input-file" {
            if !execution_command(command) {
                return Err("--input-file is available only for executable programs");
            }
            if input_file.is_some() {
                return Err("--input-file cannot be repeated");
            }
            let path = args.get(index + 1).ok_or("--input-file requires a path")?;
            if path.to_string_lossy().starts_with("--") {
                return Err("--input-file requires a path");
            }
            input_file = Some(path.as_os_str());
            index += 2;
            continue;
        }
        let flag = match argument.to_str() {
            Some(flag) if execution_limit_flag(flag) => flag,
            _ => break,
        };
        if !execution_command(command) && command != "check" {
            return Err("execution limits are available only for run and check");
        }
        if seen.contains(&flag) {
            return Err("execution limit options cannot be repeated");
        }
        let digits = args
            .get(index + 1)
            .and_then(|value| value.to_str())
            .ok_or("expected a decimal execution limit")?;
        if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err("execution limits must contain decimal digits only");
        }
        let value = digits
            .parse::<u64>()
            .map_err(|_| "execution limit is too large")?;
        match flag {
            "--max-steps" => options.limits.max_steps = value,
            "--max-calls" => options.max_calls = value,
            _ => {
                let value = usize::try_from(value).map_err(|_| "resource limit is too large")?;
                match flag {
                    "--max-prints" => options.limits.max_prints = value,
                    "--max-call-depth" => options.max_call_depth = value,
                    "--max-live-slots" => options.max_live_slots = value,
                    "--max-capture-bytes" => options.max_capture_bytes = value,
                    "--max-vector-bytes" => options.max_vector_bytes = value,
                    "--max-text-bytes" => options.max_text_bytes = value,
                    "--max-tuple-bytes" => options.max_tuple_bytes = value,
                    "--max-bigint-digits" => {
                        if value > scarp::bigint::MAX_BIGINT_DIGITS {
                            return Err("bigint digit limit exceeds platform ceiling (1000000000 on 64-bit, 10000000 otherwise)");
                        }
                        options.max_bigint_digits = value;
                    }
                    "--max-bigint-bytes" => options.max_bigint_bytes = value,
                    "--max-array-bytes" => options.max_array_bytes = value,
                    "--max-input-line-bytes" => input_limits.max_line_bytes = value,
                    "--max-input-bytes" => input_limits.max_total_bytes = value,
                    "--max-input-reads" => input_limits.max_reads = value,
                    _ => unreachable!(),
                }
            }
        }
        seen.push(flag);
        index += 2;
    }
    let filename = args.get(index).map(OsString::as_os_str);
    if filename.is_some_and(|path| {
        index + 1 != args.len() || (!separator && path.to_string_lossy().starts_with('-'))
    }) {
        return Err("expected a command and a file path");
    }
    Ok(Invocation {
        command: command.as_os_str(),
        filename,
        options,
        input_limits,
        input_file,
        interactive: interactive || command == "exec",
        json,
        why,
        json_diagnostics,
    })
}

fn report_diagnostic(
    error: &Diagnostic,
    path: &Path,
    source: &str,
    errors: &mut impl Write,
    json: bool,
) -> u8 {
    if json {
        let _ = error.write_json(&path.to_string_lossy(), source, errors);
    } else {
        let _ = writeln!(errors, "{}", error.render(&path.to_string_lossy(), source));
    }
    1
}

fn report_module_diagnostic(
    error: &modules::ModuleDiagnostic,
    errors: &mut impl Write,
    json: bool,
) -> u8 {
    if json {
        let _ = error.write_json(errors);
    } else {
        let _ = writeln!(errors, "{}", error.render());
    }
    1
}

fn write_formatted_output(result: io::Result<()>, errors: &mut impl Write, json: bool) -> u8 {
    match result {
        Ok(()) => 0,
        Err(error) if error.kind() == io::ErrorKind::BrokenPipe => 0,
        Err(error) => {
            if json {
                let _ = scarp::diagnostics::write_json_message(
                    &format!("could not write output: {error}"),
                    None,
                    errors,
                );
            } else {
                let _ = writeln!(errors, "error: could not write output: {error}");
            }
            1
        }
    }
}

fn write_output(result: io::Result<()>, errors: &mut impl Write) -> u8 {
    write_formatted_output(result, errors, false)
}

#[cfg(test)]
mod frontend_handle_tests {
    use super::*;

    #[test]
    fn opened_source_enforces_byte_limit_and_strict_utf8() {
        let directory =
            env::temp_dir().join(format!("scarp-frontend-handle-{}", std::process::id()));
        fs::create_dir(&directory).unwrap();
        let path = directory.join("main.srp");
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_file(self.0.join("main.srp"));
                let _ = fs::remove_dir(&self.0);
            }
        }
        let _cleanup = Cleanup(directory);
        fs::write(&path, "é").unwrap();
        assert_eq!(
            read_frontend_source_file(fs::File::open(&path).unwrap(), 2).unwrap(),
            "é"
        );
        assert!(read_frontend_source_file(fs::File::open(&path).unwrap(), 1).is_err());
        fs::write(&path, [0xff]).unwrap();
        assert_eq!(
            read_frontend_source_file(fs::File::open(&path).unwrap(), 2)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn final_flush_uses_parsed_format_and_preserves_broken_pipe() {
        struct FailsOnWrite(io::ErrorKind);
        impl Write for FailsOnWrite {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                Err(io::Error::new(self.0, "simulated output failure"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let path = env::temp_dir().join(format!("scarp-flush-project-{}", std::process::id()));
        project::init(&path).unwrap();
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let cleanup = Cleanup(path);
        for (kind, format, status, json) in [
            (io::ErrorKind::Other, "json", 1, true),
            (io::ErrorKind::Other, "text", 1, false),
            (io::ErrorKind::BrokenPipe, "json", 0, false),
        ] {
            let args = vec![
                "project".into(),
                "info".into(),
                "--json".into(),
                format!("--diagnostic-format={format}").into(),
                cleanup.0.as_os_str().to_owned(),
            ];
            let mut errors = Vec::new();
            assert_eq!(run_cli(args, FailsOnWrite(kind), &mut errors), status);
            if kind == io::ErrorKind::BrokenPipe {
                assert!(errors.is_empty());
            } else {
                let errors = String::from_utf8(errors).unwrap();
                assert!(errors.contains("could not write output"));
                assert_eq!(errors.starts_with("{\"schema_version\":1,"), json);
                assert_eq!(errors.lines().count(), 1);
            }
        }
    }
}
