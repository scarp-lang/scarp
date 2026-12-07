mod bigint_cli;
mod cli_arguments;
mod cli_diagnostic_style;
mod cli_project_diagnostics;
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
    modules::{self, ModuleLimits, ModuleRunError},
};

use cli_arguments::{diagnostic_format_hint, file_command, invocation, Invocation};

const HELP: &str = "Scarp — Build Beyond Boundaries.

Usage:
  scarp <command> [options]

Commands:
  inspect symbols|references [--json] <file.srp|project-directory>  Source navigation
  exec [file.srp|project-directory]  Execute current project or selected source
  verify [file.srp|directory]      Perform static source or project validation
  inspect tokens <file.srp>        Inspect lexer tokens and source locations
  create <directory>               Create a new scarp.project app (same as init)
  init <directory>                 Initialize a new scarp.project app
  project info [options] [directory] Display validated project metadata
  launch <directory>               Execute a Scarp project entrypoint
  run [directory|file.srp]          Run a project or legacy source file
  test [--json|--json=v2] [--list] [--require-tests] [--filter SUBSTRING] [--shard INDEX/TOTAL] [--case tests/NAME.srp] [directory]  Project tests
  bigint add|sub|mul|div|div-wide [options] <left> <right> <new-output>  Calculate with decimal files
  bigint encode|decode [options] <input> <new-output>  Convert a BigInt file
  native-exe <target> ... -o <file>  Emit bounded x86-64 Linux, Windows, UEFI or kernel images
  native-object [--json] <target> <mode> ... -o <file>  Emit an experimental relocatable object
  inspect ast <file.srp>           Show the parsed syntax tree (development)
  inspect modules [--why=ID|--affected=ID] [--json] <file.srp|directory>  Inspect statically checked modules
  explain E####                   Explain a real diagnostic code
  help [command [subcommand]]     Show contextual CLI guidance (also guide)
  guide [command [subcommand]]    Alias for help
  diagnose [--json]               Report actual compiler/host capabilities
  version                         Show the prototype version

Options:
  -h, --help                      Show this help
  -V, --version                   Show the prototype version
  --color auto|always|never       Style human source diagnostics
  --no-color                      Disable diagnostic styling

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
  scarp test --shard 1/2 modern-demo
  scarp test --case tests/smoke.srp modern-demo
  scarp launch demo
  scarp verify examples/hello.srp
  scarp inspect tokens examples/hello.srp
  scarp inspect ast examples/hello.srp
  scarp inspect modules --json examples/module_inspection.srp
  scarp guide exec
  scarp diagnose --json

The original run, check, tokens and modules commands remain available during
migration. The old check command evaluates selected paths; it is not static-only
verification. Experimental native-exe supports bounded x86-64 Linux and Windows
executables, UEFI applications and UEFI kernel images. Package management is unavailable.
";

const VERIFY_HELP: &str =
    "Usage: scarp verify [--diagnostic-format=json|human|text] [--color MODE|--no-color] [--] [file.srp|project-directory]

Statically validate a source file or project directory. Bare 'scarp verify'
validates the current directory if it contains a project manifest. When passing
options, also pass the target path (use '.' for the current project).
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
  scarp inspect tokens [--] <file.srp>
  scarp inspect ast [--] <file.srp>
  scarp inspect modules [--why=ID|--affected=ID] [--json] [--] <file.srp|project-directory>

Read-only frontend or module inspection. Tokens only lexes the entry file; AST
parses it without loading imports, resolving names or executing code. Modules
performs static loading and linking, including scalar constants.
Use --json for successful symbols, references or modules metadata, not for
tokens or ast. Use --diagnostic-format json for errors on stderr.
Use inspect modules --why=ID with a source ID from the module inventory.
";

const INSPECT_TOKENS_HELP: &str = "Usage: scarp inspect tokens [--] <file.srp>

List lexer tokens and UTF-8 source locations without parsing or executing code.
Runtime execution-limit options and --json are not accepted.
--diagnostic-format=json is available for lexer errors.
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
    "Usage: scarp inspect ast [--diagnostic-format=json|text] [--] <file.srp>

Parse one source file and print its actual syntax tree in development debug
format. This does not resolve imported modules, type-check or execute code.
The debug layout is not a stable machine-readable interface. --json is
unsupported for successful AST output; --diagnostic-format=json serializes
only source/parser errors with the existing diagnostic schema.
";

const INSPECT_MODULES_HELP: &str =
    "Usage: scarp inspect modules [--why=ID|--affected=ID] [--json] [--] <file.srp|project-directory>

Statically check the source module graph and list real imports, dependencies,
declarations and typed signatures without executing runtime statements.
An explicit project directory resolves scarp.project or legacy Scarp.project.
--why=ID (or --why ID) explains a shortest import route to the inventory source ID.
Ties use declaration order. With --why, --json emits scarp.import-route v1.
--affected=ID lists the changed module and its transitive importers by shortest distance.
For one batch use --affected=ID,ID (up to 128 IDs, no spaces). IDs are local to
this checked graph. Repeated IDs count once. Rebuild waves are dependency-first.
With --affected, --json emits scarp.module-impact v1 for a single unique ID
and v2 with sorted sources for multiple IDs. The query flags cannot be combined.
Without a query flag, --json emits module metadata; --diagnostic-format=json
selects JSON stderr only for actual errors.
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
Use --diagnostic-format json for machine-readable errors, or human (legacy text)
for terminal diagnostics. The existing --diagnostic-format=json form also works.
Execution-limit options: --max-steps, --max-prints, --max-call-depth, --max-calls,
--max-live-slots, --max-capture-bytes, --max-vector-bytes, --max-text-bytes,
--max-tuple-bytes, --max-array-bytes, --max-bigint-digits, --max-bigint-bytes,
--max-input-line-bytes, --max-input-bytes, --max-input-reads.
--input-file PATH uses an explicit regular file instead of stdin for program input.
For trusted standalone code only: scarp exec --inspect-addresses <file.srp>
This opt-in mode uses default budgets and disables imports and program input.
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

const CREATE_HELP: &str = "Usage: scarp create [--] <new-directory>

Create one new project with the lowercase scarp.project v2 manifest.
Equivalent to init: scaffold src/main.srp, tests/, examples/, README.md and .gitignore.
Reject existing directories (even empty ones); never overwrite existing files.
No network access, package installation, or native build occurs.
";

const INIT_HELP: &str = "Usage: scarp init [--] <new-directory>

Initialize a new standalone application using the declarative scarp.project
manifest, src/main.srp, README.md, .gitignore, tests/ and examples/.
Reject existing paths and do not install packages or run any source.
Use scarp verify DIRECTORY and scarp run DIRECTORY afterwards.
";

const TEST_HELP: &str =
    "Usage: scarp test [--json|--json=v2] [--diagnostic-format=json|human|text] [--list] [--require-tests] [--filter SUBSTRING] [--shard INDEX/TOTAL] [--case tests/NAME.srp] [--] [project-directory]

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
--shard INDEX/TOTAL selects one 1-based shard (1 <= INDEX <= TOTAL <= 64).
After filtering, sharded tests are selected by sorted filename ordinal with
stride TOTAL; listing and both JSON report versions use the same selection.
The literal filter does not support regex/globs; use 1..128 bytes, no leading dash, separators,
colon or control characters. A nonmatching filter reports zero tests.
--case tests/NAME.srp reruns or lists one exact report path (case-sensitive).
A missing case is an error; --case cannot be combined with --filter or --shard.
Files are sorted lexicographically, limited to 64, and checked for symlinks.
An absent tests/ directory counts as an empty suite.
Optional sibling NAME.stdin, NAME.stdout and NAME.stderr fixtures supply
bounded per-test input and compare expected output using exact UTF-8 bytes.
Tests run only trusted Scarp code with existing deterministic default budgets.
Interactive stdin and ordinary program stdout are not forwarded.
--diagnostic-format=json controls setup/usage errors on stderr; test reports
and per-test failure diagnostics on stdout retain their selected schema.
A suite with no tests succeeds by default and reports an explicit zero-test result.
Project/CLI errors go to stderr and do not output successful-report JSON.
No dependency installation, per-test timeout, or custom budgets are supported.
";

const PROJECT_HELP: &str = "Usage:
  scarp project info [--json] [--diagnostic-format=json|human|text] [--] [project-directory]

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

const GUIDE_HELP: &str =
    "Usage: scarp guide [command [subcommand]]\n       scarp help [command [subcommand]]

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
                "Scarp compiler: {version}\nHost: {os}/{arch}\nExecution: interpreter\nStatic verification: available\nModule inspection: available\nProject create/launch: available\nNative executable emission: experimental (Linux and Windows x86-64)\nExperimental x86-64 UEFI emission: applications and kernel images\nPackage management: unavailable"
            ),
            errors,
        )
    }
}

const VERSION_HELP: &str = "Usage: scarp version

Print the actual compiler package version.
";

const RUN_HELP: &str =
    "Usage: scarp run [--diagnostic-format=json|human|text] [budget options] [--] [file.srp|project-directory]

Execute a source file or a project's manifest entrypoint. Bare 'scarp run'
uses the current project if it contains a manifest. When passing options, also
pass the target path (use '.' for the current project). An explicit project
directory needs a manifest; there is no implicit search for its sources.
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
    "Usage: scarp modules [--json] [--diagnostic-format=json|human|text] [--] <file.srp|project-directory>

Load and statically check the module graph, then list files, imports, dependencies
and public/private declarations with typed function signatures and source locations.
A project directory resolves its scarp.project or legacy Scarp.project entrypoint.
No runtime statements, defaults or contracts execute. Scalar module constants are
evaluated during compilation with separate work limits. No runtime-budget options.
Uses the same trusted source root and default module-loading limits as run/check.
Filenames are escaped; dependency labels use the loader's canonical paths.
--diagnostic-format=json writes schema-1 errors to stderr; --json controls successful metadata.
Use scarp inspect modules --why=ID for shortest import routes and --affected=ID for impact.
With inspect modules --why, --json emits schema-v1 scarp.import-route with file-local UTF-8 spans.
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
    let mut status = dispatch(args, &mut output, &mut errors, &mut json_diagnostics);
    // Preserve an already failed command's status if a downstream pipe closes.
    // Try flushing both streams even when one reports an error.
    if let Err(error) = output.flush() {
        if error.kind() != io::ErrorKind::BrokenPipe {
            let flush_status = write_formatted_output(Err(error), &mut errors, json_diagnostics);
            if status == 0 {
                status = flush_status;
            }
        }
    }
    if let Err(error) = errors.flush() {
        if error.kind() != io::ErrorKind::BrokenPipe {
            let flush_status = write_formatted_output(Err(error), &mut errors, json_diagnostics);
            if status == 0 {
                status = flush_status;
            }
        }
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

// Every accepted top-level and inspection topic has one discoverable help page.
const COMMAND_HELP: &[(&str, &str)] = &[
    ("exec", EXEC_HELP),
    ("bigint", bigint_cli::HELP),
    ("native-exe", object_cli::EXECUTABLE_HELP),
    ("native-object", object_cli::HELP),
    ("inspect", INSPECT_HELP),
    ("verify", VERIFY_HELP),
    ("explain", EXPLAIN_HELP),
    ("guide", GUIDE_HELP),
    ("help", GUIDE_HELP),
    ("version", VERSION_HELP),
    ("diagnose", DIAGNOSE_HELP),
    ("create", CREATE_HELP),
    ("init", INIT_HELP),
    ("test", TEST_HELP),
    ("project", PROJECT_HELP),
    ("launch", LAUNCH_HELP),
    ("run", RUN_HELP),
    ("check", CHECK_HELP),
    ("tokens", TOKENS_HELP),
    ("modules", MODULES_HELP),
];

const INSPECT_TOPICS: &[(&str, &str)] = &[
    ("tokens", INSPECT_TOKENS_HELP),
    ("ast", INSPECT_AST_HELP),
    ("modules", INSPECT_MODULES_HELP),
    ("symbols", SYMBOLS_HELP),
    ("references", REFERENCES_HELP),
];

fn help_page(name: &OsStr, topics: &[(&'static str, &'static str)]) -> Option<&'static str> {
    let spelling = name.to_str()?;
    topics
        .iter()
        .find_map(|&(topic, page)| (topic == spelling).then_some(page))
}

fn unknown_topic(kind: &str, name: &OsStr, topics: &[(&'static str, &'static str)]) -> String {
    let candidates: Vec<_> = topics.iter().map(|&(topic, _)| topic).collect();
    cli_arguments::unknown_name(kind, name, &candidates)
}

fn show_inspect_help(topic: &OsStr, output: &mut impl Write, errors: &mut impl Write) -> u8 {
    match help_page(topic, INSPECT_TOPICS) {
        Some(page) => write_output(output.write_all(page.as_bytes()), errors),
        None => {
            let message = unknown_topic("inspect topic", topic, INSPECT_TOPICS);
            file_usage_error(&message, INSPECT_HELP, errors, false)
        }
    }
}

fn show_help_topic(args: &[OsString], output: &mut impl Write, errors: &mut impl Write) -> u8 {
    let page = match args {
        [] => HELP,
        [flag] if cli_arguments::is_help(flag) => GUIDE_HELP,
        [target] => match help_page(target, COMMAND_HELP) {
            Some(page) => page,
            None => {
                let message = unknown_topic("guide topic", target, COMMAND_HELP);
                return file_usage_error(&message, GUIDE_HELP, errors, false);
            }
        },
        [group, topic] if group == "inspect" => return show_inspect_help(topic, output, errors),
        [group, topic] if group == "project" => {
            if topic != "info" {
                let message = cli_arguments::unknown_name("project topic", topic, &["info"]);
                return file_usage_error(&message, PROJECT_HELP, errors, false);
            }
            PROJECT_HELP
        }
        _ => return file_usage_error("invalid guide arguments", GUIDE_HELP, errors, false),
    };
    write_output(output.write_all(page.as_bytes()), errors)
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
    if args[0] == "help" || args[0] == "guide" {
        return show_help_topic(&args[1..], output, errors);
    }
    if args[0] == "exec" && args.get(1).is_some_and(|arg| arg == "--inspect-addresses") {
        return inspect_local_addresses(&args[2..], output, errors);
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
        [command] if command == "version" || command == "--version" || command == "-V" => {
            return write_output(
                writeln!(output, "scarp {}", env!("CARGO_PKG_VERSION")),
                errors,
            );
        }
        [command, flag] if command == "version" && (flag == "--help" || flag == "-h") => {
            return write_output(output.write_all(VERSION_HELP.as_bytes()), errors);
        }
        [command, ..] if command == "version" || command == "--version" || command == "-V" => {
            return file_usage_error("unexpected version arguments", VERSION_HELP, errors, false);
        }
        [command] if command == "inspect" => {
            return write_output(output.write_all(INSPECT_HELP.as_bytes()), errors);
        }
        [command, flag] if command == "inspect" && (flag == "--help" || flag == "-h") => {
            return write_output(output.write_all(INSPECT_HELP.as_bytes()), errors);
        }
        [command, topic, flag] if command == "inspect" && cli_arguments::is_help(flag) => {
            return show_inspect_help(topic, output, errors);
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
            let message = match args.get(1) {
                Some(topic) => cli_arguments::unknown_name("project topic", topic, &["info"]),
                None => "expected 'project info'".into(),
            };
            return file_usage_error(&message, PROJECT_HELP, errors, false);
        }
        let json_diagnostics = cli_project_diagnostics::requested_json(&args[2..]);
        let mut format = cli_project_diagnostics::Format::default();
        let mut json = false;
        let mut directory = None;
        let mut separator = false;
        let mut parsed_json = false;
        let mut arguments = args.iter().skip(2).peekable();
        while let Some(arg) = arguments.next() {
            if !separator {
                if let Some(result) = format.consume(arg, &mut arguments) {
                    match result {
                        Ok(value) => parsed_json = value,
                        Err(message) => {
                            return file_usage_error(
                                message,
                                PROJECT_HELP,
                                errors,
                                json_diagnostics,
                            )
                        }
                    }
                    continue;
                }
            }
            if !separator && arg == "--" {
                separator = true;
            } else if !separator && arg == "--json" {
                if json {
                    return file_usage_error(
                        "--json cannot be repeated",
                        PROJECT_HELP,
                        errors,
                        json_diagnostics,
                    );
                }
                json = true;
            } else if !separator && arg.to_string_lossy().starts_with('-') {
                let message = cli_arguments::unknown_flag(arg, &["--json", "--diagnostic-format"]);
                return file_usage_error(&message, PROJECT_HELP, errors, json_diagnostics);
            } else if directory.is_some() {
                return file_usage_error(
                    "only one project directory is accepted",
                    PROJECT_HELP,
                    errors,
                    json_diagnostics,
                );
            } else {
                directory = Some(Path::new(arg));
            }
        }
        let json_diagnostics = parsed_json;
        *output_json_diagnostics = json_diagnostics;
        let directory = directory.unwrap_or(Path::new("."));
        return match project::info(directory) {
            Ok(info) => write_formatted_output(
                project_info::write(&info, output, json),
                errors,
                json_diagnostics,
            ),
            Err(message) => cli_project_diagnostics::report(&message, errors, json_diagnostics),
        };
    }
    if args.first().is_some_and(|command| command == "test") {
        use project_tests::JsonVersion;

        let json_diagnostics = cli_project_diagnostics::requested_json(&args[1..]);
        let mut format = cli_project_diagnostics::Format::default();
        let mut json = None;
        let mut list_only = false;
        let mut require_tests = false;
        let mut filter: Option<String> = None;
        let mut shard = None;
        let mut case = None;
        let mut separator = false;
        let mut directory = None;
        let mut parsed_json = false;
        let mut arguments = args.iter().skip(1).peekable();
        while let Some(arg) = arguments.next() {
            if !separator {
                if let Some(result) = format.consume(arg, &mut arguments) {
                    match result {
                        Ok(value) => parsed_json = value,
                        Err(message) => {
                            return file_usage_error(message, TEST_HELP, errors, json_diagnostics)
                        }
                    }
                    continue;
                }
            }
            if !separator && arg == "--" {
                separator = true;
            } else if !separator && (arg == "--json" || arg == "--json=v2") {
                if json.is_some() {
                    return file_usage_error(
                        "--json and --json=v2 cannot be repeated or combined",
                        TEST_HELP,
                        errors,
                        json_diagnostics,
                    );
                }
                json = Some(if arg == "--json" {
                    JsonVersion::V1
                } else {
                    JsonVersion::V2
                });
            } else if !separator && arg == "--list" {
                if list_only {
                    return file_usage_error(
                        "--list cannot be repeated",
                        TEST_HELP,
                        errors,
                        json_diagnostics,
                    );
                }
                list_only = true;
            } else if !separator && arg == "--require-tests" {
                if require_tests {
                    return file_usage_error(
                        "--require-tests cannot be repeated",
                        TEST_HELP,
                        errors,
                        json_diagnostics,
                    );
                }
                require_tests = true;
            } else if !separator && arg == "--filter" {
                if filter.is_some() {
                    return file_usage_error(
                        "--filter cannot be repeated",
                        TEST_HELP,
                        errors,
                        json_diagnostics,
                    );
                }
                let Some(value) = arguments
                    .next()
                    .filter(|value| !value.to_string_lossy().starts_with('-'))
                else {
                    return file_usage_error(
                        "--filter requires a filename substring",
                        TEST_HELP,
                        errors,
                        json_diagnostics,
                    );
                };
                let Some(value) = value
                    .to_str()
                    .filter(|value| project_tests::valid_filter(value))
                else {
                    return file_usage_error("--filter must be a valid UTF-8 filename substring (1–128 bytes, without separators or control characters)", TEST_HELP, errors, json_diagnostics);
                };
                filter = Some(value.to_owned());
            } else if !separator && arg == "--case" {
                if case.is_some() {
                    return file_usage_error(
                        "--case cannot be repeated",
                        TEST_HELP,
                        errors,
                        json_diagnostics,
                    );
                }
                // A path from the report can never consume a subsequent flag.
                let value = arguments
                    .next_if(|arg| !arg.to_string_lossy().starts_with('-'))
                    .and_then(|value| value.to_str())
                    .filter(|value| project_tests::valid_case_label(value));
                let Some(value) = value else {
                    return file_usage_error(
                        "--case requires an exact tests/NAME.srp report path",
                        TEST_HELP,
                        errors,
                        json_diagnostics,
                    );
                };
                case = Some(value);
            } else if !separator
                && (arg == "--shard" || arg.to_str().is_some_and(|arg| arg.starts_with("--shard=")))
            {
                if shard.is_some() {
                    return file_usage_error(
                        "--shard cannot be repeated",
                        TEST_HELP,
                        errors,
                        json_diagnostics,
                    );
                }
                let value = if arg == "--shard" {
                    arguments.next().and_then(|value| value.to_str())
                } else {
                    arg.to_str().and_then(|arg| arg.strip_prefix("--shard="))
                };
                shard = value.and_then(project_tests::Shard::parse);
                if shard.is_none() {
                    return file_usage_error(
                        "--shard requires INDEX/TOTAL with 1 <= INDEX <= TOTAL <= 64",
                        TEST_HELP,
                        errors,
                        json_diagnostics,
                    );
                }
            } else if !separator && arg.to_string_lossy().starts_with('-') {
                if arg.to_string_lossy().starts_with("--json=") {
                    return file_usage_error(
                        "expected --json or --json=v2",
                        TEST_HELP,
                        errors,
                        json_diagnostics,
                    );
                }
                let message = cli_arguments::unknown_flag(
                    arg,
                    &[
                        "--json",
                        "--list",
                        "--require-tests",
                        "--filter",
                        "--shard",
                        "--case",
                        "--diagnostic-format",
                    ],
                );
                return file_usage_error(&message, TEST_HELP, errors, json_diagnostics);
            } else if directory.is_some() {
                return file_usage_error(
                    "only one project directory is accepted",
                    TEST_HELP,
                    errors,
                    json_diagnostics,
                );
            } else {
                directory = Some(Path::new(arg));
            }
        }
        if case.is_some() && filter.is_some() {
            return file_usage_error(
                "--case and --filter cannot be combined",
                TEST_HELP,
                errors,
                json_diagnostics,
            );
        }
        if case.is_some() && shard.is_some() {
            return file_usage_error(
                "--case and --shard cannot be combined",
                TEST_HELP,
                errors,
                json_diagnostics,
            );
        }
        let json_diagnostics = parsed_json;
        *output_json_diagnostics = json_diagnostics;
        return project_tests::run(
            directory.unwrap_or(Path::new(".")),
            output,
            errors,
            project_tests::ReportFormat {
                version: json,
                diagnostic_json: json_diagnostics,
            },
            project_tests::Selection {
                list_only,
                require_tests,
                filter: filter.as_deref(),
                shard,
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
        let destination = match args.as_slice() {
            [_, path] if !path.to_string_lossy().starts_with('-') => Some(path),
            [_, separator, path] if separator == "--" => Some(path),
            _ => None,
        };
        let Some(destination) = destination else {
            let _ = writeln!(
                errors,
                "error: expected a new project directory\n\n{command_help}"
            );
            return 2;
        };
        let destination = Path::new(destination);
        let created = if modern {
            project::init(destination)
        } else {
            project::create(destination)
        };
        return match created {
            Ok(()) => write_output(
                writeln!(output, "Created Scarp project: {}", destination.display()),
                errors,
            ),
            Err(message) => {
                let _ = writeln!(errors, "error: {message}");
                1
            }
        };
    }
    let navigation = if args.first().is_some_and(|command| command == "inspect") {
        match args.get(1).and_then(|s| s.to_str()) {
            Some("symbols") => Some(false),
            Some("references") => Some(true),
            _ => None,
        }
    } else {
        None
    };
    let inspect_modules = args.first().is_some_and(|command| command == "inspect")
        && args.get(1).is_some_and(|topic| topic == "modules");
    let inspect_ast = args.first().is_some_and(|command| command == "inspect")
        && args.get(1).is_some_and(|topic| topic == "ast");
    // Read formatting intent before inspect topics are rewritten as aliases.
    let format_hint = diagnostic_format_hint(&args);
    // Keep user-facing help tied to the original inspect topic, not the
    // legacy parser alias used for its shared source-file options.
    let inspect_help = if args.first().is_some_and(|command| command == "inspect") {
        args.get(1)
            .and_then(|topic| help_page(topic, INSPECT_TOPICS))
    } else {
        None
    };
    if args.first().is_some_and(|command| command == "inspect") {
        match args.get(1).and_then(|topic| topic.to_str()) {
            Some("tokens" | "ast" | "modules" | "symbols" | "references") => {
                args.remove(0);
                if navigation.is_some() {
                    args[0] = OsString::from("modules");
                }
                if inspect_ast {
                    // Route through the existing file option parser without
                    // adding an unintended top-level 'ast' alias.
                    args[0] = OsString::from("tokens");
                }
            }
            _ => {
                let message = unknown_topic("inspect topic", &args[1], INSPECT_TOPICS);
                return file_usage_error(
                    &message,
                    INSPECT_HELP,
                    errors,
                    diagnostic_format_hint(&args),
                );
            }
        }
    }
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
            return write_output(output.write_all(file_help(command).as_bytes()), errors);
        }

        _ => {}
    }
    if help_page(&args[0], COMMAND_HELP).is_none() {
        let message = if args[0].to_string_lossy().starts_with('-') {
            cli_arguments::unknown_flag(&args[0], &["--help", "--version", "-h", "-V"])
        } else {
            unknown_topic("command", &args[0], COMMAND_HELP)
        };
        return file_usage_error(&message, HELP, errors, format_hint);
    }
    let Invocation {
        command,
        filename,
        options,
        input_limits,
        input_file,
        interactive,
        json,
        why,
        affected,
        json_diagnostics,
        color,
    } = match invocation(&args, inspect_modules) {
        Ok(invocation) => invocation,
        Err(message) => {
            return file_usage_error(
                &message,
                inspect_help.unwrap_or_else(|| file_help(&args[0])),
                errors,
                format_hint,
            );
        }
    };
    *output_json_diagnostics = json_diagnostics;
    let color = !json_diagnostics && color.stderr_enabled();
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
            inspect_help.unwrap_or_else(|| file_help(command)),
            errors,
            json_diagnostics,
        ),
    };
    let path = Path::new(filename);
    // Resolve the parsed target once. In particular, an option operand is
    // never mistaken for a project path, and launch never reparses a manifest
    // entrypoint as a new command line.
    let use_manifest = match command.to_str() {
        Some("launch") => true,
        Some("exec" | "verify" | "modules") => path.is_dir(),
        // Historical run treats a manifest-free directory as a source path.
        Some("run") => path.is_dir() && project::has_manifest_candidate(path),
        _ => false,
    };
    let project = if use_manifest {
        match project::info(path) {
            Ok(project) => Some(project),
            Err(message) => {
                if json_diagnostics {
                    let _ = scarp::diagnostics::write_json_message(&message, None, errors);
                } else {
                    let _ = writeln!(errors, "error: {message}");
                }
                return 1;
            }
        }
    } else {
        None
    };
    if let Some(references) = navigation {
        let limits = ModuleLimits::default();
        let index = modules::symbols::IndexLimits::default();
        let compiled = match &project {
            Some(project) => modules::compile_indexed_file_in_root(
                &project.entry_path,
                &project.root,
                limits,
                index,
            ),
            None => modules::compile_indexed_file(path, limits, index),
        };
        let indexed = match compiled {
            Ok(p) => p,
            Err(error) => return report_module_diagnostic(&error, errors, json_diagnostics, color),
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
        let limits = ModuleLimits::default();
        let compiled = match &project {
            Some(project) => {
                modules::compile_file_in_root(&project.entry_path, &project.root, limits)
            }
            None => modules::compile_file(path, limits),
        };
        let program = match compiled {
            Ok(program) => program,
            Err(error) => {
                return report_module_diagnostic(&error, errors, json_diagnostics, color);
            }
        };
        return if command == "modules" {
            if let Some(sources) = affected {
                if let Some(source) = sources
                    .iter()
                    .find(|&&id| id >= program.sources().files().len())
                {
                    return file_usage_error(
                        &format!("no module with source ID {source}; run inspect modules to list source IDs"),
                        INSPECT_MODULES_HELP,
                        errors,
                        json_diagnostics,
                    );
                }
                let Some(plan) = program.plan_module_impact(&sources) else {
                    return file_usage_error(
                        "cannot plan impact on this module graph",
                        INSPECT_MODULES_HELP,
                        errors,
                        json_diagnostics,
                    );
                };
                return write_formatted_output(
                    if json {
                        plan.write_json(output)
                    } else {
                        plan.write_text(output)
                    },
                    errors,
                    json_diagnostics,
                );
            }
            if let Some(target) = why {
                let Some(route) = program.import_path(0, target) else {
                    return file_usage_error(
                        &format!("no reachable module with source ID {target}; run inspect modules to list source IDs"),
                        INSPECT_MODULES_HELP,
                        errors,
                        json_diagnostics,
                    );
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
                Err(error) => report_module_diagnostic(&error, errors, json_diagnostics, color),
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
                    report_module_diagnostic(&error, errors, json_diagnostics, color)
                }
                Err(ModuleRunError::Output(error)) => {
                    write_formatted_output(Err(error), errors, json_diagnostics)
                }
            }
        };
    }
    let source = match read_frontend_source(path) {
        Ok(source) => source,
        Err(error) => {
            let message = format!("could not read '{}': {error}", path.display());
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
            Err(error) => {
                report_source_diagnostic(&error, path, &source, errors, json_diagnostics, color)
            }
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
            Err(error) => {
                report_source_diagnostic(&error, path, &source, errors, json_diagnostics, color)
            }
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

fn inspect_local_addresses(
    args: &[OsString],
    output: &mut impl Write,
    errors: &mut impl Write,
) -> u8 {
    let [filename] = args else {
        return file_usage_error(
            "expected exactly one trusted standalone source file",
            EXEC_HELP,
            errors,
            false,
        );
    };
    let path = Path::new(filename);
    let source = match read_frontend_source(path) {
        Ok(source) => source,
        Err(error) => {
            let _ = writeln!(
                errors,
                "error: could not read '{}': {error}",
                path.display()
            );
            return 1;
        }
    };
    match scarp::run_local_address_inspection(&source, output, errors) {
        Ok(()) => 0,
        Err(scarp::RunError::Diagnostic(error)) => {
            report_diagnostic(&error, path, &source, errors, false)
        }
        Err(scarp::RunError::Output(error)) => write_output(Err(error), errors),
    }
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
    read_frontend_bytes(file, limit, too_large)
}

fn read_frontend_bytes(
    reader: impl Read,
    limit: usize,
    too_large: impl FnOnce() -> io::Error,
) -> io::Result<String> {
    let mut bytes = Vec::new();
    // Check the byte budget before decoding. The bounded read can end
    // inside a UTF-8 sequence when an opened file grows past the cap.
    reader
        .take((limit as u64).saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(too_large());
    }
    String::from_utf8(bytes).map_err(|error| {
        let encoding = error.utf8_error();
        let offset = encoding.valid_up_to();
        let detail = match encoding.error_len() {
            Some(length) => format!(
                "source is not valid UTF-8: invalid sequence at byte offset {offset} (length {length})"
            ),
            None => format!(
                "source is not valid UTF-8: incomplete sequence at byte offset {offset}"
            ),
        };
        io::Error::new(io::ErrorKind::InvalidData, detail)
    })
}

fn file_help(command: &OsStr) -> &'static str {
    help_page(command, COMMAND_HELP).unwrap_or(HELP)
}

fn file_usage_error(message: &str, help: &str, errors: &mut impl Write, json: bool) -> u8 {
    if json {
        let _ = scarp::diagnostics::write_json_message(message, Some(help), errors);
    } else {
        let _ = writeln!(errors, "error: {message}\n\n{help}");
    }
    2
}

fn report_diagnostic(
    error: &Diagnostic,
    path: &Path,
    source: &str,
    errors: &mut impl Write,
    json: bool,
) -> u8 {
    report_source_diagnostic(error, path, source, errors, json, false)
}

fn report_source_diagnostic(
    error: &Diagnostic,
    path: &Path,
    source: &str,
    errors: &mut impl Write,
    json: bool,
    color: bool,
) -> u8 {
    if json {
        let _ = error.write_json(&path.to_string_lossy(), source, errors);
    } else {
        let _ = write_styled_diagnostic(
            errors,
            &error.render(&path.to_string_lossy(), source),
            color,
        );
    }
    1
}

fn report_module_diagnostic(
    error: &modules::ModuleDiagnostic,
    errors: &mut impl Write,
    json: bool,
    color: bool,
) -> u8 {
    if json {
        let _ = error.write_json(errors);
    } else {
        let _ = write_styled_diagnostic(errors, &error.render(), color);
    }
    1
}

fn write_styled_diagnostic(errors: &mut impl Write, rendered: &str, color: bool) -> io::Result<()> {
    cli_diagnostic_style::write_human_diagnostic(errors, rendered, color)?;
    errors.write_all(b"\n")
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
    fn byte_budget_wins_over_a_utf8_sequence_truncated_by_the_read_cap() {
        let bytes = "a\u{1f680}".as_bytes();
        let error = read_frontend_bytes(bytes, 2, || {
            io::Error::new(io::ErrorKind::InvalidData, "configured byte cap")
        })
        .unwrap_err();
        assert_eq!(error.to_string(), "configured byte cap");
    }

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
