//! Scarp language front end and interpreter.
//!
//! The prototype separates tokenization, parsing, and execution. A whole file is
//! validated before any statements execute.
//!
//! ```
//! let mut output = Vec::new();
//! scarp::run(r#"print("Hello from Scarp!");"#, &mut output)?;
//! assert_eq!(output, b"Hello from Scarp!\n");
//! # Ok::<(), scarp::RunError>(())
//! ```

pub mod ast;
pub mod bigint;
/// Opt-in, experimental scalar C11 emitter (not a CLI build command).
pub mod c_backend;
/// Experimental bounded exact decimal arithmetic shared by the Rust API and source-level development.
pub mod decimal;
pub mod diagnostics;
/// Optional cumulative host quotas for repeated Rust embedding calls.
pub mod embedding;
pub mod evaluator;
pub mod input;
pub mod interpreter;
mod json;
pub mod lexer;
pub mod limits;
pub mod modules;
/// Experimental Linux x86-64 ELF object generation for checked scalar computation.
pub mod native_object;
mod native_platform;
mod native_preflight;
pub mod numeric;
mod output_stage;
pub mod parser;
pub mod resolver;
mod scalar_ir;
pub mod types;
pub mod value;

use std::{fmt, io};

use ast::Program;
use diagnostics::Diagnostic;
pub use input::InputLimits;
pub use limits::{ExecutionLimits, ExecutionOptions};
pub use resolver::ResolvedProgram;

/// Parse source without performing name resolution or arithmetic evaluation.
pub fn parse(source: &str) -> Result<Program, Diagnostic> {
    parser::parse(&lexer::lex(source)?)
}

/// Parse and resolve a complete source file without evaluating arithmetic.
pub fn compile(source: &str) -> Result<ResolvedProgram, Diagnostic> {
    compile_with_type_limits(source, types::TypeLimits::default())
}

/// Execute a trusted standalone source file with explicitly enabled local
/// integer address observations. Never enable this for untrusted programs,
/// a shared service, or a sandbox. Normal compile/run APIs remain unchanged.
/// No imports, input reader, dereferencing, or arbitrary memory access.
pub fn run_local_address_inspection(
    source: &str,
    stdout: &mut impl io::Write,
    stderr: &mut impl io::Write,
) -> Result<(), RunError> {
    if cfg!(target_family = "wasm") {
        return Err(RunError::Diagnostic(Diagnostic::new(
            diagnostics::DiagnosticKind::NativeUnsupported,
            diagnostics::Span::default(),
            "local address inspection is unavailable in WebAssembly",
        )));
    }
    let syntax = parse(source).map_err(RunError::Diagnostic)?;
    // Explicitly selected profile; do not enable this in module compilation
    // or the normal embedding API. Full logical slots are retained.
    let program = resolver::resolve_native(syntax, native_platform::NativeProfile::LocalInspection)
        .map_err(RunError::Diagnostic)?;
    interpreter::execute_with_io_and_options(&program, stdout, stderr, ExecutionOptions::default())
}

pub fn compile_with_type_limits(
    source: &str,
    limits: types::TypeLimits,
) -> Result<ResolvedProgram, Diagnostic> {
    resolver::resolve_with_type_limits(parse(source)?, limits).map_err(|diagnostic| {
        diagnostic.with_return_annotation(|name| parser::result_annotation(source, name))
    })
}

/// Validate syntax, names, and checked arithmetic without writing program output.
/// A selected input operation fails without reading any external input.
///
/// ```
/// scarp::check("var count = 1; count += 2; print(count);")?;
/// assert!(scarp::check("bind value = 1 / 0;").is_err());
/// # Ok::<(), scarp::diagnostics::Diagnostic>(())
/// ```
pub fn check(source: &str) -> Result<(), Diagnostic> {
    interpreter::validate(&compile(source)?)
}

/// Validate with caller-selected deterministic execution and print budgets.
pub fn check_with_limits(source: &str, limits: ExecutionLimits) -> Result<(), Diagnostic> {
    interpreter::validate_with_limits(&compile(source)?, limits)
}

/// Runtime validation with all function and output-storage resource options.
pub fn check_with_options(source: &str, options: ExecutionOptions) -> Result<(), Diagnostic> {
    interpreter::validate_with_options(&compile(source)?, options)
}

/// Single-writer execution with all interpreter options.
pub fn run_with_options(
    source: &str,
    output: &mut impl io::Write,
    options: ExecutionOptions,
) -> Result<(), RunError> {
    interpreter::execute_with_options(
        &compile(source).map_err(RunError::Diagnostic)?,
        output,
        options,
    )
}

/// Dual-writer execution with all interpreter options.
///
/// ```
/// let (mut out, mut err) = (Vec::new(), Vec::new());
/// scarp::run_with_io_and_options(
///     "funcra twice(n: integer) -> integer { return n * 2; } print(twice(9));",
///     &mut out, &mut err, scarp::ExecutionOptions::default())?;
/// assert_eq!(out, b"18\n");
/// # Ok::<(), scarp::RunError>(())
/// ```
pub fn run_with_io_and_options(
    source: &str,
    stdout: &mut impl io::Write,
    stderr: &mut impl io::Write,
    options: ExecutionOptions,
) -> Result<(), RunError> {
    interpreter::execute_with_io_and_options(
        &compile(source).map_err(RunError::Diagnostic)?,
        stdout,
        stderr,
        options,
    )
}

/// Execute with an explicit buffered input reader and two output destinations.
/// Program output is replayed only after successful evaluation. Consumed input
/// cannot be rolled back. No prompt is flushed before a read.
///
/// ```
/// let mut input = std::io::Cursor::new(b"Ada\n");
/// let (mut out, mut err) = (Vec::new(), Vec::new());
/// scarp::run_with_input("print(read_line());", &mut input, &mut out, &mut err)?;
/// assert_eq!(out, b"Ada\n");
/// # Ok::<(), scarp::RunError>(())
/// ```
pub fn run_with_input(
    source: &str,
    input: &mut impl io::BufRead,
    stdout: &mut impl io::Write,
    stderr: &mut impl io::Write,
) -> Result<(), RunError> {
    run_with_input_and_options(
        source,
        input,
        stdout,
        stderr,
        ExecutionOptions::default(),
        InputLimits::default(),
    )
}

/// Explicit input execution with independent runtime and raw-input quotas.
pub fn run_with_input_and_options(
    source: &str,
    input: &mut impl io::BufRead,
    stdout: &mut impl io::Write,
    stderr: &mut impl io::Write,
    options: ExecutionOptions,
    input_limits: InputLimits,
) -> Result<(), RunError> {
    interpreter::execute_with_input_and_options(
        &compile(source).map_err(RunError::Diagnostic)?,
        input,
        stdout,
        stderr,
        options,
        input_limits,
    )
}

/// Run with an explicitly supplied interactive reader and prompt/output writer.
/// Unlike ordinary print events, prompts become visible before the read and
/// cannot be rolled back if a later operation fails.
pub fn run_with_interactive_input(
    source: &str,
    input: &mut impl io::BufRead,
    stdout: &mut impl io::Write,
    stderr: &mut impl io::Write,
) -> Result<(), RunError> {
    run_with_interactive_input_and_options(
        source,
        input,
        stdout,
        stderr,
        ExecutionOptions::default(),
        InputLimits::default(),
    )
}

/// Interactive execution with independent work, output and raw-input quotas.
pub fn run_with_interactive_input_and_options(
    source: &str,
    input: &mut impl io::BufRead,
    stdout: &mut impl io::Write,
    stderr: &mut impl io::Write,
    options: ExecutionOptions,
    input_limits: InputLimits,
) -> Result<(), RunError> {
    interpreter::execute_with_interactive_input_and_options(
        &compile(source).map_err(RunError::Diagnostic)?,
        input,
        stdout,
        stderr,
        options,
        input_limits,
    )
}

/// A source/evaluation diagnostic or a failure writing program output.
#[derive(Debug)]
pub enum RunError {
    Diagnostic(Diagnostic),
    Output(io::Error),
}

impl fmt::Display for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Diagnostic(error) => error.fmt(f),
            Self::Output(error) => write!(f, "could not write program output: {error}"),
        }
    }
}

impl std::error::Error for RunError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Diagnostic(error) => Some(error),
            Self::Output(error) => Some(error),
        }
    }
}

/// Compile the entire file, then execute it into the provided output stream.
pub fn run(source: &str, output: &mut impl io::Write) -> Result<(), RunError> {
    let program = compile(source).map_err(RunError::Diagnostic)?;
    interpreter::execute(&program, output)
}

/// Execute with caller-selected budgets; budget failures never write output.
pub fn run_with_limits(
    source: &str,
    output: &mut impl io::Write,
    limits: ExecutionLimits,
) -> Result<(), RunError> {
    let program = compile(source).map_err(RunError::Diagnostic)?;
    interpreter::execute_with_limits(&program, output, limits)
}

/// Execute with explicit stdout and stderr destinations; never uses global I/O.
///
/// ```
/// let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
/// scarp::run_with_io("print(\"ready\", true); eprint(\"warning\");", &mut stdout, &mut stderr)?;
/// assert_eq!(stdout, b"ready true\n");
/// assert_eq!(stderr, b"warning\n");
/// # Ok::<(), scarp::RunError>(())
/// ```
pub fn run_with_io(
    source: &str,
    stdout: &mut impl io::Write,
    stderr: &mut impl io::Write,
) -> Result<(), RunError> {
    run_with_io_and_limits(source, stdout, stderr, ExecutionLimits::default())
}

/// Dual-destination execution with deterministic work and output-statement limits.
pub fn run_with_io_and_limits(
    source: &str,
    stdout: &mut impl io::Write,
    stderr: &mut impl io::Write,
    limits: ExecutionLimits,
) -> Result<(), RunError> {
    let program = compile(source).map_err(RunError::Diagnostic)?;
    interpreter::execute_with_io_and_limits(&program, stdout, stderr, limits)
}
