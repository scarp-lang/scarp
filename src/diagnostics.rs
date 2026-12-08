//! Byte spans and source diagnostics. Columns count Unicode scalar values.

use std::fmt::{self, Write};

mod json;
mod location_index;
pub use json::{write_json_message, write_json_positioned_message};
pub(crate) use location_index::LocationIndex;

/// A half-open byte range in the original UTF-8 source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

impl Span {
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Location {
    pub line: usize,
    pub column: usize,
}

fn boundary(source: &str, offset: usize) -> usize {
    let mut offset = offset.min(source.len());
    while !source.is_char_boundary(offset) {
        offset -= 1;
    }
    offset
}

/// Resolve a byte offset to a one-based line and column, including at EOF.
/// Out-of-range and non-boundary offsets are clamped for diagnostic rendering.
pub fn location(source: &str, offset: usize) -> Location {
    let prefix = &source[..boundary(source, offset)];
    let line = prefix.bytes().filter(|byte| *byte == b'\n').count() + 1;
    let column = prefix.rsplit('\n').next().unwrap_or("").chars().count() + 1;
    Location { line, column }
}

/// Incremental locations for nondecreasing byte offsets, such as token spans.
/// Backward requests reset the scan; all offsets use the same clamping and
/// Unicode scalar column rules as `location`.
pub struct LocationTracker<'a> {
    source: &'a str,
    offset: usize,
    position: Location,
    index: Option<&'a LocationIndex>,
}

impl<'a> LocationTracker<'a> {
    pub fn new(source: &'a str) -> Self {
        Self {
            source,
            offset: 0,
            position: Location { line: 1, column: 1 },
            index: None,
        }
    }

    pub(crate) fn with_index(source: &'a str, index: &'a LocationIndex) -> Self {
        Self {
            index: Some(index),
            ..Self::new(source)
        }
    }

    pub fn at(&mut self, offset: usize) -> Location {
        let offset = boundary(self.source, offset);
        if let Some(index) = self.index {
            if index.should_seek(self.offset, offset) {
                (self.offset, self.position) = index.anchor(offset);
            }
        } else if offset < self.offset {
            self.offset = 0;
            self.position = Location { line: 1, column: 1 };
        }
        self.position = advance(self.position, &self.source[self.offset..offset]);
        self.offset = offset;
        self.position
    }

    /// Advance the cursor only to this span's start. Ordered spans can
    /// overlap, so advancing the main cursor to each end could force a
    /// backwards scan before the next start.
    pub(crate) fn span_positions(&mut self, span: Span) -> (Location, Location) {
        let start = self.at(span.start);
        let end_offset = boundary(self.source, span.end);
        let end = if let Some(index) = self
            .index
            .filter(|index| index.should_seek(self.offset, end_offset))
        {
            index.at(self.source, end_offset)
        } else if end_offset >= self.offset {
            advance(start, &self.source[self.offset..end_offset])
        } else {
            location(self.source, end_offset)
        };
        (start, end)
    }
}

fn advance(mut position: Location, fragment: &str) -> Location {
    let bytes = fragment.as_bytes();
    // Large line fragments are common in generated sources and log-sized
    // comments. Count leading UTF-8 bytes, not decoded scalars; CR is
    // deliberately an ordinary scalar here, unlike editor line splitting.
    if bytes.len() >= 64 && !bytes.contains(&b'\n') {
        position.column += if fragment.is_ascii() {
            bytes.len()
        } else {
            bytes.iter().filter(|&&byte| byte & 0xc0 != 0x80).count()
        };
        return position;
    }
    for &byte in bytes {
        if byte == b'\n' {
            position.line += 1;
            position.column = 1;
        } else if byte & 0xc0 != 0x80 {
            position.column += 1;
        }
    }
    position
}

// One catalogue owns variants, stable codes and developer-facing explanations.
macro_rules! diagnostic_catalogue {
    ($($variant:ident => ($code:literal, $explanation:literal)),+ $(,)?) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum DiagnosticKind { $($variant),+ }
        impl DiagnosticKind {
            /// Every supported diagnostic kind in stable code order.
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];
            pub const fn code(self) -> &'static str {
                match self { $(Self::$variant => $code),+ }
            }
            /// Standalone explanation and actionable repair guidance.
            pub const fn explanation(self) -> &'static str {
                match self { $(Self::$variant => $explanation),+ }
            }
            /// Look up an exact canonical code such as E0007.
            pub fn from_code(code: &str) -> Option<Self> {
                Self::ALL.iter().copied().find(|kind| kind.code() == code)
            }
        }
    };
}
diagnostic_catalogue! {
    InvalidCharacter => ("E0001", "Invalid source character. Use the documented punctuation and ASCII identifiers; write Unicode text inside strings or comments."),
    UnterminatedString => ("E0002", "Unterminated string. Match the opening quote or raw delimiter. Ordinary strings must close before a physical newline; use escaped newline text or a multiline literal."),
    InvalidEscape => ("E0003", "Invalid string escape. Use backslash, double quote, n, t or r after a backslash, or \\u{HEX} with one to six ASCII hexadecimal digits for a Unicode scalar value."),
    UnexpectedToken => ("E0004", "Unexpected syntax or invalid binding type. Check punctuation, required initializers, braces and primitive type names at the highlighted token."),
    UnknownStatement => ("E0005", "Unknown statement form. Use bind/var, supported output forms and documented control flow; migrate old let declarations to bind or var."),
    InvalidInteger => ("E0006", "Invalid integer literal or magnitude outside signed 64-bit range. Use decimal, 0x hexadecimal or 0b binary digits from -9223372036854775808 through 9223372036854775807; the minimum magnitude requires direct unary minus. Radix literals do not support separators or fractional parts."),
    ArithmeticOverflow => ("E0007", "Integer arithmetic overflow. Every evaluated intermediate result must fit signed 64-bit, including negation and minimum-integer division by -1. Reduce the operands; a later operation cannot undo an overflow."),
    DivisionByZero => ("E0008", "Division by zero. Supply a nonzero divisor; either sign of floating zero is invalid. Only selected runtime or constant branches are evaluated."),
    ExpressionNesting => ("E0009", "Expression nesting limit exceeded. Reduce nested groups, unary forms, calls or conditional expressions; long flat operator sequences are handled iteratively."),
    UnknownName => ("E0010", "Unknown or inaccessible binding. Declare the name in the current lexical scope before use; functions cannot capture entry-script bindings, and constant initializers cannot read runtime values."),
    DuplicateBinding => ("E0011", "Duplicate binding or module alias collision. Choose a distinct name or a nested lexical scope, and follow the related declaration site."),
    ReservedName => ("E0012", "Reserved binding name. Choose a name outside the language keywords and output forms; identifiers are case-sensitive ASCII names."),
    ImmutableAssignment => ("E0013", "Assignment to an immutable binding. Declare a var when mutation is intended; module constants and repeat indices remain immutable."),
    BlockNesting => ("E0014", "Statement-block nesting limit exceeded. Simplify nested blocks or extract a function without changing scope and control-flow semantics."),
    TypeMismatch => ("E0015", "Incompatible primitive types. Operators, annotations, arguments and assignments require their documented kinds. Use to_float/to_integer only when an explicit exact conversion is intended, and follow related type sites."),
    LoopControl => ("E0016", "Loop control outside its valid context. Use break/continue inside the loop they control; function calls do not inherit a caller's loop."),
    ExecutionLimit => ("E0017", "Execution work budget exceeded. Check loop progress, recursive work and text scan costs; reduce work or explicitly raise --max-steps. The budget counts deterministic tasks, not elapsed time."),
    OutputLimit => ("E0018", "Selected output-statement limit exceeded. Reduce print/write statements or raise --max-prints; check mode enforces the same selected-output budget."),
    RepeatCount => ("E0019", "Invalid counted-repeat value. Supply a nonnegative integer count; the repeat index is immutable and local to the loop."),
    FunctionDefinition => ("E0020", "Invalid or duplicate function declaration. Check names, parameter types/order and defaults; the declared result may be unit, while parameters must be value types."),
    InvalidReturn => ("E0021", "Invalid return context or result type. Return only inside funcra; use a bare return for unit and an expression matching the declared result otherwise."),
    MissingReturn => ("E0022", "A value-returning function has an uncovered path. Return a matching value on every branch or after control flow; a loop alone does not establish a guaranteed return."),
    UnknownFunction => ("E0023", "Unknown or non-callable name. Declare a funcra or use an available built-in with its exact spelling; ordinary bindings are not callable values."),
    CallArguments => ("E0024", "Arguments do not fit the call signature. Check arity, required/default parameters, labels and duplicates. Positional arguments precede named ones; built-ins use positional arguments only."),
    ImpureFunction => ("E0025", "An effect violates a pure context. Pure functions/defaults/contracts cannot call impure user functions; move output to an appropriate runtime caller."),
    ContractViolation => ("E0026", "A needs/ensures condition evaluated to false. Repair the supplied arguments or function result to satisfy the predicate; related call locations identify the invocation."),
    CallLimit => ("E0027", "Function-call count, depth or live-slot allowance exceeded. Check recursion and frame size, then explicitly adjust the named ExecutionOptions or CLI limit when appropriate."),
    FunctionUnsupported => ("E0028", "Unsupported function form or value use. Nested/first-class functions and unsupported captures require a future callable-value design; use a file-level funcra and explicit parameters."),
    CaptureLimit => ("E0029", "Buffered output capture allowance exceeded. Reduce selected output payload or raise --max-capture-bytes; output is prepared before either stream is written."),
    InvalidFloat => ("E0030", "Invalid or nonfinite floating literal. Use a finite binary64 decimal/scientific value; NaN and infinities are not valid Scarp float values."),
    NonFiniteNumber => ("E0031", "A numerical intermediate became nonfinite. Reduce magnitudes or use stable numerical kernels; every stored numerical result must stay finite."),
    VectorLength => ("E0032", "Invalid numerical length or shape. Check matching vector lengths, tile dimensions and kernel-specific nonempty requirements against the related argument locations."),
    VectorIndex => ("E0033", "Numerical vector or tile index outside bounds. Use a nonnegative index within the visible vector window or tile dimensions; negative indexing is not supported."),
    NumericDomain => ("E0034", "Numerical kernel domain requirement failed. Check nonempty inputs, clamp bounds, class indices and the operation's documented mathematical conditions."),
    VectorAllocation => ("E0035", "A bounded numerical buffer could not be reserved. Reduce the requested materialization or host memory pressure; this differs from the configured cumulative payload quota."),
    VectorBudget => ("E0036", "Cumulative numerical payload quota exceeded. Reuse shared immutable windows or reduce materialization, or explicitly raise --max-vector-bytes. This is not a live-heap/process-memory measurement."),
    ModuleSyntax => ("E0037", "Invalid module declaration or constant initializer. Libraries contain imports, functions and immutable scalar constants; calls/vectors/indexing remain forbidden in constant initializers. Put runtime work in a function or entry script."),
    ModuleLoad => ("E0038", "A module source could not be loaded. Check the path, trusted source root, permissions and UTF-8 encoding; explicit loaders own filesystem access."),
    ModuleCycle => ("E0039", "Import or constant dependency cycle. Follow the actual related edges and remove a cycle; local constant initializers may reference only earlier constants."),
    ModuleLimit => ("E0040", "Module-loading, expansion or constant-compilation allowance exceeded. Reduce the graph/expressions or adjust ModuleLimits/ConstantLimits in an embedding host. Runtime --max-steps does not raise compiler limits."),
    ModuleVisibility => ("E0041", "Imported member is private. Use a public wrapper or mark the intended declaration pub in its defining module; aliases do not grant private access."),
    ModuleSymbol => ("E0042", "Unknown alias/member, wrong symbol kind or later constant reference. Check spelling, public declarations and declaration order; functions must be called and constants read as values."),
    ModulePath => ("E0043", "Invalid portable module path. Use a relative slash-separated .srp path inside the trusted root; absolute/platform-specific or escaping paths are rejected."),
    NumericConversion => ("E0044", "Numeric conversion failed or would lose precision. to_float requires exact representability; to_integer requires an integral binary64 value in [-2^63,2^63). The positive i64 boundary rounds upward and is rejected. text_to_integer requires in-range ASCII decimal text; text_to_float requires complete finite decimal syntax and uses binary64 literal rounding. Whitespace, radix prefixes and separators are rejected; trim explicitly."),
    TextIndex => ("E0045", "Text scalar index or slice outside bounds. Use nonnegative indices/counts; single indices must be below text_len(text), while slice start + count may equal it. Indices count Unicode scalar values, not UTF-8 bytes or grapheme clusters."),
    InvalidShift => ("E0046", "Invalid integer shift count. Supply an integer from 0 through 63. Left shift operates on a fixed 64-bit bit pattern, >> extends the sign and >>> fills with zero. Counts are checked rather than masked."),
    TypeComplexity => ("E0047", "Semantic type registry limit exceeded or invalid type limits. Reduce signature/type complexity or adjust TypeLimits in an embedding host. These compiler limits are independent of runtime execution and allocation budgets."),
    TextConstruction => ("E0048", "Invalid or excessive text construction. Repetition counts must be nonnegative, each materialized string is limited to 1048576 UTF-8 bytes, and cumulative new payload is limited by --max-text-bytes / ExecutionOptions.max_text_bytes. Sharing strings does not recharge; retirement does not refund allocation. This is a logical payload cap, not a physical process-memory limit."),
    NativeUnsupported => ("E0049", "Experimental scalar native emission cannot represent this program or would exceed its explicit resource caps. Use interpreter execution, or restrict the source to supported integer/boolean operations, bounded control flow and single-argument stdout lines."),
    SymbolIndexLimit => ("E0050", "Symbol navigation index limit exceeded. Reduce symbol/reference metadata or adjust IndexLimits in Rust embedding. These opt-in limits are separate from compiler module, constant, type, and runtime limits."),
    InvalidBigInt => ("E0051", "Invalid bigint decimal text. Use an optional ASCII + or - followed by at least one ASCII decimal digit. Whitespace, separators, radix prefixes, non-ASCII digits and fractional/exponent notation are rejected; leading zeros and negative zero normalize."),
    BigIntLimit => ("E0052", "Bigint digit or cumulative limb-payload allowance exceeded. Reduce operands/results or explicitly raise --max-bigint-digits or --max-bigint-bytes. Leading input zeros and division scratch count; digit limits have a 1000000000 ceiling on 64-bit targets and 10000000 on other targets. This is not a process-memory cap; work remains bounded separately by --max-steps."),
    BigIntAllocation => ("E0053", "A bigint limb buffer could not be reserved or its capacity calculation overflowed. Reduce operand sizes or host memory pressure; configured digit/payload quota exhaustion uses E0052 instead."),
    InputUnavailable => ("E0054", "Program input is unavailable in this execution mode. Supply an explicit buffered reader, redirect stdin, or use --input-file PATH. Terminal input and visible prompts require --interactive or an explicit interactive Rust API. Legacy check never reads input."),
    InputEof => ("E0055", "End of program input before a new line. An empty LF/CRLF-terminated line is valid empty text and a final nonempty unterminated line is valid. Supply another line or use try_read_line, read_line_or or ask_or to handle EOF."),
    InputEncoding => ("E0056", "Program input contains invalid UTF-8. Encode input as UTF-8; no replacement, normalization or implicit numeric conversion is performed."),
    InputIo => ("E0057", "The explicit program input reader failed. Check the host reader or redirected input source. Consumed input cannot be rolled back; source and runtime failures still prevent program-output replay."),
    InputLimit => ("E0058", "Program input exceeded a raw per-line byte, cumulative-byte, or selected-read quota, or bounded storage reservation failed. InputLimits and --max-input-* configure these bounds; CR/LF terminators count. Text and work budgets also apply; raising input limits cannot exceed the existing string ceiling."),
    TupleIndex => ("E0059", "Tuple projection requires a nonnegative integer literal within the fixed tuple arity. Use t[0], not a runtime/computed/negative index. Numerical collection indexing retains its existing rules."),
    TupleLimit => ("E0060", "Tuple shape exceeds the supported bounds. Use one through 32 members, tuple depth at most 32 and structural type size at most 4096 nodes. Empty tuples and unit members are unsupported."),
    TupleAllocation => ("E0061", "Tuple payload allocation exceeded its cumulative quota or bounded reservation failed. Reuse immutable tuples or reduce construction; adjust --max-tuple-bytes / ExecutionOptions.max_tuple_bytes explicitly. This is a logical payload quota, not process RAM."),
    ArrayLimit => ("E0062", "Fixed array shape exceeds the supported bounds. Use 0 through 4096 elements, at most 32 composite levels and 4096 type nodes, and at most 65536 expanded value nodes. Use a non-unit element type."),
    ArrayIndex => ("E0063", "Fixed array index is outside its length. Use an integer index from zero through length minus one. An empty array has no valid index."),
    ArrayAllocation => ("E0064", "Fixed array payload allocation exceeded its cumulative quota or bounded reservation failed. Reuse immutable arrays or adjust --max-array-bytes / ExecutionOptions.max_array_bytes. The quota measures logical payload."),

    AssertionFailure => ("E0065", "A selected assert(condition) statement evaluated to false. Check the boolean predicate and test inputs; an optional bounded literal message is included in the diagnostic. Assertions run only when reached and never emit ordinary program output."),
    PromptIo => ("E0066", "An explicitly enabled interactive prompt could not be written and flushed. Check the host stdout/prompt writer. A partially visible prompt cannot be rolled back, but buffered print events are not replayed on failure."),
    StreamFlush => ("E0067", "An explicitly flushed interactive output stream could not be written or flushed. Check the selected host writer. Previously visible bytes cannot be rolled back."),
    InvalidDecimal => ("E0068", "Invalid exact decimal text or rounding mode. Use ASCII decimal digits with an optional sign and fractional part, or one of half_even, half_up, toward_zero and away_from_zero for rounding. No implicit float conversion occurs."),
    DecimalLimit => ("E0069", "Exact decimal precision or scale limit exceeded. Coefficients have at most 28 canonical digits and at most 18 fractional places. Use explicit rounding, smaller operands or a different numeric type; no silent f64 fallback occurs."),
    DecimalInexact => ("E0070", "Exact decimal division or conversion would lose precision. Select an explicitly rounded operation, or use a terminating quotient within the 28-digit and 18-place bounds."),
    RecordDefinition => ("E0071", "Check record declarations, field types and record visibility. Record layouts must be acyclic and bounded."),
    RecordField => ("E0072", "Check record field spelling and provide each declared field exactly once."),
    RecordAllocation => ("E0073", "Record construction exceeds the allocation budget or could not reserve storage."),
    VariantDefinition => ("E0074", "Check variant declarations and visibility. Variants have one to 32 unique cases and acyclic payload types."),
    VariantCase => ("E0075", "Check the variant case name and whether the case expects zero or one typed payload."),
    MatchCoverage => ("E0076", "Cover every case once, or place a reachable wildcard last."),
    VariantAllocation => ("E0077", "Variant payload allocation exceeded the cumulative tuple, record and variant allowance."),
    ListLimit => ("E0078", "Typed dynamic list length or type complexity exceeded limits. A list holds at most 4096 elements, uses one exact non-unit element type and has bounded nesting."),
    ListIndex => ("E0079", "Dynamic list index is outside its current length. An empty list has no valid index; use a nonnegative integer less than its length."),
    ListAllocation => ("E0080", "Typed list payload allocation exceeded the shared fixed-array/list byte quota or bounded storage reservation failed. Reuse immutable snapshots or adjust --max-array-bytes."),
    MapLimit => ("E0081", "Typed map key, value or length limits were exceeded. Keys must be integer, bigint, boolean or string. Maps contain at most 1024 distinct entries."),
    MapKey => ("E0082", "Duplicate map key in a source map literal, or map key not found where a key is required. Use unique keys; order is canonical rather than insertion based."),
    MapAllocation => ("E0083", "Map payload exceeded the existing shared array/list/map byte quota, or its storage could not be reserved."),
    InvalidBooleanInput => ("E0084", "Invalid boolean input. Enter the lowercase literal true or false without surrounding whitespace."),
    GenericDefinition => ("E0085", "Invalid generic declaration or parameter. Declare distinct type parameters after the function name and use a supported constraint."),
    GenericArguments => ("E0086", "Type arguments could not be inferred or checked. Supply explicit arguments with name::<type>(...) or pass values of a consistent type that satisfies the declared constraints."),
    GenericLimit => ("E0087", "Generic specialization exceeded a compiler budget or produced an oversized type. Reduce the number and size of distinct instantiations, or keep recursive type arguments unchanged."),
    TensorShape => ("E0088", "Tensor shape is invalid or incompatible with the operation. Use float cells, at most eight axes and at most 65536 cells."),
    TensorIndex => ("E0089", "Tensor index is out of bounds for the selected axis, or a scalar tensor was indexed. Use a nonnegative index smaller than the axis length."),
    AutoDiffExpression => ("E0090", "Unsupported source differentiation expression or graph shape. Use named bindings for the selected parameters and a bounded expression of supported operations."),
    FixedIntegerOverflow => ("E0091", "Fixed-width integer arithmetic overflow. Use a wider destination or reduce the operands."),
    UnterminatedBlockComment => ("E0092", "Unterminated block comment. Match each opening /* with a closing */; block comments may nest."),
    RawStringFenceLimit => ("E0093", "A raw string fence accepts one through sixteen hash marks. Use matching shorter delimiters or escape the quotes in an ordinary string."),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub kind: DiagnosticKind,
    pub message: String,
    pub span: Span,
    pub help: Option<String>,
    pub related: Vec<RelatedDiagnostic>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelatedDiagnostic {
    pub span: Span,
    pub message: String,
}

impl Diagnostic {
    pub fn new(kind: DiagnosticKind, span: Span, message: impl Into<String>) -> Self {
        Self {
            kind,
            span,
            message: message.into(),
            help: None,
            related: Vec::new(),
        }
    }

    pub fn with_help(mut self, help: impl Into<String>) -> Self {
        self.help = Some(help.into());
        self
    }

    pub fn with_related(mut self, span: Span, message: impl Into<String>) -> Self {
        self.related.push(RelatedDiagnostic {
            span,
            message: message.into(),
        });
        self
    }

    /// Render the first affected source line with a caret and optional help.
    pub fn render(&self, filename: &str, source: &str) -> String {
        let mut rendered = self.to_string();
        rendered.push('\n');
        append_excerpt(&mut rendered, self.span, filename, source, |start| {
            location(source, start)
        });
        for related in &self.related {
            write!(rendered, "\n = note: {}\n", related.message).unwrap();
            append_excerpt(&mut rendered, related.span, filename, source, |start| {
                location(source, start)
            });
        }
        if let Some(help) = &self.help {
            write!(rendered, "\n = help: {help}").unwrap();
        }
        rendered
    }
}

pub(crate) fn append_indexed_excerpt(
    rendered: &mut String,
    span: Span,
    filename: &str,
    source: &str,
    index: &LocationIndex,
) {
    append_excerpt(rendered, span, filename, source, |start| {
        index.at(source, start)
    })
}

fn append_excerpt(
    rendered: &mut String,
    span: Span,
    filename: &str,
    source: &str,
    position_of: impl FnOnce(usize) -> Location,
) {
    let start = boundary(source, span.start);
    let end = boundary(source, span.end).max(start);
    let position = position_of(start);
    let line_start = source[..start].rfind('\n').map_or(0, |index| index + 1);
    let line_end = source[start..]
        .find('\n')
        .map_or(source.len(), |index| start + index);
    let line = source[line_start..line_end].trim_end_matches('\r');
    let visible_start = start.min(line_start + line.len());
    let visible_end = end.min(line_start + line.len()).max(visible_start);
    let indent = display_width(&source[line_start..visible_start]);
    let width = display_width(&source[visible_start..visible_end]).max(1);
    let gutter = position.line.ilog10() as usize + 1;

    // Reserve for the raw line and its markers, then render into the final
    // report. UTF-8 and escaped controls keep their original display rules.
    // In particular, a large column must not allocate separate padding,
    // caret and per-excerpt strings proportional to the length of the line.
    rendered.reserve(line.len() + indent + width);
    write!(
        rendered,
        " --> {}:{}:{}\n{:gutter$} |\n{} | {}\n{:gutter$} | ",
        DiagnosticPath(filename),
        position.line,
        position.column,
        "",
        position.line,
        DisplayText(line),
        "",
    )
    .unwrap();
    append_marker_run(
        rendered,
        "                                                                ",
        indent,
    );
    append_marker_run(
        rendered,
        "^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^",
        width,
    );
}

fn append_marker_run(rendered: &mut String, block: &str, width: usize) {
    for _ in 0..width / block.len() {
        rendered.push_str(block);
    }
    rendered.push_str(&block[..width % block.len()]);
}

struct DisplayText<'a>(&'a str);

/// Text-report location labels stay on one line even when a valid native
/// filename contains control characters. JSON still serializes the raw path.
pub(crate) struct DiagnosticPath<'a>(pub(crate) &'a str);

impl fmt::Display for DiagnosticPath<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_visible(self.0, formatter, false)
    }
}

impl fmt::Display for DisplayText<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_visible(self.0, formatter, true)
    }
}

fn write_visible(text: &str, formatter: &mut fmt::Formatter<'_>, expand_tab: bool) -> fmt::Result {
    // Copy ordinary spans in batches. Only controls need a replacement,
    // and neither a scalar nor its escape needs its own heap string.
    let mut start = 0;
    for (offset, character) in text.char_indices().filter(|(_, ch)| ch.is_control()) {
        formatter.write_str(&text[start..offset])?;
        if expand_tab && character == '\t' {
            formatter.write_str("    ")?;
        } else {
            for escaped in character.escape_default() {
                formatter.write_char(escaped)?;
            }
        }
        start = offset + character.len_utf8();
    }
    formatter.write_str(&text[start..])
}

fn display_width(text: &str) -> usize {
    text.chars()
        .map(|character| match character {
            '\t' => 4,
            ch if ch.is_control() => ch.escape_default().count(),
            _ => 1,
        })
        .sum()
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "error[{}]: {}", self.kind.code(), self.message)
    }
}

impl std::error::Error for Diagnostic {}
