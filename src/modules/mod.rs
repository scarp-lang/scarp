//! Explicit source loading, bounded module graphs and source-aware compilation.
//!
//! ```
//! use scarp::{modules::{self, MemorySourceLoader, ModuleLimits}, ExecutionOptions};
//! let mut loader = MemorySourceLoader::new();
//! loader.insert("main.srp", "import \"math.srp\" as math; print(math.twice(3));")?;
//! loader.insert("math.srp", "pub pure funcra twice(n: integer)->integer {return n*2;}")?;
//! let program = modules::compile_with_loader("main.srp", &loader, ModuleLimits::default())?;
//! let (mut out, mut err) = (Vec::new(), Vec::new());
//! program.execute(&mut out, &mut err, ExecutionOptions::default())?;
//! assert_eq!(out, b"6\n");
//! assert!(err.is_empty());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
use crate::{
    ast::{Program, Statement},
    diagnostics::{self, Diagnostic, DiagnosticKind as Kind, Span},
    interpreter, lexer, parser,
    resolver::ResolvedProgram,
    ExecutionOptions, RunError,
};
use std::{borrow::Cow, collections::HashMap, fmt, io, path::Path, sync::Arc};

pub mod cache;
mod callable;
mod constants;
mod inspection;
pub mod invalidation;
mod json;
pub mod symbols;
pub use callable::{
    ExportedCallableSlot, ExportedNamedCallable, ExportedSlotBindError, ExportedSlotInvokeError,
    ModuleCallableBindError, ModuleCallableCatalog,
};
pub use constants::{ConstantDependency, ConstantLimits};
mod spelling;
use spelling::spelling_hint;
mod linker;
mod loader;
pub use inspection::{ImportInfo, ImportPath, ImportRoute, ModuleImpactPlan, SourceLocation};
pub use loader::{
    FileSourceLoader, LoadedSource, MemorySourceLoader, SourceLoadError, SourceLoadKind,
    SourceLoader,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModuleLimits {
    pub max_files: usize,
    /// Maximum import edges on a path; the entry file has depth zero.
    pub max_depth: usize,
    pub max_file_bytes: usize,
    pub max_total_bytes: usize,
    pub max_imports: usize,
    /// New symbol/string text created during linking, separate from source bytes.
    pub max_expansion_bytes: usize,
}
impl Default for ModuleLimits {
    fn default() -> Self {
        Self {
            max_files: 128,
            max_depth: 32,
            max_file_bytes: 1024 * 1024,
            max_total_bytes: 8 * 1024 * 1024,
            max_imports: 1024,
            max_expansion_bytes: 8 * 1024 * 1024,
        }
    }
}

pub(crate) const IMPORT_ANCESTRY_NOTE: &str = "imported from here";

pub type SourceId = usize;
#[derive(Debug, Clone)]
pub struct SourceFile {
    pub name: String,
    start: usize,
    length: usize,
    location_index: diagnostics::LocationIndex,
    imported_from: Option<Span>,
}
impl SourceFile {
    pub fn range(&self) -> std::ops::Range<usize> {
        self.start..self.start + self.length
    }
}
/// One immutable coordinate space keeps the established public Span layout.
#[derive(Debug, Clone)]
pub struct SourceMap {
    file_texts: Vec<String>,
    // Absolute coordinates keep a virtual separator after every file.
    // No synthetic newline or concatenated graph string is materialized.
    coordinate_bytes: usize,
    files: Vec<SourceFile>,
    entry: String,
}
impl SourceMap {
    fn new(entry: String) -> Self {
        Self {
            file_texts: Vec::new(),
            coordinate_bytes: 0,
            files: Vec::new(),
            entry,
        }
    }

    /// Logical source-map payload, including the original virtual separator
    /// for every file. Cache quotas do not depend on String capacity.
    fn retained_bytes(&self) -> usize {
        self.coordinate_bytes
    }

    pub fn files(&self) -> &[SourceFile] {
        &self.files
    }
    pub fn source(&self, id: SourceId) -> Option<&str> {
        self.file_texts.get(id).map(String::as_str)
    }

    fn source_span(&self, id: SourceId, span: Span) -> Option<&str> {
        let file = self.files.get(id)?;
        let start = span.start.checked_sub(file.start)?;
        let end = span.end.checked_sub(file.start)?;
        self.source(id)?.get(start..end)
    }

    /// Convert a file-local UTF-8 byte range into a span in this source map.
    ///
    /// Both endpoints must be character boundaries in the named source. An
    /// empty range at EOF is valid, including for an empty source. The returned
    /// span is only meaningful in this source map.
    pub fn global_span(&self, source: SourceId, local: Span) -> Option<Span> {
        let file = self.files.get(source)?;
        let text = self.source(source)?;
        if local.end < local.start
            || !text.is_char_boundary(local.start)
            || !text.is_char_boundary(local.end)
        {
            return None;
        }
        Some(Span::new(file.start + local.start, file.start + local.end))
    }

    /// Locate a valid span within one source, including zero-width EOF spans.
    /// Cross-source, reversed, out-of-range and non-UTF-8-boundary spans are None.
    pub fn locate_span(&self, span: Span) -> Option<SourceLocation> {
        let (id, local, source) = self.locate(span)?;
        let file = &self.files[id];
        let start = file.location_index.at(source, local.start);
        let end = if local.start == local.end {
            start
        } else {
            file.location_index.at(source, local.end)
        };
        Some(SourceLocation {
            source: id,
            span: local,
            start,
            end,
        })
    }
    fn locate(&self, span: Span) -> Option<(SourceId, Span, &str)> {
        if span.end < span.start {
            return None;
        }
        let id = self
            .files
            .partition_point(|file| file.start <= span.start)
            .checked_sub(1)?;
        let file = &self.files[id];
        if span.end > file.range().end {
            return None;
        }
        let local = Span::new(span.start - file.start, span.end - file.start);
        let source = self.source(id)?;
        if !source.is_char_boundary(local.start) || !source.is_char_boundary(local.end) {
            return None;
        }
        Some((id, local, source))
    }
    pub fn render(&self, error: &Diagnostic) -> String {
        self.render_with_location_notes(error, error.related.len(), true)
    }

    fn render_with_location_notes(
        &self,
        error: &Diagnostic,
        excerpt_count: usize,
        terminal_safe: bool,
    ) -> String {
        fn field(text: &str, terminal_safe: bool) -> Cow<'_, str> {
            if terminal_safe {
                diagnostics::terminal_field(text)
            } else {
                Cow::Borrowed(text)
            }
        }

        let mut text = if terminal_safe {
            error.terminal_header()
        } else {
            error.to_string()
        };
        if let Some((id, span, source)) = self.locate(error.span) {
            text.push('\n');
            text.push_str(&diagnostics::indexed_excerpt(
                span,
                &self.files[id].name,
                source,
                &self.files[id].location_index,
            ));
        } else {
            text.push_str(&format!("\n --> {}", field(&self.entry, terminal_safe)));
        }
        for (index, note) in error.related.iter().enumerate() {
            text.push_str(&format!(
                "\n = note: {}",
                field(&note.message, terminal_safe)
            ));
            if index < excerpt_count && note.message != IMPORT_ANCESTRY_NOTE {
                if let Some((id, span, source)) = self.locate(note.span) {
                    text.push('\n');
                    text.push_str(&diagnostics::indexed_excerpt(
                        span,
                        &self.files[id].name,
                        source,
                        &self.files[id].location_index,
                    ));
                }
            } else if let Some(location) = self.locate_span(note.span) {
                // Inferred ancestry is navigation context, not failing code.
                // Printing the entire line can echo unrelated statements.
                let name = field(&self.files[location.source].name, terminal_safe);
                let start = location.start;
                text.push_str(&format!("\n --> {name}:{}:{}", start.line, start.column));
            }
        }
        if let Some(help) = &error.help {
            text.push_str(&format!("\n = help: {}", field(help, terminal_safe)));
        }
        text
    }
    // Imports form a tree of first-discovery edges, even when later aliases
    // reach the same module. Report that path, not a fabricated call stack.
    fn trace_imports<'a>(&self, diagnostic: &'a Diagnostic) -> Cow<'a, Diagnostic> {
        let mut location = self.locate_span(diagnostic.span);
        let mut diagnostic = Cow::Borrowed(diagnostic);
        while let Some(current) = location {
            let Some(import) = self.files[current.source].imported_from else {
                break;
            };
            let Some(parent) = self
                .locate_span(import)
                .filter(|parent| parent.source < current.source)
            else {
                break;
            };
            if !diagnostic.related.iter().any(|note| note.span == import) {
                diagnostic
                    .to_mut()
                    .related
                    .push(diagnostics::RelatedDiagnostic {
                        span: import,
                        message: IMPORT_ANCESTRY_NOTE.into(),
                    });
            }
            location = Some(parent);
        }
        diagnostic
    }

    fn add(
        &mut self,
        name: String,
        mut source: String,
        imported_from: Option<Span>,
    ) -> Result<(SourceId, usize), Diagnostic> {
        let start = self.coordinate_bytes;
        let next = start
            .checked_add(source.len())
            .and_then(|end| end.checked_add(1))
            .ok_or_else(|| limit(Span::default(), "source coordinate size"))?;
        self.files
            .try_reserve(1)
            .and_then(|_| self.file_texts.try_reserve(1))
            .map_err(|_| limit(Span::default(), "source coordinate storage"))?;
        // Host loaders may return a small text backed by a much larger
        // reusable capacity. Do not retain that unrelated slack indefinitely.
        const MAX_SOURCE_SLACK: usize = 4096;
        if source.capacity() - source.len() > MAX_SOURCE_SLACK {
            let mut compact = String::new();
            compact
                .try_reserve_exact(source.len())
                .map_err(|_| limit(Span::default(), "source coordinate storage"))?;
            compact.push_str(&source);
            source = compact;
        }
        let location_index = diagnostics::LocationIndex::new(&source)
            .map_err(|_| limit(Span::default(), "source position index storage"))?;
        let id = self.files.len();
        self.files.push(SourceFile {
            name,
            start,
            length: source.len(),
            location_index,
            imported_from,
        });
        self.file_texts.push(source);
        self.coordinate_bytes = next;
        Ok((id, start))
    }
}

#[derive(Debug, Clone)]
pub struct ModuleDiagnostic {
    pub diagnostic: Diagnostic,
    pub sources: Arc<SourceMap>,
}
impl ModuleDiagnostic {
    // Import provenance supplements presentation; it is not part of the
    // underlying diagnostic's type annotations or runtime call trace.
    pub(crate) fn display_diagnostic(&self) -> Cow<'_, Diagnostic> {
        if self.diagnostic.kind == Kind::ModuleCycle
            || self
                .diagnostic
                .related
                .iter()
                .any(|note| note.message == IMPORT_ANCESTRY_NOTE)
        {
            // An explicit traversal path takes precedence over first-discovery provenance.
            // Cycle notes intentionally identify only the actual cycle edges.
            Cow::Borrowed(&self.diagnostic)
        } else {
            self.sources.trace_imports(&self.diagnostic)
        }
    }

    pub fn render(&self) -> String {
        self.render_with_terminal_policy(true)
    }

    fn render_with_terminal_policy(&self, terminal_safe: bool) -> String {
        self.sources.render_with_location_notes(
            &self.display_diagnostic(),
            self.diagnostic.related.len(),
            terminal_safe,
        )
    }
}
impl fmt::Display for ModuleDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.render_with_terminal_policy(false))
    }
}
impl std::error::Error for ModuleDiagnostic {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.diagnostic)
    }
}

#[derive(Debug)]
pub enum ModuleRunError {
    Diagnostic(ModuleDiagnostic),
    Output(io::Error),
}
impl fmt::Display for ModuleRunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Diagnostic(error) => error.fmt(f),
            Self::Output(error) => write!(f, "could not write program output: {error}"),
        }
    }
}
impl std::error::Error for ModuleRunError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Diagnostic(error) => Some(error),
            Self::Output(error) => Some(error),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SymbolKind {
    Function {
        parameters: Vec<crate::types::SourceType>,
        result: crate::types::SourceType,
        pure: bool,
    },
    Constant(crate::types::SourceType),
    Record {
        fields: Vec<(String, crate::types::SourceType)>,
    },
    Variant {
        cases: Vec<(String, Option<crate::types::SourceType>)>,
    },
}
#[derive(Debug, Clone)]
pub struct SymbolInfo {
    pub name: String,
    pub public: bool,
    pub span: Span,
    pub kind: SymbolKind,
}
#[derive(Debug, Clone)]
pub struct ModuleInfo {
    pub source: SourceId,
    pub identity: String,
    pub imports: Vec<(String, SourceId)>,
    pub symbols: Vec<SymbolInfo>,
}

#[derive(Debug, Clone)]
pub struct ModuleProgram {
    program: ResolvedProgram,
    sources: Arc<SourceMap>,
    modules: Vec<ModuleInfo>,
    diagnostic_qualifiers: Arc<[Option<String>]>,
    inspection: inspection::Inspection,
    constant_dependencies: Vec<ConstantDependency>,
}
impl ModuleProgram {
    /// Direct constant uses in module discovery, declaration and reference order.
    pub fn constant_dependencies(&self) -> &[ConstantDependency] {
        &self.constant_dependencies
    }
    pub fn program(&self) -> &ResolvedProgram {
        &self.program
    }
    pub fn sources(&self) -> &Arc<SourceMap> {
        &self.sources
    }
    pub fn modules(&self) -> &[ModuleInfo] {
        &self.modules
    }
    pub fn check(&self, options: ExecutionOptions) -> Result<(), ModuleDiagnostic> {
        interpreter::validate_with_options(&self.program, options).map_err(|diagnostic| {
            ModuleDiagnostic {
                diagnostic,
                sources: self.sources.clone(),
            }
        })
    }
    pub fn execute(
        &self,
        stdout: &mut impl io::Write,
        stderr: &mut impl io::Write,
        options: ExecutionOptions,
    ) -> Result<(), ModuleRunError> {
        interpreter::execute_with_io_and_options(&self.program, stdout, stderr, options).map_err(
            |error| match error {
                RunError::Diagnostic(diagnostic) => ModuleRunError::Diagnostic(ModuleDiagnostic {
                    diagnostic,
                    sources: self.sources.clone(),
                }),
                RunError::Output(error) => ModuleRunError::Output(error),
            },
        )
    }

    /// Execute with a caller-owned buffered reader, preserving source-map diagnostics.
    pub fn execute_with_input(
        &self,
        input: &mut impl io::BufRead,
        stdout: &mut impl io::Write,
        stderr: &mut impl io::Write,
        options: ExecutionOptions,
        input_limits: crate::InputLimits,
    ) -> Result<(), ModuleRunError> {
        interpreter::execute_with_input_and_options(
            &self.program,
            input,
            stdout,
            stderr,
            options,
            input_limits,
        )
        .map_err(|error| match error {
            RunError::Diagnostic(diagnostic) => ModuleRunError::Diagnostic(ModuleDiagnostic {
                diagnostic,
                sources: self.sources.clone(),
            }),
            RunError::Output(error) => ModuleRunError::Output(error),
        })
    }

    /// Explicit opt-in interactive prompts with source-mapped diagnostics.
    /// Visible prompts cannot be rolled back after subsequent runtime failures.
    pub fn execute_with_interactive_input(
        &self,
        input: &mut impl io::BufRead,
        stdout: &mut impl io::Write,
        stderr: &mut impl io::Write,
        options: ExecutionOptions,
        input_limits: crate::InputLimits,
    ) -> Result<(), ModuleRunError> {
        interpreter::execute_with_interactive_input_and_options(
            &self.program,
            input,
            stdout,
            stderr,
            options,
            input_limits,
        )
        .map_err(|error| match error {
            RunError::Diagnostic(diagnostic) => ModuleRunError::Diagnostic(ModuleDiagnostic {
                diagnostic,
                sources: self.sources.clone(),
            }),
            RunError::Output(error) => ModuleRunError::Output(error),
        })
    }
}

#[derive(Debug, Clone)]
struct Import {
    path: String,
    alias: String,
    span: Span,
    alias_span: Span,
    statement_span: Span,
}
#[derive(Debug, Clone)]
struct ParsedModule {
    identity: String,
    diagnostic_qualifier: Option<String>,
    revision: Option<u64>,
    program: Program,
    dependencies: Vec<(Import, SourceId)>,
}

/// Parsed, nonexecuted source graph. Link/type-check it with `resolve`.
#[derive(Debug)]
pub struct ModuleGraph {
    sources: SourceMap,
    modules: Vec<ParsedModule>,
    limits: ModuleLimits,
    source_bytes: usize,
    imports: usize,
    completion_order: Vec<SourceId>,
}
impl ModuleGraph {
    // Keep the primary span on the failing source/import. Add only distinct
    // ancestor import sites so nested loads can be followed back to the entry.
    fn annotate_import_error(
        &self,
        ancestors: impl IntoIterator<Item = Span>,
        mut error: Diagnostic,
    ) -> Diagnostic {
        for span in ancestors {
            if span != error.span && !error.related.iter().any(|note| note.span == span) {
                error = error.with_related(span, IMPORT_ANCESTRY_NOTE);
            }
        }
        error
    }

    pub fn sources(&self) -> &SourceMap {
        &self.sources
    }
    pub fn file_count(&self) -> usize {
        self.modules.len()
    }
    /// The editor revision supplied in the same read as this source's text.
    pub fn source_revision(&self, source: SourceId) -> Option<u64> {
        self.modules.get(source)?.revision
    }
    fn load_one(
        &mut self,
        loader: &dyn SourceLoader,
        identity: String,
        label: String,
        span: Span,
        token_cache: Option<&mut cache::TokenCache>,
        mut syntax_cache: Option<&mut cache::SyntaxCache>,
    ) -> Result<(SourceId, Vec<Import>), Diagnostic> {
        if self.modules.len() >= self.limits.max_files {
            return Err(limit(span, "unique module file count"));
        }
        let allowance = self
            .limits
            .max_total_bytes
            .saturating_sub(self.source_bytes)
            .min(self.limits.max_file_bytes);
        let LoadedSource {
            text: source,
            revision,
        } = loader
            .load_with_revision(&identity, allowance)
            .map_err(|error| load_error(error, span))?;
        if source.len() > allowance {
            return Err(limit(span, "module source bytes"));
        }
        self.source_bytes += source.len();
        let imported_from = (!self.modules.is_empty()).then_some(span);
        let (source_id, base) = self.sources.add(label, source, imported_from)?;
        let source = self.sources.source(source_id).expect("newly stored source");
        let reused = match &mut syntax_cache {
            Some(cache) => cache.try_reuse(&identity, source, base),
            None => None,
        };
        let program = if let Some(program) = reused {
            program
        } else {
            let program = if let Some(cache) = token_cache {
                // Cached tokens are intentionally file-local and may be
                // borrowed directly. Parse without copying their strings
                // or changing cached spans. Relocate only the parsed output.
                let tokens = cache
                    .lex(&identity, source)
                    .map_err(|error| shift_diagnostic(error, base))?;
                let mut program =
                    parser::parse(&tokens).map_err(|error| shift_diagnostic(error, base))?;
                if base != 0 {
                    crate::ast::relocate(&mut program, base, false);
                }
                program
            } else {
                let mut tokens =
                    lexer::lex(source).map_err(|error| shift_diagnostic(error, base))?;
                for token in &mut tokens {
                    shift(&mut token.span, base);
                }
                parser::parse(&tokens)?
            };
            if let Some(cache) = syntax_cache {
                cache.store(&identity, source, base, &program);
            }
            program
        };
        let imports = validate_imports(
            &program,
            self.limits.max_imports.saturating_sub(self.imports),
        )?;
        self.imports += imports.len();
        debug_assert_eq!(source_id, self.modules.len());
        self.modules.push(ParsedModule {
            diagnostic_qualifier: loader.diagnostic_qualifier(&identity),
            identity,
            revision,
            program,
            dependencies: Vec::new(),
        });
        Ok((source_id, imports))
    }
    fn discover(
        &mut self,
        entry: &str,
        loader: &dyn SourceLoader,
        identity: Option<String>,
        mut token_cache: Option<&mut cache::TokenCache>,
        mut syntax_cache: Option<&mut cache::SyntaxCache>,
    ) -> Result<(), Diagnostic> {
        let identity = match identity {
            Some(identity) => identity,
            None => loader
                .resolve(None, entry)
                .map_err(|e| load_error(e, Span::default()))?,
        };
        struct Frame {
            id: SourceId,
            imports: std::vec::IntoIter<Import>,
            incoming: Option<Span>,
        }

        let (entry_id, imports) = self.load_one(
            loader,
            identity.clone(),
            entry.to_string(),
            Span::default(),
            token_cache.as_deref_mut(),
            syntax_cache.as_deref_mut(),
        )?;
        let mut known = HashMap::from([(identity, entry_id)]);
        let mut active = vec![true];
        let mut stack = vec![Frame {
            id: entry_id,
            imports: imports.into_iter(),
            incoming: None,
        }];
        let mut ordered = Vec::new();
        while let Some(frame) = stack.last_mut() {
            let id = frame.id;
            let Some(import) = frame.imports.next() else {
                ordered.push(id);
                active[id] = false;
                stack.pop();
                continue;
            };
            let identity = loader
                .resolve(Some(&self.modules[id].identity), &import.path)
                .map_err(|e| {
                    self.annotate_import_error(
                        stack.iter().rev().filter_map(|frame| frame.incoming),
                        load_error(e, import.span),
                    )
                })?;
            let child = if let Some(&child) = known.get(&identity) {
                if active[child] {
                    let cycle_start = stack.iter().position(|frame| frame.id == child).unwrap();
                    let cycle_length = stack.len() - cycle_start;
                    let mut error = Diagnostic::new(
                        Kind::ModuleCycle,
                        import.span,
                        format!(
                            "circular import reaches {:?} via {:?} as {:?} ({cycle_length} import {})",
                            self.sources.files[child].name,
                            import.path,
                            import.alias,
                            if cycle_length == 1 { "edge" } else { "edges" },
                        ),
                    )
                    .with_help(if cycle_length == 1 {
                        "remove the self-import; declarations in the same module need no import"
                    } else {
                        "remove an import edge; mutually recursive functions belong in one module"
                    });
                    // The closing edge is primary; each child frame records
                    // exactly the edge that entered it. Exclude the prefix.
                    for pair in stack[cycle_start..].windows(2) {
                        let child_frame = &pair[1];
                        let incoming = child_frame
                            .incoming
                            .expect("non-entry frame has incoming edge");
                        let (edge, _) = self.modules[pair[0].id]
                            .dependencies
                            .iter()
                            .find(|(edge, target)| {
                                edge.span == incoming && *target == child_frame.id
                            })
                            .expect("validated discovery edge belongs to parent");
                        error = error.with_related(
                            edge.span,
                            format!(
                                "import {:?} as {:?} continues the cycle",
                                edge.path, edge.alias
                            ),
                        );
                    }
                    return Err(error);
                }
                child
            } else {
                if stack.len() > self.limits.max_depth {
                    return Err(self.annotate_import_error(
                        stack.iter().rev().filter_map(|frame| frame.incoming),
                        limit(import.span, "import depth"),
                    ));
                }
                let (child, imports) = self
                    .load_one(
                        loader,
                        identity.clone(),
                        loader.display_name(&identity),
                        import.span,
                        token_cache.as_deref_mut(),
                        syntax_cache.as_deref_mut(),
                    )
                    .map_err(|error| {
                        self.annotate_import_error(
                            std::iter::once(import.span)
                                .chain(stack.iter().rev().filter_map(|frame| frame.incoming)),
                            error,
                        )
                    })?;
                known.insert(identity, child);
                active.push(true);
                stack.push(Frame {
                    id: child,
                    imports: imports.into_iter(),
                    incoming: Some(import.span),
                });
                child
            };
            self.modules[id].dependencies.push((import, child));
        }
        // Cached diamonds must obey the longest graph path, not only the path
        // on which each source happened to be discovered first.
        let mut longest = vec![(0usize, None); self.modules.len()];
        for &id in &ordered {
            for (import, child) in &self.modules[id].dependencies {
                // Every DAG path has fewer edges than the number of modules.
                let height = longest[*child].0 + 1;
                if height > longest[id].0 {
                    longest[id] = (height, Some((import.span, *child)));
                }
            }
        }
        if longest[0].0 > self.limits.max_depth {
            let mut current = 0;
            let mut ancestors = Vec::new();
            for _ in 0..self.limits.max_depth {
                let (edge, child) = longest[current].1.expect("validated longest path");
                ancestors.push(edge);
                current = child;
            }
            let (edge, _) = longest[current].1.expect("over-limit edge");
            let mut error = limit(edge, "import depth");
            for ancestor in ancestors.into_iter().rev() {
                error = error.with_related(ancestor, IMPORT_ANCESTRY_NOTE);
            }
            return Err(error);
        }
        self.completion_order = ordered;
        Ok(())
    }
}

fn duplicate(name: &str, span: Span, previous: Span) -> Diagnostic {
    Diagnostic::new(
        Kind::DuplicateBinding,
        span,
        format!("module symbol {name:?} is already declared"),
    )
    .with_related(previous, "the conflicting declaration is here")
    .with_help("choose distinct import aliases and exported declaration names")
}

/// Validate the whole list before any dependency-loader callback. Borrowed name
/// maps avoid the previous repeated scans over imports and declarations.
fn validate_imports(program: &Program, allowance: usize) -> Result<Vec<Import>, Diagnostic> {
    if !program
        .statements
        .iter()
        .any(|s| matches!(s, Statement::Import { .. }))
    {
        return Ok(Vec::new());
    }
    let mut declarations = HashMap::new();
    for wrapped in &program.statements {
        let statement = match wrapped {
            Statement::Export { declaration, .. } => declaration.as_ref(),
            other => other,
        };
        let declared = match statement {
            Statement::Function(f) => Some((f.name.as_str(), f.name_span)),
            Statement::Record(r) => Some((r.name.as_str(), r.name_span)),
            Statement::Variant(v) => Some((v.name.as_str(), v.name_span)),
            Statement::Declaration {
                name, name_span, ..
            } => Some((name.as_str(), *name_span)),
            Statement::Destructure { pattern, .. } => {
                for (name, span) in pattern.bindings() {
                    declarations.entry(name).or_insert(span);
                }
                None
            }
            _ => None,
        };
        if let Some((name, span)) = declared {
            declarations.entry(name).or_insert(span);
        }
    }
    let mut aliases = HashMap::new();
    let mut imports = Vec::new();
    for statement in &program.statements {
        if let Statement::Import {
            path,
            alias,
            path_span,
            alias_span,
            span,
        } = statement
        {
            if imports.len() >= allowance {
                return Err(limit(*path_span, "import declaration count"));
            }
            loader::validate_path(path, true).map_err(|e| load_error(e, *path_span))?;
            crate::resolver::check_name(alias, *alias_span)?;
            if let Some(previous) = aliases.insert(alias.as_str(), *alias_span) {
                return Err(duplicate(alias, *alias_span, previous));
            }
            if let Some(previous) = declarations.get(alias.as_str()) {
                return Err(duplicate(alias, *alias_span, *previous));
            }
            imports.push(Import {
                path: path.clone(),
                alias: alias.clone(),
                span: *path_span,
                alias_span: *alias_span,
                statement_span: *span,
            });
        }
    }
    Ok(imports)
}

pub fn load(
    entry: &str,
    loader: &dyn SourceLoader,
    limits: ModuleLimits,
) -> Result<ModuleGraph, ModuleDiagnostic> {
    load_identity(entry, loader, limits, None, None, None)
}

/// Discover and parse a complete source graph with optional lexical token reuse.
///
/// The trusted loader, import resolver, parser, cycle checks and all module
/// budgets still execute on EVERY call. Parsing borrows source-relative
/// cached tokens; its AST and diagnostics are relocated to the new source map.
pub fn load_with_token_cache(
    entry: &str,
    loader: &dyn SourceLoader,
    limits: ModuleLimits,
    token_cache: &mut cache::TokenCache,
) -> Result<ModuleGraph, ModuleDiagnostic> {
    load_identity(entry, loader, limits, None, Some(token_cache), None)
}

/// Load with opt-in per-file parsed syntax tree reuse. Every source is still
/// fetched and all import/graph/semantic validation is performed anew.
pub fn load_with_syntax_cache(
    entry: &str,
    loader: &dyn SourceLoader,
    limits: ModuleLimits,
    syntax: &mut cache::SyntaxCache,
) -> Result<ModuleGraph, ModuleDiagnostic> {
    load_identity(entry, loader, limits, None, None, Some(syntax))
}

/// Supply both independent front-end caches. A parsed AST hit skips lexing
/// and parsing; a syntax miss can still reuse source-relative lexical tokens.
pub fn load_with_frontend_caches(
    entry: &str,
    loader: &dyn SourceLoader,
    limits: ModuleLimits,
    tokens: &mut cache::TokenCache,
    syntax: &mut cache::SyntaxCache,
) -> Result<ModuleGraph, ModuleDiagnostic> {
    load_identity(entry, loader, limits, None, Some(tokens), Some(syntax))
}
fn load_identity(
    entry: &str,
    loader: &dyn SourceLoader,
    limits: ModuleLimits,
    identity: Option<String>,
    token_cache: Option<&mut cache::TokenCache>,
    syntax_cache: Option<&mut cache::SyntaxCache>,
) -> Result<ModuleGraph, ModuleDiagnostic> {
    let mut graph = ModuleGraph {
        sources: SourceMap::new(entry.to_string()),
        modules: Vec::new(),
        limits,
        source_bytes: 0,
        imports: 0,
        completion_order: Vec::new(),
    };
    match graph.discover(entry, loader, identity, token_cache, syntax_cache) {
        Ok(()) => Ok(graph),
        Err(diagnostic) => Err(ModuleDiagnostic {
            diagnostic,
            sources: Arc::new(graph.sources),
        }),
    }
}
pub fn resolve(graph: ModuleGraph) -> Result<ModuleProgram, ModuleDiagnostic> {
    resolve_with_constant_limits(graph, ConstantLimits::default())
}
/// Link/type-check a loaded graph with separate compile-time scalar work limits.
pub fn resolve_with_constant_limits(
    graph: ModuleGraph,
    limits: ConstantLimits,
) -> Result<ModuleProgram, ModuleDiagnostic> {
    resolve_with_compiler_limits(graph, limits, crate::types::TypeLimits::default())
}
pub fn resolve_with_compiler_limits(
    graph: ModuleGraph,
    constants: ConstantLimits,
    types: crate::types::TypeLimits,
) -> Result<ModuleProgram, ModuleDiagnostic> {
    linker::resolve(graph, constants, types, None)
}
/// Compile a freshly loaded graph with caller-owned reuse of scalar constant
/// evaluations. Imports, references and all compile limits still apply.
pub fn resolve_with_constant_cache(
    graph: ModuleGraph,
    constants: ConstantLimits,
    types: crate::types::TypeLimits,
    cache: &mut cache::ConstantCache,
) -> Result<ModuleProgram, ModuleDiagnostic> {
    linker::resolve(graph, constants, types, Some(cache))
}
/// Compile and build an opt-in navigation snapshot without executing statements.
pub fn resolve_indexed(
    graph: ModuleGraph,
    limits: symbols::IndexLimits,
) -> Result<symbols::IndexedProgram, ModuleDiagnostic> {
    resolve_indexed_with_compiler_limits(
        graph,
        ConstantLimits::default(),
        crate::types::TypeLimits::default(),
        limits,
    )
}
/// Build navigation while retaining an embedder's existing compilation budgets.
pub fn resolve_indexed_with_compiler_limits(
    graph: ModuleGraph,
    constants: ConstantLimits,
    types: crate::types::TypeLimits,
    index: symbols::IndexLimits,
) -> Result<symbols::IndexedProgram, ModuleDiagnostic> {
    linker::resolve_indexed(graph, constants, types, index, None)
}
/// Compile with scalar constant reuse and build a fresh navigation index in
/// the current graph's source coordinates. Callers can combine this with
/// [load_with_frontend_caches] for independent token and AST reuse.
pub fn resolve_indexed_with_constant_cache(
    graph: ModuleGraph,
    constants: ConstantLimits,
    types: crate::types::TypeLimits,
    index: symbols::IndexLimits,
    cache: &mut cache::ConstantCache,
) -> Result<symbols::IndexedProgram, ModuleDiagnostic> {
    linker::resolve_indexed(graph, constants, types, index, Some(cache))
}
pub fn compile_indexed_with_loader(
    entry: &str,
    loader: &dyn SourceLoader,
    modules: ModuleLimits,
    index: symbols::IndexLimits,
) -> Result<symbols::IndexedProgram, ModuleDiagnostic> {
    resolve_indexed(load(entry, loader, modules)?, index)
}
pub fn compile_indexed_file(
    path: impl AsRef<Path>,
    modules: ModuleLimits,
    index: symbols::IndexLimits,
) -> Result<symbols::IndexedProgram, ModuleDiagnostic> {
    resolve_indexed(load_file(path.as_ref(), modules)?, index)
}

/// Compile an indexed native entry with an explicit source root, matching
/// the import resolution and native diagnostic paths of compile_file_in_root.
pub fn compile_indexed_file_in_root(
    path: impl AsRef<Path>,
    root: impl AsRef<Path>,
    modules: ModuleLimits,
    index: symbols::IndexLimits,
) -> Result<symbols::IndexedProgram, ModuleDiagnostic> {
    resolve_indexed(
        load_file_in_root(path.as_ref(), root.as_ref(), modules)?,
        index,
    )
}

pub fn compile_with_loader(
    entry: &str,
    loader: &dyn SourceLoader,
    limits: ModuleLimits,
) -> Result<ModuleProgram, ModuleDiagnostic> {
    resolve(load(entry, loader, limits)?)
}
/// Compile using explicit loading and constant-evaluation allowances.
pub fn compile_with_loader_and_constant_limits(
    entry: &str,
    loader: &dyn SourceLoader,
    limits: ModuleLimits,
    constants: ConstantLimits,
) -> Result<ModuleProgram, ModuleDiagnostic> {
    resolve_with_constant_limits(load(entry, loader, limits)?, constants)
}
pub fn compile_file(
    path: impl AsRef<Path>,
    limits: ModuleLimits,
) -> Result<ModuleProgram, ModuleDiagnostic> {
    compile_file_with_constant_limits(path, limits, ConstantLimits::default())
}
/// Native-path compilation with explicit scalar constant limits.
pub fn compile_file_with_constant_limits(
    path: impl AsRef<Path>,
    limits: ModuleLimits,
    constants: ConstantLimits,
) -> Result<ModuleProgram, ModuleDiagnostic> {
    resolve_with_constant_limits(load_file(path.as_ref(), limits)?, constants)
}
/// Compile a native entry path using an explicitly trusted local source root.
/// Relative imports may refer to siblings inside the root; standalone
/// compilation instead uses the entry file's parent as its root.
pub fn compile_file_in_root(
    path: impl AsRef<Path>,
    root: impl AsRef<Path>,
    limits: ModuleLimits,
) -> Result<ModuleProgram, ModuleDiagnostic> {
    resolve(load_file_in_root(path.as_ref(), root.as_ref(), limits)?)
}

fn load_file(path: &Path, limits: ModuleLimits) -> Result<ModuleGraph, ModuleDiagnostic> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    load_file_in_root(path, parent, limits)
}

fn load_file_in_root(
    path: &Path,
    root: &Path,
    limits: ModuleLimits,
) -> Result<ModuleGraph, ModuleDiagnostic> {
    let label = path.to_string_lossy().into_owned();
    let make_error = |message: String| ModuleDiagnostic {
        diagnostic: Diagnostic::new(Kind::ModuleLoad, Span::default(), message),
        sources: Arc::new(SourceMap::new(label.clone())),
    };
    let loader = FileSourceLoader::new(root)
        .map_err(|e| make_error(format!("could not read '{}': {e}", path.display())))?;
    let identity = loader.identify(path).map_err(|error| ModuleDiagnostic {
        diagnostic: load_error(error, Span::default()),
        sources: Arc::new(SourceMap::new(label.clone())),
    })?;
    load_identity(&label, &loader, limits, Some(identity), None, None)
}
fn shift(span: &mut Span, base: usize) {
    span.start += base;
    span.end += base;
}
fn shift_diagnostic(mut error: Diagnostic, base: usize) -> Diagnostic {
    shift(&mut error.span, base);
    for detail in &mut error.related {
        shift(&mut detail.span, base);
    }
    error
}
fn limit(span: Span, what: &str) -> Diagnostic {
    Diagnostic::new(
        Kind::ModuleLimit,
        span,
        format!("module {what} limit exceeded"),
    )
    .with_help("reduce the source graph or explicitly adjust ModuleLimits in the embedding host")
}
fn load_error(error: SourceLoadError, span: Span) -> Diagnostic {
    let kind = match error.kind {
        SourceLoadKind::InvalidPath => Kind::ModulePath,
        SourceLoadKind::Limit => Kind::ModuleLimit,
        _ => Kind::ModuleLoad,
    };
    Diagnostic::new(kind, span, error.message).with_help(
        "check the importing path, trusted source root, UTF-8 encoding and module limits",
    )
}

#[cfg(test)]
mod terminal_render_tests {
    use super::*;

    #[test]
    fn escapes_location_only_names_and_fallback_entry_in_human_render() {
        let mut sources = SourceMap::new("entry\nname.srp".into());
        let (_, parent) = sources
            .add("parent\u{202e}.srp".into(), "import".into(), None)
            .unwrap();
        let (_, child) = sources
            .add(
                "child.srp".into(),
                "x".into(),
                Some(Span::new(parent, parent + 1)),
            )
            .unwrap();
        let sources = Arc::new(sources);
        let diagnostic = ModuleDiagnostic {
            diagnostic: Diagnostic::new(Kind::ALL[0], Span::new(child, child + 1), "message"),
            sources: Arc::clone(&sources),
        };
        assert!(diagnostic
            .render()
            .contains("\n --> parent\\u{202e}.srp:1:1"));
        assert!(diagnostic
            .to_string()
            .contains("\n --> parent\u{202e}.srp:1:1"));
        let fallback = ModuleDiagnostic {
            diagnostic: Diagnostic::new(Kind::ALL[0], Span::new(usize::MAX, usize::MAX), "message"),
            sources,
        };
        assert!(fallback.render().contains("\n --> entry\\nname.srp"));
        assert!(fallback.to_string().contains("\n --> entry\nname.srp"));
    }
}
