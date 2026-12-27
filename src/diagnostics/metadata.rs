//! Structured diagnostic metadata; no renderer or reporter dependencies.

use super::{location, Diagnostic, DiagnosticKind, Location, Span};

/// A diagnostic or attachment's severity, independent of its formatting.
///
/// Existing E-codes all default to `Error`. Defining the other severities does
/// not emit warnings, change exit codes, or change how errors are rendered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DiagnosticSeverity {
    Error,
    Warning,
    Note,
    Help,
}

impl DiagnosticSeverity {
    /// Stable, presentation-free spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warning => "warning",
            Self::Note => "note",
            Self::Help => "help",
        }
    }
}

/// Diagnostic subject, not the compiler phase that happened to detect it.
///
/// The preexisting E-codes are mixed across subjects; their printed numbers are
/// not a category prefix. Do not renumber them when refining this metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DiagnosticCategory {
    Lexer,
    Parser,
    Type,
    Scope,
    Function,
    Native,
    Runtime,
    Module,
    Numeric,
    Collection,
    Text,
    Resource,
    InputOutput,
    Tooling,
}

impl DiagnosticCategory {
    /// Stable, presentation-free spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lexer => "lexer",
            Self::Parser => "parser",
            Self::Type => "type",
            Self::Scope => "scope",
            Self::Function => "function",
            Self::Native => "native",
            Self::Runtime => "runtime",
            Self::Module => "module",
            Self::Numeric => "numeric",
            Self::Collection => "collection",
            Self::Text => "text",
            Self::Resource => "resource",
            Self::InputOutput => "input-output",
            Self::Tooling => "tooling",
        }
    }
}

/// Compiler-owned metadata for one existing, stable diagnostic kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiagnosticDescriptor {
    pub kind: DiagnosticKind,
    pub code: &'static str,
    pub category: DiagnosticCategory,
    pub severity: DiagnosticSeverity,
    pub explanation: &'static str,
}

/// A verified, file-local UTF-8 byte range and scalar positions.
///
/// This is data for consumers that have actual source text. Unlike the legacy
/// rendering helper that clamps a malformed offset, this constructor rejects
/// nonboundaries, reversed spans, and offsets beyond the supplied source.
/// The caller supplies a source identity; no file is read or inferred.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocatedSpan<'a> {
    file: &'a str,
    span: Span,
    start: Location,
    end: Location,
}

impl<'a> LocatedSpan<'a> {
    /// Resolve an original half-open byte span against the exact supplied text.
    /// Zero-width spans, including an insertion at EOF, are valid.
    pub fn new(file: &'a str, source: &str, span: Span) -> Option<Self> {
        if file.is_empty()
            || span.start > span.end
            || span.end > source.len()
            || !source.is_char_boundary(span.start)
            || !source.is_char_boundary(span.end)
        {
            return None;
        }

        let start = location(source, span.start);
        let end = if span.start == span.end {
            start
        } else {
            super::advance(start, &source[span.start..span.end])
        };
        Some(Self {
            file,
            span,
            start,
            end,
        })
    }

    pub const fn file(self) -> &'a str {
        self.file
    }

    pub const fn span(self) -> Span {
        self.span
    }

    pub const fn start(self) -> Location {
        self.start
    }

    pub const fn end(self) -> Location {
        self.end
    }
}

/// Explicit expected-versus-actual data supplied by a diagnostic producer.
/// This is not extracted from English diagnostic messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpectedActual<'a> {
    pub expected: &'a str,
    pub actual: &'a str,
}

/// An optional machine-readable replacement of one verified source range.
/// Consumers must still confirm that this is the current file revision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiagnosticEdit<'a> {
    pub location: LocatedSpan<'a>,
    pub replacement: &'a str,
}

/// One additional note or help item with an optional known source range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagnosticAttachment<'a> {
    Note {
        message: &'a str,
        location: Option<LocatedSpan<'a>>,
    },
    Help {
        message: &'a str,
        location: Option<LocatedSpan<'a>>,
    },
}

impl DiagnosticAttachment<'_> {
    pub const fn severity(&self) -> DiagnosticSeverity {
        match self {
            Self::Note { .. } => DiagnosticSeverity::Note,
            Self::Help { .. } => DiagnosticSeverity::Help,
        }
    }
}

/// A borrowed structured view of an existing diagnostic.
///
/// Keeps the existing public `Diagnostic` layout and constructor intact.
/// Optional producer-provided fields are absent by default; in particular an
/// absent file or source range is not converted to an entrypoint or line 1.
/// Related spans already present in `Diagnostic` remain available there and
/// may be resolved independently by the relevant module source map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiagnosticView<'a> {
    pub diagnostic: &'a Diagnostic,
    pub primary: Option<LocatedSpan<'a>>,
    pub expected_actual: Option<ExpectedActual<'a>>,
    pub attachments: &'a [DiagnosticAttachment<'a>],
    pub edit: Option<DiagnosticEdit<'a>>,
}

impl<'a> DiagnosticView<'a> {
    pub const fn new(diagnostic: &'a Diagnostic) -> Self {
        Self {
            diagnostic,
            primary: None,
            expected_actual: None,
            attachments: &[],
            edit: None,
        }
    }

    pub const fn descriptor(self) -> DiagnosticDescriptor {
        self.diagnostic.kind.descriptor()
    }

    /// Attach a location only when it agrees with this single-source
    /// diagnostic's legacy byte range. Module offsets must be localized by the
    /// module resolver before creating a file-local metadata view.
    pub fn with_source(mut self, file: &'a str, source: &str) -> Self {
        self.primary = LocatedSpan::new(file, source, self.diagnostic.span);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_registry_is_unique_and_exact() {
        use std::collections::BTreeSet;

        let mut seen = BTreeSet::new();
        let mut previous = "";
        for (kind, descriptor) in DiagnosticKind::ALL.iter().zip(DiagnosticKind::REGISTRY) {
            assert_eq!(*kind, descriptor.kind);
            assert_eq!(kind.descriptor(), *descriptor);
            assert_eq!(kind.code(), descriptor.code);
            assert_eq!(kind.category(), descriptor.category);
            assert_eq!(kind.default_severity(), DiagnosticSeverity::Error);
            assert_eq!(kind.explanation(), descriptor.explanation);
            assert_eq!(DiagnosticKind::from_code(descriptor.code), Some(*kind));
            assert!(descriptor.code > previous);
            assert!(seen.insert(descriptor.code));
            assert_eq!(descriptor.code.len(), 5);
            assert!(descriptor.code.as_bytes()[0] == b'E');
            assert!(descriptor.code.as_bytes()[1..]
                .iter()
                .all(u8::is_ascii_digit));
            assert!(!descriptor.explanation.is_empty());
            previous = descriptor.code;
        }
        assert_eq!(seen.len(), DiagnosticKind::ALL.len());
        assert_eq!(seen.len(), DiagnosticKind::REGISTRY.len());
        for invalid in ["e0001", "E1", " E0001", "E0001 ", "E0000", "E9999", "W0001"] {
            assert_eq!(DiagnosticKind::from_code(invalid), None);
        }
    }

    #[test]
    fn representative_legacy_codes_keep_their_identity() {
        for (kind, code, category) in [
            (
                DiagnosticKind::InvalidCharacter,
                "E0001",
                DiagnosticCategory::Lexer,
            ),
            (
                DiagnosticKind::UnexpectedToken,
                "E0004",
                DiagnosticCategory::Parser,
            ),
            (
                DiagnosticKind::UnknownName,
                "E0010",
                DiagnosticCategory::Scope,
            ),
            (
                DiagnosticKind::TypeMismatch,
                "E0015",
                DiagnosticCategory::Type,
            ),
            (
                DiagnosticKind::CallArguments,
                "E0024",
                DiagnosticCategory::Function,
            ),
            (
                DiagnosticKind::ModuleLoad,
                "E0038",
                DiagnosticCategory::Module,
            ),
            (
                DiagnosticKind::NativeUnsupported,
                "E0049",
                DiagnosticCategory::Native,
            ),
            (
                DiagnosticKind::AssertionFailure,
                "E0065",
                DiagnosticCategory::Runtime,
            ),
            (
                DiagnosticKind::RawStringFenceLimit,
                "E0093",
                DiagnosticCategory::Lexer,
            ),
        ] {
            assert_eq!(kind.code(), code);
            assert_eq!(kind.category(), category);
        }
    }

    #[test]
    fn severity_labels_are_independent_of_existing_error_output() {
        assert_eq!(DiagnosticSeverity::Error.as_str(), "error");
        assert_eq!(DiagnosticSeverity::Warning.as_str(), "warning");
        assert_eq!(DiagnosticSeverity::Note.as_str(), "note");
        assert_eq!(DiagnosticSeverity::Help.as_str(), "help");
        let diagnostic =
            Diagnostic::new(DiagnosticKind::TypeMismatch, Span::new(0, 1), "wrong type");
        assert_eq!(diagnostic.to_string(), "error[E0015]: wrong type");
    }

    #[test]
    fn resolves_multiline_unicode_and_crlf_from_real_source() {
        let file = "édition.srp";
        let located = LocatedSpan::new(file, "a\u{301}\r\n🧪z", Span::new(1, 9)).unwrap();
        assert_eq!(located.file(), file);
        assert_eq!(located.span(), Span::new(1, 9));
        assert_eq!(located.start(), Location { line: 1, column: 2 });
        assert_eq!(located.end(), Location { line: 2, column: 2 });
    }

    #[test]
    fn exact_spans_do_not_clamp_or_guess_locations() {
        let file = "source.srp";
        let text = "é";
        assert!(LocatedSpan::new("", text, Span::default()).is_none());
        for span in [
            Span::new(1, 2),
            Span::new(0, 1),
            Span::new(2, 1),
            Span::new(2, 3),
        ] {
            assert!(LocatedSpan::new(file, text, span).is_none());
        }
        let eof = LocatedSpan::new(file, text, Span::new(2, 2)).unwrap();
        assert_eq!(eof.start(), eof.end());
        assert_eq!(eof.end(), Location { line: 1, column: 2 });
        let empty = LocatedSpan::new(file, "", Span::default()).unwrap();
        assert_eq!(empty.end(), Location { line: 1, column: 1 });
    }

    #[test]
    fn view_keeps_legacy_data_and_explicit_attachments_separate() {
        let diagnostic = Diagnostic::new(DiagnosticKind::TypeMismatch, Span::new(0, 2), "wrong")
            .with_help("use a number")
            .with_related(Span::new(2, 2), "declared here");
        let bare = DiagnosticView::new(&diagnostic);
        assert!(bare.primary.is_none());
        assert!(bare.expected_actual.is_none());
        assert!(bare.attachments.is_empty());
        assert!(bare.edit.is_none());
        assert_eq!(bare.diagnostic.related.len(), 1);
        assert_eq!(bare.descriptor().code, "E0015");
        assert!(bare.with_source("source.srp", "a").primary.is_none());
        let primary = bare.with_source("source.srp", "é").primary.unwrap();
        let related = LocatedSpan::new("decl.srp", "var x", Span::new(4, 5)).unwrap();
        let attachments = [DiagnosticAttachment::Note {
            message: "declaration",
            location: Some(related),
        }];
        let enriched = DiagnosticView {
            primary: Some(primary),
            attachments: &attachments,
            expected_actual: Some(ExpectedActual {
                expected: "integer",
                actual: "string",
            }),
            edit: Some(DiagnosticEdit {
                location: primary,
                replacement: "1",
            }),
            ..bare
        };
        assert_eq!(enriched.attachments[0].severity(), DiagnosticSeverity::Note);
        assert_eq!(enriched.edit.unwrap().replacement, "1");
        assert_eq!(enriched.primary.unwrap().file(), "source.srp");
    }
}
