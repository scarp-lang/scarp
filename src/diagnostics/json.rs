use super::{location, Diagnostic, Location, LocationIndex, Span};
use crate::{
    json::string,
    modules::{ModuleDiagnostic, IMPORT_ANCESTRY_NOTE},
};
use std::cell::OnceCell;
use std::io::{self, Write};

struct SourceLocation<'a> {
    path: &'a str,
    span: Span,
    start: Location,
    end: Location,
}
fn position(out: &mut impl Write, value: Location) -> io::Result<()> {
    write!(
        out,
        "{{\"line\":{},\"column\":{}}}",
        value.line, value.column
    )
}
fn source_location(out: &mut impl Write, value: Option<SourceLocation<'_>>) -> io::Result<()> {
    let Some(value) = value else {
        return out.write_all(b"null");
    };
    out.write_all(b"{\"path\":")?;
    string(out, value.path)?;
    write!(
        out,
        ",\"span\":[{},{}],\"start\":",
        value.span.start, value.span.end
    )?;
    position(out, value.start)?;
    out.write_all(b",\"end\":")?;
    position(out, value.end)?;
    out.write_all(b"}")
}
fn header(out: &mut impl Write, code: Option<&str>, message: &str) -> io::Result<()> {
    out.write_all(b"{\"schema_version\":1,\"severity\":\"error\",\"code\":")?;
    if let Some(code) = code {
        string(out, code)?;
    } else {
        out.write_all(b"null")?;
    }
    out.write_all(b",\"message\":")?;
    string(out, message)?;
    out.write_all(b",\"span_encoding\":\"utf-8-bytes\",\"column_encoding\":\"unicode-scalar\",\"position_base\":1,\"primary\":")
}
fn finish(out: &mut impl Write, help: Option<&str>) -> io::Result<()> {
    out.write_all(b",\"help\":")?;
    if let Some(help) = help {
        string(out, help)?;
    } else {
        out.write_all(b"null")?;
    }
    out.write_all(b"}\n")
}
fn diagnostic<'a>(
    value: &Diagnostic,
    out: &mut impl Write,
    locate: impl Fn(Span) -> Option<SourceLocation<'a>>,
    limits: ReportLimits,
) -> io::Result<()> {
    header(
        out,
        Some(value.kind.code()),
        prefix(&value.message, limits.message),
    )?;
    source_location(out, locate(value.span))?;
    out.write_all(b",\"related\":[")?;
    let entry_import = if value.related.len() > limits.related && limits.related != 0 {
        // Keep a route back to the entry even when a long call/import chain
        // exceeds the project report's bounded detail. Prefer a usable
        // location, and never replace a note if the ancestor already fits.
        value
            .related
            .iter()
            .rposition(|note| note.message == IMPORT_ANCESTRY_NOTE && locate(note.span).is_some())
            .filter(|&index| index >= limits.related)
    } else {
        None
    };
    let prefix_count = limits.related - usize::from(entry_import.is_some());
    let notes = value
        .related
        .iter()
        .take(prefix_count)
        .chain(entry_import.map(|index| &value.related[index]));
    for (index, note) in notes.enumerate() {
        if index != 0 {
            out.write_all(b",")?;
        }
        out.write_all(b"{\"message\":")?;
        string(out, prefix(&note.message, limits.detail))?;
        out.write_all(b",\"location\":")?;
        source_location(out, locate(note.span))?;
        out.write_all(b"}")?;
    }
    out.write_all(b"]")?;
    finish(
        out,
        value
            .help
            .as_deref()
            .filter(|_| limits.detail != 0)
            .map(|text| prefix(text, limits.detail)),
    )
}

#[derive(Clone, Copy)]
struct ReportLimits {
    message: usize,
    detail: usize,
    related: usize,
}

const UNRESTRICTED: ReportLimits = ReportLimits {
    message: usize::MAX,
    detail: usize::MAX,
    related: usize::MAX,
};
const PROJECT: ReportLimits = ReportLimits {
    message: 1600,
    detail: 512,
    related: 8,
};
const MAX_PROJECT_PATH_BYTES: usize = 4096;

fn prefix(value: &str, limit: usize) -> &str {
    if value.len() <= limit {
        return value;
    }
    value
        .char_indices()
        .nth(limit)
        .map_or(value, |(end, _)| &value[..end])
}
fn valid_span(source: &str, span: Span) -> bool {
    span.start <= span.end
        && source.is_char_boundary(span.start)
        && source.is_char_boundary(span.end)
}

fn index_report_prefix<'a>(
    diagnostic: &Diagnostic,
    source: &'a str,
) -> Option<(&'a str, LocationIndex)> {
    // Indexing short reports or just a few locations costs more than scanning
    // their prefixes directly. Avoid scanning unreferenced source suffixes.
    if diagnostic.related.len() < 4 {
        return None;
    }
    let mut last = 0;
    let mut direct_cost = 0usize;
    for span in
        std::iter::once(diagnostic.span).chain(diagnostic.related.iter().map(|note| note.span))
    {
        if valid_span(source, span) {
            last = last.max(span.end);
            direct_cost = direct_cost
                .saturating_add(span.start)
                .saturating_add(span.end);
        }
    }
    // Do not index a deep prefix just for one distant location surrounded by
    // invalid spans or notes near the beginning.
    if last < 8 * 1024 || direct_cost / last < 4 {
        return None;
    }
    let prefix = &source[..last];
    LocationIndex::new(prefix).ok().map(|index| (prefix, index))
}

impl Diagnostic {
    // Schema 1: half-open local UTF-8 byte spans, one-based scalar positions.
    // Invalid source spans are null. Source excerpts are not serialized.
    pub fn write_json(&self, filename: &str, source: &str, out: &mut impl Write) -> io::Result<()> {
        // Defer the allocation and scan until a valid location is requested;
        // writers failing during the header should fail without indexing.
        let index = OnceCell::new();
        diagnostic(
            self,
            out,
            |span| {
                if !valid_span(source, span) {
                    return None;
                }
                let at = |offset| match index.get_or_init(|| index_report_prefix(self, source)) {
                    Some((prefix, index)) => index.at(prefix, offset),
                    None => location(source, offset),
                };
                Some(SourceLocation {
                    path: filename,
                    span,
                    start: at(span.start),
                    end: at(span.end),
                })
            },
            UNRESTRICTED,
        )
    }
}
impl ModuleDiagnostic {
    pub fn write_json(&self, out: &mut impl Write) -> io::Result<()> {
        self.write_json_with_paths(out, UNRESTRICTED, Some)
    }

    /// Write the compiler diagnostic envelope for a bounded project test report.
    /// Use a source loader configured to supply project-relative paths.
    /// Locations without a portable relative path are omitted.
    pub fn write_project_json(&self, out: &mut impl Write) -> io::Result<()> {
        self.write_json_with_paths(out, PROJECT, project_path)
    }

    /// Keep the diagnostic identity and an optional bounded primary location
    /// when a full envelope will not fit the enclosing project report.
    pub fn write_project_json_summary(
        &self,
        out: &mut impl Write,
        include_primary: bool,
    ) -> io::Result<()> {
        const SUMMARY: ReportLimits = ReportLimits {
            message: 96,
            detail: 0,
            related: 0,
        };
        self.write_json_with_paths(out, SUMMARY, |path| {
            (include_primary && path.len() <= 768)
                .then(|| project_path(path))
                .flatten()
        })
    }

    fn write_json_with_paths<'a>(
        &'a self,
        out: &mut impl Write,
        limits: ReportLimits,
        path: impl Fn(&'a str) -> Option<&'a str>,
    ) -> io::Result<()> {
        diagnostic(
            &self.display_diagnostic(),
            out,
            |span| {
                let value = self.sources.locate_span(span)?;
                Some(SourceLocation {
                    path: path(&self.sources.files().get(value.source)?.name)?,
                    span: value.span,
                    start: value.start,
                    end: value.end,
                })
            },
            limits,
        )
    }
}

fn project_path(value: &str) -> Option<&str> {
    if value.len() > MAX_PROJECT_PATH_BYTES
        || value.split('/').any(|part| matches!(part, "" | "." | ".."))
        || value
            .chars()
            .any(|ch| ch.is_control() || matches!(ch, ':' | '\\'))
    {
        return None;
    }
    Some(value)
}
// Non-source errors share the envelope, with null code and primary location.
pub fn write_json_message(
    message: &str,
    help: Option<&str>,
    out: &mut impl Write,
) -> io::Result<()> {
    header(out, None, message)?;
    out.write_all(b"null,\"related\":[]")?;
    finish(out, help)
}
