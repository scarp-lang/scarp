//! Declarative, offline v2 project manifest parsing.
//!
//! This is deliberately not the Scarp source parser: manifests cannot run code,
//! interpolate values, open files, or access a package registry.

use scarp::diagnostics::{Location, Span};
use std::{borrow::Cow, fmt};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    pub name: String,
    pub version: String,
    pub entry: String,
    pub kind: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Kind<'a> {
    Word(&'a str),
    Text(Cow<'a, str>),
    Open,
    Close,
    Colon,
    End,
}

#[derive(Debug)]
struct Token<'a> {
    kind: Kind<'a>,
    offset: usize,
}

struct Lexer<'a> {
    src: &'a str,
    pos: usize,
}

#[derive(Debug)]
pub struct SyntaxError {
    message: String,
    pub span: Span,
    pub start: Location,
    pub end: Location,
}

impl fmt::Display for SyntaxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

fn position(source: &str, offset: usize) -> Location {
    let mut prefix = source[..offset].chars().peekable();
    let (mut line, mut column) = (1, 1);
    while let Some(ch) = prefix.next() {
        match ch {
            '\r' | '\n' => {
                if ch == '\r' {
                    prefix.next_if_eq(&'\n');
                }
                line += 1;
                column = 1;
            }
            _ => column += 1,
        }
    }
    Location { line, column }
}

impl SyntaxError {
    fn at(source: &str, offset: usize, message: &str, show_location: bool) -> Self {
        let start = position(source, offset);
        let end_offset = offset + source[offset..].chars().next().map_or(0, char::len_utf8);
        Self {
            message: if show_location {
                format!("scarp.project:{}:{}: {message}", start.line, start.column)
            } else {
                message.to_owned()
            },
            span: Span::new(offset, end_offset),
            start,
            end: position(source, end_offset),
        }
    }
}

impl<'a> Lexer<'a> {
    fn error(&self, offset: usize, message: &str) -> SyntaxError {
        SyntaxError::at(self.src, offset, message, true)
    }

    fn next(&mut self) -> Result<Token<'a>, SyntaxError> {
        let bytes = self.src.as_bytes();
        loop {
            if self.pos >= bytes.len() {
                return Ok(Token {
                    kind: Kind::End,
                    offset: self.pos,
                });
            }
            if bytes[self.pos].is_ascii_whitespace() {
                self.pos += 1;
                continue;
            }
            if bytes[self.pos] == b'/' && bytes.get(self.pos + 1) == Some(&b'/') {
                while self.pos < bytes.len() && !matches!(bytes[self.pos], b'\r' | b'\n') {
                    self.pos += 1;
                }
                continue;
            }
            break;
        }
        let offset = self.pos;
        let kind = match bytes[self.pos] {
            b'{' => {
                self.pos += 1;
                Kind::Open
            }
            b'}' => {
                self.pos += 1;
                Kind::Close
            }
            b':' => {
                self.pos += 1;
                Kind::Colon
            }
            b'"' => Kind::Text(self.quoted(offset)?),
            byte if byte.is_ascii_alphabetic() => {
                self.pos += 1;
                while self.pos < bytes.len()
                    && (bytes[self.pos].is_ascii_alphanumeric()
                        || matches!(bytes[self.pos], b'_' | b'-'))
                {
                    self.pos += 1;
                }
                Kind::Word(&self.src[offset..self.pos])
            }
            _ => return Err(self.error(offset, "unexpected character in manifest")),
        };
        Ok(Token { kind, offset })
    }
    fn quoted(&mut self, offset: usize) -> Result<Cow<'a, str>, SyntaxError> {
        self.pos += 1; // opening quote
        let mut segment = self.pos;
        let mut decoded = None::<String>;
        let bytes = self.src.as_bytes();
        // Special bytes are ASCII, so every slice boundary found here is
        // also a UTF-8 boundary. Ordinary Unicode text is copied only if
        // an escape forces decoding or the final manifest takes ownership.
        while let Some(&byte) = bytes.get(self.pos) {
            match byte {
                b'"' => {
                    let suffix = &self.src[segment..self.pos];
                    self.pos += 1;
                    return Ok(match decoded {
                        Some(mut result) => {
                            result.push_str(suffix);
                            Cow::Owned(result)
                        }
                        None => Cow::Borrowed(suffix),
                    });
                }
                b'\\' => {
                    let marker = self.pos;
                    self.pos += 1;
                    let Some(&escaped) = bytes.get(self.pos) else {
                        return Err(self.error(offset, "unterminated string escape"));
                    };
                    if !matches!(escaped, b'"' | b'\\') {
                        return Err(self.error(self.pos, "unsupported string escape"));
                    }
                    let buffer = decoded.get_or_insert_with(String::new);
                    buffer.push_str(&self.src[segment..marker]);
                    buffer.push(char::from(escaped));
                    self.pos += 1;
                    segment = self.pos;
                }
                b'\n' | b'\r' => return Err(self.error(offset, "newline inside a quoted string")),
                _ => self.pos += 1,
            }
        }
        Err(self.error(offset, "unterminated quoted string"))
    }
}

struct Parser<'a> {
    lexer: Lexer<'a>,
    token: Token<'a>,
}

impl<'a> Parser<'a> {
    fn bump(&mut self) -> Result<(), SyntaxError> {
        self.token = self.lexer.next()?;
        Ok(())
    }

    fn expect(&mut self, kind: Kind<'a>) -> Result<(), SyntaxError> {
        if self.token.kind != kind {
            return Err(self
                .lexer
                .error(self.token.offset, &format!("expected {kind:?}")));
        }
        self.bump()
    }

    fn quoted(&mut self) -> Result<Cow<'a, str>, SyntaxError> {
        if !matches!(self.token.kind, Kind::Text(_)) {
            return Err(self
                .lexer
                .error(self.token.offset, "expected a quoted string"));
        }
        let next = self.lexer.next()?;
        let Kind::Text(value) = std::mem::replace(&mut self.token, next).kind else {
            unreachable!("checked quoted token")
        };
        Ok(value)
    }
}

pub fn valid_name(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 96
        && value.trim() == value
        && !value
            .chars()
            .any(|ch| ch.is_control() || matches!(ch, ':' | '/' | '\\'))
}

fn valid_version(value: &str) -> bool {
    let (without_build, build) = match value.split_once('+') {
        Some((core, build)) => (core, Some(build)),
        None => (value, None),
    };
    let (core, pre) = match without_build.split_once('-') {
        Some((core, pre)) => (core, Some(pre)),
        None => (without_build, None),
    };
    let mut parts = core.split('.');
    for _ in 0..3 {
        let Some(part) = parts.next() else {
            return false;
        };
        if part.is_empty()
            || !part.bytes().all(|b| b.is_ascii_digit())
            || (part.len() > 1 && part.starts_with('0'))
        {
            return false;
        }
    }
    if parts.next().is_some() {
        return false;
    }
    fn identifiers(value: &str, pre: bool) -> bool {
        value.split('.').all(|part| {
            !part.is_empty()
                && part.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
                && (!pre
                    || !part.bytes().all(|b| b.is_ascii_digit())
                    || part.len() == 1
                    || !part.starts_with('0'))
        })
    }
    pre.map_or(true, |v| identifiers(v, true)) && build.map_or(true, |v| identifiers(v, false))
}

pub fn valid_entry(value: &str) -> bool {
    value.len() <= 512
        && value.ends_with(".srp")
        && !value
            .chars()
            .any(|ch| ch.is_control() || matches!(ch, '\\' | ':'))
        && value
            .split('/')
            .all(|part| !part.is_empty() && part != "." && part != "..")
        && !std::path::Path::new(value).is_absolute()
}

/// Parse the original strict three-line manifest format. Normalize only the
/// line breaks, not field whitespace, and preserve original UTF-8 offsets.
pub fn parse_legacy(source: &str) -> Result<(&str, &str), SyntaxError> {
    let mut offset = 0;
    let mut next_line = || {
        let start = offset;
        let remaining = &source[start..];
        if remaining.is_empty() {
            return (source.len(), None);
        }
        let end = remaining.find(['\r', '\n']).unwrap_or(remaining.len());
        let ending = &remaining[end..];
        offset += end
            + if ending.starts_with("\r\n") {
                2
            } else {
                usize::from(!ending.is_empty())
            };
        (start, Some(&remaining[..end]))
    };
    let error = |offset, message| SyntaxError::at(source, offset, message, false);
    let (start, header) = next_line();
    if header != Some("scarp-project: 1") {
        return Err(error(
            start,
            "expected 'scarp-project: 1' as the first manifest line",
        ));
    }
    const NAME_PREFIX: &str = "name: ";
    let (start, name) = next_line();
    let name = name
        .and_then(|line| line.strip_prefix(NAME_PREFIX))
        .ok_or_else(|| error(start, "expected 'name: NAME' as the second manifest line"))?;
    if !valid_name(name) {
        return Err(error(
            start + NAME_PREFIX.len(),
            "invalid project name in manifest",
        ));
    }
    const ENTRY_PREFIX: &str = "entry: ";
    let (start, entry) = next_line();
    let entry = entry
        .and_then(|line| line.strip_prefix(ENTRY_PREFIX))
        .ok_or_else(|| {
            error(
                start,
                "expected 'entry: SOURCE.srp' as the third manifest line",
            )
        })?;
    let (extra_start, extra) = next_line();
    if extra.is_some() {
        return Err(error(
            extra_start,
            "unknown or duplicate project manifest fields",
        ));
    }
    if !valid_entry(entry) {
        return Err(error(
            start + ENTRY_PREFIX.len(),
            "entry must be a contained, relative .srp path without traversal",
        ));
    }
    Ok((name, entry))
}

/// Parse a bounded UTF-8 manifest. Dependencies are recognized only as an
/// empty block until a reproducible local dependency specification exists.
pub fn parse(source: &str) -> Result<Manifest, SyntaxError> {
    let mut parser = Parser {
        lexer: Lexer {
            src: source,
            pos: 0,
        },
        token: Token {
            kind: Kind::End,
            offset: 0,
        },
    };
    parser.bump()?;
    parser.expect(Kind::Word("project"))?;
    let name_offset = parser.token.offset;
    let name = parser.quoted()?;
    if !valid_name(&name) {
        return Err(parser.lexer.error(
            name_offset,
            "project name must be 1..96 UTF-8 bytes without separators or controls",
        ));
    }
    parser.expect(Kind::Open)?;
    let (mut version, mut entry, mut kind) = (None, None, None);
    let mut dependencies = false;
    while parser.token.kind != Kind::Close {
        if parser.token.kind == Kind::End {
            return Err(parser
                .lexer
                .error(parser.token.offset, "missing closing project brace"));
        }
        let at = parser.token.offset;
        let key = match parser.token.kind {
            Kind::Word(key) => key,
            _ => return Err(parser.lexer.error(at, "expected a project field")),
        };
        parser.bump()?;
        if key == "dependencies" {
            if dependencies {
                return Err(parser.lexer.error(at, "duplicate dependencies block"));
            }
            dependencies = true;
            parser.expect(Kind::Open)?;
            if parser.token.kind != Kind::Close {
                return Err(parser.lexer.error(
                    parser.token.offset,
                    "dependency declarations are not implemented; only an empty block is supported",
                ));
            }
            parser.bump()?;
            continue;
        }
        parser.expect(Kind::Colon)?;
        let value_offset = parser.token.offset;
        let value = parser.quoted()?;
        let field = match key {
            "version" => &mut version,
            "entry" => &mut entry,
            "type" => &mut kind,
            _ => {
                return Err(parser
                    .lexer
                    .error(at, &format!("unsupported project field '{key}'")))
            }
        };
        if field.replace((value, value_offset)).is_some() {
            return Err(parser
                .lexer
                .error(at, &format!("duplicate project field '{key}'")));
        }
    }
    parser.bump()?;
    parser.expect(Kind::End)?;
    let (version, version_offset) =
        version.ok_or_else(|| parser.lexer.error(0, "missing required 'version' field"))?;
    let (entry, entry_offset) =
        entry.ok_or_else(|| parser.lexer.error(0, "missing required 'entry' field"))?;
    let (kind, kind_offset) =
        kind.ok_or_else(|| parser.lexer.error(0, "missing required 'type' field"))?;
    if !valid_version(&version) {
        return Err(parser
            .lexer
            .error(version_offset, "version must be a valid semantic version"));
    }
    if !valid_entry(&entry) {
        return Err(parser.lexer.error(
            entry_offset,
            "entry must be a safe relative .srp path without traversal",
        ));
    }
    if kind != "application" {
        return Err(parser.lexer.error(
            kind_offset,
            "only project type 'application' is currently supported",
        ));
    }
    Ok(Manifest {
        name: name.into_owned(),
        version: version.into_owned(),
        entry: entry.into_owned(),
        kind: kind.into_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(source: &str) -> Result<Manifest, String> {
        super::parse(source).map_err(|error| error.to_string())
    }

    const GOOD: &str = r#"project "unicode नमस्ते" {
        version: "0.1.0-beta.2+build.4"
        entry: "src/main.srp"
        type: "application"
        dependencies {}
    }"#;

    #[test]
    fn comment_and_coordinate_rules_agree_for_all_manifest_line_endings() {
        for ending in ["\n", "\r\n", "\r"] {
            let good = GOOD.replace('\n', ending);
            let commented = good.replace("version:", &format!("// नमस्ते{ending}version:"));
            assert_eq!(parse(&commented).unwrap(), parse(GOOD).unwrap());
            let invalid = format!("project \"a\" {{{ending}entry: \"नमस्ते.srp\" !{ending}}}");
            assert_eq!(
                parse(&invalid).unwrap_err(),
                "scarp.project:2:21: unexpected character in manifest",
            );
        }
    }

    #[test]
    fn parses_a_real_project_without_executing_it() {
        let manifest = parse(GOOD).unwrap();
        assert_eq!(manifest.entry, "src/main.srp");
        assert_eq!(manifest.name, "unicode नमस्ते");
        assert_eq!(manifest.version, "0.1.0-beta.2+build.4");
        assert_eq!(manifest.kind, "application");
    }

    #[test]
    fn accepts_comments_and_independent_field_order() {
        assert!(parse("project \"a\" { // header\n type: \"application\"\n entry: \"src/main.srp\"\n version: \"1.0.0\"\n }").is_ok());
    }

    #[test]
    fn plain_words_and_unescaped_literals_are_borrowed() {
        let source = "project \"🪷 नमस्ते\" \"\"";
        let mut lexer = Lexer {
            src: source,
            pos: 0,
        };
        let token = lexer.next().unwrap();
        let Kind::Word(word) = token.kind else {
            panic!("expected a word")
        };
        assert_eq!(word.as_ptr(), source.as_ptr());
        let second = lexer.next().unwrap();
        let Kind::Text(Cow::Borrowed(text)) = second.kind else {
            panic!("unescaped Unicode must be borrowed")
        };
        assert_eq!(second.offset, "project ".len());
        assert_eq!(text, "🪷 नमस्ते");
        assert_eq!(text.as_ptr(), source["project \"".len()..].as_ptr());
        assert_eq!(lexer.next().unwrap().kind, Kind::Text(Cow::Borrowed("")));
        assert_eq!(lexer.next().unwrap().kind, Kind::End);
    }

    #[test]
    fn quoted_contents_decode_multiple_escapes_without_losing_unicode() {
        let source = r#"project "🪷\"a\\न\"b🚲" {
            type: "application" entry: "src/run.srp" version: "10.0.5-rc.1+5"
        }"#;
        let mut lexer = Lexer {
            src: source,
            pos: 0,
        };
        lexer.next().unwrap();
        let token = lexer.next().unwrap();
        let Kind::Text(Cow::Owned(text)) = token.kind else {
            panic!("literal containing escapes must be decoded")
        };
        assert_eq!(text, "🪷\"a\\न\"b🚲");
        // The scanner accepts an escaped backslash, but project names
        // still reject the decoded path separator.
        assert!(parse(source).unwrap_err().contains("project name must be"));
        let admissible = source.replace(r"a\\न", "aन");
        assert_eq!(parse(&admissible).unwrap().name, "🪷\"aन\"b🚲");
    }

    #[test]
    fn byte_scanning_preserves_precise_unicode_error_coordinates() {
        for (source, expected) in [
            (
                "project \"🪷\\न\"",
                "scarp.project:1:12: unsupported string escape",
            ),
            (
                "project \"🪷\\",
                "scarp.project:1:9: unterminated string escape",
            ),
            (
                "project \"🪷🚲",
                "scarp.project:1:9: unterminated quoted string",
            ),
            (
                "project \"🪷\r\n\"",
                "scarp.project:1:9: newline inside a quoted string",
            ),
        ] {
            assert_eq!(parse(source).unwrap_err(), expected, "{source:?}");
        }
    }

    #[test]
    fn rejects_duplicate_or_unknown_fields() {
        for value in [
            GOOD.replace(
                "type: \"application\"",
                "type: \"application\" type: \"application\"",
            ),
            GOOD.replace("dependencies {}", "dependencies {} dependencies {}"),
            GOOD.replace("dependencies {}", "garbage: \"ignored\""),
        ] {
            assert!(parse(&value).is_err(), "{value}");
        }
    }

    #[test]
    fn rejects_wrong_versions_and_missing_fields() {
        for version in [
            "0.01.0",
            "01.0.0",
            "1.0",
            "1.0.0-",
            "1.0.0+",
            "1.0.0-alpha..1",
            "1.0.0-01",
            "1.0.0-α",
            "1.0.0+foo+bar",
        ] {
            let bad = GOOD.replace("0.1.0-beta.2+build.4", version);
            assert!(parse(&bad).is_err(), "{version}");
        }
        assert!(parse(&GOOD.replace("type: \"application\"", "")).is_err());
    }

    #[test]
    fn rejects_unsafe_entries_and_executable_dependency_blocks() {
        for value in [
            "../outside.srp",
            "/root.srp",
            "src/./main.srp",
            "C:/tmp/main.srp",
            "src\\main.srp",
            "src//main.srp",
        ] {
            let bad = GOOD.replace("src/main.srp", value);
            assert!(parse(&bad).is_err(), "{value}");
        }
        assert!(parse(&GOOD.replace("dependencies {}", "dependencies { evil: \"run\" }")).is_err());
    }

    #[test]
    fn rejects_unterminated_input_and_reports_locations() {
        let error = parse("project \"app\" {\n version: \"0.1.0\"\n !").unwrap_err();
        assert!(error.contains("scarp.project:3:"), "{error}");
        assert!(parse("project \"app\" {").is_err());
        assert!(parse("").is_err());
        assert!(parse(&GOOD.replace("project \"unicode नमस्ते\"", "project \"a\\nb\"")).is_err());
    }

    #[test]
    fn semantic_errors_report_the_actual_value_location() {
        for (source, location) in [
            (
                GOOD.replace("0.1.0-beta.2+build.4", "0.01.0"),
                "scarp.project:2:18:",
            ),
            (
                GOOD.replace("src/main.srp", "../outside.srp"),
                "scarp.project:3:16:",
            ),
            (
                GOOD.replace("type: \"application\"", "type: \"library\""),
                "scarp.project:4:15:",
            ),
            (
                GOOD.replace("unicode नमस्ते", " invalid"),
                "scarp.project:1:9:",
            ),
        ] {
            let error = parse(&source).unwrap_err();
            assert!(error.starts_with(location), "{error}");
        }
    }

    #[test]
    fn accepts_valid_semver_and_rejects_invalid_pre_release_identifiers() {
        for v in [
            "0.0.0",
            "1.2.3",
            "1.2.3-alpha",
            "1.2.3-0",
            "1.2.3+001",
            "12.100.999-rc.1+git.abc",
        ] {
            assert!(valid_version(v), "{v}");
        }
        for v in ["1.2.3-01", "1.2.3-1.02", "1.2.3-", "1.2.3++x"] {
            assert!(!valid_version(v), "{v}");
        }
    }
}
