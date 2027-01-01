//! Declarative, offline v2 project manifest parsing.
//!
//! This is deliberately not the Scarp source parser: manifests cannot run code,
//! interpolate values, open files, or access a package registry.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    pub name: String,
    pub version: String,
    pub entry: String,
    pub kind: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Kind {
    Word(String),
    Text(String),
    Open,
    Close,
    Colon,
    End,
}

#[derive(Debug, Clone)]
struct Token {
    kind: Kind,
    offset: usize,
}

struct Lexer<'a> {
    src: &'a str,
    pos: usize,
}

impl Lexer<'_> {
    fn location(&self, offset: usize) -> (usize, usize) {
        let mut chars = self.src[..offset].chars().peekable();
        let (mut line, mut column) = (1, 1);
        while let Some(ch) = chars.next() {
            if matches!(ch, '\r' | '\n') {
                // Treat CRLF as one newline, and accept bare CR just as the
                // manifest comment scanner does.
                if ch == '\r' && chars.peek() == Some(&'\n') {
                    chars.next();
                }
                line += 1;
                column = 1;
            } else {
                column += 1;
            }
        }
        (line, column)
    }

    fn error(&self, offset: usize, message: &str) -> String {
        let (line, column) = self.location(offset);
        format!("scarp.project:{line}:{column}: {message}")
    }

    fn next(&mut self) -> Result<Token, String> {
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
            b'"' => {
                self.pos += 1;
                let mut value = String::new();
                loop {
                    let Some(ch) = self.src[self.pos..].chars().next() else {
                        return Err(self.error(offset, "unterminated quoted string"));
                    };
                    self.pos += ch.len_utf8();
                    match ch {
                        '"' => break,
                        '\\' => {
                            let Some(escaped) = self.src[self.pos..].chars().next() else {
                                return Err(self.error(offset, "unterminated string escape"));
                            };
                            self.pos += escaped.len_utf8();
                            match escaped {
                                '"' | '\\' => value.push(escaped),
                                _ => {
                                    return Err(self.error(
                                        self.pos - escaped.len_utf8(),
                                        "unsupported string escape",
                                    ))
                                }
                            }
                        }
                        '\n' | '\r' => {
                            return Err(self.error(offset, "newline inside a quoted string"))
                        }
                        _ => value.push(ch),
                    }
                }
                Kind::Text(value)
            }
            byte if byte.is_ascii_alphabetic() => {
                self.pos += 1;
                while self.pos < bytes.len()
                    && (bytes[self.pos].is_ascii_alphanumeric()
                        || matches!(bytes[self.pos], b'_' | b'-'))
                {
                    self.pos += 1;
                }
                Kind::Word(self.src[offset..self.pos].to_owned())
            }
            _ => return Err(self.error(offset, "unexpected character in manifest")),
        };
        Ok(Token { kind, offset })
    }
}

struct Parser<'a> {
    lexer: Lexer<'a>,
    token: Token,
}

impl Parser<'_> {
    fn bump(&mut self) -> Result<(), String> {
        self.token = self.lexer.next()?;
        Ok(())
    }

    fn expect(&mut self, kind: Kind, expected: &'static str) -> Result<usize, String> {
        let offset = self.token.offset;
        if self.token.kind != kind {
            return Err(self.lexer.error(offset, expected));
        }
        self.bump()?;
        Ok(offset)
    }

    fn missing_close(&self, opening: usize, block: &str) -> String {
        let (line, column) = self.lexer.location(opening);
        self.lexer.error(
            self.token.offset,
            &format!("missing closing brace for {block} opened at {line}:{column}"),
        )
    }

    fn quoted(&mut self) -> Result<String, String> {
        match &self.token.kind {
            Kind::Text(value) => {
                let value = value.clone();
                self.bump()?;
                Ok(value)
            }
            _ => Err(self
                .lexer
                .error(self.token.offset, "expected a quoted string")),
        }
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
    let parts: Vec<_> = core.split('.').collect();
    if parts.len() != 3
        || parts.iter().any(|part| {
            part.is_empty()
                || !part.bytes().all(|b| b.is_ascii_digit())
                || (part.len() > 1 && part.starts_with('0'))
        })
    {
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

/// Parse a bounded UTF-8 manifest. Dependencies are recognized only as an
/// empty block until a reproducible local dependency specification exists.
pub fn parse(source: &str) -> Result<Manifest, String> {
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
    parser.expect(Kind::Word("project".into()), "expected project declaration")?;
    let name_offset = parser.token.offset;
    let name = parser.quoted()?;
    if !valid_name(&name) {
        return Err(parser.lexer.error(
            name_offset,
            "project name must be 1..96 UTF-8 bytes without separators or controls",
        ));
    }
    let opening = parser.expect(Kind::Open, "expected '{' after project name")?;
    let (mut version, mut entry, mut kind) = (None, None, None);
    let mut dependencies = false;
    while parser.token.kind != Kind::Close {
        if parser.token.kind == Kind::End {
            return Err(parser.missing_close(opening, "project block"));
        }
        let at = parser.token.offset;
        let key = match parser.token.kind.clone() {
            Kind::Word(key) => key,
            _ => return Err(parser.lexer.error(at, "expected a project field")),
        };
        if key == "dependencies" {
            if dependencies {
                return Err(parser.lexer.error(at, "duplicate dependencies block"));
            }
            parser.bump()?;
            let dependency_opening =
                parser.expect(Kind::Open, "expected '{' after dependencies")?;
            if parser.token.kind == Kind::End {
                return Err(parser.missing_close(dependency_opening, "dependencies block"));
            }
            if parser.token.kind != Kind::Close {
                return Err(parser.lexer.error(
                    parser.token.offset,
                    "dependency declarations are not implemented; only an empty block is supported",
                ));
            }
            parser.bump()?;
            dependencies = true;
            continue;
        }
        // Point to the unsupported or duplicate key, even if the token
        // after it is also malformed.
        let field = match key.as_str() {
            "version" => &mut version,
            "entry" => &mut entry,
            "type" => &mut kind,
            _ => {
                return Err(parser
                    .lexer
                    .error(at, &format!("unsupported project field '{key}'")))
            }
        };
        if field.is_some() {
            return Err(parser
                .lexer
                .error(at, &format!("duplicate project field '{key}'")));
        }
        parser.bump()?;
        parser.expect(Kind::Colon, "expected ':' after project field name")?;
        let value_offset = parser.token.offset;
        *field = Some((parser.quoted()?, value_offset));
    }
    let closing = parser.expect(Kind::Close, "expected '}' after the project fields")?;
    parser.expect(
        Kind::End,
        "expected end of manifest after the project block",
    )?;
    let (version, version_offset) = version.ok_or_else(|| {
        parser
            .lexer
            .error(closing, "missing required 'version' field")
    })?;
    let (entry, entry_offset) = entry.ok_or_else(|| {
        parser
            .lexer
            .error(closing, "missing required 'entry' field")
    })?;
    let (kind, kind_offset) =
        kind.ok_or_else(|| parser.lexer.error(closing, "missing required 'type' field"))?;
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
        name,
        version,
        entry,
        kind,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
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
