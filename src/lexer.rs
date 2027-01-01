//! UTF-8 aware lexer. Token spans always refer to source bytes, not decoded text.

use std::fmt;

use crate::diagnostics::{Diagnostic, DiagnosticKind, Span};

const MAX_RAW_FENCE_HASHES: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenKind {
    LeftBracket,
    RightBracket,
    Identifier(String),
    String(String),
    Integer(String),
    Float(String),
    /// Exact base-10 scalar (`0.1d`), never a binary64 float.
    Decimal(String),
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    BitAnd,
    BitOr,
    BitXor,
    BitNot,
    ShiftLeft,
    ShiftRight,
    UnsignedRight,
    PercentEqual,
    AndEqual,
    OrEqual,
    XorEqual,
    LeftEqual,
    RightEqual,
    UnsignedEqual,
    Equal,
    EqualEqual,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    PlusEqual,
    MinusEqual,
    StarEqual,
    SlashEqual,
    LeftParen,
    RightParen,
    LeftBrace,
    RightBrace,
    Semicolon,
    Comma,
    Colon,
    Question,
    Dot,
    Arrow,
    Eof,
}

impl fmt::Display for TokenKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LeftBracket => f.write_str("["),
            Self::RightBracket => f.write_str("]"),
            Self::Identifier(name) => write!(f, "identifier({name})"),
            Self::String(value) => write!(f, "string({value:?})"),
            Self::Integer(digits) => write!(f, "integer({digits})"),
            Self::Float(digits) => write!(f, "float({digits})"),
            Self::Decimal(digits) => write!(f, "decimal({digits})"),
            Self::Plus => f.write_str("+"),
            Self::Minus => f.write_str("-"),
            Self::Star => f.write_str("*"),
            Self::Slash => f.write_str("/"),
            Self::Percent => f.write_str("%"),
            Self::BitAnd => f.write_str("&"),
            Self::BitOr => f.write_str("|"),
            Self::BitXor => f.write_str("^"),
            Self::BitNot => f.write_str("~"),
            Self::ShiftLeft => f.write_str("<<"),
            Self::ShiftRight => f.write_str(">>"),
            Self::UnsignedRight => f.write_str(">>>"),
            Self::PercentEqual => f.write_str("%="),
            Self::AndEqual => f.write_str("&="),
            Self::OrEqual => f.write_str("|="),
            Self::XorEqual => f.write_str("^="),
            Self::LeftEqual => f.write_str("<<="),
            Self::RightEqual => f.write_str(">>="),
            Self::UnsignedEqual => f.write_str(">>>="),
            Self::Equal => f.write_str("="),
            Self::EqualEqual => f.write_str("=="),
            Self::NotEqual => f.write_str("!="),
            Self::Less => f.write_str("<"),
            Self::LessEqual => f.write_str("<="),
            Self::Greater => f.write_str(">"),
            Self::GreaterEqual => f.write_str(">="),
            Self::PlusEqual => f.write_str("+="),
            Self::MinusEqual => f.write_str("-="),
            Self::StarEqual => f.write_str("*="),
            Self::SlashEqual => f.write_str("/="),
            Self::LeftParen => f.write_str("("),
            Self::RightParen => f.write_str(")"),
            Self::LeftBrace => f.write_str("{"),
            Self::RightBrace => f.write_str("}"),
            Self::Comma => f.write_str(","),
            Self::Colon => f.write_str(":"),
            Self::Question => f.write_str("?"),
            Self::Dot => f.write_str("."),
            Self::Arrow => f.write_str("->"),
            Self::Semicolon => f.write_str(";"),
            Self::Eof => f.write_str("<eof>"),
        }
    }
}

impl TokenKind {
    /// Bound diagnostic payloads without truncating the token or its span.
    /// Keep the full Display implementation for existing embedding clients.
    pub(crate) fn diagnostic_preview(&self) -> String {
        const MAX_SCALARS: usize = 64;
        let (label, text, quoted) = match self {
            Self::Identifier(text) => ("identifier", text, false),
            Self::String(text) => ("string", text, true),
            Self::Integer(text) => ("integer", text, false),
            Self::Float(text) => ("float", text, false),
            Self::Decimal(text) => ("decimal", text, false),
            _ => return self.to_string(),
        };
        let Some((end, _)) = text.char_indices().nth(MAX_SCALARS) else {
            return self.to_string();
        };
        let preview = &text[..end];
        if quoted {
            format!("{label}({preview:?}...)")
        } else {
            format!("{label}({preview}...)")
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

pub fn lex(source: &str) -> Result<Vec<Token>, Diagnostic> {
    Lexer { source, cursor: 0 }.scan()
}

/// Lex the source for syntax diagnostics. If any lexical error occurs,
/// discard the partial token stream so parser errors cannot cascade from
/// missing or invalid tokens.
pub(crate) fn lex_for_diagnostics(
    source: &str,
    limit: usize,
) -> Result<Vec<Token>, (Vec<Diagnostic>, bool)> {
    let mut lexer = Lexer { source, cursor: 0 };
    lexer.skip_bom();
    let mut tokens = Vec::new();
    let mut errors = Vec::new();
    loop {
        let before = lexer.cursor;
        match lexer.next_token() {
            Ok(token) => {
                let eof = token.kind == TokenKind::Eof;
                if errors.is_empty() {
                    tokens.push(token);
                }
                if eof {
                    return if errors.is_empty() {
                        Ok(tokens)
                    } else {
                        Err((errors, true))
                    };
                }
            }
            Err(error) => {
                lexer.recover(&error, before);
                errors.push(error);
                tokens.clear();
                if errors.len() == limit {
                    return Err((errors, lexer.cursor == source.len()));
                }
            }
        }
    }
}

struct Lexer<'a> {
    source: &'a str,
    cursor: usize,
}

impl Lexer<'_> {
    fn peek(&self) -> Option<char> {
        self.source[self.cursor..].chars().next()
    }

    fn bump(&mut self) -> Option<char> {
        let character = self.peek()?;
        self.cursor += character.len_utf8();
        Some(character)
    }

    fn consume_ascii(&mut self, accepts: impl Fn(u8) -> bool) {
        let bytes = &self.source.as_bytes()[self.cursor..];
        // Every accepted byte is ASCII. In particular, a UTF-8 leading byte
        // always stops this scan without moving into the scalar's encoding.
        let length = bytes
            .iter()
            .position(|&byte| !byte.is_ascii() || !accepts(byte))
            .unwrap_or(bytes.len());
        self.cursor += length;
    }

    fn identifier_tail(byte: u8) -> bool {
        byte.is_ascii_alphanumeric() || byte == b'_'
    }

    fn scan(mut self) -> Result<Vec<Token>, Diagnostic> {
        self.skip_bom();
        let mut tokens = Vec::new();
        loop {
            let token = self.next_token()?;
            let eof = token.kind == TokenKind::Eof;
            tokens.push(token);
            if eof {
                return Ok(tokens);
            }
        }
    }

    fn skip_bom(&mut self) {
        // A byte order mark is accepted only at the start of the file.
        if self.cursor == 0 && self.peek() == Some('\u{feff}') {
            self.bump();
        }
    }

    fn next_token(&mut self) -> Result<Token, Diagnostic> {
        while let Some(character) = self.peek() {
            let start = self.cursor;
            if character.is_whitespace() {
                self.bump();
                continue;
            }
            if self.source[self.cursor..].starts_with("//") {
                let bytes = &self.source.as_bytes()[self.cursor + 2..];
                // CR and LF cannot occur inside a multibyte scalar. Other
                // Unicode separators still belong to the comment.
                let length = bytes
                    .iter()
                    .position(|&byte| matches!(byte, b'\r' | b'\n'))
                    .unwrap_or(bytes.len());
                self.cursor += 2 + length;
                continue;
            }
            if self.source[self.cursor..].starts_with("/*") {
                self.block_comment()?;
                continue;
            }
            let kind = match character {
                '<' | '>'
                    if self.source[self.cursor..].starts_with(if character == '<' {
                        "<<"
                    } else {
                        ">>"
                    }) =>
                {
                    self.bump();
                    self.bump();
                    let unsigned = character == '>' && self.peek() == Some('>');
                    if unsigned {
                        self.bump();
                    }
                    let assign = self.peek() == Some('=');
                    if assign {
                        self.bump();
                    }
                    match (character, unsigned, assign) {
                        ('<', _, false) => TokenKind::ShiftLeft,
                        ('<', _, true) => TokenKind::LeftEqual,
                        ('>', true, false) => TokenKind::UnsignedRight,
                        ('>', true, true) => TokenKind::UnsignedEqual,
                        ('>', false, false) => TokenKind::ShiftRight,
                        _ => TokenKind::RightEqual,
                    }
                }
                '~' => {
                    self.bump();
                    TokenKind::BitNot
                }
                '%' | '&' | '|' | '^' => {
                    self.bump();
                    let assign = self.peek() == Some('=');
                    if assign {
                        self.bump();
                    }
                    match (character, assign) {
                        ('%', false) => TokenKind::Percent,
                        ('%', true) => TokenKind::PercentEqual,
                        ('&', false) => TokenKind::BitAnd,
                        ('&', true) => TokenKind::AndEqual,
                        ('|', false) => TokenKind::BitOr,
                        ('|', true) => TokenKind::OrEqual,
                        ('^', false) => TokenKind::BitXor,
                        _ => TokenKind::XorEqual,
                    }
                }

                ':' => {
                    self.bump();
                    TokenKind::Colon
                }
                '?' => {
                    self.bump();
                    TokenKind::Question
                }
                '-' if self.source[self.cursor..].starts_with("->") => {
                    self.bump();
                    self.bump();
                    TokenKind::Arrow
                }
                '{' => {
                    self.bump();
                    TokenKind::LeftBrace
                }
                '}' => {
                    self.bump();
                    TokenKind::RightBrace
                }
                '=' | '<' | '>' => {
                    self.bump();
                    let paired = self.peek() == Some('=');
                    if paired {
                        self.bump();
                    }
                    match (character, paired) {
                        ('=', false) => TokenKind::Equal,
                        ('=', true) => TokenKind::EqualEqual,
                        ('<', false) => TokenKind::Less,
                        ('<', true) => TokenKind::LessEqual,
                        ('>', false) => TokenKind::Greater,
                        _ => TokenKind::GreaterEqual,
                    }
                }
                '!' if self.source[self.cursor..].starts_with("!=") => {
                    self.bump();
                    self.bump();
                    TokenKind::NotEqual
                }
                '(' => {
                    self.bump();
                    TokenKind::LeftParen
                }
                ')' => {
                    self.bump();
                    TokenKind::RightParen
                }
                ',' => {
                    self.bump();
                    TokenKind::Comma
                }
                ';' => {
                    self.bump();
                    TokenKind::Semicolon
                }
                '"' if self.source[self.cursor..].starts_with("\"\"\"") => {
                    TokenKind::String(self.literal_text(3, true)?)
                }
                'r' if self.source[self.cursor..].starts_with("r\"") => {
                    TokenKind::String(self.literal_text(2, false)?)
                }
                'r' if self.source[self.cursor..].starts_with("r#") => {
                    // A hash opener is only a string when followed by a
                    // quote. Otherwise keep the previous r / invalid-# split.
                    match self.raw_fenced_prefix() {
                        Some(hashes) => TokenKind::String(self.fenced_raw_text(hashes)?),
                        None => {
                            self.bump();
                            TokenKind::Identifier("r".to_owned())
                        }
                    }
                }
                '"' => TokenKind::String(self.string()?),
                '+' | '-' | '*' | '/' => {
                    self.bump();
                    if self.peek() == Some('=') {
                        self.bump();
                        match character {
                            '+' => TokenKind::PlusEqual,
                            '-' => TokenKind::MinusEqual,
                            '*' => TokenKind::StarEqual,
                            _ => TokenKind::SlashEqual,
                        }
                    } else {
                        match character {
                            '+' => TokenKind::Plus,
                            '-' => TokenKind::Minus,
                            '*' => TokenKind::Star,
                            _ => TokenKind::Slash,
                        }
                    }
                }
                '[' => {
                    self.bump();
                    TokenKind::LeftBracket
                }
                ']' => {
                    self.bump();
                    TokenKind::RightBracket
                }
                ch if ch.is_ascii_digit() => self.number(start)?,
                '.' if self.source[self.cursor + 1..]
                    .chars()
                    .next()
                    .is_some_and(|ch| ch.is_ascii_digit()) =>
                {
                    let (kind, message, example) = match self.number(start)? {
                        TokenKind::Decimal(_) => (
                            DiagnosticKind::InvalidDecimal,
                            "an exact decimal literal requires digits before the point",
                            ".5d",
                        ),
                        _ => (
                            DiagnosticKind::InvalidFloat,
                            "a float literal requires digits before the point",
                            ".5",
                        ),
                    };
                    // Preserve the entered digits, exponent and exact-decimal suffix.
                    // Use a short example instead of echoing a very long token.
                    let spelling = &self.source[start..self.cursor];
                    let example = if spelling.len() <= 40 {
                        spelling
                    } else {
                        example
                    };
                    return Err(
                        Diagnostic::new(kind, Span::new(start, self.cursor), message)
                            .with_help(format!("write 0{example} instead of {example}")),
                    );
                }
                '.' => {
                    self.bump();
                    TokenKind::Dot
                }
                ch if ch.is_ascii_alphabetic() || ch == '_' => {
                    self.consume_ascii(Self::identifier_tail);
                    TokenKind::Identifier(self.source[start..self.cursor].to_string())
                }
                ch => {
                    let diagnostic = Diagnostic::new(
                        DiagnosticKind::InvalidCharacter,
                        Span::new(start, start + ch.len_utf8()),
                        format!("unexpected character {ch:?}"),
                    );
                    let help = match ch {
                        '!' => Some(
                            "use 'not' for logical negation, or '!=' to compare for inequality",
                        ),
                        '\u{201c}' | '\u{201d}' => {
                            Some("use a straight double quote to delimit a string")
                        }
                        '\u{2212}' => {
                            Some("use the ASCII '-' for subtraction or a negative number")
                        }
                        '\u{2018}' | '\u{2019}' | '\x27' => {
                            Some("Scarp strings use straight double quotes; apostrophes belong inside strings")
                        }
                        '\u{00d7}' => Some("use ASCII '*' for multiplication"),
                        '\u{00f7}' => Some("use ASCII '/' for division"),
                        '\u{2260}' => Some("use ASCII '!=' to compare for inequality"),
                        '\u{2264}' => Some("use ASCII '<=' for less than or equal to"),
                        '\u{2265}' => Some("use ASCII '>=' for greater than or equal to"),
                        '\u{ff08}' | '\u{ff09}' => Some("use ASCII '(' and ')' for groups and calls"),
                        '\u{ff3b}' | '\u{ff3d}' => Some("use ASCII '[' and ']' for collections and indices"),
                        '\u{ff5b}' | '\u{ff5d}' => Some("use ASCII '{' and '}' for blocks"),
                        '\u{ff0c}' => Some("use the ASCII ',' item separator"),
                        '\u{ff1b}' => Some("use the ASCII ';' statement terminator"),
                        '\u{ff1a}' => Some("use the ASCII ':' for type annotations and labels"),
                        '\u{feff}' => Some("a UTF-8 byte order mark belongs only at the beginning of the file"),
                        ch if ch.is_alphabetic() || ch.is_numeric() => {
                            Some("source identifiers use ASCII letters, digits and underscores; Unicode text is allowed inside strings")
                        }
                        _ => None,
                    };
                    return Err(match help {
                        Some(help) => diagnostic.with_help(help),
                        None => diagnostic,
                    });
                }
            };
            return Ok(Token {
                kind,
                span: Span::new(start, self.cursor),
            });
        }
        Ok(Token {
            kind: TokenKind::Eof,
            span: Span::new(self.cursor, self.cursor),
        })
    }

    /// Resume at a safe lexical boundary after one diagnostic. No malformed
    /// token is emitted, and every recovery step advances the byte cursor.
    fn recover(&mut self, diagnostic: &Diagnostic, before: usize) {
        match diagnostic.kind {
            DiagnosticKind::UnterminatedBlockComment => self.cursor = self.source.len(),
            DiagnosticKind::InvalidEscape => {
                // Skip the rest of the *ordinary* string that had an invalid
                // escape, respecting escaped quotes and physical newlines.
                // The invalid character itself may not have been consumed.
                if self.cursor < diagnostic.span.end {
                    self.cursor = diagnostic.span.end.min(self.source.len());
                }
                while let Some(ch) = self.peek() {
                    match ch {
                        '\n' | '\r' => break,
                        '"' => {
                            self.bump();
                            break;
                        }
                        '\\' => {
                            self.bump();
                            if !matches!(self.peek(), None | Some('\r' | '\n')) {
                                self.bump();
                            }
                        }
                        _ => {
                            self.bump();
                        }
                    }
                }
            }
            DiagnosticKind::RawStringFenceLimit => {
                // The rejected opening fence is still a string, so consume
                // its body rather than diagnosing the raw contents as code.
                let start = diagnostic.span.start;
                let body = diagnostic.span.end;
                let fence = &self.source[start + 1..body - 1];
                let mut search = body;
                self.cursor = self.source.len();
                while let Some(relative) = self.source[search..].find('"') {
                    let quote_end = search + relative + 1;
                    if self.source[quote_end..].starts_with(fence) {
                        self.cursor = quote_end + fence.len();
                        break;
                    }
                    search = quote_end;
                }
            }
            DiagnosticKind::UnterminatedString if self.cursor == diagnostic.span.start => {
                // Fenced raw strings can span newlines; an unclosed fence
                // consumes the entire remaining source.
                self.cursor = self.source.len();
            }
            _ => {
                // Complete the invalid token if the scanner stopped before
                // its highlighted end (notably a single unexpected scalar).
                self.cursor = self.cursor.max(diagnostic.span.end).min(self.source.len());
            }
        }
        if self.cursor <= before {
            self.bump();
        }
    }

    fn number(&mut self, start: usize) -> Result<TokenKind, Diagnostic> {
        if matches!(
            self.source.as_bytes().get(start..start + 2),
            Some(b"0x" | b"0X" | b"0b" | b"0B")
        ) {
            self.cursor += 2;
            self.consume_ascii(Self::identifier_tail);
            return Ok(TokenKind::Integer(
                self.source[start..self.cursor].to_string(),
            ));
        }
        self.consume_ascii(|byte| byte.is_ascii_digit());
        let mut float = false;
        let mut exponent = false;
        if self.peek() == Some('.') {
            float = true;
            self.bump();
            self.decimal_digits(start)?;
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            float = true;
            exponent = true;
            self.bump();
            if matches!(self.peek(), Some('+' | '-')) {
                self.bump();
            }
            self.decimal_digits(start)?;
        }
        // The `d` suffix explicitly chooses exact decimal arithmetic.
        // Exponents remain binary-float-only; never silently convert f64.
        if !exponent && self.peek() == Some('d') {
            let digits_end = self.cursor;
            self.bump();
            self.consume_ascii(Self::identifier_tail);
            if self.cursor != digits_end + 1 {
                return Err(Diagnostic::new(
                    DiagnosticKind::InvalidDecimal,
                    Span::new(start, self.cursor),
                    "invalid suffix after exact decimal literal",
                )
                .with_help("write an exact decimal as 0.1d or 42d"));
            }
            return Ok(TokenKind::Decimal(
                self.source[start..digits_end].to_string(),
            ));
        }
        if float
            && self
                .peek()
                .is_some_and(|ch| ch == '.' || ch == '_' || ch.is_ascii_alphabetic())
        {
            self.consume_ascii(|byte| matches!(byte, b'.' | b'_') || byte.is_ascii_alphanumeric());
            return Err(Diagnostic::new(
                DiagnosticKind::InvalidFloat,
                Span::new(start, self.cursor),
                "unexpected suffix or repeated point/exponent in float literal",
            )
            .with_help(
                "use digits, an optional fractional part, and at most one complete exponent",
            ));
        }
        let digits = self.source[start..self.cursor].to_string();
        Ok(if float {
            TokenKind::Float(digits)
        } else {
            TokenKind::Integer(digits)
        })
    }

    fn block_comment(&mut self) -> Result<(), Diagnostic> {
        let opening = self.cursor;
        let bytes = self.source.as_bytes();
        let mut at = opening + 2;
        let mut depth: usize = 1;
        // ASCII marker bytes cannot be part of a UTF-8 multibyte character.
        // Scan one byte at a time and only resume lexing after an ASCII close.
        // Depth is bounded by half the source length; there is no recursion
        // or per-nesting storage. An opening delimiter is never reused.
        while let Some(pair) = bytes.get(at..at + 2) {
            match pair {
                b"/*" => {
                    depth += 1;
                    at += 2;
                }
                b"*/" => {
                    depth -= 1;
                    at += 2;
                    if depth == 0 {
                        self.cursor = at;
                        return Ok(());
                    }
                }
                _ => at += 1,
            }
        }
        Err(Diagnostic::new(
            DiagnosticKind::UnterminatedBlockComment,
            Span::new(opening, opening + 2),
            "unterminated block comment",
        )
        .with_help("close each nested /* with a matching */"))
    }

    fn decimal_digits(&mut self, start: usize) -> Result<(), Diagnostic> {
        let digits_start = self.cursor;
        self.consume_ascii(|byte| byte.is_ascii_digit());
        if self.cursor == digits_start {
            return Err(Diagnostic::new(
                DiagnosticKind::InvalidFloat,
                Span::new(start, self.cursor),
                "expected decimal digits after the point or exponent",
            )
            .with_help("write a complete float such as 1.0, 0.5, or 1e3"));
        }
        Ok(())
    }

    // Raw and triple-quoted literals retain their bytes, without escape decoding.
    fn literal_text(&mut self, prefix: usize, multiline: bool) -> Result<String, Diagnostic> {
        let start = self.cursor;
        let body = start + prefix;
        let tail = &self.source[body..];
        // Each delimiter begins with ASCII, which cannot occur within a
        // multibyte scalar. Find the structural marker without decoding or
        // allocating the raw body; all resulting offsets are byte boundaries.
        let (close, stop, width) = if multiline {
            let close = tail.find("\"\"\"");
            (close, close.unwrap_or(tail.len()), 3)
        } else {
            let stop = tail.find(['"', '\n', '\r']).unwrap_or(tail.len());
            let close = (tail.as_bytes().get(stop) == Some(&b'"')).then_some(stop);
            (close, stop, 1)
        };
        if let Some(close) = close {
            self.cursor = body + close + width;
            return Ok(tail[..close].to_owned());
        }
        // The original diagnostic ends at (but does not eat) the first
        // line terminator, or EOF if no terminator or closer is present.
        self.cursor = body + stop;
        Err(Diagnostic::new(
            DiagnosticKind::UnterminatedString,
            Span::new(start, self.cursor),
            "unterminated raw or multiline string literal",
        )
        .with_help("close the literal with its opening quote delimiter"))
    }

    fn raw_fenced_prefix(&self) -> Option<usize> {
        let after_r = &self.source.as_bytes()[self.cursor + 1..];
        let hashes = after_r.iter().take_while(|&&byte| byte == b'#').count();
        (after_r.get(hashes) == Some(&b'"')).then_some(hashes)
    }

    /// A fenced raw literal keeps every body byte, including Unicode bytes,
    /// CRLF, comments and quotes followed by fewer than the opening hashes.
    /// Scan only ASCII quote boundaries; the body allocates once on success.
    fn fenced_raw_text(&mut self, hashes: usize) -> Result<String, Diagnostic> {
        let start = self.cursor;
        let quote = start + 1 + hashes;
        let body = quote + 1;
        if hashes > MAX_RAW_FENCE_HASHES {
            return Err(Diagnostic::new(
                DiagnosticKind::RawStringFenceLimit,
                Span::new(start, body),
                format!("raw string fence exceeds {MAX_RAW_FENCE_HASHES} hash marks"),
            )
            .with_help(
                "use a shorter fence not present in the string body, or use an escaped string",
            ));
        }
        let fence = &self.source[start + 1..quote];
        let mut search = body;
        while let Some(relative) = self.source[search..].find('"') {
            let candidate = search + relative;
            let after_quote = candidate + 1;
            if self.source[after_quote..].starts_with(fence) {
                self.cursor = after_quote + hashes;
                return Ok(self.source[body..candidate].to_owned());
            }
            search = after_quote;
        }
        Err(Diagnostic::new(
            DiagnosticKind::UnterminatedString,
            Span::new(start, body),
            "unterminated fenced raw string literal",
        )
        .with_help(format!(r#"close the literal with "{fence}"#)))
    }

    fn string(&mut self) -> Result<String, Diagnostic> {
        let start = self.cursor;
        self.cursor += 1;
        let mut fragment = self.cursor;
        let mut value = String::new();
        loop {
            let bytes = &self.source.as_bytes()[self.cursor..];
            // These ASCII delimiters cannot occur inside a UTF-8 encoding.
            // Find and copy ordinary text as one slice, not one scalar at a
            // time. Do not copy the trailing fragment on an error.
            let Some(marker) = bytes
                .iter()
                .position(|&byte| matches!(byte, b'"' | b'\\' | b'\n' | b'\r'))
            else {
                self.cursor = self.source.len();
                break;
            };
            self.cursor += marker;
            match bytes[marker] {
                b'"' => {
                    let tail = &self.source[fragment..self.cursor];
                    self.cursor += 1;
                    if value.is_empty() {
                        return Ok(tail.to_owned());
                    }
                    value.push_str(tail);
                    return Ok(value);
                }
                b'\n' | b'\r' => break,
                b'\\' => {
                    let escape_start = self.cursor;
                    self.cursor += 1;
                    let decoded = match self.peek() {
                        Some('u') => self.unicode_escape(escape_start)?,
                        Some(ch @ ('\\' | '"' | 'n' | 't' | 'r')) => {
                            self.cursor += 1;
                            match ch {
                                'n' => '\n',
                                't' => '\t',
                                'r' => '\r',
                                _ => ch,
                            }
                        }
                        Some('\n' | '\r') | None => break,
                        Some(ch) => {
                            return Err(Diagnostic::new(
                                DiagnosticKind::InvalidEscape,
                                Span::new(escape_start, self.cursor + ch.len_utf8()),
                                format!("unsupported escape {:?}", format!("\\{ch}")),
                            )
                            .with_help(r#"supported escapes are \\, \", \n, \t, \r and \u{HEX}"#));
                        }
                    };
                    value.push_str(&self.source[fragment..escape_start]);
                    value.push(decoded);
                    fragment = self.cursor;
                }
                _ => unreachable!("marker classified by the byte scan"),
            }
        }
        Err(Diagnostic::new(
            DiagnosticKind::UnterminatedString,
            Span::new(start, self.cursor),
            "unterminated string literal",
        )
        .with_help(r#"close the string with a double quote; use \n for a line break"#))
    }

    fn unicode_escape(&mut self, start: usize) -> Result<char, Diagnostic> {
        let invalid = |end, message| {
            Diagnostic::new(
                DiagnosticKind::InvalidEscape,
                Span::new(start, end),
                message,
            )
            .with_help(r#"write \u{HEX} with one to six ASCII hex digits for a Unicode scalar"#)
        };
        self.bump(); // u
        if self.peek() != Some('{') {
            return Err(invalid(self.cursor, "expected '{' after \\u"));
        }
        self.bump();

        let mut scalar = 0;
        let mut digits = 0;
        loop {
            match self.peek() {
                Some('}') => {
                    self.bump();
                    break;
                }
                Some('"' | '\n' | '\r') | None => {
                    return Err(invalid(
                        self.cursor,
                        "expected '}' to end the Unicode escape",
                    ));
                }
                Some(ch) => {
                    self.bump();
                    let digit = ch.to_digit(16).ok_or_else(|| {
                        invalid(self.cursor, "expected an ASCII hexadecimal digit")
                    })?;
                    if digits == 6 {
                        return Err(invalid(
                            self.cursor,
                            "Unicode escape exceeds six hex digits",
                        ));
                    }
                    scalar = (scalar << 4) | digit;
                    digits += 1;
                }
            }
        }
        if digits == 0 {
            return Err(invalid(
                self.cursor,
                "Unicode escape requires at least one hex digit",
            ));
        }
        char::from_u32(scalar).ok_or_else(|| {
            invalid(
                self.cursor,
                "Unicode escape is outside the scalar value range",
            )
        })
    }
}

#[cfg(test)]
mod diagnostic_tests {
    use super::*;

    #[test]
    fn unsupported_operator_gets_contextual_help() {
        let diag = lex("!true").unwrap_err();
        assert_eq!(diag.kind, DiagnosticKind::InvalidCharacter);
        assert_eq!(diag.span, Span::new(0, 1));
        assert!(diag.help.unwrap().contains("'not'"));
        assert!(lex("not true != false").is_ok());
    }

    #[test]
    fn typographic_punctuation_highlights_the_entire_utf8_character() {
        for (source, hint) in [
            ("\u{201c}quote", "straight double quote"),
            ("\u{2212}42", "ASCII '-'"),
        ] {
            let diag = lex(source).unwrap_err();
            assert_eq!(diag.span, Span::new(0, 3));
            assert!(diag.help.unwrap().contains(hint));
        }
    }

    #[test]
    fn unknown_character_does_not_suggest_unrelated_print_syntax() {
        let diag = lex("@").unwrap_err();
        assert_eq!(diag.kind, DiagnosticKind::InvalidCharacter);
        assert_eq!(diag.span, Span::new(0, 1));
        assert!(diag.help.is_none());
    }
}
