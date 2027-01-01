//! Parse declarations, assignments, blocks, and print statements without execution.

use crate::types::{
    SourceType, TypeConstraint, TypeParameter, MAX_ARRAY_LENGTH, MAX_COMPOSITE_DEPTH,
    MAX_LIST_LENGTH, MAX_MAP_ENTRIES, MAX_SOURCE_TYPE_NODES, MAX_TUPLE_ARITY,
};
use std::collections::BTreeMap;

mod patterns;
mod variants;

use crate::{
    ast::{
        AssignmentOperator, BinaryOperator, CallArgument, ConditionalBranch,
        ConditionalExpressionBranch, Contract, Expression, ExpressionKind, ExpressionNode,
        FunctionDeclaration, GenericParameter, LogicalOperator, OutputTarget, Parameter,
        PrintArgument, Program, Statement, MAX_ASSERT_MESSAGE_BYTES, MAX_FUNCTION_PARAMETERS,
    },
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    lexer::{Token, TokenKind},
    value::{FiniteFloat, ValueType, MAX_TENSOR_RANK, MAX_VECTOR_LENGTH},
};

/// Maximum expression nesting, excluding the output call itself.
pub const MAX_EXPRESSION_DEPTH: usize = 64;

/// Maximum nested statement blocks, independent of expression parentheses.
pub const MAX_BLOCK_DEPTH: usize = 64;

/// Maximum immediate members in one fixed-array destructuring group.
pub const MAX_DESTRUCTURE_BINDINGS: usize = 128;

pub(crate) const MAX_TYPE_PARAMETERS: usize = 64;

/// Parse a token stream. An omitted EOF token is treated as the end of input.
pub fn parse(tokens: &[Token]) -> Result<Program, Diagnostic> {
    Parser::new(tokens).program().map_err(|error| *error.0)
}

/// Maximum number of diagnostics collected by an opt-in syntax scan.
pub const MAX_SYNTAX_DIAGNOSTICS: usize = 32;

/// A syntax-only scan for editor and tooling clients. Unlike the ordinary
/// parser, the scan can continue after independent errors. It never executes,
/// resolves names, or returns a partially recovered AST.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntaxDiagnostics {
    pub diagnostics: Vec<Diagnostic>,
    /// True when the full lexical or syntax scan reached the end. False
    /// means diagnostic collection stopped at the limit; more may remain.
    pub complete: bool,
}

/// Collect lexical diagnostics, or (when lexing succeeds) syntax diagnostics.
/// A malformed lexical token is not fed to the parser. Syntax recovery skips
/// a failed top-level statement, including its nested body if present, and
/// resumes at the next plausible statement boundary. This avoids cascading
/// errors from broken scopes while preserving independent later errors.
pub fn diagnose(source: &str) -> SyntaxDiagnostics {
    match crate::lexer::lex_for_diagnostics(source, MAX_SYNTAX_DIAGNOSTICS) {
        Ok(tokens) => Parser::new(&tokens).diagnose_program(),
        Err((diagnostics, complete)) => SyntaxDiagnostics {
            diagnostics,
            complete,
        },
    }
}

/// Recover a result annotation on demand, without adding source bookkeeping
/// to the public AST or to the syntax cache.
pub(crate) fn result_annotation(source: &str, name: Span) -> Option<Span> {
    let tokens = crate::lexer::lex(source).ok()?;
    let name_index = tokens
        .binary_search_by_key(&name.start, |token| token.span.start)
        .ok()?;
    if tokens[name_index].span != name {
        return None;
    }
    let start = name_index.checked_sub(1)?;
    let signature = Parser::new(&tokens[start..]).function_signature().ok()?;
    (signature.name_span == name).then_some(signature.result_span)
}

const GENERIC_SYNTAX_HELP: &str = r#"use print("text"); or print(1 + 2);"#;

const CLOSE_STATEMENT_BLOCK_HELP: &str = "close the statement block with '}'";
const MISMATCHED_DELIMITER_HELP: &str =
    "check that the closing delimiter matches the corresponding opening delimiter";

// Keep recursive success paths' Result values small. Public diagnostics retain
// their original representation; only failures allocate this internal box.
#[derive(Debug)]
struct ParseError(Box<Diagnostic>);

impl ParseError {
    fn new(kind: DiagnosticKind, span: Span, message: impl Into<String>) -> Self {
        Self(Box::new(Diagnostic::new(kind, span, message)))
    }
    fn with_help(mut self, help: impl Into<String>) -> Self {
        self.0.help = Some(help.into());
        self
    }

    fn with_terminator_context(self, help: impl FnOnce() -> String) -> Self {
        if self.0.help.as_deref() == Some("insert ';' at the end of the statement") {
            self.with_help(help())
        } else {
            self
        }
    }

    /// An enclosing statement can improve generic syntax guidance but must
    /// not hide a more specific repair selected by the inner grammar.
    fn with_syntax_context<H: Into<String>>(self, help: impl FnOnce() -> H) -> Self {
        if self.0.kind == DiagnosticKind::UnexpectedToken
            && matches!(self.0.help.as_deref(), None | Some(GENERIC_SYNTAX_HELP))
        {
            self.with_help(help())
        } else {
            self
        }
    }
}

/// Recognize strong statement starts only; do not treat arbitrary
/// identifiers as restart points inside malformed expressions.
fn recovery_statement_start(tokens: &[Token], index: usize) -> bool {
    let Some(Token {
        kind: TokenKind::Identifier(name),
        ..
    }) = tokens.get(index)
    else {
        return false;
    };
    match name.as_str() {
        "bind" | "var" | "funcra" | "pure" | "import" | "pub" | "record" | "variant" => true,
        "print" | "println" | "write" | "eprint" | "ewrite" | "assert" => tokens
            .get(index + 1)
            .is_some_and(|token| token.kind == TokenKind::LeftParen),
        "if" | "while" | "repeat" | "match" | "let" | "return" | "break" | "continue" => true,
        _ => tokens.get(index + 1).is_some_and(|token| {
            assignment_operator(&token.kind).is_some() || token.kind == TokenKind::LeftParen
        }),
    }
}

/// Locate the next independent statement after a syntax error. Braces
/// protect nested statements from being diagnosed as top-level code;
/// semicolons at file scope also recover missing ')' or ']' closers.
/// The scan starts at the failed statement (not the error) to recover
/// delimiter depth and never returns a cursor before the failed item.
fn recovery_boundary(
    tokens: &[Token],
    start: usize,
    cursor: usize,
    missing_semicolon: bool,
) -> usize {
    let mut braces = 0usize;
    let mut parens = 0usize;
    let mut brackets = 0usize;
    let mut index = start;
    while let Some(token) = tokens.get(index) {
        if token.kind == TokenKind::Eof {
            return tokens.len();
        }
        if index > start
            && index >= cursor
            && braces == 0
            && parens == 0
            && brackets == 0
            && (missing_semicolon || index == cursor)
            && recovery_statement_start(tokens, index)
        {
            return index;
        }
        match &token.kind {
            TokenKind::LeftBrace => braces += 1,
            TokenKind::RightBrace => {
                braces = braces.saturating_sub(1);
                if index >= cursor && braces == 0 {
                    let continuation = tokens.get(index + 1).is_some_and(|next| {
                        matches!(&next.kind, TokenKind::Identifier(name)
                            if name == "else" || name == "elif")
                    });
                    if !continuation {
                        let trailing_semicolon = tokens
                            .get(index + 1)
                            .is_some_and(|next| next.kind == TokenKind::Semicolon);
                        return index + 1 + usize::from(trailing_semicolon);
                    }
                }
            }
            TokenKind::LeftParen => parens += 1,
            TokenKind::RightParen => parens = parens.saturating_sub(1),
            TokenKind::LeftBracket => brackets += 1,
            TokenKind::RightBracket => brackets = brackets.saturating_sub(1),
            TokenKind::Semicolon if index >= cursor && braces == 0 => {
                return index + 1;
            }
            _ => {}
        }
        index += 1;
    }
    tokens.len()
}

struct Parser<'a> {
    tokens: &'a [Token],
    cursor: usize,
    pending: Option<TypeCloseTail>,
    type_end: usize,
    builtin_variants: BTreeMap<String, crate::ast::VariantDeclaration>,
    type_parameters: Vec<(GenericParameter, SourceType)>,
    last_delimiter_match: Option<(usize, Option<usize>)>,
}

// A physical >-family token can leave at most two more '>' bytes followed
// by '='. Keep only the current virtual token and the count still behind it.
struct TypeCloseTail {
    token: Token,
    more_closers: u8,
    assignment: bool,
}

impl TypeCloseTail {
    fn new(start: usize, closers: u8, assignment: bool) -> Option<Self> {
        let (kind, more_closers, assignment) = if closers != 0 {
            (TokenKind::Greater, closers - 1, assignment)
        } else if assignment {
            (TokenKind::Equal, 0, false)
        } else {
            return None;
        };
        Some(Self {
            token: Token {
                kind,
                span: Span::new(start, start + 1),
            },
            more_closers,
            assignment,
        })
    }

    fn advance(&mut self) -> bool {
        if self.more_closers != 0 {
            self.more_closers -= 1;
        } else if self.assignment {
            self.token.kind = TokenKind::Equal;
            self.assignment = false;
        } else {
            return false;
        }
        self.token.span = Span::new(self.token.span.end, self.token.span.end + 1);
        true
    }
}

/// The grammar is shared across all these sites. Reporting each site
/// explicitly keeps the diagnostic accurate and avoids rewriting the
/// misspelled type name as a side effect of rewording an error.
#[derive(Clone, Copy)]
enum TypeSite {
    Binding,
    Parameter,
    Result,
    RecordField,
    VariantPayload,
    VariantConstructor,
    CompositeMember,
    CallArgument,
}

impl TypeSite {
    fn description(self) -> &'static str {
        match self {
            Self::Binding => "binding type",
            Self::Parameter => "parameter type",
            Self::Result => "result type",
            Self::RecordField => "record field type",
            Self::VariantPayload => "variant payload type",
            Self::VariantConstructor => "variant constructor type",
            Self::CompositeMember => "composite member type",
            Self::CallArgument => "call type argument",
        }
    }

    fn permits_unit(self) -> bool {
        matches!(self, Self::Result)
    }

    fn diagnostic_kind(self) -> DiagnosticKind {
        if matches!(self, Self::Binding) {
            DiagnosticKind::UnexpectedToken
        } else {
            DiagnosticKind::FunctionDefinition
        }
    }

    fn suggestion(self) -> &'static str {
        match self {
            Self::Result => "use a result type such as integer, string, list<integer>, or unit",
            Self::Parameter => "use a non-unit parameter type such as integer, string, or list<integer>",
            Self::CallArgument => "supply a concrete type such as integer, decimal, or tuple<integer, string>",
            Self::VariantConstructor => "use option<type> or result<value_type, error_type> with non-unit payloads",
            _ => "use a value type such as integer, decimal, tuple<integer, string>, or list<integer>",
        }
    }
}

struct FunctionSignature {
    name: String,
    name_span: Span,
    parameters: Vec<Parameter>,
    result: SourceType,
    result_span: Span,
    pure: bool,
}

impl<'a> Parser<'a> {
    fn new(tokens: &'a [Token]) -> Self {
        Self {
            tokens,
            cursor: 0,
            pending: None,
            type_end: 0,
            builtin_variants: BTreeMap::new(),
            type_parameters: Vec::new(),
            last_delimiter_match: None,
        }
    }

    fn current(&self) -> Option<&Token> {
        self.pending
            .as_ref()
            .map(|tail| &tail.token)
            .or_else(|| self.tokens.get(self.cursor))
    }

    fn advance(&mut self) {
        if let Some(tail) = &mut self.pending {
            if !tail.advance() {
                self.pending = None;
            }
        } else {
            self.cursor += 1;
        }
    }

    fn type_close(&mut self) -> Result<Span, ParseError> {
        let token = self
            .current()
            .ok_or_else(|| self.expected("'>' after a type"))?;
        let (closers, assignment) = match token.kind {
            TokenKind::Greater => (0, false),
            TokenKind::ShiftRight => (1, false),
            TokenKind::UnsignedRight => (2, false),
            TokenKind::GreaterEqual => (0, true),
            TokenKind::RightEqual => (1, true),
            TokenKind::UnsignedEqual => (2, true),
            _ => return Err(self.expected("'>' after a type")),
        };
        let start = token.span.start;
        self.advance();
        if let Some(tail) = TypeCloseTail::new(start + 1, closers, assignment) {
            // Only a physical token has a tail. For a virtual '>', advance()
            // already moved within the existing tail and no replacement occurs.
            debug_assert!(self.pending.is_none());
            self.pending = Some(tail);
        }
        self.type_end = start + 1;
        Ok(Span::new(start, self.type_end))
    }

    // Type-closing tokens can be split from >> or >=. Preserve that logic
    // and attach the opening '<' only if the existing closer rejects input.
    fn close_type_context(
        &mut self,
        opening: Span,
        context: &'static str,
    ) -> Result<Span, ParseError> {
        self.type_close().map_err(|mut error| {
            error.0.related.push(crate::diagnostics::RelatedDiagnostic {
                span: opening,
                message: format!("this opens {context}"),
            });
            error.with_syntax_context(|| format!("close {context} with '>'"))
        })
    }

    fn expected(&self, expected: &str) -> ParseError {
        let (found, span) = self.current().map_or_else(
            || {
                let end = self.tokens.last().map_or(0, |token| token.span.end);
                ("<eof>".to_string(), Span::new(end, end))
            },
            |token| (token.kind.diagnostic_preview(), token.span),
        );
        ParseError::new(
            DiagnosticKind::UnexpectedToken,
            span,
            format!("expected {expected}, found {found}"),
        )
        .with_help(GENERIC_SYNTAX_HELP)
    }

    fn punctuation(&mut self, kind: TokenKind, label: &str) -> Result<Span, ParseError> {
        if let Some(token) = self.current() {
            if token.kind == kind {
                let span = token.span;
                self.advance();
                return Ok(span);
            }
        }
        let error = self.expected(label);
        let misplaced_separator = kind == TokenKind::Semicolon
            && self.current().is_some_and(|token| {
                matches!(
                    token.kind,
                    TokenKind::RightParen | TokenKind::RightBracket | TokenKind::Comma
                )
            });
        let mismatched_closer = matches!(
            kind,
            TokenKind::RightParen | TokenKind::RightBracket | TokenKind::RightBrace
        ) && self.current().is_some_and(|token| {
            matches!(
                token.kind,
                TokenKind::RightParen | TokenKind::RightBracket | TokenKind::RightBrace
            )
        });
        if misplaced_separator {
            return Err(error.with_help(
                "check for an extra delimiter or separator before ending the statement",
            ));
        }
        if mismatched_closer {
            return Err(error.with_help(MISMATCHED_DELIMITER_HELP));
        }
        let help = match kind {
            TokenKind::Semicolon => Some("insert ';' at the end of the statement"),
            TokenKind::RightParen => Some("close the argument list or grouped expression with ')'"),
            TokenKind::RightBracket => Some("close the array or index expression with ']'"),
            TokenKind::RightBrace => Some("close the block or declaration with '}'"),
            _ => None,
        };
        Err(match help {
            Some(help) => error.with_help(help),
            None => error,
        })
    }

    fn program(mut self) -> Result<Program, ParseError> {
        let mut statements = self.statement_list(0, false)?;
        // Monomorphized built-in variants share the exact same checked
        // construction, matching, and value paths as user-defined variants.
        // Their names contain '<' and cannot collide with source identifiers.
        let mut generated: Vec<_> = self
            .builtin_variants
            .into_values()
            .map(|declaration| Statement::Variant(Box::new(declaration)))
            .collect();
        generated.append(&mut statements);
        Ok(Program {
            statements: generated,
        })
    }

    // Only compact container state survives recursive block parsing. Leaf
    // declarations/output have larger temporaries and finish in a separate call.
    fn statement_list(
        &mut self,
        depth: usize,
        in_block: bool,
    ) -> Result<Vec<Statement>, ParseError> {
        let mut statements = Vec::new();
        while let Some(token) = self.current() {
            if self.keyword_then_identifier("variant") {
                self.variant_into(&mut statements, in_block)?;
                continue;
            }
            if self.match_start() {
                self.match_into(&mut statements, depth)?;
                continue;
            }
            if self.keyword_then_identifier("record") {
                self.record_into(&mut statements, in_block)?;
                continue;
            }
            if self.module_start() {
                self.module_into(&mut statements, in_block)?;
                continue;
            }
            match &token.kind {
                TokenKind::Eof => {
                    if in_block {
                        return Err(self.expected("'}'").with_help(CLOSE_STATEMENT_BLOCK_HELP));
                    }
                    if self.cursor + 1 != self.tokens.len() {
                        return Err(self.expected("the end of the token stream"));
                    }
                    break;
                }
                TokenKind::RightBrace if in_block => break,
                _ if self.container_start() => {
                    statements.push(self.container_statement(depth, in_block)?)
                }
                _ => self.leaf_statements(in_block, &mut statements, false)?,
            }
        }
        if in_block && self.current().is_none() {
            return Err(self.expected("'}'").with_help(CLOSE_STATEMENT_BLOCK_HELP));
        }
        Ok(statements)
    }

    /// Parse exactly one statement or declaration, including its entire
    /// nested body. Use the exact existing declaration and statement parsers during recovery.
    fn diagnostic_statement_into(
        &mut self,
        depth: usize,
        in_block: bool,
        statements: &mut Vec<Statement>,
    ) -> Result<bool, ParseError> {
        let Some(token) = self.current() else {
            return Ok(false);
        };
        if self.keyword_then_identifier("variant") {
            self.variant_into(statements, in_block)?;
        } else if self.match_start() {
            self.match_into(statements, depth)?;
        } else if self.keyword_then_identifier("record") {
            self.record_into(statements, in_block)?;
        } else if self.module_start() {
            self.module_into(statements, in_block)?;
        } else {
            match &token.kind {
                TokenKind::Eof => {
                    if in_block {
                        return Err(self.expected("'}'").with_help(CLOSE_STATEMENT_BLOCK_HELP));
                    }
                    if self.cursor + 1 != self.tokens.len() {
                        return Err(self.expected("the end of the token stream"));
                    }
                    return Ok(false);
                }
                TokenKind::RightBrace if in_block => return Ok(false),
                _ if self.container_start() => {
                    statements.push(self.container_statement(depth, in_block)?);
                }
                _ => self.leaf_statements(in_block, statements, true)?,
            }
        }
        Ok(true)
    }

    fn diagnose_program(mut self) -> SyntaxDiagnostics {
        let mut diagnostics = Vec::new();
        let mut statements = Vec::new();
        loop {
            let start = self.cursor;
            match self.diagnostic_statement_into(0, false, &mut statements) {
                Ok(false) => {
                    return SyntaxDiagnostics {
                        diagnostics,
                        complete: true,
                    }
                }
                Ok(true) => {
                    // Syntax diagnostics do not need to keep the recovered AST.
                    statements.clear();
                }
                Err(error) => {
                    let missing_semicolon = error.0.message.starts_with("expected ';'");
                    diagnostics.push(*error.0);
                    self.cursor =
                        recovery_boundary(self.tokens, start, self.cursor, missing_semicolon);
                    // Type-close fragments and generic scope can have been
                    // left behind by a failure inside a declaration.
                    self.pending.clear();
                    self.type_end = 0;
                    self.type_parameters.clear();
                    // Keep concrete variants from earlier valid statements:
                    // the global 4096-type limit still applies. Only discard
                    // entries first generated inside the failed statement.
                    let failed_start = self.tokens.get(start).map_or(0, |token| token.span.start);
                    self.builtin_variants
                        .retain(|_, variant| variant.span.start < failed_start);
                    statements.clear();
                    if diagnostics.len() == MAX_SYNTAX_DIAGNOSTICS {
                        let complete = self.cursor >= self.tokens.len()
                            || (self.cursor + 1 == self.tokens.len() && self.at(&TokenKind::Eof));
                        return SyntaxDiagnostics {
                            diagnostics,
                            complete,
                        };
                    }
                }
            }
        }
    }

    fn container_start(&self) -> bool {
        match self.current().map(|token| &token.kind) {
            Some(TokenKind::LeftBrace) => true,
            Some(TokenKind::Identifier(name)) => match name.as_str() {
                "funcra" | "pure" | "if" | "while" => true,
                "repeat" => !self.repeat_is_assignment(),
                _ => false,
            },
            _ => false,
        }
    }

    // The contextual name `repeat` is also a valid assignment target. A
    // bracket may instead be the first primary of a loop's count expression;
    // only a complete indexed target followed by an assignment owns it.
    fn repeat_is_assignment(&self) -> bool {
        let Some(first) = self.tokens.get(self.cursor + 1) else {
            return false;
        };
        if first.kind != TokenKind::LeftBracket {
            return assignment_operator(&first.kind).is_some();
        }

        let mut nesting = 1;
        let mut following = self.tokens[self.cursor + 2..].iter();
        while let Some(token) = following.next() {
            match token.kind {
                TokenKind::LeftBracket => nesting += 1,
                TokenKind::RightBracket => {
                    nesting -= 1;
                    if nesting == 0 {
                        return following
                            .next()
                            .is_some_and(|next| assignment_operator(&next.kind).is_some());
                    }
                }
                // An index is one expression, never a statement list.
                TokenKind::Semicolon | TokenKind::Eof => break,
                _ => {}
            }
        }
        false
    }

    fn module_start(&self) -> bool {
        (self.keyword("import") || self.keyword("pub"))
            // An explicit type argument list is call syntax, even when the
            // callable's name also serves as a contextual module keyword.
            && !self.explicit_type_arguments_at(self.cursor + 1)
            && !self.tokens.get(self.cursor + 1).is_some_and(|token| {
                matches!(token.kind, TokenKind::LeftParen | TokenKind::Dot)
                    || token.kind == TokenKind::LeftBracket
                    || assignment_operator(&token.kind).is_some()
            })
    }

    fn module_statement(&mut self, in_block: bool) -> Result<Statement, ParseError> {
        let start = self.current().unwrap().span;
        if in_block {
            return Err(ParseError::new(
                DiagnosticKind::ModuleSyntax,
                start,
                "imports and public declarations are allowed only at file scope",
            )
            .with_help("move this declaration outside the block"));
        }
        let import = self.keyword("import");
        self.advance();
        if import {
            let (path, path_span) = match self.current() {
                Some(Token {
                    kind: TokenKind::String(path),
                    span,
                }) => (path.clone(), *span),
                _ => {
                    return Err(ParseError::new(
                        DiagnosticKind::ModuleSyntax,
                        start,
                        "import requires a source path string and an explicit alias",
                    )
                    .with_help("use import \"library.srp\" as library;"))
                }
            };
            self.advance();
            if !self.keyword("as") {
                return Err(ParseError::new(
                    DiagnosticKind::ModuleSyntax,
                    path_span,
                    "import requires an explicit as alias",
                )
                .with_help("use import \"library.srp\" as library;"));
            }
            self.advance();
            let (alias, alias_span) = self.identifier()?;
            let end = self.punctuation(TokenKind::Semicolon, "';'")?.end;
            Ok(Statement::Import {
                path,
                path_span,
                alias,
                alias_span,
                span: Span::new(start.start, end),
            })
        } else {
            let declaration = if self.keyword("funcra") || self.keyword("pure") {
                Statement::Function(Box::new(self.function()?))
            } else if self.keyword_then_identifier("variant") {
                Statement::Variant(Box::new(self.variant_declaration()?))
            } else if self.keyword_then_identifier("record") {
                Statement::Record(Box::new(self.record()?))
            } else if self.keyword("bind") {
                self.declaration()?
            } else {
                return Err(ParseError::new(
                    DiagnosticKind::ModuleSyntax,
                    start,
                    "pub requires a funcra, record, variant or immutable scalar bind declaration",
                )
                .with_help("export a function or write pub bind name = scalar_literal;"));
            };
            let end = declaration.span().end;
            Ok(Statement::Export {
                declaration: Box::new(declaration),
                span: Span::new(start.start, end),
            })
        }
    }

    // Keep an extra Statement-sized temporary out of every recursive block frame.
    fn module_into(
        &mut self,
        statements: &mut Vec<Statement>,
        in_block: bool,
    ) -> Result<(), ParseError> {
        statements.push(self.module_statement(in_block)?);
        Ok(())
    }

    fn keyword_then_identifier(&self, word: &str) -> bool {
        self.keyword(word)
            && self
                .tokens
                .get(self.cursor + 1)
                .is_some_and(|token| matches!(token.kind, TokenKind::Identifier(_)))
    }

    #[inline(never)]
    fn record_into(
        &mut self,
        statements: &mut Vec<Statement>,
        in_block: bool,
    ) -> Result<(), ParseError> {
        if in_block {
            return Err(ParseError::new(
                DiagnosticKind::RecordDefinition,
                self.current().unwrap().span,
                "record declarations are allowed only at file scope",
            ));
        }
        statements.push(Statement::Record(Box::new(self.record()?)));
        Ok(())
    }

    fn record(&mut self) -> Result<crate::ast::RecordDeclaration, ParseError> {
        let start = self.current().unwrap().span.start;
        self.advance();
        let (name, name_span) = self.identifier()?;
        let fields_open = self.punctuation(TokenKind::LeftBrace, "'{' after the record name")?;
        let mut fields = Vec::new();
        while !self.record_fields_end() {
            let (field, field_span) = self.identifier()?;
            self.record_width(fields.len(), field_span)?;
            self.punctuation(TokenKind::Colon, "':' after the field name")?;
            let start = self
                .current()
                .ok_or_else(|| self.expected("a field type"))?
                .span
                .start;
            let kind = self.value_type(TypeSite::RecordField)?;
            fields.push((
                field,
                field_span,
                crate::ast::TypeAnnotation {
                    kind,
                    span: Span::new(start, self.type_end),
                },
            ));
            if !self.at(&TokenKind::Comma) {
                break;
            }
            self.advance();
        }
        let end = self
            .close_delimiter(
                TokenKind::RightBrace,
                "'}'",
                fields_open,
                "the record declaration",
            )?
            .end;
        Ok(crate::ast::RecordDeclaration {
            name,
            name_span,
            fields,
            span: Span::new(start, end),
        })
    }

    // At a field boundary, EOF or a different closing delimiter refers
    // to the record braces, not to a missing identifier after a comma.
    fn record_fields_end(&self) -> bool {
        matches!(
            self.current().map(|token| &token.kind),
            None | Some(
                TokenKind::Eof
                    | TokenKind::RightBrace
                    | TokenKind::RightParen
                    | TokenKind::RightBracket
            )
        )
    }

    fn record_width(&self, count: usize, span: Span) -> Result<(), ParseError> {
        if count >= crate::types::MAX_RECORD_FIELDS {
            return Err(ParseError::new(
                DiagnosticKind::RecordField,
                span,
                "records support at most 32 fields",
            ));
        }
        Ok(())
    }

    fn record_literal_start(&self) -> bool {
        if !self.keyword_then_identifier("new") {
            return false;
        }
        let after_name = self.cursor + 2;
        let after_type = if self
            .tokens
            .get(after_name)
            .is_some_and(|t| t.kind == TokenKind::Dot)
        {
            after_name + 2
        } else {
            after_name
        };
        self.tokens
            .get(after_type)
            .is_some_and(|t| t.kind == TokenKind::LeftBrace)
    }

    #[inline(never)]
    fn record_literal(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
    ) -> Result<usize, ParseError> {
        let opening = self.current().unwrap().span;
        self.expression_depth(depth, opening)?;
        self.advance();
        let (name, name_span) = self.qualified_identifier()?;
        let fields_open = self.punctuation(TokenKind::LeftBrace, "'{' after the record name")?;
        let mut fields = Vec::new();
        while !self.record_fields_end() {
            let label = self.identifier()?;
            self.record_width(fields.len(), label.1)?;
            self.punctuation(TokenKind::Colon, "':' after the field name")?;
            let expression = self.logical_or(nodes, depth + 1)?;
            fields.push(CallArgument {
                label: Some(label),
                expression,
            });
            if !self.at(&TokenKind::Comma) {
                break;
            }
            self.advance();
        }
        let end = self
            .close_delimiter(
                TokenKind::RightBrace,
                "'}'",
                fields_open,
                "the record literal",
            )?
            .end;
        Ok(push(
            nodes,
            ExpressionKind::Record {
                name,
                name_span,
                fields,
            },
            Span::new(opening.start, end),
        ))
    }

    fn qualified_identifier(&mut self) -> Result<(String, Span), ParseError> {
        let (mut name, mut span) = self.identifier()?;
        if self.at(&TokenKind::Dot) {
            self.advance();
            let (member, member_span) = self.identifier()?;
            name.push('.');
            name.push_str(&member);
            span.end = member_span.end;
        }
        Ok((name, span))
    }

    // Qualified names add owned text only on this leaf path, not on each nested
    // grouping/call frame in atom.
    fn explicit_type_arguments_at(&self, cursor: usize) -> bool {
        matches!(self.tokens.get(cursor..cursor.saturating_add(3)), Some([first, second, third])
            if first.kind == TokenKind::Colon && second.kind == TokenKind::Colon
                && third.kind == TokenKind::Less)
    }

    // A single colon after the first name is a collection tag. The '::<'
    // sequence belongs to a generic call used as the first element instead.
    fn collection_tag_at(&self, name_cursor: usize) -> bool {
        let colon = name_cursor + 1;
        self.tokens
            .get(colon)
            .is_some_and(|token| token.kind == TokenKind::Colon)
            && !self.explicit_type_arguments_at(colon)
    }

    fn qualified_atom(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
    ) -> Result<usize, ParseError> {
        if self
            .tokens
            .get(self.cursor + 3)
            .is_some_and(|t| t.kind == TokenKind::LeftParen)
            || self.explicit_type_arguments_at(self.cursor + 3)
        {
            self.call_expression(nodes, depth)
        } else {
            let (name, span) = self.qualified_identifier()?;
            Ok(push(nodes, ExpressionKind::Name(name), span))
        }
    }

    /// Collapse a consecutive brace-only chain into one physical parse frame.
    ///
    /// Every intermediate block contains exactly one child block and no
    /// sibling statements. Their AST and byte spans remain identical to the
    /// ordinary recursive parser, but 64 nested braces do not retain 64
    /// statement-list frames while parsing a deeply nested expression.
    ///
    /// A preflight of matching braces is required: if a parent has further
    /// statements after the child block, fall back to the general parser.
    #[inline(never)]
    fn compact_block_chain(&mut self, depth: usize) -> Result<Option<Statement>, ParseError> {
        if !self.pending.is_none() {
            return Ok(None);
        }
        let start = self.cursor;
        let mut count = 0usize;
        while matches!(
            self.tokens.get(start + count).map(|t| &t.kind),
            Some(TokenKind::LeftBrace)
        ) {
            count += 1;
            // Stop before bounds that would violate the normal depth limit.
            if count > MAX_BLOCK_DEPTH {
                break;
            }
        }
        if count < 2 {
            return Ok(None);
        }
        // Every brace in this consecutive run immediately begins a block.
        // Thus excessive depth is the first error, independent of the body.
        if depth + count > MAX_BLOCK_DEPTH {
            let opening = self.tokens[start + MAX_BLOCK_DEPTH - depth].span;
            return Err(Self::block_nesting_error(opening));
        }
        let Some(inner_close) = self.match_compact_inner_brace(start + count - 1) else {
            return Ok(None);
        };
        // A string with an unmatched parent block is still handled by the
        // standard parser; optimization does not change syntax diagnostics.
        if (1..count).any(|offset| {
            !matches!(
                self.tokens.get(inner_close + offset).map(|t| &t.kind),
                Some(TokenKind::RightBrace)
            )
        }) {
            return Ok(None);
        }
        self.cursor += count;
        let mut body = self.statement_list(depth + count, true)?;
        for offset in (0..count).rev() {
            let end = self.punctuation(TokenKind::RightBrace, "'}'")?.end;
            let span = Span::new(self.tokens[start + offset].span.start, end);
            let node = Statement::Block {
                statements: body,
                span,
            };
            body = vec![node];
        }
        Ok(body.pop())
    }

    fn match_compact_inner_brace(&mut self, opening: usize) -> Option<usize> {
        // When a consecutive opening run has a sibling after its deepest
        // child, fallback visits shorter suffixes of the same run. Those
        // suffixes have the same inner opener. Keep only its last match (or
        // failed match) rather than scanning a large body once per parent.
        if let Some((cached_opening, closing)) = self.last_delimiter_match {
            if cached_opening == opening {
                return closing;
            }
        }
        let mut balance = 1;
        let mut closing = None;
        for (offset, token) in self.tokens[opening + 1..].iter().enumerate() {
            match token.kind {
                TokenKind::LeftBrace => balance += 1,
                TokenKind::RightBrace => {
                    balance -= 1;
                    if balance == 0 {
                        closing = Some(opening + 1 + offset);
                        break;
                    }
                }
                TokenKind::Eof => break,
                _ => {}
            }
        }
        self.last_delimiter_match = Some((opening, closing));
        closing
    }

    fn container_statement(
        &mut self,
        depth: usize,
        in_block: bool,
    ) -> Result<Statement, ParseError> {
        if let Some(compact) = self.compact_block_chain(depth)? {
            return Ok(compact);
        }
        match &self.current().expect("container start").kind {
            TokenKind::LeftBrace => {
                let (statements, span) = self.block(depth)?;
                Ok(Statement::Block { statements, span })
            }
            TokenKind::Identifier(name) if name == "funcra" || name == "pure" => {
                if in_block {
                    return Err(ParseError::new(
                        DiagnosticKind::FunctionUnsupported,
                        self.current().unwrap().span,
                        "nested function declarations are not supported",
                    ));
                }
                Ok(Statement::Function(Box::new(self.function()?)))
            }
            TokenKind::Identifier(name) if name == "if" => self.conditional(depth),
            TokenKind::Identifier(name) if name == "repeat" => self.repeat_loop(depth),
            TokenKind::Identifier(name) if name == "while" => self.while_loop(depth),
            _ => unreachable!("checked container start"),
        }
    }

    fn repeat_loop(&mut self, depth: usize) -> Result<Statement, ParseError> {
        let start = self.current().unwrap().span.start;
        self.advance();
        let mut nodes = Vec::new();
        let root = self.logical_or(&mut nodes, 0)?;
        if !self.keyword("as") {
            return Err(self
                .expected("as followed by an index name")
                .with_help("use repeat count as index { statements }"));
        }
        self.advance();
        let (index, index_span) = match self.current() {
            Some(Token {
                kind: TokenKind::Identifier(name),
                span,
            }) => (name.clone(), *span),
            _ => {
                return Err(self
                    .expected("an immutable repeat index name")
                    .with_help("use repeat count as index { statements }"))
            }
        };
        self.advance();
        if !matches!(self.current().map(|t| &t.kind), Some(TokenKind::LeftBrace)) {
            return Err(self.expected("'{'").with_help(
                "enclose the repeat body in braces: repeat count as index { statements }",
            ));
        }
        let (body, body_span) = self.block(depth)?;
        Ok(Statement::Repeat {
            count: Expression { nodes, root },
            index,
            index_span,
            statements: body,
            span: Span::new(start, body_span.end),
        })
    }

    fn while_loop(&mut self, depth: usize) -> Result<Statement, ParseError> {
        let start = self.current().unwrap().span.start;
        self.advance();
        let mut nodes = Vec::new();
        let root = self.logical_or(&mut nodes, 0).map_err(|error| {
            error.with_syntax_context(|| "use while boolean_condition { statements }")
        })?;
        if !matches!(self.current().map(|t| &t.kind), Some(TokenKind::LeftBrace)) {
            return Err(self
                .expected("'{'")
                .with_help("enclose the while body in braces: while condition { statements }"));
        }
        let (body, span) = self.block(depth)?;
        Ok(Statement::While {
            condition: Expression { nodes, root },
            statements: body,
            span: Span::new(start, span.end),
        })
    }

    fn leaf_statements(
        &mut self,
        in_block: bool,
        statements: &mut Vec<Statement>,
        single_leaf: bool,
    ) -> Result<(), ParseError> {
        let initial_len = statements.len();
        while let Some(token) = self.current() {
            if single_leaf && statements.len() != initial_len {
                break;
            }
            if self.container_start()
                || self.module_start()
                || self.match_start()
                || self.keyword_then_identifier("record")
                || self.keyword_then_identifier("variant")
            {
                break;
            }
            match &token.kind {
                TokenKind::Eof => {
                    if in_block {
                        return Err(self.expected("'}'").with_help(CLOSE_STATEMENT_BLOCK_HELP));
                    }
                    if self.cursor + 1 != self.tokens.len() {
                        return Err(self.expected("the end of the token stream"));
                    }
                    break;
                }
                TokenKind::RightBrace if in_block => break,
                TokenKind::LeftParen => statements.push(self.grouped_call_statement()?),
                TokenKind::Identifier(name) if name == "return" => {
                    let start = token.span.start;
                    self.advance();
                    let value = if self.at(&TokenKind::Semicolon) {
                        None
                    } else {
                        Some(self.expression()?)
                    };
                    let end = self.punctuation(TokenKind::Semicolon, "';'")?.end;
                    statements.push(Statement::Return {
                        value,
                        span: Span::new(start, end),
                    });
                }
                TokenKind::Identifier(name) if name == "break" || name == "continue" => {
                    let start = token.span.start;
                    let is_break = name == "break";
                    self.advance();
                    let end = self.punctuation(TokenKind::Semicolon, "';'")?.end;
                    let span = Span::new(start, end);
                    statements.push(if is_break {
                        Statement::Break { span }
                    } else {
                        Statement::Continue { span }
                    });
                }
                TokenKind::Identifier(name)
                    if matches!(
                        name.as_str(),
                        "print" | "println" | "write" | "eprint" | "ewrite"
                    ) =>
                {
                    statements.push(self.output_statement()?);
                }
                TokenKind::Identifier(name) if name == "assert" => {
                    statements.push(self.assertion()?);
                }
                TokenKind::Identifier(name) if name == "let" => {
                    let modifier = self.tokens.get(self.cursor + 1).filter(
                        |next| matches!(&next.kind, TokenKind::Identifier(name) if name == "mut"),
                    );
                    let (span, old, replacement) = if let Some(modifier) = modifier {
                        (
                            Span::new(token.span.start, modifier.span.end),
                            "let mut",
                            "var",
                        )
                    } else {
                        (token.span, "let", "bind")
                    };
                    return Err(ParseError::new(
                        DiagnosticKind::UnknownStatement,
                        span,
                        format!("legacy declaration {old:?} is not supported"),
                    )
                    .with_help(format!(
                        "replace {old:?} with {replacement:?}: {replacement} name = expression;"
                    )));
                }
                TokenKind::Identifier(name) if name == "bind" || name == "var" => {
                    statements.push(self.declaration()?);
                }
                TokenKind::Identifier(name) => {
                    if let Some(arrow) = self
                        .tokens
                        .get(self.cursor + 1)
                        .filter(|t| t.kind == TokenKind::Arrow)
                    {
                        return Err(ParseError::new(
                            DiagnosticKind::ImmutableAssignment,
                            arrow.span,
                            "record fields are immutable",
                        )
                        .with_help(
                            "construct a replacement record and assign it to the var binding",
                        ));
                    }
                    if self
                        .tokens
                        .get(self.cursor + 1)
                        .is_some_and(|t| t.kind == TokenKind::Dot)
                        && self
                            .tokens
                            .get(self.cursor + 3)
                            .is_some_and(|t| assignment_operator(&t.kind).is_some())
                    {
                        let (_, span) = self.qualified_identifier()?;
                        return Err(ParseError::new(
                            DiagnosticKind::ModuleSyntax,
                            span,
                            "imported module members are not assignment targets",
                        )
                        .with_help(
                            "read the exported value, or copy it into a local var before assigning",
                        ));
                    }
                    if self
                        .tokens
                        .get(self.cursor + 1)
                        .is_some_and(|t| matches!(t.kind, TokenKind::LeftParen | TokenKind::Dot))
                        || self.explicit_type_arguments_at(self.cursor + 1)
                    {
                        let start = token.span.start;
                        let expression = self.expression()?;
                        if !matches!(
                            expression.nodes[expression.root].kind,
                            ExpressionKind::UserCall { .. }
                        ) {
                            let span = expression.nodes[expression.root].span;
                            return Err(ParseError::new(
                                DiagnosticKind::UnexpectedToken,
                                span,
                                "expected a standalone function call, found a value expression",
                            )
                            .with_help(
                                "remove the surrounding operation or use the value in a binding",
                            ));
                        }
                        let end = self.punctuation(TokenKind::Semicolon, "';'")?.end;
                        statements.push(Statement::Call {
                            expression,
                            span: Span::new(start, end),
                        });
                        continue;
                    }

                    if self
                        .tokens
                        .get(self.cursor + 1)
                        .is_some_and(|token| token.kind == TokenKind::LeftBracket)
                    {
                        statements.push(self.assignment()?);
                        continue;
                    }
                    if self
                        .tokens
                        .get(self.cursor + 1)
                        .and_then(|token| assignment_operator(&token.kind))
                        .is_some()
                    {
                        statements.push(self.assignment()?);
                        continue;
                    }
                    return Err(ParseError::new(
                        DiagnosticKind::UnknownStatement,
                        token.span,
                        format!("unknown statement {name:?}"),
                    )
                    .with_help(
                        "use bind, var, print, write, or an assignment to a declared mutable variable",
                    ));
                }
                _ => return Err(self.expected("an output statement or binding declaration")),
            }
        }
        if in_block && self.current().is_none() {
            return Err(self.expected("'}'").with_help(CLOSE_STATEMENT_BLOCK_HELP));
        }
        Ok(())
    }

    /// Parentheses may group an entire call statement without making other
    /// expression statements legal. Canonicalize only its outer Group nodes:
    /// the resolver still receives the same direct-call root as for bare calls,
    /// including the special handling of discarded unit results.
    #[inline(never)]
    fn grouped_call_statement(&mut self) -> Result<Statement, ParseError> {
        let mut expression = self.expression()?;
        let outer = expression.nodes[expression.root].span;
        let mut root = expression.root;
        while let ExpressionKind::Group { expression: inner } = expression.nodes[root].kind {
            root = inner;
        }
        if !matches!(expression.nodes[root].kind, ExpressionKind::UserCall { .. }) {
            return Err(ParseError::new(
                DiagnosticKind::UnexpectedToken,
                outer,
                "only a function call may be a grouped statement",
            )
            .with_help("use the value in a binding, or remove the operation around the call"));
        }
        // The expression arena is in postorder, so the unwrapped groups are
        // precisely the trailing nodes. Argument groups and spans are retained.
        expression.nodes.truncate(root + 1);
        expression.root = root;
        let end = self
            .punctuation(TokenKind::Semicolon, "';' after the call statement")?
            .end;
        Ok(Statement::Call {
            expression,
            span: Span::new(outer.start, end),
        })
    }

    #[inline(never)]
    fn destructure(&mut self, start: usize, mutable: bool) -> Result<Statement, ParseError> {
        let pattern = self.binding_pattern()?;
        self.punctuation(TokenKind::Equal, "'=' after the destructuring pattern")?;
        let initializer = self.expression()?;
        let end = self
            .punctuation(TokenKind::Semicolon, "';' after destructuring")
            .map_err(|error| {
                error.with_terminator_context(|| {
                    "finish the destructuring declaration with ';'".to_owned()
                })
            })?
            .end;
        Ok(Statement::Destructure {
            pattern,
            mutable,
            initializer,
            span: Span::new(start, end),
        })
    }

    // Keep declaration temporaries out of recursive statement-list frames.
    fn declaration(&mut self) -> Result<Statement, ParseError> {
        let token = self.current().expect("declaration keyword is present");
        let TokenKind::Identifier(name) = &token.kind else {
            unreachable!()
        };
        let start = token.span.start;
        let mutable = name == "var";
        let keyword = if mutable { "var" } else { "bind" };
        self.advance();
        if self.pattern_group_kind().is_some() {
            return self.destructure(start, mutable);
        }
        if self.keyword("mut")
            && matches!(
                self.tokens.get(self.cursor + 1).map(|token| &token.kind),
                Some(TokenKind::Identifier(_))
            )
        {
            return Err(self
                .expected("a binding name followed by '='")
                .with_help("use var name = expression; for mutation; remove mut"));
        }
        let (name, name_span) = match self.current() {
            Some(Token {
                kind: TokenKind::Identifier(name),
                span,
            }) => (name.clone(), *span),
            _ => {
                return Err(self
                    .expected("a binding name")
                    .with_help(format!("use {keyword} name = expression;")))
            }
        };
        self.advance();
        let annotation = if self.at(&TokenKind::Colon) {
            self.advance();
            let span = self
                .current()
                .map_or_else(Span::default, |token| token.span);
            let kind = self.value_type(TypeSite::Binding).map_err(|mut error| {
                // Keep the legacy binding diagnostic category for errors
                // in a nested type as well as in the outer annotation.
                if error.0.kind == DiagnosticKind::FunctionDefinition {
                    error.0.kind = DiagnosticKind::UnexpectedToken;
                }
                error.with_syntax_context(|| format!("use {keyword} name: type = expression;"))
            })?;
            Some(crate::ast::TypeAnnotation {
                kind,
                span: Span::new(span.start, self.type_end),
            })
        } else {
            None
        };
        self.punctuation(TokenKind::Equal, "'='").map_err(|error|
            error.with_help("declarations require an initializer: bind name = expression; or var name = expression;"))?;
        let mut nodes = Vec::new();
        let initializer = self.binding_initializer(&mut nodes, annotation.as_ref());
        let root = initializer.map_err(|error: ParseError| {
            error.with_syntax_context(|| {
                format!("provide an initializer after '=': {keyword} name = expression;")
            })
        })?;
        let propagate = if self.at(&TokenKind::Question) {
            let span = self.current().expect("question mark is present").span;
            self.advance();
            if mutable {
                return Err(ParseError::new(
                    DiagnosticKind::InvalidReturn,
                    span,
                    "propagation binding must use bind, not var",
                ));
            }
            Some(span)
        } else {
            None
        };
        let end = self
            .punctuation(TokenKind::Semicolon, "';'")
            .map_err(|error| {
                error.with_terminator_context(|| {
                    format!("end the {keyword} declaration: insert ';' after its initializer")
                })
            })?
            .end;
        Ok(Statement::Declaration {
            name,
            name_span,
            mutable,
            annotation,
            initializer: Expression { nodes, root },
            propagate,
            span: Span::new(start, end),
        })
    }

    #[inline(never)]
    fn binding_initializer(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        annotation: Option<&crate::ast::TypeAnnotation>,
    ) -> Result<usize, ParseError> {
        let bare_tensor = annotation.filter(|type_| {
            type_
                .kind
                .as_tensor()
                .is_some_and(|tensor| !tensor.dimensions().is_empty())
                && self.at(&TokenKind::LeftBracket)
                && !self.collection_tag_at(self.cursor + 1)
        });
        if let Some(type_) = bare_tensor {
            let opening = self.current().expect("opening tensor bracket").span;
            let elements = self.tensor_payload(nodes, 0, &type_.kind)?;
            let end = self.tokens[self.cursor - 1].span.end;
            Ok(push(
                nodes,
                ExpressionKind::Tensor {
                    kind: type_.kind.clone(),
                    elements,
                },
                Span::new(opening.start, end),
            ))
        } else {
            self.logical_or(nodes, 0)
        }
    }

    fn assignment(&mut self) -> Result<Statement, ParseError> {
        let token = self.current().expect("assignment name is present");
        let TokenKind::Identifier(name) = &token.kind else {
            unreachable!()
        };
        let name = name.clone();
        let name_span = token.span;
        self.advance();
        let index = if self.at(&TokenKind::LeftBracket) {
            let opening = self.punctuation(TokenKind::LeftBracket, "'['")?;
            let expression = self.expression()?;
            // Preserve literal provenance even after module constant folding.
            let mut literal = expression.root();
            while let ExpressionKind::Group { expression: inner } = expression.nodes()[literal].kind
            {
                literal = inner;
            }
            if !matches!(
                expression.nodes()[literal].kind,
                ExpressionKind::Integer(n) if n >= 0
            ) {
                let span = expression.nodes()[expression.root()].span;
                return Err(ParseError::new(
                    DiagnosticKind::TupleIndex,
                    span,
                    "tuple assignment index must be a nonnegative integer literal",
                )
                .with_help("use tuple[0] = value; computed indices are not supported"));
            }
            self.close_delimiter(
                TokenKind::RightBracket,
                "']' after tuple index",
                opening,
                "the tuple assignment index",
            )?;
            Some(expression)
        } else {
            None
        };
        let operator_span = self.current().ok_or_else(|| self.expected("'='"))?.span;
        let operator = self
            .current()
            .and_then(|token| assignment_operator(&token.kind))
            .ok_or_else(|| self.expected("an assignment operator"))?;
        if index.is_some() && operator != AssignmentOperator::Set {
            return Err(ParseError::new(
                DiagnosticKind::UnexpectedToken,
                operator_span,
                "indexed tuple assignment currently supports '=' only",
            )
            .with_help("use tuple[index] = expression;"));
        }
        self.advance();
        let mut nodes = Vec::new();
        let root = self.logical_or(&mut nodes, 0).map_err(|error| {
            error.with_syntax_context(|| "provide a value expression after the assignment operator")
        })?;
        let end = self
            .punctuation(TokenKind::Semicolon, "';'")
            .map_err(|error| {
                error.with_terminator_context(|| "end the assignment with ';'".to_owned())
            })?
            .end;
        Ok(Statement::Assign {
            name,
            name_span,
            index,
            operator,
            operator_span,
            value: Expression { nodes, root },
            span: Span::new(name_span.start, end),
        })
    }

    fn keyword(&self, expected: &str) -> bool {
        matches!(self.current().map(|token| &token.kind), Some(TokenKind::Identifier(name)) if name == expected)
    }

    fn at(&self, kind: &TokenKind) -> bool {
        self.current().is_some_and(|token| &token.kind == kind)
    }

    // Keep delimiter context private to the parser. Preserve the primary
    // range and any specific mismatched-delimiter repair from punctuation.
    fn close_delimiter(
        &mut self,
        kind: TokenKind,
        label: &str,
        opening: Span,
        context: &'static str,
    ) -> Result<Span, ParseError> {
        self.punctuation(kind, label)
            .map_err(|error| Self::with_delimiter_context(error, opening, context))
    }

    #[cold]
    fn with_delimiter_context(
        mut error: ParseError,
        opening: Span,
        context: &'static str,
    ) -> ParseError {
        error.0.related.push(crate::diagnostics::RelatedDiagnostic {
            span: opening,
            message: format!("this opens {context}"),
        });
        error.with_syntax_context(|| format!("close {context} with its matching delimiter"))
    }

    fn expression(&mut self) -> Result<Expression, ParseError> {
        let mut nodes = Vec::new();
        let root = self.logical_or(&mut nodes, 0)?;
        Ok(Expression { nodes, root })
    }

    fn identifier(&mut self) -> Result<(String, Span), ParseError> {
        match self.current() {
            Some(Token {
                kind: TokenKind::Identifier(name),
                span,
            }) => {
                let result = (name.clone(), *span);
                self.advance();
                Ok(result)
            }
            _ => Err(self.expected("an identifier")),
        }
    }

    fn value_type(&mut self, site: TypeSite) -> Result<SourceType, ParseError> {
        let mut remaining = MAX_SOURCE_TYPE_NODES;
        self.source_type(site, 0, &mut remaining, false)
    }

    fn source_type(
        &mut self,
        site: TypeSite,
        depth: usize,
        remaining: &mut usize,
        inside_array: bool,
    ) -> Result<SourceType, ParseError> {
        // Parentheses construct tuple values, not type annotations. Diagnose
        // this directly in every type context, including nested payloads.
        if self.at(&TokenKind::LeftParen) {
            return Err(self.expected("a type name").with_help(
                "write tuple<T, U> for a tuple type; parentheses are for tuple values",
            ));
        }
        let (name, span) = self.identifier()?;
        self.type_end = span.end;
        let inside_array = inside_array || name == "array";
        let limit = if inside_array {
            DiagnosticKind::ArrayLimit
        } else {
            DiagnosticKind::TupleLimit
        };
        *remaining = remaining
            .checked_sub(1)
            .ok_or_else(|| ParseError::new(limit, span, "type exceeds 4096 structural nodes"))?;
        if matches!(name.as_str(), "tuple" | "array" | "list" | "map" | "tensor")
            && depth >= MAX_COMPOSITE_DEPTH
        {
            return Err(ParseError::new(
                limit,
                span,
                "composite type nesting exceeds 32 levels",
            ));
        }
        if name == "tensor" {
            *remaining = remaining.checked_sub(1).ok_or_else(|| {
                ParseError::new(limit, span, "type exceeds 4096 structural nodes")
            })?;
            return self.tensor_type(span, remaining);
        }
        if name == "map" {
            let type_opening = self.punctuation(TokenKind::Less, "'<' after map")?;
            let key = self.source_type(
                TypeSite::CompositeMember,
                depth + 1,
                remaining,
                inside_array,
            )?;
            self.punctuation(TokenKind::Comma, "',' separating map key and value types")?;
            let value = self.source_type(
                TypeSite::CompositeMember,
                depth + 1,
                remaining,
                inside_array,
            )?;
            let end = self.close_type_context(type_opening, "the map type")?.end;
            return SourceType::map(key, value).ok_or_else(|| {
                ParseError::new(
                    DiagnosticKind::MapLimit,
                    Span::new(span.start, end),
                    "map keys must be integer, bigint, boolean or string, or a parameter constrained by MapKey; map values must be non-unit",
                )
            });
        }
        if name == "list" {
            let type_opening = self.punctuation(TokenKind::Less, "'<' after list")?;
            let element = self.source_type(
                TypeSite::CompositeMember,
                depth + 1,
                remaining,
                inside_array,
            )?;
            let end = self.close_type_context(type_opening, "the list type")?.end;
            return SourceType::list(element).ok_or_else(|| {
                ParseError::new(
                    DiagnosticKind::ListLimit,
                    Span::new(span.start, end),
                    "list element type exceeds the supported shape limits",
                )
            });
        }
        if name == "array" {
            let type_opening = self.punctuation(TokenKind::Less, "'<' after array")?;
            let element =
                self.source_type(TypeSite::CompositeMember, depth + 1, remaining, true)?;
            self.punctuation(TokenKind::Comma, "',' before the array length")?;
            let length = self.array_length()?;
            let end = self.close_type_context(type_opening, "the array type")?.end;
            return SourceType::array(element, length).ok_or_else(|| {
                ParseError::new(
                    DiagnosticKind::ArrayLimit,
                    Span::new(span.start, end),
                    "array type exceeds shape limits",
                )
            });
        }
        if name == "tuple" {
            let type_opening = self.punctuation(TokenKind::Less, "'<' after tuple")?;
            let mut elements = Vec::new();
            loop {
                if elements.len() >= MAX_TUPLE_ARITY {
                    return Err(ParseError::new(
                        DiagnosticKind::TupleLimit,
                        span,
                        "tuple type arity exceeds 32",
                    ));
                }
                elements.push(self.source_type(
                    TypeSite::CompositeMember,
                    depth + 1,
                    remaining,
                    inside_array,
                )?);
                if !self.at(&TokenKind::Comma) {
                    break;
                }
                self.advance();
                if self.current().is_some_and(|t| is_type_close(&t.kind)) {
                    break;
                }
            }
            let end = self.close_type_context(type_opening, "the tuple type")?.end;
            let limit = if elements.iter().any(SourceType::contains_array) {
                DiagnosticKind::ArrayLimit
            } else {
                limit
            };
            return SourceType::tuple(elements).ok_or_else(|| {
                ParseError::new(
                    limit,
                    Span::new(span.start, end),
                    "tuple type exceeds shape limits",
                )
            });
        }
        if matches!(name.as_str(), "option" | "result") && self.at(&TokenKind::Less) {
            return self.builtin_variant_type(&name, span, depth, remaining, inside_array);
        }
        if name == "variant" {
            let (name, span) = self.qualified_identifier()?;
            self.type_end = span.end;
            return Ok(SourceType::VariantRef(name.into()));
        }
        if name == "record" {
            let (name, span) = self.qualified_identifier()?;
            self.type_end = span.end;
            return Ok(SourceType::RecordRef(name.into()));
        }
        if let Some((_, parameter)) = self.type_parameters.iter().find(|(p, _)| p.name == name) {
            return Ok(parameter.clone());
        }
        if let Some(kind) = ValueType::from_name(&name)
            .filter(|kind| site.permits_unit() || *kind != ValueType::Unit)
        {
            return Ok(kind.into());
        }
        if name == "unit" {
            let guidance = if matches!(site, TypeSite::VariantPayload) {
                "omit the payload parentheses for a variant case without a value"
            } else {
                "use unit only as a function result, or choose a value type here"
            };
            return Err(ParseError::new(
                site.diagnostic_kind(),
                span,
                format!("unit is not valid as a {}", site.description()),
            )
            .with_help(guidance));
        }
        if !self.type_parameters.is_empty() && name != "funcra" && name != "pure" {
            return Err(ParseError::new(
                DiagnosticKind::GenericDefinition,
                span,
                format!("unknown type or type parameter {name:?}"),
            )
            .with_help("declare type parameters after the funcra name"));
        }
        match name.as_str() {
            "funcra" | "pure" => Err(ParseError::new(
                DiagnosticKind::FunctionUnsupported,
                span,
                "function types and first-class functions are not supported yet",
            )),
            _ => Err(ParseError::new(
                site.diagnostic_kind(),
                span,
                format!("invalid {} {name:?}", site.description()),
            )
            .with_help(site.suggestion())),
        }
    }

    /// Reify a concrete Option/Result specialization as a private nominal
    /// variant. This deliberately does not introduce user-defined generics.
    /// The regular nominal resolver assigns checked TypeIds and case layouts.
    fn builtin_variant_type(
        &mut self,
        family: &str,
        opening: Span,
        depth: usize,
        remaining: &mut usize,
        inside_array: bool,
    ) -> Result<SourceType, ParseError> {
        if depth >= MAX_COMPOSITE_DEPTH {
            return Err(ParseError::new(
                DiagnosticKind::TupleLimit,
                opening,
                "parameterized type nesting exceeds 32 levels",
            ));
        }
        let type_opening = self.punctuation(TokenKind::Less, "'<' after the type constructor")?;
        let first_start = self
            .current()
            .ok_or_else(|| self.expected("the first type argument"))?
            .span
            .start;
        let first = self.source_type(
            TypeSite::CompositeMember,
            depth + 1,
            remaining,
            inside_array,
        )?;
        let first_span = Span::new(first_start, self.type_end);
        let second = if family == "result" {
            self.punctuation(TokenKind::Comma, "',' between result type arguments")?;
            let start = self
                .current()
                .ok_or_else(|| self.expected("the second type argument"))?
                .span
                .start;
            let kind = self.source_type(
                TypeSite::CompositeMember,
                depth + 1,
                remaining,
                inside_array,
            )?;
            Some((kind, Span::new(start, self.type_end)))
        } else {
            None
        };
        let end = self
            .close_type_context(type_opening, "the option or result type")?
            .end;
        if first == ValueType::Unit
            || second
                .as_ref()
                .is_some_and(|(ty, _)| ty == &ValueType::Unit)
        {
            return Err(ParseError::new(
                DiagnosticKind::VariantDefinition,
                Span::new(opening.start, end),
                "option and result payload types cannot be unit",
            ));
        }
        if first.has_parameter() || second.as_ref().is_some_and(|(ty, _)| ty.has_parameter()) {
            let family = if family == "option" {
                crate::types::BuiltinVariant::Option
            } else {
                crate::types::BuiltinVariant::Result
            };
            return SourceType::variant_application(family, first, second.map(|(ty, _)| ty))
                .ok_or_else(|| {
                    ParseError::new(
                        DiagnosticKind::VariantDefinition,
                        Span::new(opening.start, end),
                        "option or result application exceeds type shape limits",
                    )
                });
        }
        let name = match &second {
            Some((error, _)) => format!("result<{first}, {error}>"),
            None => format!("option<{first}>"),
        };
        if name.len() > 4096 {
            return Err(ParseError::new(
                DiagnosticKind::TupleLimit,
                Span::new(opening.start, end),
                "parameterized type spelling exceeds 4096 bytes",
            ));
        }
        if !self.builtin_variants.contains_key(&name) {
            if self.builtin_variants.len() >= 4096 {
                return Err(ParseError::new(
                    DiagnosticKind::VariantDefinition,
                    opening,
                    "program exceeds 4096 concrete option/result types",
                ));
            }
            let span = Span::new(opening.start, end);
            let case = |tag: &str, payload: Option<(SourceType, Span)>| crate::ast::VariantCase {
                name: tag.to_owned(),
                span: opening,
                payload: payload.map(|(kind, span)| crate::ast::TypeAnnotation { kind, span }),
            };
            let cases = match second {
                Some(error) => vec![
                    case("Ok", Some((first, first_span))),
                    case("Err", Some(error)),
                ],
                None => vec![case("None", None), case("Some", Some((first, first_span)))],
            };
            self.builtin_variants.insert(
                name.clone(),
                crate::ast::VariantDeclaration {
                    name: name.clone(),
                    name_span: opening,
                    cases,
                    span,
                },
            );
        }
        Ok(SourceType::VariantRef(name.into()))
    }

    fn array_length(&mut self) -> Result<usize, ParseError> {
        let Some(Token {
            kind: TokenKind::Integer(digits),
            span,
        }) = self.current()
        else {
            return Err(self.array_length_error(self.current().map(|token| token.span)));
        };
        let mut span = *span;
        let mut length = digits.parse::<usize>().ok();
        self.advance();
        // The ordinary decimal lexer deliberately leaves separators unsupported.
        // Join only an immediately adjacent suffix in this type position.
        if let Some(Token {
            kind: TokenKind::Identifier(suffix),
            span: suffix_span,
        }) = self.current()
        {
            if span.end == suffix_span.start && suffix.starts_with('_') {
                span.end = suffix_span.end;
                length = length.and_then(|initial| {
                    suffix[1..].split('_').try_fold(initial, |n, group| {
                        if group.is_empty() {
                            return None;
                        }
                        group.bytes().try_fold(n, |n, digit| {
                            if !digit.is_ascii_digit() {
                                return None;
                            }
                            n.checked_mul(10)?.checked_add(usize::from(digit - b'0'))
                        })
                    })
                });
                self.advance();
            }
        }
        // A complete length followed by EOF belongs to the enclosing
        // type's missing-'>' diagnostic, not to the length diagnostic.
        if self
            .current()
            .is_some_and(|token| token.kind != TokenKind::Eof && !is_type_close(&token.kind))
        {
            return Err(self.array_length_error(Some(span)));
        }
        length
            .filter(|&n| n <= MAX_ARRAY_LENGTH)
            .ok_or_else(|| self.array_length_error(Some(span)))
    }

    fn tensor_type(
        &mut self,
        opening: Span,
        remaining: &mut usize,
    ) -> Result<SourceType, ParseError> {
        let type_opening = self.punctuation(TokenKind::Less, "'<' before tensor type")?;
        let (element, span) = self.identifier()?;
        if element != "float" {
            return Err(ParseError::new(
                DiagnosticKind::TensorShape,
                span,
                "tensor elements must have type float",
            ));
        }
        let mut shape = [0; MAX_TENSOR_RANK];
        let mut rank = 0;
        while self.at(&TokenKind::Comma) {
            self.advance();
            let span = self.current().map_or(opening, |token| token.span);
            if rank == MAX_TENSOR_RANK {
                return Err(ParseError::new(
                    DiagnosticKind::TensorShape,
                    span,
                    "tensor rank exceeds eight axes",
                ));
            }
            let axis = match self.current().map(|token| &token.kind) {
                Some(TokenKind::Integer(text)) if text.bytes().all(|b| b.is_ascii_digit()) => {
                    text.parse::<usize>().ok()
                }
                _ => None,
            }
            .filter(|&n| n <= MAX_VECTOR_LENGTH)
            .ok_or_else(|| {
                ParseError::new(
                    DiagnosticKind::TensorShape,
                    span,
                    "tensor axes require decimal literals from 0 through 65536",
                )
            })?;
            *remaining = remaining.checked_sub(1).ok_or_else(|| {
                ParseError::new(
                    DiagnosticKind::TensorShape,
                    span,
                    "type exceeds 4096 structural nodes",
                )
            })?;
            shape[rank] = axis;
            rank += 1;
            self.advance();
        }
        let end = self
            .close_type_context(type_opening, "the tensor type")?
            .end;
        SourceType::tensor(&shape[..rank]).ok_or_else(|| {
            ParseError::new(
                DiagnosticKind::TensorShape,
                Span::new(opening.start, end),
                "tensor shape exceeds 65536 cells",
            )
        })
    }

    fn array_length_error(&self, span: Option<Span>) -> ParseError {
        let mut span = span.unwrap_or_else(|| {
            let end = self.tokens.last().map_or(0, |token| token.span.end);
            Span::new(end, end)
        });
        if self.pending.is_none() {
            for token in &self.tokens[self.cursor..] {
                if is_type_close(&token.kind)
                    || matches!(
                        token.kind,
                        TokenKind::Comma
                            | TokenKind::RightBracket
                            | TokenKind::RightParen
                            | TokenKind::Semicolon
                            | TokenKind::Equal
                            | TokenKind::Eof
                    )
                {
                    break;
                }
                span.end = token.span.end;
            }
        }
        ParseError::new(
            DiagnosticKind::ArrayLimit,
            span,
            "array length must be a decimal integer literal from 0 through 4096",
        )
        .with_help("write a nonnegative base-10 length, such as array<integer, 2>")
    }

    fn generic_parameters(&mut self) -> Result<(), ParseError> {
        let opening = self.punctuation(TokenKind::Less, "'<' before type parameters")?;
        loop {
            let (name, span) = self.identifier()?;
            if self.type_parameters.len() == MAX_TYPE_PARAMETERS {
                return Err(ParseError::new(
                    DiagnosticKind::GenericLimit,
                    span,
                    "a function can declare at most 64 type parameters",
                ));
            }
            if self.type_parameters.iter().any(|(p, _)| p.name == name) {
                return Err(ParseError::new(
                    DiagnosticKind::GenericDefinition,
                    span,
                    format!("duplicate type parameter {name:?}"),
                ));
            }
            if ValueType::from_name(&name).is_some()
                || matches!(
                    name.as_str(),
                    "tuple"
                        | "array"
                        | "tensor"
                        | "list"
                        | "map"
                        | "option"
                        | "result"
                        | "record"
                        | "variant"
                        | "funcra"
                        | "pure"
                )
            {
                return Err(ParseError::new(
                    DiagnosticKind::GenericDefinition,
                    span,
                    format!("{name:?} is reserved as a type name"),
                ));
            }
            let constraint = if self.at(&TokenKind::Colon) {
                self.advance();
                let (constraint, span) = self.identifier()?;
                Some(match constraint.as_str() {
                    "Numeric" => TypeConstraint::Numeric,
                    "Comparable" => TypeConstraint::Comparable,
                    "Integral" => TypeConstraint::Integral,
                    "Bitwise" => TypeConstraint::Bitwise,
                    "MapKey" => TypeConstraint::MapKey,
                    _ => {
                        return Err(ParseError::new(
                            DiagnosticKind::GenericDefinition,
                            span,
                            format!("unknown constraint {constraint:?}"),
                        )
                        .with_help("use Numeric, Comparable, Integral, Bitwise or MapKey"))
                    }
                })
            } else {
                None
            };
            let ty = SourceType::Parameter(std::sync::Arc::new(TypeParameter {
                id: None,
                index: self.type_parameters.len(),
                name: name.as_str().into(),
                constraint,
            }));
            self.type_parameters.push((
                GenericParameter {
                    name,
                    span,
                    constraint,
                },
                ty,
            ));
            if !self.at(&TokenKind::Comma) {
                break;
            }
            self.advance();
            if self.current().is_some_and(|t| is_type_close(&t.kind)) {
                break;
            }
        }
        self.close_type_context(opening, "the function type parameters")?;
        Ok(())
    }

    fn function_signature(&mut self) -> Result<FunctionSignature, ParseError> {
        let pure = self.keyword("pure");
        if pure {
            self.advance();
        }
        if !self.keyword("funcra") {
            return Err(self.expected("funcra"));
        }
        self.advance();
        let (name, name_span) = self.identifier()?;
        if self.at(&TokenKind::Less) {
            self.generic_parameters()?;
        }
        let opening = self.punctuation(TokenKind::LeftParen, "'('")?;
        let mut parameters = Vec::new();
        while !self.at(&TokenKind::RightParen) {
            self.require_delimited_continuation(
                opening,
                &TokenKind::RightParen,
                "the function parameter list",
                "')' to close the parameter list",
            )?;
            // Stop at the excess name, before allocating its type or default.
            // A punctuation error still belongs to the identifier parser.
            if parameters.len() == MAX_FUNCTION_PARAMETERS {
                if let Some(Token {
                    kind: TokenKind::Identifier(_),
                    span,
                }) = self.current()
                {
                    return Err(ParseError::new(
                        DiagnosticKind::FunctionDefinition,
                        *span,
                        format!("function supports at most {MAX_FUNCTION_PARAMETERS} parameters"),
                    )
                    .with_help("remove parameters or group related inputs into a record"));
                }
            }
            let (name, span) = self.identifier()?;
            self.punctuation(TokenKind::Colon, "':' before the parameter type")?;
            let kind = self.value_type(TypeSite::Parameter)?;
            let default = if self.at(&TokenKind::Equal) {
                self.advance();
                Some(self.expression()?)
            } else {
                None
            };
            parameters.push(Parameter {
                name,
                span,
                kind,
                default,
            });
            self.expect_list_separator(
                opening,
                &TokenKind::RightParen,
                "the function parameter list",
                "',' or ')' after an item",
            )?;
            if !self.at(&TokenKind::Comma) {
                break;
            }
            self.advance();
        }
        self.close_delimiter(
            TokenKind::RightParen,
            "')'",
            opening,
            "the function parameter list",
        )?;
        let arrow = self.punctuation(TokenKind::Arrow, "'->' before the result type")?;
        let result_start = self.current().map_or(arrow.end, |token| token.span.start);
        let result = self.value_type(TypeSite::Result)?;
        Ok(FunctionSignature {
            name,
            name_span,
            parameters,
            result,
            result_span: Span::new(result_start, self.type_end),
            pure,
        })
    }

    fn function(&mut self) -> Result<FunctionDeclaration, ParseError> {
        let start = self.current().unwrap().span.start;
        let FunctionSignature {
            name,
            name_span,
            parameters,
            result,
            pure,
            ..
        } = self.function_signature()?;
        let mut contracts = Vec::new();
        while self.keyword("needs") || self.keyword("ensures") {
            let start = self.current().unwrap().span.start;
            let postcondition = self.keyword("ensures");
            self.advance();
            let expression = self.expression()?;
            let end = self
                .punctuation(TokenKind::Semicolon, "';' after the contract")?
                .end;
            contracts.push(Contract {
                postcondition,
                expression,
                span: Span::new(start, end),
            });
        }
        let (statements, body) = self.block(0)?;
        Ok(FunctionDeclaration {
            name,
            name_span,
            type_parameters: self.type_parameters.drain(..).map(|(p, _)| p).collect(),
            parameters,
            result,
            pure,
            contracts,
            statements,
            span: Span::new(start, body.end),
        })
    }

    /// `assert(boolean_expression);` or `assert(condition, "message");`.
    /// The message is static, bounded and never treated as executable code.
    fn assertion(&mut self) -> Result<Statement, ParseError> {
        let start = self
            .current()
            .expect("assert keyword is present")
            .span
            .start;
        self.advance();
        let opening = self.punctuation(TokenKind::LeftParen, "'(' after assert")?;
        self.require_delimited_continuation(
            opening,
            &TokenKind::RightParen,
            "the assertion arguments",
            "')' to close assert",
        )?;
        let condition = self.expression()?;
        let message = if self.at(&TokenKind::Comma) {
            self.advance();
            self.require_delimited_continuation(
                opening,
                &TokenKind::RightParen,
                "the assertion arguments",
                "')' to close assert",
            )?;
            let (text, span) = match self.current() {
                Some(Token {
                    kind: TokenKind::String(text),
                    span,
                }) => (text, *span),
                _ => return Err(self.expected("a quoted assertion message")),
            };
            if text.len() > MAX_ASSERT_MESSAGE_BYTES {
                return Err(ParseError::new(
                    DiagnosticKind::CallArguments,
                    span,
                    format!("assertion message exceeds {MAX_ASSERT_MESSAGE_BYTES} UTF-8 bytes"),
                ));
            }
            // Only a message that fits the AST budget needs owned storage.
            let text = text.clone();
            self.advance();
            Some(text)
        } else {
            None
        };
        self.close_delimiter(
            TokenKind::RightParen,
            "')' after assert",
            opening,
            "the assertion arguments",
        )?;
        let end = self
            .punctuation(TokenKind::Semicolon, "';' after assert")?
            .end;
        Ok(Statement::Assert {
            condition,
            message,
            span: Span::new(start, end),
        })
    }

    fn output_statement(&mut self) -> Result<Statement, ParseError> {
        let token = self.current().expect("output keyword is present");
        let TokenKind::Identifier(name) = &token.kind else {
            unreachable!()
        };
        let start = token.span.start;
        let target = if name.starts_with('e') {
            OutputTarget::Stderr
        } else {
            OutputTarget::Stdout
        };
        let newline = name != "write" && name != "ewrite";
        self.advance();
        let opening = self.punctuation(TokenKind::LeftParen, "'('")?;
        let mut arguments = Vec::new();
        // Keep ordinary one-argument line output free of list allocations.
        let mut first_argument = None;
        if !matches!(
            self.current().map(|token| &token.kind),
            Some(TokenKind::RightParen)
        ) {
            loop {
                self.require_delimited_continuation(
                    opening,
                    &TokenKind::RightParen,
                    "the output arguments",
                    "')' to close the output arguments",
                )?;
                let direct_string = self.tokens.get(self.cursor + 1).is_some_and(|next| {
                    matches!(next.kind, TokenKind::Comma | TokenKind::RightParen)
                });
                let argument = if let Some(Token {
                    kind: TokenKind::String(value),
                    ..
                }) = self.current().filter(|_| direct_string)
                {
                    let argument = PrintArgument::String(value.clone());
                    self.advance();
                    argument
                } else {
                    if !matches!(
                        self.current().map(|token| &token.kind),
                        Some(
                            TokenKind::Integer(_)
                                | TokenKind::Float(_)
                                | TokenKind::Decimal(_)
                                | TokenKind::String(_)
                                | TokenKind::Identifier(_)
                                | TokenKind::BitNot
                                | TokenKind::Minus
                                | TokenKind::LeftParen
                                | TokenKind::LeftBracket
                        )
                    ) {
                        return Err(self.expected("a string literal or value expression"));
                    }
                    let mut nodes = Vec::new();
                    let root = self.logical_or(&mut nodes, 0)?;
                    PrintArgument::Expression(Expression { nodes, root })
                };
                if arguments.is_empty() && first_argument.is_none() {
                    first_argument = Some(argument);
                } else {
                    if let Some(first) = first_argument.take() {
                        arguments.push(first);
                    }
                    arguments.push(argument);
                }
                self.expect_list_separator(
                    opening,
                    &TokenKind::RightParen,
                    "the output arguments",
                    "',' or ')' after an item",
                )?;
                if !matches!(
                    self.current().map(|token| &token.kind),
                    Some(TokenKind::Comma)
                ) {
                    break;
                }
                self.advance();
                if matches!(
                    self.current().map(|token| &token.kind),
                    Some(TokenKind::RightParen)
                ) {
                    break;
                }
            }
        }
        self.close_delimiter(
            TokenKind::RightParen,
            "')'",
            opening,
            "the output arguments",
        )?;
        let end = self.punctuation(TokenKind::Semicolon, "';'")?.end;
        let span = Span::new(start, end);
        if target == OutputTarget::Stdout && newline && arguments.is_empty() {
            if let Some(argument) = first_argument.take() {
                return Ok(Statement::Println { argument, span });
            }
        }
        if let Some(argument) = first_argument {
            arguments.push(argument);
        }
        Ok(Statement::Output {
            arguments,
            target,
            newline,
            span,
        })
    }

    fn block_nesting_error(opening: Span) -> ParseError {
        ParseError::new(
            DiagnosticKind::BlockNesting,
            opening,
            format!("block nesting exceeds {MAX_BLOCK_DEPTH} levels"),
        )
        .with_help("reduce the number of nested statement blocks")
    }

    fn block(&mut self, depth: usize) -> Result<(Vec<Statement>, Span), ParseError> {
        let opening = self.punctuation(TokenKind::LeftBrace, "'{'")?;
        if depth >= MAX_BLOCK_DEPTH {
            return Err(Self::block_nesting_error(opening));
        }
        let inner = self.statement_list(depth + 1, true).map_err(|mut error| {
            if error.0.help.as_deref() == Some(CLOSE_STATEMENT_BLOCK_HELP)
                && error.0.related.is_empty()
            {
                error.0.related.push(crate::diagnostics::RelatedDiagnostic {
                    span: opening,
                    message: "the unclosed statement block starts here".into(),
                });
            }
            error
        })?;
        let end = self.punctuation(TokenKind::RightBrace, "'}'")?.end;
        Ok((inner, Span::new(opening.start, end)))
    }

    fn conditional(&mut self, depth: usize) -> Result<Statement, ParseError> {
        let start = self.current().unwrap().span.start;
        let mut branches = Vec::new();
        let mut end;
        loop {
            self.advance(); // if or elif
            let mut nodes = Vec::new();
            let root = self.logical_or(&mut nodes, 0)?;
            let (statements, span) = self.block(depth)?;
            end = span.end;
            branches.push(ConditionalBranch {
                condition: Expression { nodes, root },
                statements,
                span,
            });
            if !self.keyword("elif") {
                break;
            }
        }
        let otherwise = if self.keyword("else") {
            self.consume_conditional_else()?;
            let (statements, span) = self.block(depth)?;
            end = span.end;
            statements
        } else {
            Vec::new()
        };
        Ok(Statement::If {
            branches,
            otherwise,
            span: Span::new(start, end),
        })
    }

    // Keep the nested expression stack bounded even with 64 nested groups.
    #[inline(never)]
    fn logical_or(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
    ) -> Result<usize, ParseError> {
        let mut left = self.logical_and(nodes, depth)?;
        while self.keyword("or") {
            let operator_span = self.current().unwrap().span;
            self.advance();
            let right = self.logical_and(nodes, depth)?;
            left = logical(nodes, left, LogicalOperator::Or, right, operator_span);
        }
        Ok(left)
    }

    fn logical_and(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
    ) -> Result<usize, ParseError> {
        let mut left = self.logical_not(nodes, depth)?;
        while self.keyword("and") {
            let operator_span = self.current().unwrap().span;
            self.advance();
            let right = self.logical_not(nodes, depth)?;
            left = logical(nodes, left, LogicalOperator::And, right, operator_span);
        }
        Ok(left)
    }

    fn logical_not(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
    ) -> Result<usize, ParseError> {
        // Keyword tokens cannot come from the virtual type-closer tail.
        // Their immutable token range already stores all the original spans.
        let prefix_start = self.cursor;
        while self.keyword("not") {
            self.advance();
        }
        let prefix_end = self.cursor;
        let mut operand = self.comparison(nodes, depth)?;
        for token in self.tokens[prefix_start..prefix_end].iter().rev() {
            let operator_span = token.span;
            let span = Span::new(operator_span.start, nodes[operand].span.end);
            operand = push(
                nodes,
                ExpressionKind::Not {
                    operand,
                    operator_span,
                },
                span,
            );
        }
        Ok(operand)
    }

    fn comparison(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
    ) -> Result<usize, ParseError> {
        let left = self.arithmetic(nodes, depth)?;
        if let Some(operator) = self
            .current()
            .and_then(|token| comparison_operator(&token.kind))
        {
            let operator_span = self.current().unwrap().span;
            self.advance();
            let right = self.arithmetic(nodes, depth)?;
            if self
                .current()
                .and_then(|token| comparison_operator(&token.kind))
                .is_some()
            {
                return Err(self
                    .expected("'and' between separate comparisons")
                    .with_help("write a < b and b < c; chained comparisons are not supported"));
            }
            return Ok(binary(nodes, left, operator, right, operator_span));
        }
        Ok(left)
    }

    fn arithmetic(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
    ) -> Result<usize, ParseError> {
        let mut left = self.unary(nodes, depth)?;
        while let Some((operator, precedence)) =
            self.current().and_then(|token| infix_operator(&token.kind))
        {
            let span = self.current().unwrap().span;
            self.advance();
            let right = self.unary(nodes, depth)?;
            if self
                .current()
                .and_then(|token| infix_operator(&token.kind))
                .is_some_and(|(_, incoming)| incoming > precedence)
            {
                return self.infix_chain(nodes, depth, left, (operator, span, precedence), right);
            }
            // Equal or weaker incoming operators cannot bind to the right
            // operand before this one. Keep these common left-associative
            // chains allocation-free apart from the shared expression arena.
            left = binary(nodes, left, operator, right, span);
        }
        Ok(left)
    }

    // Allocate operator/operand stacks only when precedence rises. Keep their
    // storage out of simple terms nested under calls, groups and collections.
    #[inline(never)]
    fn infix_chain(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
        left: usize,
        pending: (BinaryOperator, Span, u8),
        right: usize,
    ) -> Result<usize, ParseError> {
        // Both stacks are about to receive another operator/operand pair.
        // A small initial capacity avoids reallocating immediately on entry.
        let mut operands = Vec::with_capacity(4);
        operands.extend([left, right]);
        let mut operators = Vec::with_capacity(4);
        operators.push(pending);
        while let Some((operator, precedence)) =
            self.current().and_then(|token| infix_operator(&token.kind))
        {
            let span = self.current().unwrap().span;
            while operators
                .last()
                .is_some_and(|(_, _, previous)| *previous >= precedence)
            {
                let (operator, span, _) = operators.pop().unwrap();
                reduce_binary(nodes, &mut operands, operator, span);
            }
            operators.push((operator, span, precedence));
            self.advance();
            operands.push(self.unary(nodes, depth)?);
        }
        while let Some((operator, span, _)) = operators.pop() {
            reduce_binary(nodes, &mut operands, operator, span);
        }
        Ok(operands.pop().unwrap())
    }

    fn unary(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
    ) -> Result<usize, ParseError> {
        if matches!(
            self.current().map(|token| &token.kind),
            Some(TokenKind::BitNot)
        ) {
            let operator_span = self.current().unwrap().span;
            self.advance();
            let operand = self.postfix(nodes, depth)?;
            let span = Span::new(operator_span.start, nodes[operand].span.end);
            return Ok(push(
                nodes,
                ExpressionKind::BitNot {
                    operand,
                    operator_span,
                },
                span,
            ));
        }
        if let Some(Token {
            kind: TokenKind::Minus,
            span,
        }) = self.current()
        {
            let operator_span = *span;
            self.advance();
            // The minimum integer has no representable positive i64 magnitude.
            // Only a direct literal after '-' gets this special treatment.
            if let Some(Token {
                kind: TokenKind::Integer(digits),
                span,
            }) = self.current()
            {
                if integer_magnitude(digits) == Some(1_u64 << 63) {
                    let span = Span::new(operator_span.start, span.end);
                    self.advance();
                    return Ok(push(nodes, ExpressionKind::Integer(i64::MIN), span));
                }
            }
            let operand = self.postfix(nodes, depth)?;
            let span = Span::new(operator_span.start, nodes[operand].span.end);
            Ok(push(
                nodes,
                ExpressionKind::Negate {
                    operand,
                    operator_span,
                },
                span,
            ))
        } else {
            self.postfix(nodes, depth)
        }
    }

    fn expression_depth(&self, depth: usize, span: Span) -> Result<(), ParseError> {
        if depth >= MAX_EXPRESSION_DEPTH {
            return Err(ParseError::new(
                DiagnosticKind::ExpressionNesting,
                span,
                "expression nesting exceeds 64 levels",
            ));
        }
        Ok(())
    }

    // Public parse accepts token streams with or without an explicit EOF.
    // At a list boundary, EOF and a wrong closer belong to this delimiter.
    // A matching closer and non-delimiter item errors remain the caller's
    // responsibility (for example, a tensor axis with too few cells).
    fn require_delimited_continuation(
        &self,
        opening: Span,
        closing: &TokenKind,
        context: &'static str,
        expected: &'static str,
    ) -> Result<(), ParseError> {
        match self.current().map(|token| &token.kind) {
            None | Some(TokenKind::Eof) => Err(Self::with_delimiter_context(
                self.expected(expected),
                opening,
                context,
            )),
            Some(
                kind @ (TokenKind::RightParen | TokenKind::RightBracket | TokenKind::RightBrace),
            ) if kind != closing => Err(Self::with_delimiter_context(
                self.expected(expected).with_help(MISMATCHED_DELIMITER_HELP),
                opening,
                context,
            )),
            _ => Ok(()),
        }
    }

    // Only identify a missing comma when the next token actually starts an
    // expression. Other token errors retain the existing closer diagnostic.
    fn expect_list_separator(
        &self,
        opening: Span,
        closing: &TokenKind,
        context: &'static str,
        expected: &'static str,
    ) -> Result<(), ParseError> {
        if !self.at(&TokenKind::Comma)
            && !self.at(closing)
            && matches!(
                self.current().map(|token| &token.kind),
                Some(
                    TokenKind::Integer(_)
                        | TokenKind::Float(_)
                        | TokenKind::Decimal(_)
                        | TokenKind::String(_)
                        | TokenKind::Identifier(_)
                        | TokenKind::LeftParen
                        | TokenKind::LeftBracket
                        | TokenKind::BitNot
                )
            )
        {
            return Err(Self::with_delimiter_context(
                self.expected(expected)
                    .with_help(format!("separate items in {context} with ','")),
                opening,
                context,
            ));
        }
        Ok(())
    }

    fn postfix(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
    ) -> Result<usize, ParseError> {
        let mut vector = self.primary(nodes, depth)?;
        while self.at(&TokenKind::LeftBracket) || self.at(&TokenKind::Arrow) {
            if self.at(&TokenKind::Arrow) {
                vector = self.record_field(nodes, vector)?;
                continue;
            }
            let opening = self.current().unwrap().span;
            self.expression_depth(depth, opening)?;
            self.advance();
            self.require_delimited_continuation(
                opening,
                &TokenKind::RightBracket,
                "the index",
                "']' to close the index",
            )?;
            let index = self.logical_or(nodes, depth + 1)?;
            let end = self
                .close_delimiter(TokenKind::RightBracket, "']'", opening, "the index")?
                .end;
            let span = Span::new(nodes[vector].span.start, end);
            let mut literal = index;
            while let ExpressionKind::Group { expression } = nodes[literal].kind {
                literal = expression;
            }
            let source_literal =
                matches!(nodes[literal].kind, ExpressionKind::Integer(n) if n >= 0);
            vector = push(
                nodes,
                ExpressionKind::Index {
                    vector,
                    index,
                    operator_span: Span::new(opening.start, end),
                    source_literal,
                },
                span,
            );
        }
        Ok(vector)
    }

    #[inline(never)]
    fn record_field(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        receiver: usize,
    ) -> Result<usize, ParseError> {
        self.advance();
        let (name, name_span) = self.identifier()?;
        let span = Span::new(nodes[receiver].span.start, name_span.end);
        Ok(push(
            nodes,
            ExpressionKind::Field {
                receiver,
                name,
                name_span,
            },
            span,
        ))
    }

    // Keep list/call buffers out of every parenthesized primary's debug frame.
    // Combined block/expression limits must also fit small native thread stacks.
    fn vector_literal(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
    ) -> Result<usize, ParseError> {
        let opening = self.punctuation(TokenKind::LeftBracket, "'['")?;
        self.expression_depth(depth, opening)?;
        // This prefix extends previously invalid syntax; [integer] still reads
        // a normal binding named integer and does not change float vectors.
        let tagged = self.collection_tag_at(self.cursor);
        if tagged && self.keyword("tensor") {
            self.advance();
            self.advance();
            let mut remaining = MAX_SOURCE_TYPE_NODES;
            let kind = self.tensor_type(opening, &mut remaining)?;
            return self.tensor_literal(nodes, depth, opening, kind);
        }
        if tagged && self.keyword("array") {
            self.advance();
            self.advance();
            return self.array_literal(nodes, depth, opening);
        }
        if tagged && self.keyword("list") {
            self.advance();
            self.advance();
            return self.list_literal(nodes, depth, opening);
        }
        if tagged && self.keyword("map") {
            self.advance();
            self.advance();
            return self.map_literal(nodes, depth, opening);
        }
        let integers = tagged && self.keyword("integer");
        if integers {
            self.advance();
            self.advance();
        }
        let mut elements = Vec::new();
        while !self.at(&TokenKind::RightBracket) {
            self.require_delimited_continuation(
                opening,
                &TokenKind::RightBracket,
                "the vector literal",
                "']' to close the vector literal",
            )?;
            let element = self.logical_or(nodes, depth + 1)?;
            if elements.len() == MAX_VECTOR_LENGTH {
                return Err(ParseError::new(
                    DiagnosticKind::VectorLength,
                    nodes[element].span,
                    "vector literal exceeds 65536 elements",
                ));
            }
            elements.push(element);
            self.expect_list_separator(
                opening,
                &TokenKind::RightBracket,
                "the vector literal",
                "',' or ']' after an item",
            )?;
            if !self.at(&TokenKind::Comma) {
                break;
            }
            self.advance();
        }
        let end = self
            .close_delimiter(
                TokenKind::RightBracket,
                "']'",
                opening,
                "the vector literal",
            )?
            .end;
        Ok(push(
            nodes,
            if integers {
                ExpressionKind::Integers { elements }
            } else {
                ExpressionKind::Vector { elements }
            },
            Span::new(opening.start, end),
        ))
    }

    #[inline(never)]
    fn tensor_literal(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
        opening: Span,
        kind: SourceType,
    ) -> Result<usize, ParseError> {
        let elements = self.tensor_payload(nodes, depth + 1, &kind)?;
        let end = self
            .close_delimiter(
                TokenKind::RightBracket,
                "']' after tensor literal",
                opening,
                "the tensor literal",
            )?
            .end;
        Ok(push(
            nodes,
            ExpressionKind::Tensor { kind, elements },
            Span::new(opening.start, end),
        ))
    }

    fn tensor_payload(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
        kind: &SourceType,
    ) -> Result<Vec<usize>, ParseError> {
        let tensor = kind.as_tensor().expect("validated tensor type");
        let mut elements = Vec::new();
        if tensor.cell_count() == 0 {
            let opening =
                self.punctuation(TokenKind::LeftBracket, "'[' for empty tensor payload")?;
            self.close_delimiter(
                TokenKind::RightBracket,
                "']' for empty tensor payload",
                opening,
                "the empty tensor payload",
            )?;
        } else {
            self.tensor_cells(nodes, depth, tensor.dimensions(), &mut elements)?;
        }
        Ok(elements)
    }

    #[inline(never)]
    fn tensor_cells(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
        shape: &[usize],
        elements: &mut Vec<usize>,
    ) -> Result<(), ParseError> {
        if shape.is_empty() {
            elements.push(self.logical_or(nodes, depth)?);
            return Ok(());
        }
        // The tensor type has already validated rank and extents. Brackets
        // walk those dimensions iteratively; only a cell expression calls
        // back into the expression grammar, not every intervening axis.
        debug_assert!(shape.len() <= MAX_TENSOR_RANK);
        let mut axes = [(Span::new(0, 0), 0); MAX_TENSOR_RANK];
        axes[0].0 = self.open_tensor_axis(depth)?;
        let mut axis = 0;
        loop {
            let (opening, parsed) = axes[axis];
            let extent = shape[axis];
            if parsed == extent {
                if self.at(&TokenKind::Comma) {
                    self.advance();
                }
                self.require_delimited_continuation(
                    opening,
                    &TokenKind::RightBracket,
                    "the tensor axis",
                    "']' to close the tensor axis",
                )?;
                if !self.at(&TokenKind::RightBracket) {
                    let span = self.current().map_or(opening, |token| token.span);
                    let mut error = ParseError::new(
                        DiagnosticKind::TensorShape,
                        span,
                        format!("tensor axis requires exactly {extent} entries"),
                    )
                    .with_help("match the number of cells or rows to the declared tensor extent");
                    error.0.related.push(crate::diagnostics::RelatedDiagnostic {
                        span: opening,
                        message: "this opens the tensor axis".into(),
                    });
                    return Err(error);
                }
                self.advance();
                if axis == 0 {
                    return Ok(());
                }
                axis -= 1;
                continue;
            }
            self.require_delimited_continuation(
                opening,
                &TokenKind::RightBracket,
                "the tensor axis",
                "']' to close the tensor axis",
            )?;
            if parsed != 0 && !self.at(&TokenKind::RightBracket) {
                self.punctuation(TokenKind::Comma, "',' between tensor cells or rows")
                    .map_err(|error| {
                        Self::with_delimiter_context(
                            error.with_help("separate tensor cells or rows with ','"),
                            opening,
                            "the tensor axis",
                        )
                    })?;
                self.require_delimited_continuation(
                    opening,
                    &TokenKind::RightBracket,
                    "the tensor axis",
                    "']' to close the tensor axis",
                )?;
            }
            if self.at(&TokenKind::RightBracket) {
                return Err(ParseError::new(
                    DiagnosticKind::TensorShape,
                    opening,
                    format!("tensor axis requires {extent} entries, found {parsed}"),
                ));
            }
            axes[axis].1 += 1;
            let next_axis = axis + 1;
            if next_axis == shape.len() {
                elements.push(self.logical_or(nodes, depth + next_axis)?);
            } else {
                axes[next_axis] = (self.open_tensor_axis(depth + next_axis)?, 0);
                axis = next_axis;
            }
        }
    }

    fn open_tensor_axis(&mut self, depth: usize) -> Result<Span, ParseError> {
        let opening = self.punctuation(TokenKind::LeftBracket, "'[' opening a tensor axis")?;
        self.expression_depth(depth, opening)?;
        Ok(opening)
    }

    fn array_literal(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
        opening: Span,
    ) -> Result<usize, ParseError> {
        let mut elements = Vec::new();
        let empty_element_type = if self.at(&TokenKind::Less) {
            let type_opening = self.punctuation(TokenKind::Less, "'<'")?;
            let mut remaining = MAX_SOURCE_TYPE_NODES - 1;
            let element = self.source_type(TypeSite::CompositeMember, 1, &mut remaining, true)?;
            self.close_type_context(type_opening, "the empty array element type")?;
            Some(element)
        } else {
            if self.at(&TokenKind::RightBracket) {
                return Err(self
                    .expected("an array element or '<type>'")
                    .with_help("write a typed empty array such as [array: <integer>]"));
            }
            loop {
                self.require_delimited_continuation(
                    opening,
                    &TokenKind::RightBracket,
                    "the array literal",
                    "an array element or '<type>', then ']'",
                )?;
                if elements.len() == MAX_ARRAY_LENGTH {
                    return Err(ParseError::new(
                        DiagnosticKind::ArrayLimit,
                        self.current().map_or(opening, |token| token.span),
                        "array literal exceeds 4096 elements",
                    ));
                }
                elements.push(self.logical_or(nodes, depth + 1)?);
                self.expect_list_separator(
                    opening,
                    &TokenKind::RightBracket,
                    "the array literal",
                    "',' or ']' after an item",
                )?;
                if !self.at(&TokenKind::Comma) {
                    break;
                }
                self.advance();
                if self.at(&TokenKind::RightBracket) {
                    break;
                }
            }
            None
        };
        let end = self
            .close_delimiter(
                TokenKind::RightBracket,
                "']' after array literal",
                opening,
                "the array literal",
            )?
            .end;
        Ok(push(
            nodes,
            ExpressionKind::Array {
                elements,
                empty_element_type,
            },
            Span::new(opening.start, end),
        ))
    }

    fn list_literal(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
        opening: Span,
    ) -> Result<usize, ParseError> {
        let mut elements = Vec::new();
        let empty_element_type = if self.at(&TokenKind::Less) {
            let type_opening = self.punctuation(TokenKind::Less, "'<'")?;
            let mut remaining = MAX_SOURCE_TYPE_NODES - 1;
            let element = self.source_type(TypeSite::CompositeMember, 1, &mut remaining, false)?;
            self.close_type_context(type_opening, "the empty list element type")?;
            Some(element)
        } else {
            if self.at(&TokenKind::RightBracket) {
                return Err(self.expected("a list element or '<type>'").with_help(
                    "write an explicitly typed empty list, for example [list: <integer>]",
                ));
            }
            loop {
                self.require_delimited_continuation(
                    opening,
                    &TokenKind::RightBracket,
                    "the list literal",
                    "a list element or '<type>', then ']'",
                )?;
                if elements.len() == MAX_LIST_LENGTH {
                    return Err(ParseError::new(
                        DiagnosticKind::ListLimit,
                        self.current().map_or(opening, |token| token.span),
                        "list literal exceeds 4096 elements",
                    ));
                }
                elements.push(self.logical_or(nodes, depth + 1)?);
                self.expect_list_separator(
                    opening,
                    &TokenKind::RightBracket,
                    "the list literal",
                    "',' or ']' after an item",
                )?;
                if !self.at(&TokenKind::Comma) {
                    break;
                }
                self.advance();
                if self.at(&TokenKind::RightBracket) {
                    break;
                }
            }
            None
        };
        let end = self
            .close_delimiter(
                TokenKind::RightBracket,
                "']' after list literal",
                opening,
                "the list literal",
            )?
            .end;
        Ok(push(
            nodes,
            ExpressionKind::List {
                elements,
                empty_element_type,
            },
            Span::new(opening.start, end),
        ))
    }

    fn map_literal(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
        opening: Span,
    ) -> Result<usize, ParseError> {
        let mut entries = Vec::new();
        let empty_types = if self.at(&TokenKind::Less) {
            let type_opening = self.punctuation(TokenKind::Less, "'<'")?;
            let mut remaining = MAX_SOURCE_TYPE_NODES - 1;
            let key = self.source_type(TypeSite::CompositeMember, 1, &mut remaining, false)?;
            self.punctuation(TokenKind::Comma, "',' between map key and value types")?;
            let value = self.source_type(TypeSite::CompositeMember, 1, &mut remaining, false)?;
            self.close_type_context(type_opening, "the empty map types")?;
            Some((key, value))
        } else {
            if self.at(&TokenKind::RightBracket) {
                return Err(self
                    .expected("a map key/value entry or '<key, value>'")
                    .with_help("write [map: <integer, string>] for an empty map"));
            }
            loop {
                self.require_delimited_continuation(
                    opening,
                    &TokenKind::RightBracket,
                    "the map literal",
                    "a map entry or '<key, value>', then ']'",
                )?;
                if entries.len() == MAX_MAP_ENTRIES {
                    return Err(ParseError::new(
                        DiagnosticKind::MapLimit,
                        self.current().map_or(opening, |token| token.span),
                        "map literal exceeds 1024 entries",
                    ));
                }
                let key = self.logical_or(nodes, depth + 1)?;
                self.punctuation(TokenKind::Colon, "':' separating map key and value")?;
                let value = self.logical_or(nodes, depth + 1)?;
                entries.push((key, value));
                self.expect_list_separator(
                    opening,
                    &TokenKind::RightBracket,
                    "the map literal",
                    "',' or ']' after an item",
                )?;
                if !self.at(&TokenKind::Comma) {
                    break;
                }
                self.advance();
                if self.at(&TokenKind::RightBracket) {
                    break;
                }
            }
            None
        };
        let end = self
            .close_delimiter(
                TokenKind::RightBracket,
                "']' after map literal",
                opening,
                "the map literal",
            )?
            .end;
        Ok(push(
            nodes,
            ExpressionKind::Map {
                entries,
                empty_types,
            },
            Span::new(opening.start, end),
        ))
    }

    // Keep type parsing off the common recursive expression call stack.
    #[inline(never)]
    fn call_type_arguments(
        &mut self,
    ) -> Result<std::sync::Arc<Vec<crate::ast::TypeAnnotation>>, ParseError> {
        self.punctuation(TokenKind::Colon, "':' before call type arguments")?;
        self.punctuation(
            TokenKind::Colon,
            "the second ':' before call type arguments",
        )?;
        let opening = self.punctuation(TokenKind::Less, "'<' before call type arguments")?;
        let mut types = Vec::new();
        let mut remaining = MAX_SOURCE_TYPE_NODES;
        loop {
            let start = self
                .current()
                .ok_or_else(|| self.expected("a type argument"))?
                .span
                .start;
            if types.len() == MAX_TYPE_PARAMETERS {
                return Err(ParseError::new(
                    DiagnosticKind::GenericLimit,
                    Span::new(start, start),
                    "a call can supply at most 64 type arguments",
                ));
            }
            let kind = self.source_type(TypeSite::CallArgument, 0, &mut remaining, false)?;
            types.push(crate::ast::TypeAnnotation {
                kind,
                span: Span::new(start, self.type_end),
            });
            if !self.at(&TokenKind::Comma) {
                break;
            }
            self.advance();
            if self.current().is_some_and(|t| is_type_close(&t.kind)) {
                break;
            }
        }
        self.close_type_context(opening, "the call type arguments")?;
        Ok(std::sync::Arc::new(types))
    }

    fn call_expression(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
    ) -> Result<usize, ParseError> {
        let (name, function_span) = self.qualified_identifier()?;
        let type_arguments =
            if self.at(&TokenKind::Colon) && self.explicit_type_arguments_at(self.cursor) {
                Some(self.call_type_arguments()?)
            } else {
                None
            };
        let opening = self.punctuation(TokenKind::LeftParen, "'('")?;
        self.expression_depth(depth, opening)?;
        let mut arguments = Vec::new();
        while !self.at(&TokenKind::RightParen) {
            self.require_delimited_continuation(
                opening,
                &TokenKind::RightParen,
                "the call arguments",
                "')' to close the call",
            )?;
            let label = if matches!(
                self.current().map(|token| &token.kind),
                Some(TokenKind::Identifier(_))
            ) && self
                .tokens
                .get(self.cursor + 1)
                .is_some_and(|t| t.kind == TokenKind::Colon)
                && !self.explicit_type_arguments_at(self.cursor + 1)
            {
                let label = self.identifier()?;
                self.advance();
                Some(label)
            } else {
                None
            };
            let expression = self.logical_or(nodes, depth + 1)?;
            arguments.push(CallArgument { label, expression });
            if self.at(&TokenKind::RightParen) {
                break;
            }
            if !self.at(&TokenKind::Comma) {
                self.require_delimited_continuation(
                    opening,
                    &TokenKind::RightParen,
                    "the call arguments",
                    "')' to close the call",
                )?;
                return Err(Self::with_delimiter_context(
                    self.expected("',' or ')' after a call argument")
                        .with_help("separate call arguments with ',' and close the call with ')'"),
                    opening,
                    "the call arguments",
                ));
            }
            self.advance();
        }
        let end = self
            .close_delimiter(TokenKind::RightParen, "')'", opening, "the call arguments")?
            .end;
        Ok(push(
            nodes,
            ExpressionKind::UserCall {
                name,
                type_arguments,
                arguments,
                function_span,
            },
            Span::new(function_span.start, end),
        ))
    }

    // Keep the nested expression stack bounded even with 64 nested groups.
    #[inline(never)]
    fn primary(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
    ) -> Result<usize, ParseError> {
        match self.current().map(|token| &token.kind) {
            Some(TokenKind::Identifier(_)) if self.variant_literal_start() => {
                self.variant_literal(nodes, depth)
            }
            Some(TokenKind::Identifier(_)) if self.record_literal_start() => {
                self.record_literal(nodes, depth)
            }
            Some(TokenKind::Identifier(_))
                if self
                    .tokens
                    .get(self.cursor + 1)
                    .is_some_and(|t| t.kind == TokenKind::Dot) =>
            {
                self.qualified_atom(nodes, depth)
            }
            Some(TokenKind::LeftBracket) => self.vector_literal(nodes, depth),
            Some(TokenKind::LeftParen) => self.group_expression(nodes, depth),
            Some(TokenKind::Identifier(name)) if name == "if" => {
                self.conditional_expression(nodes, depth)
            }
            Some(TokenKind::Identifier(name))
                if !matches!(
                    name.as_str(),
                    "funcra" | "pure" | "print" | "println" | "write" | "eprint" | "ewrite"
                ) && (self
                    .tokens
                    .get(self.cursor + 1)
                    .is_some_and(|t| t.kind == TokenKind::LeftParen)
                    || self.explicit_type_arguments_at(self.cursor + 1)) =>
            {
                self.call_expression(nodes, depth)
            }
            _ => self.atom(nodes),
        }
    }

    fn conditional_expression(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
    ) -> Result<usize, ParseError> {
        let opening = self.current().unwrap().span;
        self.expression_depth(depth, opening)?;
        let depth = depth + 1;
        let mut branches = Vec::new();
        loop {
            self.advance(); // if or elif
            let condition = self.logical_or(nodes, depth)?;
            let (result, _) = self.conditional_result(nodes, depth)?;
            branches.push(ConditionalExpressionBranch { condition, result });
            if !self.keyword("elif") {
                break;
            }
        }
        if !self.keyword("else") {
            return Err(self
                .expected("'else' in a conditional expression")
                .with_help("finish the conditional expression with else { expression }"));
        }
        self.consume_conditional_else()?;
        let (otherwise, end) = self.conditional_result(nodes, depth)?;
        Ok(push(
            nodes,
            ExpressionKind::Conditional {
                branches,
                otherwise,
            },
            Span::new(opening.start, end),
        ))
    }

    fn consume_conditional_else(&mut self) -> Result<(), ParseError> {
        let else_span = self.current().expect("current token is else").span;
        self.advance();
        if let Some(Token {
            kind: TokenKind::Identifier(name),
            span,
        }) = self.current()
        {
            if name == "if" {
                let mut error = ParseError::new(
                    DiagnosticKind::UnexpectedToken,
                    *span,
                    "use elif to continue a conditional instead of else if",
                )
                .with_help("replace else if with elif, or put a nested if inside else { ... }");
                error.0.related.push(crate::diagnostics::RelatedDiagnostic {
                    span: else_span,
                    message: "else starts here".into(),
                });
                return Err(error);
            }
        }
        Ok(())
    }

    fn conditional_result(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
    ) -> Result<(usize, usize), ParseError> {
        let opening = self.punctuation(TokenKind::LeftBrace, "'{' before conditional result")?;
        // Output is a statement, not a value. Recognize its call-shaped
        // spelling here so the diagnostic names the actual offending keyword.
        if let Some(Token {
            kind: TokenKind::Identifier(name),
            span,
        }) = self.current()
        {
            if matches!(
                name.as_str(),
                "print" | "println" | "write" | "eprint" | "ewrite"
            ) && self
                .tokens
                .get(self.cursor + 1)
                .is_some_and(|next| next.kind == TokenKind::LeftParen)
            {
                return Err(ParseError::new(
                    DiagnosticKind::UnexpectedToken,
                    *span,
                    format!("{name} is an output statement and cannot be a conditional result"),
                )
                .with_help("use an if/else statement for output, or call an option<T>-returning helper from a branch when the result may be absent"));
            }
        }
        let result = self.logical_or(nodes, depth)?;
        let end = self
            .punctuation(
                TokenKind::RightBrace,
                "'}' after one conditional result expression",
            )
            .map_err(|mut error| {
                if self.at(&TokenKind::Semicolon) {
                    error = error.with_help("remove ';' after the conditional result expression");
                }
                error.0.related.push(crate::diagnostics::RelatedDiagnostic {
                    span: opening,
                    message: "the conditional result branch starts here".into(),
                });
                error
            })?
            .end;
        Ok((result, end))
    }

    /// Parse deeply nested parenthesized integer infix expressions with a
    /// bounded *heap* operator stack instead of recursively consuming every
    /// logical/arithmetic precedence frame for each pair of parentheses.
    ///
    /// This is a conservative fast path. It requires a balanced, syntactically
    /// valid region consisting exclusively of integer literals, known binary
    /// arithmetic/bitwise operators, and parentheses. All mixed expressions,
    /// tuples, function calls, conditions, unary signs and invalid syntax
    /// continue through the existing complete grammar without reinterpretation.
    ///
    /// Only four-or-more nested groups use this path; ordinary source remains
    /// on the original parser. Each Group retains its original byte spans and
    /// every operator is reduced using the existing precedence table.
    #[inline(never)]
    fn grouped_integer_infix(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
    ) -> Result<Option<usize>, ParseError> {
        if !self.pending.is_none() {
            return Ok(None);
        }
        let start = self.cursor;
        let mut openings = 0usize;
        let mut max_openings = 0usize;
        let mut expecting_operand = true;
        let mut final_position = None;
        for (position, token) in self.tokens.iter().enumerate().skip(start) {
            match &token.kind {
                TokenKind::LeftParen if expecting_operand => {
                    openings += 1;
                    max_openings = max_openings.max(openings);
                }
                TokenKind::Integer(_) if expecting_operand => expecting_operand = false,
                TokenKind::RightParen if !expecting_operand && openings > 0 => {
                    openings -= 1;
                    if openings == 0 {
                        final_position = Some(position);
                        break;
                    }
                }
                kind if !expecting_operand && infix_operator(kind).is_some() => {
                    expecting_operand = true;
                }
                _ => return Ok(None),
            }
        }
        let Some(final_position) = final_position else {
            return Ok(None);
        };
        if max_openings < 4 {
            return Ok(None);
        }
        enum Operator {
            Opening(Span),
            Binary(BinaryOperator, Span, u8),
        }
        let mut operators: Vec<Operator> = Vec::new();
        let mut operands: Vec<usize> = Vec::new();
        let mut open_groups = 0;
        while self.cursor <= final_position {
            let token = self.current().expect("preflight validated expression");
            match &token.kind {
                TokenKind::LeftParen => {
                    let span = token.span;
                    self.expression_depth(depth + open_groups, span)?;
                    open_groups += 1;
                    operators.push(Operator::Opening(span));
                    self.advance();
                }
                TokenKind::Integer(_) => {
                    operands.push(self.atom(nodes)?);
                }
                TokenKind::RightParen => {
                    open_groups -= 1;
                    let closing = token.span;
                    self.advance();
                    loop {
                        match operators.pop().expect("preflight checked balanced groups") {
                            Operator::Opening(opening) => {
                                let expression =
                                    operands.pop().expect("preflight checked group operand");
                                operands.push(push(
                                    nodes,
                                    ExpressionKind::Group { expression },
                                    Span::new(opening.start, closing.end),
                                ));
                                break;
                            }
                            Operator::Binary(operator, span, _) => {
                                reduce_binary(nodes, &mut operands, operator, span);
                            }
                        }
                    }
                }
                kind => {
                    let (operator, precedence) =
                        infix_operator(kind).expect("preflight validated infix operator");
                    let span = token.span;
                    self.advance();
                    while matches!(
                        operators.last(),
                        Some(Operator::Binary(_, _, old)) if *old >= precedence
                    ) {
                        let Some(Operator::Binary(operator, span, _)) = operators.pop() else {
                            unreachable!("checked binary operator");
                        };
                        reduce_binary(nodes, &mut operands, operator, span);
                    }
                    operators.push(Operator::Binary(operator, span, precedence));
                }
            }
        }
        debug_assert!(operators.is_empty());
        debug_assert_eq!(operands.len(), 1);
        Ok(operands.pop())
    }

    // Compact a chain whose enclosing groups contain only their next group.
    // The innermost grammar still handles any expression (including tuples,
    // calls, and collections); the outer shapes and exact spans stay intact.
    #[inline(never)]
    fn compact_group_chain(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
    ) -> Result<Option<usize>, ParseError> {
        if self.pending.is_some() {
            return Ok(None);
        }
        let start = self.cursor;
        // Skip preflight entirely on ordinary expressions with <4 openers.
        if !self.tokens.get(start..start + 4).is_some_and(|tokens| {
            tokens
                .iter()
                .all(|token| token.kind == TokenKind::LeftParen)
        }) {
            return Ok(None);
        }
        let mut count = 4;
        while count <= MAX_EXPRESSION_DEPTH
            && self
                .tokens
                .get(start + count)
                .is_some_and(|token| token.kind == TokenKind::LeftParen)
        {
            count += 1;
        }
        if depth + count > MAX_EXPRESSION_DEPTH {
            let excess = MAX_EXPRESSION_DEPTH.saturating_sub(depth);
            self.expression_depth(depth + excess, self.tokens[start + excess].span)?;
        }
        let wrappers = count - 1;
        let Some(close) = self.match_inner_group(start + wrappers) else {
            return Ok(None);
        };
        if !self
            .tokens
            .get(close + 1..close + count)
            .is_some_and(|tokens| {
                tokens
                    .iter()
                    .all(|token| token.kind == TokenKind::RightParen)
            })
        {
            return Ok(None);
        }
        self.cursor += wrappers;
        let mut expression = self.group_expression(nodes, depth + wrappers)?;
        for offset in (0..wrappers).rev() {
            let end = self.punctuation(TokenKind::RightParen, "')'")?.end;
            expression = push(
                nodes,
                ExpressionKind::Group { expression },
                Span::new(self.tokens[start + offset].span.start, end),
            );
        }
        Ok(Some(expression))
    }

    fn match_inner_group(&mut self, opening: usize) -> Option<usize> {
        // A chain with siblings falls back through shorter opening suffixes
        // with the same innermost opener. Reuse its match on that path.
        if let Some((cached_opening, closing)) = self.last_delimiter_match {
            if cached_opening == opening {
                return closing;
            }
        }
        let mut balance = 1;
        let mut closing = None;
        for (offset, token) in self.tokens[opening + 1..].iter().enumerate() {
            match token.kind {
                TokenKind::LeftParen => balance += 1,
                TokenKind::RightParen => {
                    balance -= 1;
                    if balance == 0 {
                        closing = Some(opening + 1 + offset);
                        break;
                    }
                }
                TokenKind::Eof => break,
                _ => {}
            }
        }
        self.last_delimiter_match = Some((opening, closing));
        closing
    }

    // Keep the nested expression stack bounded even with 64 nested groups.
    #[inline(never)]
    fn group_expression(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
    ) -> Result<usize, ParseError> {
        if self
            .tokens
            .get(self.cursor + 3)
            .is_some_and(|token| token.kind == TokenKind::LeftParen)
        {
            if let Some(compact) = self.compact_group_chain(nodes, depth)? {
                return Ok(compact);
            }
        }
        if let Some(compact) = self.grouped_integer_infix(nodes, depth)? {
            return Ok(compact);
        }
        let opening = self.current().unwrap().span;
        self.expression_depth(depth, opening)?;
        self.advance();
        self.require_delimited_continuation(
            opening,
            &TokenKind::RightParen,
            "the expression group",
            "')' to close the expression group",
        )?;
        let first = self.logical_or(nodes, depth + 1)?;
        if !self.at(&TokenKind::Comma) {
            let end = self
                .close_delimiter(
                    TokenKind::RightParen,
                    "')'",
                    opening,
                    "the expression group",
                )?
                .end;
            return Ok(push(
                nodes,
                ExpressionKind::Group { expression: first },
                Span::new(opening.start, end),
            ));
        }
        // Keep list storage out of the ordinary grouping stack frame.
        self.tuple_literal(nodes, depth, opening, first)
    }

    fn tuple_literal(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
        opening: Span,
        first: usize,
    ) -> Result<usize, ParseError> {
        let mut elements = vec![first];
        while self.at(&TokenKind::Comma) {
            self.advance();
            if self.at(&TokenKind::RightParen) {
                break;
            }
            self.require_delimited_continuation(
                opening,
                &TokenKind::RightParen,
                "the tuple literal",
                "')' to close the tuple literal",
            )?;
            if elements.len() >= MAX_TUPLE_ARITY {
                return Err(ParseError::new(
                    DiagnosticKind::TupleLimit,
                    opening,
                    "tuple literal arity exceeds 32",
                ));
            }
            elements.push(self.logical_or(nodes, depth + 1)?);
            self.expect_list_separator(
                opening,
                &TokenKind::RightParen,
                "the tuple literal",
                "',' or ')' after a tuple element",
            )?;
        }
        let end = self
            .close_delimiter(
                TokenKind::RightParen,
                "')' after tuple elements",
                opening,
                "the tuple literal",
            )?
            .end;
        Ok(push(
            nodes,
            ExpressionKind::Tuple { elements },
            Span::new(opening.start, end),
        ))
    }

    fn atom(&mut self, nodes: &mut Vec<ExpressionNode>) -> Result<usize, ParseError> {
        match self.current() {
            Some(Token {
                kind: TokenKind::Decimal(digits),
                span,
            }) => {
                // Parse the exact base-10 source spelling, without binary64.
                let value = digits.parse::<crate::decimal::Decimal>().map_err(|error| {
                    let kind = match error {
                        crate::decimal::DecimalError::ScaleExceeded
                        | crate::decimal::DecimalError::PrecisionExceeded => {
                            DiagnosticKind::DecimalLimit
                        }
                        _ => DiagnosticKind::InvalidDecimal,
                    };
                    ParseError::new(kind, *span, error.to_string())
                })?;
                let span = *span;
                self.advance();
                Ok(push(nodes, ExpressionKind::Decimal(value), span))
            }
            Some(Token {
                kind: TokenKind::Float(digits),
                span,
            }) => {
                let value = digits
                    .parse::<f64>()
                    .ok()
                    .and_then(FiniteFloat::new)
                    .ok_or_else(|| {
                        ParseError::new(
                            DiagnosticKind::InvalidFloat,
                            *span,
                            "float literal is not a finite binary64 value",
                        )
                    })?;
                let span = *span;
                self.advance();
                Ok(push(nodes, ExpressionKind::Float(value), span))
            }
            Some(Token {
                kind: TokenKind::String(value),
                span,
            }) => {
                let kind = ExpressionKind::String(value.clone());
                let span = *span;
                self.advance();
                Ok(push(nodes, kind, span))
            }
            Some(Token {
                kind: TokenKind::Identifier(name),
                span,
            }) => {
                if name == "funcra" || name == "pure" {
                    return Err(ParseError::new(
                        DiagnosticKind::FunctionUnsupported,
                        *span,
                        "anonymous funcra expressions are not supported yet",
                    ));
                }
                let kind = match name.as_str() {
                    "true" => ExpressionKind::Boolean(true),
                    "false" => ExpressionKind::Boolean(false),
                    _ => ExpressionKind::Name(name.clone()),
                };
                let span = *span;
                self.advance();
                Ok(push(nodes, kind, span))
            }
            Some(Token {
                kind: TokenKind::Integer(digits),
                span,
            }) => {
                let span = *span;
                let radix = ["0x", "0X", "0b", "0B"]
                    .iter()
                    .any(|prefix| digits.starts_with(prefix));
                let message = if radix {
                    "radix integer literal requires valid digits and a signed 64-bit magnitude"
                } else {
                    "integer literal is outside the signed 64-bit range"
                };
                let value = integer_magnitude(digits)
                    .and_then(|value| i64::try_from(value).ok())
                    .ok_or_else(|| {
                        ParseError::new(DiagnosticKind::InvalidInteger, span, message).with_help(
                            "use a value from -9223372036854775808 to 9223372036854775807",
                        )
                    })?;
                self.advance();
                Ok(push(nodes, ExpressionKind::Integer(value), span))
            }
            _ => Err(self.expected("a literal, variable name, or '('")),
        }
    }
}

fn is_type_close(kind: &TokenKind) -> bool {
    matches!(
        kind,
        TokenKind::Greater
            | TokenKind::ShiftRight
            | TokenKind::UnsignedRight
            | TokenKind::GreaterEqual
            | TokenKind::RightEqual
            | TokenKind::UnsignedEqual
    )
}

fn assignment_operator(kind: &TokenKind) -> Option<AssignmentOperator> {
    Some(match kind {
        TokenKind::Equal => AssignmentOperator::Set,
        TokenKind::PlusEqual => AssignmentOperator::Compound(BinaryOperator::Add),
        TokenKind::MinusEqual => AssignmentOperator::Compound(BinaryOperator::Subtract),
        TokenKind::StarEqual => AssignmentOperator::Compound(BinaryOperator::Multiply),
        TokenKind::SlashEqual => AssignmentOperator::Compound(BinaryOperator::Divide),
        TokenKind::PercentEqual => AssignmentOperator::Compound(BinaryOperator::Remainder),
        TokenKind::AndEqual => AssignmentOperator::Compound(BinaryOperator::BitAnd),
        TokenKind::OrEqual => AssignmentOperator::Compound(BinaryOperator::BitOr),
        TokenKind::XorEqual => AssignmentOperator::Compound(BinaryOperator::BitXor),
        TokenKind::LeftEqual => AssignmentOperator::Compound(BinaryOperator::ShiftLeft),
        TokenKind::RightEqual => AssignmentOperator::Compound(BinaryOperator::ShiftRight),
        TokenKind::UnsignedEqual => AssignmentOperator::Compound(BinaryOperator::UnsignedRight),
        _ => return None,
    })
}

fn reduce_binary(
    nodes: &mut Vec<ExpressionNode>,
    operands: &mut Vec<usize>,
    operator: BinaryOperator,
    span: Span,
) {
    let right = operands.pop().unwrap();
    let left = operands.pop().unwrap();
    operands.push(binary(nodes, left, operator, right, span));
}

fn integer_magnitude(digits: &str) -> Option<u64> {
    if let Some(digits) = digits
        .strip_prefix("0x")
        .or_else(|| digits.strip_prefix("0X"))
    {
        u64::from_str_radix(digits, 16).ok()
    } else if let Some(digits) = digits
        .strip_prefix("0b")
        .or_else(|| digits.strip_prefix("0B"))
    {
        u64::from_str_radix(digits, 2).ok()
    } else {
        digits.parse().ok()
    }
}

fn infix_operator(kind: &TokenKind) -> Option<(BinaryOperator, u8)> {
    Some(match kind {
        TokenKind::BitOr => (BinaryOperator::BitOr, 1),
        TokenKind::BitXor => (BinaryOperator::BitXor, 2),
        TokenKind::BitAnd => (BinaryOperator::BitAnd, 3),
        TokenKind::ShiftLeft => (BinaryOperator::ShiftLeft, 4),
        TokenKind::ShiftRight => (BinaryOperator::ShiftRight, 4),
        TokenKind::UnsignedRight => (BinaryOperator::UnsignedRight, 4),
        TokenKind::Plus => (BinaryOperator::Add, 5),
        TokenKind::Minus => (BinaryOperator::Subtract, 5),
        TokenKind::Star => (BinaryOperator::Multiply, 6),
        TokenKind::Slash => (BinaryOperator::Divide, 6),
        TokenKind::Percent => (BinaryOperator::Remainder, 6),
        _ => return None,
    })
}

fn comparison_operator(kind: &TokenKind) -> Option<BinaryOperator> {
    Some(match kind {
        TokenKind::EqualEqual => BinaryOperator::Equal,
        TokenKind::NotEqual => BinaryOperator::NotEqual,
        TokenKind::Less => BinaryOperator::Less,
        TokenKind::LessEqual => BinaryOperator::LessEqual,
        TokenKind::Greater => BinaryOperator::Greater,
        TokenKind::GreaterEqual => BinaryOperator::GreaterEqual,
        _ => return None,
    })
}

fn logical(
    nodes: &mut Vec<ExpressionNode>,
    left: usize,
    operator: LogicalOperator,
    right: usize,
    operator_span: Span,
) -> usize {
    let span = Span::new(nodes[left].span.start, nodes[right].span.end);
    push(
        nodes,
        ExpressionKind::Logical {
            left,
            operator,
            right,
            operator_span,
        },
        span,
    )
}

fn push(nodes: &mut Vec<ExpressionNode>, kind: ExpressionKind, span: Span) -> usize {
    let id = nodes.len();
    nodes.push(ExpressionNode { kind, span });
    id
}

fn binary(
    nodes: &mut Vec<ExpressionNode>,
    left: usize,
    operator: BinaryOperator,
    right: usize,
    operator_span: Span,
) -> usize {
    let span = Span::new(nodes[left].span.start, nodes[right].span.end);
    push(
        nodes,
        ExpressionKind::Binary {
            left,
            operator,
            right,
            operator_span,
        },
        span,
    )
}

#[cfg(test)]
mod punctuation_diagnostic_tests {
    #[test]
    fn missing_statement_terminator_points_at_next_token() {
        let source = "bind count = 4\nprint(count);";
        let diag = crate::parse(source).unwrap_err();
        assert_eq!(&source[diag.span.start..diag.span.end], "print");
        assert!(diag.help.unwrap().contains("insert ';'"));
    }

    #[test]
    fn stray_closer_is_not_treated_as_a_missing_statement_terminator() {
        let source = "bind count = 4];";
        let diag = crate::parse(source).unwrap_err();
        assert_eq!(&source[diag.span.start..diag.span.end], "]");
        let help = diag.help.unwrap();
        assert!(help.contains("extra delimiter"));
        assert!(!help.contains("insert ';'"));
    }

    #[test]
    fn missing_nested_block_closer_points_back_to_the_innermost_opener() {
        let source = "if true {\n    while false {\n        print(1);";
        let diag = crate::parse(source).unwrap_err();
        assert_eq!(diag.span.start, source.len());
        assert_eq!(diag.span.end, source.len());
        assert_eq!(diag.related.len(), 1);
        assert_eq!(diag.related[0].span.start, source.rfind('{').unwrap());
        assert_eq!(diag.related[0].span.end, diag.related[0].span.start + 1);
    }

    #[test]
    fn missing_call_parenthesis_gives_a_closing_delimiter_hint() {
        let source = "print(14;";
        let diag = crate::parse(source).unwrap_err();
        assert_eq!(&source[diag.span.start..diag.span.end], ";");
        assert!(diag.help.unwrap().contains("with ')'"));
    }
}
