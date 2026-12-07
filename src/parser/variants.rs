use super::*;
use crate::ast::{
    MatchArm, MatchLiteral, MatchStatement, TypeAnnotation, VariantCase, VariantConstructor,
    VariantDeclaration,
};
use crate::types::MAX_VARIANT_CASES;

impl Parser<'_> {
    #[inline(never)]
    pub(super) fn variant_into(
        &mut self,
        statements: &mut Vec<Statement>,
        in_block: bool,
    ) -> Result<(), ParseError> {
        if in_block {
            return Err(ParseError::new(
                DiagnosticKind::VariantDefinition,
                self.current().unwrap().span,
                "variant declarations are allowed only at file scope",
            ));
        }
        statements.push(Statement::Variant(Box::new(self.variant_declaration()?)));
        Ok(())
    }

    pub(super) fn variant_declaration(&mut self) -> Result<VariantDeclaration, ParseError> {
        let start = self.current().unwrap().span.start;
        self.advance();
        let (name, name_span) = self.identifier()?;
        let cases_open = self.punctuation(TokenKind::LeftBrace, "'{' after the variant name")?;
        let mut cases = Vec::new();
        while !self.at(&TokenKind::RightBrace) {
            self.require_delimited_continuation(
                cases_open,
                &TokenKind::RightBrace,
                "the variant declaration",
                "a variant case or '}'",
            )?;
            let (tag, span) = self.identifier().map_err(|error| {
                error.with_syntax_context(|| "a variant case starts with its case name")
            })?;
            if cases.len() >= MAX_VARIANT_CASES {
                return Err(ParseError::new(
                    DiagnosticKind::VariantDefinition,
                    span,
                    "variants support at most 32 cases",
                ));
            }
            let payload = if self.at(&TokenKind::LeftParen) {
                let payload_open = self.punctuation(TokenKind::LeftParen, "'('")?;
                self.require_delimited_continuation(
                    payload_open,
                    &TokenKind::RightParen,
                    "the variant payload type",
                    "a payload type",
                )?;
                if self.at(&TokenKind::RightParen) {
                    return Err(Self::with_delimiter_context(
                        self.expected("a payload type")
                            .with_help("omit parentheses when declaring a case without a payload"),
                        payload_open,
                        "the variant payload type",
                    ));
                }
                let start = self
                    .current()
                    .ok_or_else(|| self.expected("the variant payload type"))?
                    .span
                    .start;
                let kind = self.value_type(TypeSite::VariantPayload)?;
                let span = Span::new(start, self.type_end);
                self.close_delimiter(
                    TokenKind::RightParen,
                    "')' after the payload type",
                    payload_open,
                    "the variant payload type",
                )?;
                Some(TypeAnnotation { kind, span })
            } else {
                None
            };
            cases.push(VariantCase {
                name: tag,
                span,
                payload,
            });
            if !self.at(&TokenKind::Comma) {
                if matches!(
                    self.current().map(|token| &token.kind),
                    Some(TokenKind::Identifier(_))
                ) {
                    return Err(Self::with_delimiter_context(
                        self.expected("',' between variant cases")
                            .with_help("separate variant cases with ','"),
                        cases_open,
                        "the variant declaration",
                    ));
                }
                break;
            }
            self.advance();
        }
        let end = self
            .close_delimiter(
                TokenKind::RightBrace,
                "'}'",
                cases_open,
                "the variant declaration",
            )?
            .end;
        if cases.is_empty() {
            return Err(ParseError::new(
                DiagnosticKind::VariantDefinition,
                name_span,
                "a variant must declare at least one case",
            ));
        }
        Ok(VariantDeclaration {
            name,
            name_span,
            cases,
            span: Span::new(start, end),
        })
    }

    pub(super) fn variant_literal_start(&self) -> bool {
        if !self.keyword_then_identifier("new") {
            return false;
        }
        let mut after_name = self.cursor + 2;
        if self.builtin_variant_annotation_at(self.cursor + 1) {
            // The prefix is unambiguous: a nominal record constructor needs
            // '{', and a nominal variant needs '::'. Let the real type parser
            // enforce its structural limits rather than scanning to the '>'.
            return true;
        }
        if self
            .tokens
            .get(after_name)
            .is_some_and(|t| t.kind == TokenKind::Dot)
        {
            after_name += 2;
        }
        self.tokens
            .get(after_name)
            .is_some_and(|token| token.kind == TokenKind::Colon)
    }

    fn builtin_variant_annotation_at(&self, cursor: usize) -> bool {
        matches!(self.tokens.get(cursor..cursor + 2), Some([name, next])
            if matches!(&name.kind, TokenKind::Identifier(name) if name == "option" || name == "result")
                && next.kind == TokenKind::Less)
    }

    #[inline(never)]
    pub(super) fn variant_literal(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
    ) -> Result<usize, ParseError> {
        let opening = self.current().unwrap().span;
        self.expression_depth(depth, opening)?;
        self.advance();
        let built_in = self.builtin_variant_annotation_at(self.cursor);
        let (name, name_span, application) = if built_in {
            let start = self
                .current()
                .expect("specialization starts with a type")
                .span
                .start;
            let kind = self.value_type(TypeSite::VariantConstructor)?;
            let span = Span::new(start, self.type_end);
            match kind {
                SourceType::VariantRef(name) => (name.to_string(), span, None),
                SourceType::VariantApplication(_) => (kind.to_string(), span, Some(kind)),
                _ => unreachable!("option/result parser made a different type"),
            }
        } else {
            let (name, span) = self.qualified_identifier()?;
            (name, span, None)
        };
        let first_colon = self.punctuation(TokenKind::Colon, "'::' before the variant case")?;
        let second_colon = self
            .punctuation(TokenKind::Colon, "'::' before the variant case")
            .map_err(|error| error.with_help("write two adjacent colons before the case name"))?;
        if first_colon.end != second_colon.start {
            return Err(ParseError::new(
                DiagnosticKind::UnexpectedToken,
                Span::new(first_colon.start, second_colon.end),
                "variant case separator '::' must not contain whitespace or comments",
            )
            .with_help("write the two colons with nothing between them"));
        }
        let (tag, tag_span) = self.identifier()?;
        let payload_open = self.punctuation(TokenKind::LeftParen, "'(' after the variant case")?;
        self.require_delimited_continuation(
            payload_open,
            &TokenKind::RightParen,
            "the variant constructor payload",
            "a payload expression or ')'",
        )?;
        let payload = if self.at(&TokenKind::RightParen) {
            None
        } else {
            Some(self.logical_or(nodes, depth + 1)?)
        };
        if self.at(&TokenKind::Comma) {
            return Err(Self::with_delimiter_context(
                self.expected("')' after the payload").with_help(
                    "a case has at most one payload; use a tuple expression for multiple values",
                ),
                payload_open,
                "the variant constructor payload",
            ));
        }
        let end = self
            .close_delimiter(
                TokenKind::RightParen,
                "')' after the payload",
                payload_open,
                "the variant constructor payload",
            )?
            .end;
        Ok(push(
            nodes,
            ExpressionKind::Variant(Box::new(VariantConstructor {
                name,
                name_span,
                application,
                tag,
                tag_span,
                payload,
            })),
            Span::new(opening.start, end),
        ))
    }

    pub(super) fn match_start(&self) -> bool {
        self.keyword("match")
            && self
                .tokens
                .get(self.cursor + 1)
                .is_some_and(|t| matches!(&t.kind, TokenKind::Identifier(name) if name == "on"))
    }

    #[inline(never)]
    pub(super) fn match_into(
        &mut self,
        statements: &mut Vec<Statement>,
        depth: usize,
    ) -> Result<(), ParseError> {
        let start = self.current().unwrap().span.start;
        self.advance();
        self.advance();
        let subject = self.expression()?;
        let match_open = self.punctuation(TokenKind::LeftBrace, "'{' before the match cases")?;
        let mut arms = Vec::new();
        while self.keyword("case") {
            let arm_start = self.current().unwrap().span.start;
            self.advance();
            // The arm cap is already decided by the 'case' token. Do not
            // clone a large decoded text label or parse a number past it.
            if arms.len() > MAX_VARIANT_CASES {
                let span = self.match_arm_label_span(arm_start);
                return Err(ParseError::new(
                    DiagnosticKind::MatchCoverage,
                    span,
                    "match supports at most 33 arms",
                ));
            }
            let (tag, tag_span, literal) = self.match_arm_label()?;
            let payload = if self.at(&TokenKind::LeftParen) {
                let payload_open = self.punctuation(TokenKind::LeftParen, "'('")?;
                self.require_delimited_continuation(
                    payload_open,
                    &TokenKind::RightParen,
                    "the match payload pattern",
                    "a payload pattern",
                )?;
                if self.at(&TokenKind::RightParen) {
                    return Err(Self::with_delimiter_context(
                        self.expected("a payload pattern").with_help(
                            "use '_' to ignore a payload, or omit parentheses for a payloadless case",
                        ),
                        payload_open,
                        "the match payload pattern",
                    ));
                }
                let pattern = self.binding_pattern().map_err(|error| {
                    error.with_syntax_context(|| {
                        "bind the payload with a name, '_', or a nested pattern"
                    })
                })?;
                if self.at(&TokenKind::Comma) {
                    return Err(Self::with_delimiter_context(
                        self.expected("')' after the payload pattern").with_help(
                            "bind the single payload with a nested tuple pattern such as case Ready((x, y))",
                        ),
                        payload_open,
                        "the match payload pattern",
                    ));
                }
                self.close_delimiter(
                    TokenKind::RightParen,
                    "')' after the payload pattern",
                    payload_open,
                    "the match payload pattern",
                )?;
                Some(pattern)
            } else {
                None
            };
            let (body, body_span) = self.block(depth)?;
            arms.push(MatchArm {
                tag,
                literal,
                tag_span,
                payload,
                statements: body,
                span: Span::new(arm_start, body_span.end),
            });
        }
        let end = self
            .close_delimiter(
                TokenKind::RightBrace,
                "'case' or '}' in match",
                match_open,
                "the match cases",
            )?
            .end;
        if arms.is_empty() {
            return Err(ParseError::new(
                DiagnosticKind::MatchCoverage,
                Span::new(start, end),
                "match requires at least one case",
            ));
        }
        statements.push(Statement::Match(Box::new(MatchStatement {
            subject,
            arms,
            span: Span::new(start, end),
        })));
        Ok(())
    }
    fn match_arm_label_span(&self, arm_start: usize) -> Span {
        let Some(token) = self.current() else {
            return Span::new(arm_start, arm_start);
        };
        // A signed integer label is two tokens with one logical span.
        if token.kind == TokenKind::Minus {
            if let Some(Token {
                kind: TokenKind::Integer(_),
                span,
            }) = self.tokens.get(self.cursor + 1)
            {
                return Span::new(token.span.start, span.end);
            }
        }
        token.span
    }

    fn match_arm_label(&mut self) -> Result<(String, Span, Option<MatchLiteral>), ParseError> {
        let label = match self.current() {
            Some(Token {
                kind: TokenKind::Integer(digits),
                span,
            }) => {
                let value = integer_magnitude(digits)
                    .and_then(|value| i64::try_from(value).ok())
                    .ok_or_else(|| Self::invalid_match_integer(*span))?;
                (String::new(), *span, Some(MatchLiteral::Integer(value)))
            }
            Some(Token {
                kind: TokenKind::Minus,
                span,
            }) => {
                let start = span.start;
                self.advance();
                let Some(Token {
                    kind: TokenKind::Integer(digits),
                    span,
                }) = self.current()
                else {
                    return Err(self.expected("an integer literal after '-' in a match case"));
                };
                let whole = Span::new(start, span.end);
                let value = integer_magnitude(digits)
                    .and_then(|magnitude| {
                        if magnitude == (1_u64 << 63) {
                            Some(i64::MIN)
                        } else {
                            i64::try_from(magnitude).ok().map(|number| -number)
                        }
                    })
                    .ok_or_else(|| Self::invalid_match_integer(whole))?;
                (String::new(), whole, Some(MatchLiteral::Integer(value)))
            }
            Some(Token {
                kind: TokenKind::String(value),
                span,
            }) => (
                String::new(),
                *span,
                Some(MatchLiteral::Text(value.clone())),
            ),
            _ => {
                let (name, span) = self.identifier()?;
                return Ok((name, span, None));
            }
        };
        self.advance();
        Ok(label)
    }

    fn invalid_match_integer(span: Span) -> ParseError {
        ParseError::new(
            DiagnosticKind::InvalidInteger,
            span,
            "match literal is outside the signed 64-bit integer range",
        )
    }
}
