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
        self.punctuation(TokenKind::LeftBrace, "'{' after the variant name")?;
        let mut cases = Vec::new();
        while !self.at(&TokenKind::RightBrace) {
            let (tag, span) = self.identifier()?;
            if cases.len() >= MAX_VARIANT_CASES {
                return Err(ParseError::new(
                    DiagnosticKind::VariantDefinition,
                    span,
                    "variants support at most 32 cases",
                ));
            }
            let payload = if self.at(&TokenKind::LeftParen) {
                let opening = self.punctuation(TokenKind::LeftParen, "'('")?;
                let start = self.current().map_or(opening.end, |token| token.span.start);
                let kind = self.value_type(false)?;
                let span = Span::new(start, self.type_end);
                self.punctuation(TokenKind::RightParen, "')' after the payload type")?;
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
                break;
            }
            self.advance();
        }
        let end = self.punctuation(TokenKind::RightBrace, "'}'")?.end;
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
            .get(after_name..after_name + 2)
            .is_some_and(|tokens| {
                tokens[0].kind == TokenKind::Colon
                    && tokens[1].kind == TokenKind::Colon
                    && tokens[0].span.end == tokens[1].span.start
            })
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
            let kind = self.value_type(false)?;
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
        let colon = self.punctuation(TokenKind::Colon, "'::' before the variant case")?;
        if !self
            .current()
            .is_some_and(|token| token.kind == TokenKind::Colon && token.span.start == colon.end)
        {
            return Err(self.expected("adjacent ':' completing '::' before the variant case"));
        }
        self.advance();
        let (tag, tag_span) = self.identifier()?;
        self.punctuation(TokenKind::LeftParen, "'(' after the variant case")?;
        let payload = if self.at(&TokenKind::RightParen) {
            None
        } else {
            Some(self.logical_or(nodes, depth + 1)?)
        };
        let end = self
            .punctuation(TokenKind::RightParen, "')' after the payload")?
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
        self.punctuation(TokenKind::LeftBrace, "'{' before the match cases")?;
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
                self.advance();
                let pattern = self.binding_pattern()?;
                self.punctuation(TokenKind::RightParen, "')' after the payload pattern")?;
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
            .punctuation(TokenKind::RightBrace, "'case' or '}' in match")?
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
