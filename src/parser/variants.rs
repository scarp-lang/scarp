use super::*;
use crate::ast::{
    MatchArm, MatchDecimalRange, MatchIntegerEndpoint, MatchIntegerRange, MatchLiteral,
    MatchStatement, TypeAnnotation, VariantCase, VariantConstructor, VariantDeclaration,
};
use crate::types::MAX_VARIANT_CASES;

fn match_integer(digits: &str, negative: bool, span: Span) -> Result<MatchLiteral, ParseError> {
    let (digits, radix) = integer_digits_and_radix(digits);
    let magnitude = u128::from_str_radix(digits, radix).map_err(|_| {
        ParseError::new(
            DiagnosticKind::InvalidInteger,
            span,
            "match integer literal requires valid digits and a magnitude fitting 128 bits",
        )
    })?;
    if negative && magnitude == (1_u128 << 63) {
        return Ok(MatchLiteral::Integer(i64::MIN));
    }
    if let Ok(number) = i64::try_from(magnitude) {
        return Ok(MatchLiteral::Integer(if negative {
            -number
        } else {
            number
        }));
    }
    Ok(MatchLiteral::WideInteger {
        negative,
        magnitude,
    })
}

#[derive(Clone, Copy)]
enum CaseNumber {
    Integer,
    Decimal,
}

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
                let kind = self.value_type(false)?;
                let span = Span::new(opening.end, self.type_end);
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
        let builtin = self.tokens.get(self.cursor + 1).is_some_and(|token| {
            matches!(&token.kind, TokenKind::Identifier(name) if name == "option" || name == "result")
        });
        if builtin
            && self
                .tokens
                .get(after_name)
                .is_some_and(|t| t.kind == TokenKind::Less)
        {
            // Recognize a fully closed, potentially nested type argument
            // group without confusing the case separator with type syntax.
            let mut nesting = 0usize;
            let mut closed = false;
            for (index, token) in self.tokens.iter().enumerate().skip(after_name).take(4096) {
                match token.kind {
                    TokenKind::Less => nesting += 1,
                    TokenKind::Greater if nesting > 0 => nesting -= 1,
                    TokenKind::ShiftRight if nesting >= 2 => nesting -= 2,
                    TokenKind::UnsignedRight if nesting >= 3 => nesting -= 3,
                    _ if nesting == 0 => return false,
                    _ => {}
                }
                if nesting == 0 {
                    after_name = index + 1;
                    closed = true;
                    break;
                }
            }
            if !closed {
                return false;
            }
        } else if self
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

    #[inline(never)]
    pub(super) fn variant_literal(
        &mut self,
        nodes: &mut Vec<ExpressionNode>,
        depth: usize,
    ) -> Result<usize, ParseError> {
        let opening = self.current().unwrap().span;
        self.expression_depth(depth, opening)?;
        self.advance();
        let built_in = self.current().is_some_and(|token| {
            matches!(&token.kind, TokenKind::Identifier(name) if name == "option" || name == "result")
        }) && self.tokens.get(self.cursor + 1).is_some_and(|token| token.kind == TokenKind::Less);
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
        self.punctuation(TokenKind::Colon, "'::' before the variant case")?;
        self.punctuation(TokenKind::Colon, "'::' before the variant case")?;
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

    fn match_number_token(
        &mut self,
        expected: Option<CaseNumber>,
    ) -> Result<(MatchLiteral, Span), ParseError> {
        let minus = self
            .current()
            .filter(|token| token.kind == TokenKind::Minus)
            .map(|token| token.span);
        if minus.is_some() {
            self.advance();
        }
        let expectation = || {
            self.expected(match (expected, minus.is_some()) {
                (Some(CaseNumber::Decimal), _) => {
                    "a decimal endpoint ending in 'd' after 'through' in a match case"
                }
                (_, true) => "an integer or decimal literal after '-' in a match case",
                _ => "an integer endpoint after 'through' in a match case",
            })
        };
        let token = self.current().cloned().ok_or_else(expectation)?;
        let whole = minus.map_or(token.span, |minus| Span::new(minus.start, token.span.end));
        let literal = match token.kind {
            TokenKind::Integer(digits) if !matches!(expected, Some(CaseNumber::Decimal)) => {
                match_integer(&digits, minus.is_some(), whole)?
            }
            TokenKind::Decimal(digits) if !matches!(expected, Some(CaseNumber::Integer)) => {
                let value = parse_decimal_literal(&digits, whole)?;
                let value = if minus.is_some() {
                    crate::decimal::Decimal::new(-value.coefficient(), value.scale())
                        .expect("negating a valid decimal preserves its bounds")
                } else {
                    value
                };
                MatchLiteral::Decimal(value)
            }
            _ => return Err(expectation()),
        };
        self.advance();
        Ok((literal, whole))
    }

    fn match_number_or_range(
        &mut self,
    ) -> Result<(String, Span, Option<MatchLiteral>), ParseError> {
        let (lower, lower_span) = self.match_number_token(None)?;
        if !self.keyword("through") {
            return Ok((String::new(), lower_span, Some(lower)));
        }
        self.advance();
        let number = if matches!(lower, MatchLiteral::Decimal(_)) {
            CaseNumber::Decimal
        } else {
            CaseNumber::Integer
        };
        let (upper, upper_span) = self.match_number_token(Some(number))?;
        let range = match (lower, upper) {
            (MatchLiteral::Decimal(lower), MatchLiteral::Decimal(upper)) => {
                MatchLiteral::DecimalRange(Box::new(MatchDecimalRange {
                    lower: (lower, lower_span),
                    upper: (upper, upper_span),
                }))
            }
            (lower, upper) => {
                let endpoint = |literal: MatchLiteral, span| {
                    let (negative, magnitude) =
                        literal.integer_parts().expect("parsed integer endpoint");
                    MatchIntegerEndpoint {
                        negative,
                        magnitude,
                        span,
                    }
                };
                MatchLiteral::IntegerRange(Box::new(MatchIntegerRange {
                    lower: endpoint(lower, lower_span),
                    upper: endpoint(upper, upper_span),
                }))
            }
        };
        Ok((
            String::new(),
            Span::new(lower_span.start, upper_span.end),
            Some(range),
        ))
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
            let (tag, tag_span, literal) = match self.current().cloned() {
                Some(Token {
                    kind: TokenKind::Integer(_) | TokenKind::Decimal(_) | TokenKind::Minus,
                    ..
                }) => self.match_number_or_range()?,
                Some(Token {
                    kind: TokenKind::String(value),
                    span,
                }) => {
                    self.advance();
                    (String::new(), span, Some(MatchLiteral::Text(value)))
                }
                _ => {
                    let (name, span) = self.identifier()?;
                    (name, span, None)
                }
            };
            if arms.len() > MAX_VARIANT_CASES {
                return Err(ParseError::new(
                    DiagnosticKind::MatchCoverage,
                    tag_span,
                    "match supports at most 33 arms",
                ));
            }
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
}
