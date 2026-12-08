use scarp::{
    ast::{Expression, ExpressionKind, PrintArgument, Statement},
    diagnostics::DiagnosticKind,
};

const OPS: [(&str, u8); 11] = [
    ("|", 1),
    ("^", 2),
    ("&", 3),
    ("<<", 4),
    (">>", 4),
    (">>>", 4),
    ("+", 5),
    ("-", 5),
    ("*", 6),
    ("/", 6),
    ("%", 6),
];
const TERMS: [&str; 4] = ["97", "19", "7", "2"];

// A split at the rightmost weakest operator gives the left-associated tree
// without using any of the compiler's infix dispatch or reduction machinery.
fn oracle(operators: &[(&str, u8)], terms: &[&str]) -> String {
    if operators.is_empty() {
        return terms[0].into();
    }
    let split = (0..operators.len())
        .min_by_key(|&index| (operators[index].1, std::cmp::Reverse(index)))
        .unwrap();
    format!(
        "({} {} {})",
        oracle(&operators[..split], &terms[..split + 1]),
        operators[split].0,
        oracle(&operators[split + 1..], &terms[split + 1..]),
    )
}

fn signature(expression: &Expression, node: usize, source: &str) -> String {
    match expression.nodes()[node].kind {
        ExpressionKind::Binary {
            left,
            right,
            operator_span,
            ..
        } => {
            let span = expression.nodes()[node].span;
            assert_eq!(span.start, expression.nodes()[left].span.start);
            assert_eq!(span.end, expression.nodes()[right].span.end);
            assert!(expression.nodes()[left].span.end <= operator_span.start);
            assert!(operator_span.end <= expression.nodes()[right].span.start);
            format!(
                "({} {} {})",
                signature(expression, left, source),
                &source[operator_span.start..operator_span.end],
                signature(expression, right, source),
            )
        }
        ExpressionKind::Integer(value) => value.to_string(),
        ref kind => panic!("unexpected expression {kind:?}"),
    }
}

#[test]
fn all_three_operator_forms_follow_the_independent_precedence_oracle() {
    for a in OPS {
        for b in OPS {
            for c in OPS {
                let operators = [a, b, c];
                let source = format!("// नमस्ते 🧪\nbind value=97 {} 19 {} 7 {} 2;", a.0, b.0, c.0);
                let tree = scarp::parse(&source).unwrap();
                let Statement::Declaration {
                    initializer: expression,
                    ..
                } = &tree.statements[0]
                else {
                    panic!("expected binding");
                };
                assert_eq!(
                    signature(expression, expression.root(), &source),
                    oracle(&operators, &TERMS),
                    "{source}",
                );
            }
        }
    }
}

#[test]
fn flat_chain_rise_and_fall_preserve_integer_results() {
    let source = "print(100/5/2-4-1, 91-7*6+8/2, 8 | 4 ^ 3 & 7 << 1 + 2 * 3);";
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    assert_eq!(output, b"5 53 12\n");
}

#[test]
fn error_stays_at_the_missing_operand_after_a_precedence_rise() {
    for source in ["print(1+2*);", "print(9-8+7/);", "print(1<<2+3*);"] {
        let diagnostic = scarp::parse(source).unwrap_err();
        assert_eq!(diagnostic.kind, DiagnosticKind::UnexpectedToken);
        let span = diagnostic.span;
        assert_eq!(&source[span.start..span.end], ")");
    }
}

#[test]
fn repeated_equal_precedence_uses_iterative_expression_nodes() {
    let source = format!("print(1{});", "+1".repeat(4096));
    let tree = scarp::parse(&source).unwrap();
    let expression = match &tree.statements[0] {
        Statement::Println {
            argument: PrintArgument::Expression(expression),
            ..
        } => expression,
        other => panic!("unexpected print syntax {other:?}"),
    };
    let mut current = expression.root();
    let mut binary_nodes = 0;
    while let ExpressionKind::Binary { left, right, .. } = expression.nodes()[current].kind {
        assert!(matches!(
            expression.nodes()[right].kind,
            ExpressionKind::Integer(1)
        ));
        current = left;
        binary_nodes += 1;
    }
    assert_eq!(binary_nodes, 4096);
}

#[test]
fn each_tier_and_long_falls_preserve_every_tree_edge_and_byte_span() {
    let mut sequences = vec![
        // Every pending slot is occupied before these drops, replacements
        // and rises. Equal substitutions exercise left association too.
        vec![
            OPS[0], OPS[1], OPS[2], OPS[3], OPS[6], OPS[8], OPS[9], OPS[1], OPS[6], OPS[0],
        ],
        vec![OPS[0], OPS[1], OPS[2], OPS[3], OPS[6], OPS[8]],
        vec![
            OPS[3], OPS[8], OPS[2], OPS[6], OPS[1], OPS[10], OPS[0], OPS[8],
        ],
    ];
    let mut state = 0x6c65_7665_6c73_u64;
    for length in (6..=20).cycle().take(2048) {
        let mut operators = Vec::new();
        for _ in 0..length {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            operators.push(OPS[state as usize % OPS.len()]);
        }
        sequences.push(operators);
    }
    for operators in sequences {
        let terms = (0..=operators.len())
            .map(|offset| offset.to_string())
            .collect::<Vec<_>>();
        let mut source = String::from("// नमस्ते 🧪\r\nbind value=");
        for (term, (operator, _)) in terms.iter().zip(&operators) {
            source.push_str(term);
            source.push(' ');
            source.push_str(operator);
            source.push(' ');
        }
        source.push_str(terms.last().unwrap());
        source.push(';');
        let tree = scarp::parse(&source).unwrap();
        let Statement::Declaration { initializer, .. } = &tree.statements[0] else {
            panic!("expected binding");
        };
        let terms = terms.iter().map(String::as_str).collect::<Vec<_>>();
        assert_eq!(
            signature(initializer, initializer.root(), &source),
            oracle(&operators, &terms),
            "{source}"
        );
    }
}

#[test]
fn mixed_operator_continuations_are_independent_in_nested_expressions() {
    let source = r#"pure funcra keep(x: integer) -> integer { return x; }
bind xs = [array: 2 + 3 * 4, 100 / 5 + 1 * 4];
print(8 | 4 ^ 3 & 7 << 1 + 2 * 3,
      1 + keep(3 + xs[0 + 1 * 0] * 2) * 4,
      (((((2 + 3 * 4) ^ (6 & 3)) + 5 * 2))));"#;
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    assert_eq!(output, b"12 125 22\n");
}
