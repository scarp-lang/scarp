use scarp::{
    ast::ExpressionKind,
    diagnostics::DiagnosticKind,
    modules::{self, MemorySourceLoader, ModuleLimits},
    resolver::ExpressionContext,
    types::{FunctionEffect, PrimitiveType as P, TypeId, TypeKind, TypeLimits},
};

const SOURCE: &str = r#"
bind a: u8 = to_u8(128);
bind b: u8 = to_u8(1);
bind c: u8 = to_u8(to_u16(2));
bind d: u128 = to_u128(2);
bind n = bits_count_ones(a);
bind first = bits_rotate_left(a, 1);
bind second = bits_rotate_right(b, 1);
bind third = bits_rotate_left(d, 1);
bind f = overflowing_add(a, b);
bind g = overflowing_sub(b, a);
bind plain = bits_count_ones(1);
print(n, first, second, third, f, g, plain, c);
"#;

#[test]
fn resolved_fixed_overloads_expose_interned_exact_signatures() {
    let program = scarp::compile(SOURCE).unwrap();
    let mut casts = Vec::new();
    let mut counts = Vec::new();
    let mut rotates = Vec::new();
    let mut reporting = Vec::new();

    for expression in program.typed_expressions() {
        let nodes: Vec<_> = expression.nodes().collect();
        for node in &nodes {
            let ExpressionKind::UserCall {
                name, arguments, ..
            } = node.syntax
            else {
                continue;
            };
            let group = match name.as_str() {
                "to_u8" => &mut casts,
                "bits_count_ones" => &mut counts,
                "bits_rotate_left" | "bits_rotate_right" => &mut rotates,
                "overflowing_add" | "overflowing_sub" => &mut reporting,
                _ => continue,
            };
            let id = node.call_signature.expect("resolved callable type");
            let Some(TypeKind::Function {
                parameters,
                result,
                effect,
            }) = program.type_registry().get(id)
            else {
                panic!("{name} has no function type");
            };
            let expected: Vec<_> = arguments
                .iter()
                .map(|arg| nodes[arg.expression].kind)
                .collect();
            assert_eq!(parameters.as_ref(), expected, "{name}");
            assert_eq!(*result, node.kind, "{name}");
            assert_eq!(*effect, FunctionEffect::Pure, "{name}");
            group.push(id);
        }
    }
    assert_eq!(casts.len(), 3);
    assert_eq!(casts[0], casts[1]);
    assert_ne!(
        casts[0], casts[2],
        "u16 and integer conversions are distinct"
    );
    assert_eq!(counts.len(), 2);
    assert_ne!(counts[0], counts[1], "fixed and plain integer are distinct");
    assert_eq!(rotates.len(), 3);
    assert_eq!(rotates[0], rotates[1]);
    assert_ne!(rotates[0], rotates[2]);
    assert_eq!(reporting.len(), 2);
    assert_eq!(reporting[0], reporting[1]);

    let Some(TypeKind::Function { result, .. }) = program.type_registry().get(reporting[0]) else {
        unreachable!();
    };
    assert!(matches!(
        program.type_registry().get(*result),
        Some(TypeKind::Tuple(elements)) if elements.as_ref() == [P::U8.id(), P::Boolean.id()]
    ));

    let mut out = Vec::new();
    scarp::interpreter::execute(&program, &mut out).unwrap();
    assert_eq!(out, b"1 1 128 4 (129, false) (129, true) 1 2\n");
}

#[test]
fn distinct_signatures_respect_type_and_arity_limits_at_the_call_site() {
    let once = "print(to_u8(1), to_u8(2));";
    let two = "print(to_u8(1), to_u16(2));";
    let limits = TypeLimits {
        max_types: P::ALL.len() + 1,
        ..TypeLimits::default()
    };
    scarp::compile_with_type_limits(once, limits).unwrap();
    let error = scarp::compile_with_type_limits(two, limits).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::TypeComplexity);
    assert_eq!(&two[error.span.start..error.span.end], "to_u16(2)");

    let rotate = "print(bits_rotate_left(to_u8(1), 1));";
    let error = scarp::compile_with_type_limits(
        rotate,
        TypeLimits {
            max_arity: 1,
            ..TypeLimits::default()
        },
    )
    .unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::TypeComplexity);
    assert_eq!(
        &rotate[error.span.start..error.span.end],
        "bits_rotate_left(to_u8(1), 1)"
    );
}

#[test]
fn contract_default_and_body_fixed_calls_keep_their_own_types() {
    let program = scarp::compile(
        "pure funcra f(x:u8=to_u8(1))->u8
             needs bits_count_ones(x) >= 0;
             ensures bits_count_ones(result) <= 8;
             { return bits_rotate_left(x,1); }
         print(f());",
    )
    .unwrap();
    let calls: Vec<(ExpressionContext, TypeId)> = program
        .typed_expressions()
        .flat_map(|expr| {
            expr.nodes()
                .filter_map(|node| node.call_signature)
                .map(|id| (expr.context(), id))
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(calls.len(), 5);
    assert!(matches!(
        calls[1].0,
        ExpressionContext::ParameterDefault { parameter: 0, .. }
    ));
    assert!(matches!(
        calls[2].0,
        ExpressionContext::Contract {
            postcondition: false,
            ..
        }
    ));
    assert!(matches!(
        calls[3].0,
        ExpressionContext::Contract {
            postcondition: true,
            ..
        }
    ));
    assert_eq!(calls[2].1, calls[3].1);
    assert!(matches!(calls[4].0, ExpressionContext::FunctionBody { .. }));
    assert_ne!(calls[1].1, calls[4].1);
}

#[test]
fn imported_fixed_calls_use_the_same_registry_and_execute_unchanged() {
    let mut loader = MemorySourceLoader::new();
    loader
        .insert(
            "main.srp",
            r#"import "bit.srp" as b; print(b.reverse(to_u8(1)));"#,
        )
        .unwrap();
    loader
        .insert(
            "bit.srp",
            "pub pure funcra reverse(x:u8)->u8 { return bits_reverse(x); }",
        )
        .unwrap();
    let linked =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let id = linked
        .program()
        .typed_expressions()
        .find_map(|expr| {
            expr.nodes().find_map(|node| match node.syntax {
                ExpressionKind::UserCall { name, .. } if name == "bits_reverse" => {
                    node.call_signature
                }
                _ => None,
            })
        })
        .expect("type for imported fixed builtin");
    assert!(
        matches!(linked.program().type_registry().get(id), Some(TypeKind::Function { parameters, result, effect: FunctionEffect::Pure }) if parameters.as_ref() == [P::U8.id()] && *result == P::U8.id())
    );
    let mut out = Vec::new();
    scarp::interpreter::execute(linked.program(), &mut out).unwrap();
    assert_eq!(out, b"128\n");
}
