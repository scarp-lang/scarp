use scarp::{
    ast::{ExpressionKind, Statement},
    diagnostics::DiagnosticKind as Kind,
    modules::{self, MemorySourceLoader, ModuleLimits},
    resolver::{CallableBindError, CallableCatalog, ExpressionContext},
    types::{PrimitiveType as P, TypeKind},
    ExecutionOptions,
};

fn run(source: &str) -> String {
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    String::from_utf8(output).unwrap()
}

#[test]
fn inference_handles_primitives_named_arguments_nested_calls_and_exact_collections() {
    let source = r#"
        pure funcra identity<T>(value: T) -> T { return value; }
        pure funcra pair<A, B>(a: A, b: B) -> tuple<A, B> { return (a, b); }
        pure funcra second<T>(items: array<T, 2>) -> T { return items[1]; }
        pure funcra values<T>(items: map<string, T>) -> list<T> {
            return map_values(items);
        }
        print(identity(100), identity("Scarp"), identity(true), identity(3.14));
        print(pair(b: "Scarp", a: identity::<integer>(7)));
        print(second([array: 10, 20]), values([map: "a": 8])[0]);
        print(identity::<list<array<integer, 0>>>([list: <array<integer, 0>>]));
        identity::<boolean>(false);
        print(3 < 4, 8 >> 1);
    "#;
    assert_eq!(
        run(source),
        "100 Scarp true 3.14\n(7, \"Scarp\")\n20 8\n[list: <array<integer, 0>>]\ntrue 4\n"
    );
}

#[test]
fn expected_type_and_defaults_select_a_specialization() {
    let source = r#"
        pure funcra vacant<T>() -> list<T> { return [list: <T>]; }
        pure funcra defaulted<T>(head: T, next: T = head) -> T
            ensures result == next;
        { bind local: T = next; return local; }
        pure funcra forwarded<T>() -> list<T> { return (vacant()); }
        bind from_annotation: list<string> = (vacant());
        bind from_components: tuple<list<boolean>, list<float>> = (vacant(), vacant());
        bind from_branch: list<string> = if true { vacant() } else { vacant() };
        print(from_annotation, forwarded::<integer>(), defaulted(29), list_len(from_branch));
        print(from_components);
        print(vacant::<record Item>());
        record Item { value: integer }
    "#;
    assert_eq!(run(source), "[list: <string>] [list: <integer>] 29 0\n([list: <boolean>], [list: <float>])\n[list: <record Item>]\n");
}

#[test]
fn collection_results_contextualize_nested_generic_calls_and_defaults() {
    let source = r#"
        pure funcra vacant<T>() -> list<T> { return [list: <T>]; }
        pure funcra lists<T>() -> list<list<T>> { return [list: <list<T>>]; }
        pure funcra mapping<K: MapKey, T>() -> map<K, list<T>> {
            return [map: <K, list<T>>];
        }
        pure funcra with_default<T>(v: T, items: array<list<T>, 1> = array_fill(vacant(), 1))
            -> array<list<T>, 1> { return items; }
        bind items: array<list<integer>, 2> = array_set(array_fill(vacant(), (2)), 0, vacant());
        bind pushed: list<list<string>> = list_push(lists(), vacant());
        bind keyed: map<string, list<boolean>> = map_set(mapping(), "usable", vacant());
        bind reversed: array<list<string>, 1> = array_reverse(array_fill(vacant(), 1));
        print(array_len(items), list_len(pushed), map_contains(keyed, "usable"), array_len(reversed));
        print(with_default(7)[0]);
    "#;
    assert_eq!(run(source), "2 1 true 1\n[list: <integer>]\n");
}

#[test]
fn collection_context_does_not_invent_lengths_or_bypass_shape_checking() {
    let prefix = "pure funcra vacant<T>() -> list<T> { return [list: <T>]; } ";
    for (expression, kind) in [
        (
            "bind a: array<list<integer>, 2> = array_fill(vacant(), 3);",
            Kind::GenericArguments,
        ),
        (
            "bind a: array<list<integer>, 2> = array_fill(vacant::<integer>(), 3);",
            Kind::TypeMismatch,
        ),
        (
            "bind a: array<list<integer>, 2> = array_fill(vacant(), 1 + 1);",
            Kind::GenericArguments,
        ),
        (
            "bind a: array<list<integer>, 2> = array_fill(vacant::<integer>(), 1 + 1);",
            Kind::ArrayLimit,
        ),
        (
            "bind a: array<list<integer>, 2> = array_fill(vacant::<string>(), 2);",
            Kind::TypeMismatch,
        ),
        ("bind a = array_fill(vacant(), 2);", Kind::GenericArguments),
    ] {
        let error = scarp::compile(&format!("{prefix}{expression}")).unwrap_err();
        assert_eq!(error.kind, kind, "{expression}: {error}");
    }
}

#[test]
fn constraints_keep_existing_precision_ordering_and_runtime_budget_rules() {
    let source = r#"
        pure funcra square<T: Numeric>(x: T) -> T { return x * x; }
        pure funcra maximum<T: Comparable>(x: T, y: T) -> T {
            if x > y { return x; }
            return y;
        }
        pure funcra use_both<T: Numeric>(x: T, y: T) -> T {
            return maximum(square(x), y);
        }
        print(square(5), square(0.1d), square(1.5), square(bigint("10000000000")));
        print(maximum((1, 3), (1, 9)), use_both(3, 7));
    "#;
    assert_eq!(
        run(source),
        "25 0.01 2.25 100000000000000000000\n(1, 9) 9\n"
    );
    let overflow = scarp::run(
        "pure funcra square<T: Numeric>(x:T)->T{return x*x;} print(square(9223372036854775807));",
        &mut Vec::new(),
    )
    .unwrap_err();
    assert!(
        matches!(overflow, scarp::RunError::Diagnostic(d) if d.kind == Kind::ArithmeticOverflow)
    );
}

#[test]
fn recursion_reuses_concrete_frames_and_preserves_returned_shared_values() {
    let source = r#"
        pure funcra left<T>(n: integer, value: T) -> T {
            if n == 0 { return value; }
            return right(n - 1, value);
        }
        pure funcra right<T>(n: integer, value: T) -> T {
            if n == 0 { return value; }
            return left::<T>(n - 1, value);
        }
        pure funcra countdown<T>(n: integer, value: T) -> T {
            if n == 0 { return value; }
            return countdown(n - 1, value);
        }
        funcra emit<T>(value: T) -> unit { print(value); }
        var source = [list: "Scarp"];
        bind saved = left(4, source);
        source = [list: "new"];
        emit(saved[0]);
        print(countdown(1000, "retained"), countdown(1, 13));
    "#;
    assert_eq!(run(source), "Scarp\nretained 13\n");
    let program = scarp::compile(source).unwrap();
    assert!(program.functions()[0..3].iter().all(|f| f.recursive));
    assert_eq!(program.functions()[0].callees, ["right"]);
}

#[test]
fn invalid_programs_report_the_right_generic_boundary() {
    let cases = [
        (
            "funcra f<T,T>(a:T)->T{return a;}",
            Kind::GenericDefinition,
            "duplicate type parameter",
        ),
        (
            "funcra f<T>(a:Other)->T{return a;}",
            Kind::GenericDefinition,
            "unknown type or type parameter",
        ),
        (
            "funcra f<T: Arithmetic>(a:T)->T{return a;}",
            Kind::GenericDefinition,
            "unknown constraint",
        ),
        (
            "funcra f<T>(a:T)->T{return a;} f::<integer,string>(1);",
            Kind::GenericArguments,
            "expects 1 type arguments",
        ),
        (
            "funcra f(a:integer)->integer{return a;} f::<integer>(1);",
            Kind::GenericArguments,
            "expects 0 type arguments",
        ),
        (
            "to_float::<integer>(1);",
            Kind::GenericArguments,
            "does not accept explicit",
        ),
        (
            "funcra f<T>(a:T,b:T)->T{return a;} f(1,2.0);",
            Kind::GenericArguments,
            "conflicting types for T",
        ),
        (
            "funcra f<T>(a:T,b:T)->T{return a;} f::<float>(1,2.0);",
            Kind::TypeMismatch,
            "expected float, found integer",
        ),
        (
            "funcra f<T>() -> list<T>{return [list:<T>];} print(f());",
            Kind::GenericArguments,
            "cannot infer type parameter T",
        ),
        (
            "funcra f<T: Numeric>(a:T)->T{return a*a;} f(\"text\");",
            Kind::GenericArguments,
            "requires Numeric, found string",
        ),
        (
            "funcra f<T: Comparable>(a:T)->T{return a;} f(true);",
            Kind::GenericArguments,
            "requires Comparable, found boolean",
        ),
        (
            "funcra f<T>(a:T)->T{return a+1;}",
            Kind::TypeMismatch,
            "found T",
        ),
        (
            "funcra f<T>(a:T)->T{return 1;}",
            Kind::InvalidReturn,
            "produce T",
        ),
        (
            "funcra f<T>(a:T)->T{return a;} pure funcra g()->integer{return f(1);}",
            Kind::ImpureFunction,
            "cannot call impure function",
        ),
    ];
    for (source, kind, message) in cases {
        let error = scarp::compile(source).unwrap_err();
        assert_eq!(error.kind, kind, "{source} {error:?}");
        assert!(error.message.contains(message), "{source} {error:?}");
        assert!(
            error.span.start < error.span.end && error.span.end <= source.len(),
            "{error:?}"
        );
    }
}

#[test]
fn reused_instances_are_hidden_from_source_metadata_and_host_templates_cannot_run() {
    let source = "pure funcra echo<T>(x:T)->T{return x;} pure funcra wrapper(x:integer)->integer{return echo(x);} echo(1); echo(2); echo(true);";
    let program = scarp::compile(source).unwrap();
    assert_eq!(program.functions().len(), 2);
    assert_eq!(program.generic_specialization_count(), 2);
    assert!(program.function_type_id(2).is_none());
    let template = program
        .type_registry()
        .get(program.function_type_id(0).unwrap());
    assert!(
        matches!(template, Some(TypeKind::Function { parameters, .. })
        if matches!(program.type_registry().get(parameters[0]), Some(TypeKind::Parameter { .. })))
    );
    let signatures: Vec<_> = program
        .typed_expressions()
        .filter(|expr| expr.context() == ExpressionContext::Entry)
        .flat_map(|expr| {
            expr.nodes()
                .filter_map(|node| node.call_signature)
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(signatures.len(), 3);
    assert_eq!(signatures[0], signatures[1]);
    assert_ne!(signatures[1], signatures[2]);
    assert_eq!(signatures[0], program.function_type_id(1).unwrap());
    let catalog = CallableCatalog::from_program(program);
    assert_eq!(
        catalog.bind_exact(0).unwrap_err(),
        CallableBindError::GenericFunction(0)
    );
    let wrapper = catalog.bind_exact(1).unwrap();
    assert_eq!(
        wrapper
            .invoke_with_io_and_options(
                vec![scarp::value::Value::Integer(42)],
                &mut Vec::new(),
                &mut Vec::new(),
                ExecutionOptions::default()
            )
            .unwrap(),
        scarp::value::Value::Integer(42)
    );
}

#[test]
fn linked_generic_calls_resolve_type_arguments_and_byte_spans() {
    let mut loader = MemorySourceLoader::new();
    let entry = r#"import "lib.srp" as lib;
        bind value = lib.echo::<record lib.Item>(new lib.Item { value: "Scarp" });
        print(value);"#;
    loader.insert("main.srp", entry).unwrap();
    loader.insert("lib.srp", "// 🌍\r\npub record Item { value: string }\r\npub pure funcra echo<T>(x: T) -> T { return x; }").unwrap();
    let linked =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    linked
        .execute(&mut out, &mut err, ExecutionOptions::default())
        .unwrap();
    assert!(String::from_utf8(out).unwrap().contains("Scarp"));
    assert!(err.is_empty());
    let parsed =
        scarp::parse("// 🌍\r\nbind value = echo::<list<list<integer>>>([list: <list<integer>>]);")
            .unwrap();
    let Statement::Declaration {
        initializer: expression,
        ..
    } = &parsed.statements[0]
    else {
        panic!("expected binding");
    };
    let ExpressionKind::UserCall {
        type_arguments: Some(type_arguments),
        ..
    } = &expression.nodes()[expression.root()].kind
    else {
        panic!("expected call");
    };
    assert_eq!(type_arguments[0].kind.to_string(), "list<list<integer>>");
    let source = "// 🌍\r\nbind value = echo::<list<list<integer>>>([list: <list<integer>>]);";
    let span = type_arguments[0].span;
    assert_eq!(&source[span.start..span.end], "list<list<integer>>");
}

#[test]
fn repeated_specializations_and_type_growth_have_bounded_outcomes() {
    let mut repeated = String::from("pure funcra f<T>(x:T)->T{return x;}\n");
    for _ in 0..1500 {
        repeated.push_str("f(1);\n");
    }
    assert_eq!(
        scarp::compile(&repeated)
            .unwrap()
            .generic_specialization_count(),
        1
    );

    let mut varied = String::from("pure funcra f<T>(x:T)->T{return x;}\n");
    for length in 0..257 {
        varied.push_str(&format!(
            "pure funcra use_{length}(x:array<integer,{length}>)->integer {{ f(x); return 0; }}\n"
        ));
    }
    assert_eq!(
        scarp::compile(&varied).unwrap_err().kind,
        Kind::GenericLimit
    );

    let error =
        scarp::compile("pure funcra grow<T>(x:T)->unit { grow((x,)); } grow(1);").unwrap_err();
    assert!(matches!(error.kind, Kind::GenericLimit | Kind::TupleLimit));
    assert!(error
        .related
        .iter()
        .any(|r| r.message.contains("specialization")));

    let result =
        scarp::compile("pure funcra f<T>(x:T)->tuple<T,T>{return (x,x);} bind y=f(false);")
            .unwrap();
    assert_eq!(
        result.binding_types()[0].tuple_elements().unwrap(),
        &[P::Boolean, P::Boolean]
    );
}

#[test]
fn abstract_signature_ids_remain_lexical_and_call_sites_show_the_substitution() {
    let source = "pure funcra first<T>(x:T)->T{return second(x);} pure funcra second<T>(x:T)->T{return x;} print(first(1));";
    let program = scarp::compile(source).unwrap();
    let other = scarp::compile(source).unwrap();
    assert_ne!(program.functions()[0].result, program.functions()[1].result);
    assert_ne!(program.functions()[0].result, other.functions()[0].result);
    let typed = program
        .typed_expressions()
        .find(|e| e.context() == ExpressionContext::FunctionBody { function: 0 })
        .unwrap();
    let node = typed.nodes().find(|n| n.call_signature.is_some()).unwrap();
    assert!(matches!(
        program.type_registry().get(node.call_signature.unwrap()),
        Some(TypeKind::Function { result, .. }) if *result == node.kind
    ));
    assert_eq!(program.generic_specialization_count(), 2);
}

#[test]
fn specialized_collection_shape_failure_precedes_execution() {
    let source = r#"
        pure funcra grow<T>(part: array<T, 8>) -> integer {
            return array_len(array_concat(part, part));
        }
        pure funcra wrapper(part: array<array<integer, 4096>, 8>) -> integer {
            return grow(part);
        }
    "#;
    let error = scarp::compile(source).unwrap_err();
    assert_eq!(error.kind, Kind::ArrayLimit);
    assert!(error
        .related
        .iter()
        .any(|r| r.message.contains("specialization")));
}

#[test]
fn native_entry_requires_a_concrete_integer_wrapper() {
    let source = r#"
        pure funcra generic<T>(x:T)->T {return x;}
        pure funcra entry(x:integer)->integer {return generic(x);}
    "#;
    let error =
        scarp::native_object::emit_elf64_bounded_integer_entry(source, "generic", 100).unwrap_err();
    assert_eq!(error.kind, Kind::NativeUnsupported);
    assert!(error.message.contains("integer wrapper"));
}

#[test]
fn generated_tuple_substitution_preserves_types_and_values() {
    for depth in 0..=10 {
        let mut arguments = ["integer", "string"].map(str::to_owned);
        let mut values = ["7", "\"text\""].map(str::to_owned);
        for _ in 0..depth {
            for (kind, value) in arguments.iter_mut().zip(&mut values) {
                *kind = format!("tuple<{kind}>");
                *value = format!("({value},)");
            }
        }
        let [left, right] = &arguments;
        let [a, b] = &values;
        let source = format!(
            "pure funcra pack<A,B>(a:A,b:B)->tuple<B,A>{{return (b,a);}}\n\
             bind actual:tuple<{right},{left}> = pack({a},{b});\n\
             assert(actual == ({b},{a}));"
        );
        assert!(run(&source).is_empty());
    }
}

#[test]
fn nested_return_only_inference_uses_concrete_callee_and_assignment_types() {
    let source = r#"
        pure funcra empty<T>() -> list<T> { return [list: <T>]; }
        pure funcra sort_key(values: list<integer>, tag: string) -> integer {
            return list_len(values) + text_len(tag);
        }
        pure funcra unwrap(values: tuple<list<boolean>>) -> integer {
            return list_len(values[0]);
        }
        var words = [list: "before"];
        words = empty();
        var group = ([list: 1], true);
        group[0] = empty();
        print(sort_key((empty()), "aa"), sort_key(tag: "b", values: empty()), unwrap((empty(),)));
        print(list_len(words), list_len(group[0]));
    "#;
    assert_eq!(run(source), "2 1 0\n0 0\n");
}

#[test]
fn a_fixed_parameter_of_a_generic_function_guides_a_named_argument() {
    let source = r#"
        pure funcra empty<T>() -> list<T> { return [list: <T>]; }
        pure funcra take<T>(value: T, ids: list<integer>) -> T {
            return value;
        }
        print(take(ids: empty(), value: "inferred"), take::<boolean>(true, empty()));
    "#;
    assert_eq!(run(source), "inferred true\n");
}

#[test]
fn nested_calls_use_explicit_and_result_inferred_parameter_types() {
    let source = r#"
        pure funcra blank<T>() -> list<T> { return [list: <T>]; }
        pure funcra identity<T>(value: T) -> T { return value; }
        pure funcra size<T>(items: list<T>) -> integer { return list_len(items); }
        pure funcra nested<T>() -> list<T> { return identity(identity(blank())); }
        bind result: list<integer> = identity(identity(blank()));
        assert(list_len(result) == 0);
        assert(size::<string>(items: (identity(blank()))) == 0);
        assert(size::<integer>(nested()) == 0);
    "#;
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    assert!(output.is_empty());
}

#[test]
fn partial_result_context_guides_nested_calls_across_modules() {
    let entry = r#"import "lib.srp" as lib;
        bind ids: list<integer> = lib.keep(tag: "ids", items: lib.blank());
        bind flags: list<boolean> = lib.keep(items: (lib.blank()), tag: 7);
        bind more: list<integer> = lib.keep(lib.blank(), "more");
        print(ids, flags, more);"#;
    let mut loader = MemorySourceLoader::new();
    loader.insert("main.srp", entry).unwrap();
    loader
        .insert(
            "lib.srp",
            "pub pure funcra blank<T>() -> list<T> { return [list: <T>]; }
             pub pure funcra keep<T, U>(items: list<T>, tag: U) -> list<T> { return items; }",
        )
        .unwrap();
    let linked =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    linked
        .execute(&mut out, &mut err, ExecutionOptions::default())
        .unwrap();
    assert_eq!(
        out,
        b"[list: <integer>] [list: <boolean>] [list: <integer>]\n"
    );
    assert!(err.is_empty());
}

#[test]
fn partial_context_preserves_constraints_and_does_not_guess_missing_types() {
    let declarations = "pure funcra blank<T>() -> list<T> { return [list: <T>]; }
        pure funcra keep<T, U: Numeric>(items: list<T>, tag: U) -> list<T> { return items; }";
    let check = |script| scarp::compile(&format!("{declarations}\n{script}")).unwrap_err();
    let missing = check("bind items = keep(blank(), 2);");
    assert_eq!(missing.kind, Kind::GenericArguments);
    assert!(missing.message.contains("cannot infer type parameter T"));
    let constraint = check("bind items: list<integer> = keep(blank(), true);");
    assert_eq!(constraint.kind, Kind::GenericArguments);
    assert!(constraint.message.contains("U requires Numeric"));
    let mismatch = check("bind items: list<integer> = keep(blank::<boolean>(), 2);");
    assert_eq!(mismatch.kind, Kind::TypeMismatch);
}

#[test]
fn integer_constraints_specialize_remainders_and_bit_patterns() {
    let source = r#"
        pure funcra largest<T: Comparable>(a: T, b: T) -> T {
            return if a < b { b } else { a };
        }
        pure funcra square<T: Numeric>(x: T) -> T { return x * x; }
        pure funcra residue<T: Integral>(n: T, m: T) -> T {
            var value = square(n);
            value %= m;
            return largest(value, n % m);
        }
        pure funcra low_bits<T: Bitwise>(n: T, mask: T, count: integer = 1) -> T {
            var value = n;
            value <<= count;
            value ^= mask;
            return ~(value | n) & ~mask;
        }
        pure funcra blend<T: Bitwise>(n: T, mask: T) -> T {
            return low_bits(n, mask) | residue(n, mask);
        }
        print(residue(17, 5), residue(bigint("10000000000017"), bigint("5")));
        print(low_bits(to_u8(5), to_u8(12)), low_bits(to_i128(3), to_i128(4)));
        print(blend(5, 12), blend(to_u8(5), to_u8(12)));
    "#;
    assert_eq!(run(source), "4 4\n240 -8\n-11 245\n");
}

#[test]
fn integral_and_bitwise_validate_arguments_and_generic_bodies_before_execution() {
    let cases = [
        (
            "pure funcra f<T: Integral>(x: T, y: T) -> T { return x % y; } f(1.0, 2.0);",
            Kind::GenericArguments,
            "requires Integral",
        ),
        (
            "pure funcra f<T: Bitwise>(x: T) -> T { return ~x; } f(bigint(\"12\"));",
            Kind::GenericArguments,
            "requires Bitwise",
        ),
        (
            "pure funcra f<T: Numeric>(x: T, y: T) -> T { return x % y; }",
            Kind::TypeMismatch,
            "requires Integral",
        ),
        (
            "pure funcra f<T: Integral>(x: T) -> T { return x >> 2; }",
            Kind::TypeMismatch,
            "requires Bitwise",
        ),
        (
            "pure funcra f<T>(x: T) -> T { return ~x; }",
            Kind::TypeMismatch,
            "requires Bitwise",
        ),
        (
            "pure funcra f<T: Bitwise>(x: T, n: T) -> T { return x >> n; }",
            Kind::TypeMismatch,
            "integer",
        ),
        (
            "pure funcra f<T: Numeric>(x: T) -> T { var v = x; v &= x; return v; }",
            Kind::TypeMismatch,
            "requires Bitwise",
        ),
    ];
    for (source, kind, message) in cases {
        let error = scarp::compile(source).unwrap_err();
        assert_eq!(error.kind, kind, "{source}: {error:?}");
        assert!(error.message.contains(message), "{source}: {error:?}");
    }
}

#[test]
fn integral_and_bitwise_reuse_concrete_checked_failure_rules() {
    for (source, kind, operator) in [
        (
            "pure funcra f<T: Integral>(x: T, y: T) -> T { return x % y; } print(f(bigint(\"3\"), bigint(\"0\")));",
            Kind::DivisionByZero,
            "%",
        ),
        (
            "pure funcra f<T: Bitwise>(x: T, n: integer) -> T { return x >> n; } print(f(to_u8(1), 8));",
            Kind::InvalidShift,
            ">>",
        ),
        (
            "pure funcra f<T: Bitwise>(x: T, n: integer) -> T { var v = x; v <<= n; return v; } print(f(to_i128(7), 128));",
            Kind::InvalidShift,
            "<<=",
        ),
    ] {
        let error = scarp::check(source).unwrap_err();
        assert_eq!(error.kind, kind, "{error:?}");
        assert_eq!(&source[error.span.start..error.span.end], operator);
    }
}

#[test]
fn exported_integer_templates_specialize_through_module_linking() {
    let mut loader = MemorySourceLoader::new();
    loader
        .insert(
            "main.srp",
            r#"
        import "bits.srp" as bit;
        pure funcra outer<T: Bitwise>(x: T, modulus: T) -> T {
            return bit.step(x, modulus);
        }
        print(outer(9, 11), outer(to_u16(9), to_u16(11)));
    "#,
        )
        .unwrap();
    loader
        .insert(
            "bits.srp",
            r#"
        pure funcra remainder<T: Integral>(x: T, divisor: T) -> T { return x % divisor; }
        pub pure funcra step<T: Bitwise>(value: T, modulus: T) -> T {
            return remainder((value << 1) | value, modulus);
        }
    "#,
        )
        .unwrap();
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let mut output = Vec::new();
    let mut errors = Vec::new();
    program
        .execute(&mut output, &mut errors, ExecutionOptions::default())
        .unwrap();
    assert_eq!(output, b"5 5\n");
    assert!(errors.is_empty());
}

#[test]
fn generic_map_key_constraint_infers_key_and_value_types() {
    let source = r#"
        pure funcra lookup<K: MapKey, V>(items: map<K, V>, key: K, fallback: V) -> V {
            return map_get_or(items, key, fallback);
        }
        pure funcra keys<K: MapKey, V>(items: map<K, V>) -> list<K> {
            return map_keys(items);
        }
        pure funcra singleton<K: MapKey, V>(key: K, value: V) -> map<K, V> {
            return map_set([map: <K, V>], key, value);
        }
        print(lookup([map: 1: "one"], 1, "missing"));
        print(lookup([map: true: 7], false, 0));
        print(lookup([map: "x": 9], "x", 0));
        print(keys([map: 2: true, 1: false])[0]);
        print(keys([map: true: 1, false: 2])[0]);
        print(keys([map: "b": 1, "a": 2])[0]);
        print(map_get_or(singleton("answer", 42), "answer", 0));
    "#;
    assert_eq!(run(source), "one\n0\n9\n1\nfalse\na\n42\n");
}

#[test]
fn generic_map_key_context_and_constraint_boundaries() {
    assert_eq!(
        run(r#"
            pure funcra vacant<K: MapKey, V>() -> map<K, V> { return [map: <K, V>]; }
            bind names: map<string, integer> = vacant();
            bind flags: map<boolean, string> = vacant();
            bind numbers: map<integer, boolean> = vacant();
            print(map_len(names), map_len(flags), map_len(numbers));
        "#),
        "0 0 0\n"
    );
    for source in [
        "pure funcra f<K,V>(items: map<K,V>) -> integer { return map_len(items); }",
        "pure funcra f<K: Numeric,V>(items: map<K,V>) -> integer { return map_len(items); }",
        "pure funcra f<K: Comparable,V>(items: map<K,V>) -> integer { return map_len(items); }",
    ] {
        let error = scarp::compile(source).unwrap_err();
        assert_eq!(error.kind, Kind::MapLimit, "{source}: {error:?}");
        assert!(error.message.contains("MapKey"), "{error:?}");
    }
    for kind in ["float", "decimal", "i32"] {
        let source =
            format!("pure funcra f<K: MapKey>(key: K) -> K {{ return key; }} f::<{kind}>(1);");
        let error = scarp::compile(&source).unwrap_err();
        assert_eq!(error.kind, Kind::GenericArguments, "{source}: {error:?}");
        assert!(error.message.contains("requires MapKey"), "{error:?}");
    }
}

#[test]
fn generic_map_key_constraint_crosses_module_boundaries() {
    let mut loader = MemorySourceLoader::new();
    loader
        .insert(
            "lib.srp",
            r#"
        pub pure funcra lookup<K: MapKey, V>(items: map<K,V>, key: K, fallback: V) -> V {
            return map_get_or(items, key, fallback);
        }
        "#,
        )
        .unwrap();
    loader
        .insert(
            "main.srp",
            r#"
        import "lib.srp" as lib;
        print(lib.lookup([map: 1: "one"], 1, "missing"));
        print(lib.lookup([map: "x": 9], "x", 0));
        print(lib.lookup([map: false: "no"], true, "missing"));
        "#,
        )
        .unwrap();
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let mut output = Vec::new();
    let mut errors = Vec::new();
    program
        .execute(&mut output, &mut errors, ExecutionOptions::default())
        .unwrap();
    assert_eq!(output, b"one\n9\nmissing\n");
    assert!(errors.is_empty());
}

#[test]
fn conditional_sibling_infers_generic_factories_through_nested_collections() {
    let source = r#"
        pure funcra vacant<T>() -> list<T> { return [list: <T>]; }
        bind witness = ([list: <integer>], [array: [list: <string>], [list: <string>]]);
        bind selected = if true {
            (vacant(), [array: vacant(), if false { vacant() } else { vacant() }])
        } else { witness };
        print(list_len(selected[0]), array_len(selected[1]), list_len(selected[1][1]));
        bind fallback = if false { vacant() } elif false { vacant() } else { [list: <integer>] };
        print(list_len(fallback));
        bind forward = if false { [list: <string>] } else { vacant() };
        print(list_len(forward));
    "#;
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    assert_eq!(String::from_utf8(out).unwrap(), "0 2 0\n0\n0\n");
}

#[test]
fn conditional_sibling_context_never_accepts_conflicting_types() {
    let source = r#"
        pure funcra vacant<T>() -> list<T> { return [list: <T>]; }
        bind mixed = if true { [list: <integer>] } elif true { vacant() } else { [list: <string>] };
        print(list_len(mixed));
    "#;
    assert_eq!(
        scarp::compile(source).unwrap_err().kind,
        Kind::GenericArguments
    );
    let source = r#"
        pure funcra vacant<T>() -> list<T> { return [list: <T>]; }
        bind typed: list<integer> = if true { vacant() } else { [list: <string>] };
        print(list_len(typed));
    "#;
    assert_eq!(scarp::compile(source).unwrap_err().kind, Kind::TypeMismatch);
}

#[test]
fn conditional_literal_witnesses_infer_nested_shapes_without_intermediate_bindings() {
    let source = r#"
        pure funcra vacant<T>() -> list<T> { return [list: <T>]; }
        bind selected = if true {
            (vacant(), [array: vacant(), vacant()])
        } else { (([list: 3, 4], [array: [list: "a"], [list: "b"]])) };
        bind reversed = if false { [array: [list: 3]] } else { [array: vacant()] };
        print(list_len(selected[0]), array_len(selected[1]), list_len(selected[1][1]),
              list_len(reversed[0]));
    "#;
    assert_eq!(run(source), "0 2 0 0\n");
}

#[test]
fn conditional_literal_witness_requires_every_element_and_exact_shape() {
    let prelude = "pure funcra vacant<T>() -> list<T> { return [list: <T>]; }";
    let malformed = format!(
        "{prelude} bind wrong = if true {{ [array: vacant()] }} else {{ [array: [list: 3], [list: 4]] }};"
    );
    // Wrong fixed-array width cannot supply element context to the generic call.
    assert_eq!(
        scarp::compile(&malformed).unwrap_err().kind,
        Kind::GenericArguments
    );
    let heterogeneous = format!(
        "{prelude} bind wrong = if false {{ [array: [list: 3], [list: true]] }} else {{ [array: vacant(), vacant()] }};"
    );
    assert_eq!(
        scarp::compile(&heterogeneous).unwrap_err().kind,
        Kind::TypeMismatch
    );
    let underdetermined = format!(
        "{prelude} bind wrong = if true {{ [array: vacant()] }} else {{ [array: vacant()] }};"
    );
    assert_eq!(
        scarp::compile(&underdetermined).unwrap_err().kind,
        Kind::GenericArguments
    );
}

#[test]
fn conditional_map_witness_infers_both_parameters_and_nested_collection_types() {
    let source = r#"
        pure funcra empty_map<K: MapKey, V>() -> map<K, V> { return [map: <K, V>]; }
        pure funcra blank<T>() -> list<T> { return [list: <T>]; }
        bind names = if true { empty_map() }
                     else { ([map: "name": [list: 3], "alias": [list: 4]]) };
        bind by_id = if false { [map: 7: ("seven", true), 8: ("eight", false)] }
                     elif false { empty_map() } else { empty_map() };
        bind nested = if true { [map: "name": blank()] }
                      else { [map: "name": [list: 3], "alias": [list: 4]] };
        print(map_len(names), list_len(map_get_or(names, "name", [list: <integer>])));
        print(map_len(by_id), map_get_or(by_id, 7, ("absent", false))[0]);
        print(map_len(nested), list_len(map_get_or(nested, "name", [list: <integer>])));
    "#;
    assert_eq!(run(source), "0 0\n0 absent\n1 0\n");
}

#[test]
fn conditional_map_witness_never_guesses_keys_or_values_from_partial_evidence() {
    let cases = [
        (
            "[map: \"name\": 1, 2: 3]",
            "empty_map()",
            Kind::TypeMismatch,
        ),
        (
            "[map: \"name\": 1, \"alias\": true]",
            "empty_map()",
            Kind::TypeMismatch,
        ),
        ("[map: \"name\": 1]", "[map: 2: 3]", Kind::TypeMismatch),
        ("empty_map()", "empty_map()", Kind::GenericArguments),
    ];
    for (left, right, expected) in cases {
        let source = format!(
            "pure funcra empty_map<K: MapKey, V>() -> map<K,V> {{ return [map: <K,V>]; }} \
             bind result = if true {{ {left} }} else {{ {right} }};"
        );
        let error = scarp::compile(&source).unwrap_err();
        assert_eq!(error.kind, expected, "{source}: {error:?}");
    }
}
