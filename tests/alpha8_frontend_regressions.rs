use scarp::{
    ast::{ExpressionKind, Program, Statement},
    diagnostics::{Diagnostic, DiagnosticKind},
    lexer, modules,
    modules::{
        cache::{SyntaxCache, SyntaxCacheLimits},
        MemorySourceLoader, ModuleLimits,
    },
    parser,
};

fn parse(source: &str) -> Result<Program, Diagnostic> {
    parser::parse(&lexer::lex(source)?)
}

fn output(source: &str) -> Vec<u8> {
    let mut stdout = Vec::new();
    scarp::run(source, &mut stdout).unwrap();
    stdout
}

fn loader(files: &[(&str, &str)]) -> MemorySourceLoader {
    let mut loader = MemorySourceLoader::new();
    for &(file, source) in files {
        loader.insert(file, source).unwrap();
    }
    loader
}

fn module_output(program: &modules::ModuleProgram) -> Vec<u8> {
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    program
        .execute(&mut stdout, &mut stderr, Default::default())
        .unwrap();
    assert!(stderr.is_empty());
    stdout
}

fn warm(loader: &MemorySourceLoader, cache: &mut SyntaxCache) -> modules::ModuleProgram {
    modules::resolve(
        modules::load_with_syntax_cache("main.srp", loader, ModuleLimits::default(), cache)
            .unwrap(),
    )
    .unwrap()
}

fn syntax_error(source: &str, highlighted: &str, message: &str, help: &str) -> Diagnostic {
    let error = parse(source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::UnexpectedToken);
    assert_eq!(&source[error.span.start..error.span.end], highlighted);
    assert!(error.message.contains(message), "{error:?}");
    assert!(
        error
            .help
            .as_deref()
            .is_some_and(|text| text.contains(help)),
        "{error:?}"
    );
    error
}

#[test]
fn grouped_call_root_is_canonical_and_argument_group_is_retained() {
    let source = "((f((g(7)))));";
    let ast = parse(source).unwrap();
    let Statement::Call { expression, span } = &ast.statements[0] else {
        panic!("expected a call statement");
    };
    assert_eq!(&source[span.start..span.end], source);
    assert_eq!(expression.root() + 1, expression.nodes().len());
    let root = &expression.nodes()[expression.root()];
    let ExpressionKind::UserCall {
        function_span,
        arguments,
        ..
    } = &root.kind
    else {
        panic!("outer groups must not reach the resolver");
    };
    assert_eq!(&source[function_span.start..function_span.end], "f");
    let argument = &expression.nodes()[arguments[0].expression];
    assert!(matches!(argument.kind, ExpressionKind::Group { .. }));
    assert_eq!(&source[argument.span.start..argument.span.end], "(g(7))");
}

#[test]
fn grouped_unit_call_runs_inside_nested_control_flow() {
    let source = "funcra report(x: integer) -> unit { print(x); } \
                  if true { { ((report(7))); } }";
    assert_eq!(output(source), b"7\n");
}

#[test]
fn grouped_non_unit_call_discards_only_the_return_value() {
    let source = "funcra report(x: integer) -> integer { print(x); return x + 1; } \
                  (((report(7)))); print(8);";
    assert_eq!(output(source), b"7\n8\n");
}

#[test]
fn grouped_call_keeps_named_and_default_arguments() {
    let source = "funcra report(a: integer, b: integer = a + 2) -> unit { print(a, b); } \
                  ((report(a: 7,)));";
    assert_eq!(output(source), b"7 9\n");
}

#[test]
fn grouped_generic_call_keeps_explicit_nested_type_arguments() {
    let source = "funcra report<T>(x: T) -> unit { print(x); } \
                  ((report::<list<array<integer, 0>>>([list: <array<integer, 0>>])));";
    assert_eq!(output(source), b"[list: <array<integer, 0>>]\n");
}

#[test]
fn grouped_call_preserves_order_and_single_evaluation_of_explicit_arguments() {
    let source = "funcra get(n: integer) -> integer { print(n); return n; } \
                  funcra take(first: integer, second: integer) -> unit { print(first, second); } \
                  (take(second: get(2), first: get(1)));";
    assert_eq!(output(source), b"2\n1\n1 2\n");
}

#[test]
fn grouped_call_can_use_qualified_function_in_another_file() {
    let source = loader(&[
        (
            "main.srp",
            r#"import "lib.srp" as lib; ((lib.report(n: 42)));"#,
        ),
        (
            "lib.srp",
            "pub funcra report(n: integer) -> unit { print(n); }",
        ),
    ]);
    let program =
        modules::compile_with_loader("main.srp", &source, ModuleLimits::default()).unwrap();
    assert_eq!(module_output(&program), b"42\n");
}

#[test]
fn grouped_call_accepts_interleaved_trivia_and_a_following_statement() {
    let source = "funcra f() -> unit { print(1); } ( /* outer */ ( f( /* args */ ) ) ); print(2);";
    assert_eq!(output(source), b"1\n2\n");
}

#[test]
fn grouped_call_without_semicolon_highlights_the_next_statement() {
    syntax_error(
        "((f())) print(1);",
        "print",
        "after the call statement",
        "insert ';'",
    );
}

#[test]
fn bare_call_with_an_extra_operation_highlights_the_value_expression() {
    syntax_error(
        "f() + 1;",
        "f() + 1",
        "standalone function call",
        "use the value in a binding",
    );
}

#[test]
fn grouped_literal_is_not_a_statement() {
    syntax_error(
        "((42));",
        "((42))",
        "only a function call",
        "use the value in a binding",
    );
}

#[test]
fn grouped_arithmetic_is_not_a_call_statement() {
    syntax_error(
        "((f() + 1));",
        "((f() + 1))",
        "only a function call",
        "use the value in a binding",
    );
}

#[test]
fn grouped_tuple_of_calls_is_not_a_statement() {
    syntax_error(
        "((f(), g()));",
        "((f(), g()))",
        "only a function call",
        "use the value in a binding",
    );
}

#[test]
fn grouped_index_projection_is_not_a_statement() {
    syntax_error(
        "((f()[0]));",
        "((f()[0]))",
        "only a function call",
        "use the value in a binding",
    );
}

#[test]
fn grouped_record_field_projection_is_not_a_statement() {
    syntax_error(
        "((f()->field));",
        "((f()->field))",
        "only a function call",
        "use the value in a binding",
    );
}

#[test]
fn operator_after_grouped_call_does_not_discard_a_value() {
    syntax_error(
        "(f()) + 2;",
        "(f()) + 2",
        "only a function call",
        "use the value in a binding",
    );
}

#[test]
fn binding_preserves_nested_comparison_repair() {
    syntax_error(
        "bind answer = outer(inner(1 < 2 < 3));",
        "<",
        "between separate comparisons",
        "chained comparisons are not supported",
    );
}

#[test]
fn assignment_preserves_nested_comparison_repair() {
    syntax_error(
        "var answer = 0; answer += outer(inner(1 < 2 < 3));",
        "<",
        "between separate comparisons",
        "chained comparisons are not supported",
    );
}

#[test]
fn while_preserves_nested_comparison_repair() {
    syntax_error(
        "while outer(inner(1 < 2 < 3)) {}",
        "<",
        "between separate comparisons",
        "chained comparisons are not supported",
    );
}

#[test]
fn binding_preserves_nested_missing_argument_separator() {
    syntax_error(
        "bind answer = outer(inner(1 2));",
        "2",
        "after a call argument",
        "separate call arguments",
    );
}

#[test]
fn assignment_preserves_nested_missing_argument_separator() {
    syntax_error(
        "var answer = 0; answer = outer(inner(1 2));",
        "2",
        "after a call argument",
        "separate call arguments",
    );
}

#[test]
fn while_preserves_conditional_expression_missing_else() {
    syntax_error(
        "while outer(if true { 1 }) {}",
        ")",
        "else",
        "finish the conditional expression",
    );
}

#[test]
fn binding_without_initializer_keeps_statement_guidance() {
    syntax_error("bind answer = ;", ";", "expected", "provide an initializer");
}

#[test]
fn assignment_without_value_keeps_operator_guidance() {
    syntax_error(
        "var answer = 0; answer += ;",
        ";",
        "expected",
        "provide a value expression",
    );
}

#[test]
fn while_without_predicate_keeps_statement_guidance() {
    syntax_error(
        "while { print(1); }",
        "{",
        "expected",
        "use while boolean_condition",
    );
}

#[test]
fn incomplete_binding_annotation_gets_its_own_guidance() {
    syntax_error(
        "bind answer: = 1;",
        "=",
        "expected",
        "use bind name: type = expression",
    );
}

#[test]
fn literal_followed_by_colon_is_rejected_at_colon_not_literal() {
    syntax_error(
        "f(1: 2);",
        ":",
        "after a call argument",
        "separate call arguments",
    );
}

#[test]
fn unicode_crlf_context_highlights_second_comparison_byte() {
    let source = "// \u{0915}\u{1f680}\r\nbind result = f(1 < 2 < 3);";
    let error = syntax_error(
        source,
        "<",
        "between separate comparisons",
        "chained comparisons",
    );
    assert_eq!(error.span.start, source.rfind('<').unwrap());
    assert!(error.render("main.srp", source).contains("main.srp:2:"));
}

#[test]
fn variant_payload_spans_exclude_trivia_but_cover_nested_type() {
    let source =
        "variant V { Case( /* \u{0915}\u{1f680} */\r\n tuple<integer, list<string>> /* end */ ) }";
    let ast = parse(source).unwrap();
    let Statement::Variant(variant) = &ast.statements[0] else {
        panic!("expected variant declaration");
    };
    let span = variant.cases[0].payload.as_ref().unwrap().span;
    assert_eq!(
        &source[span.start..span.end],
        "tuple<integer, list<string>>"
    );
}

fn check_quota(source: &str, nodes: usize) {
    let source = loader(&[("main.srp", source)]);
    for limit in [nodes - 1, nodes, nodes + 1] {
        let mut cache = SyntaxCache::new(SyntaxCacheLimits {
            max_ast_nodes: limit,
            ..Default::default()
        });
        for _ in 0..2 {
            modules::load_with_syntax_cache(
                "main.srp",
                &source,
                ModuleLimits::default(),
                &mut cache,
            )
            .unwrap();
        }
        let stats = cache.stats();
        if limit < nodes {
            assert_eq!(
                (stats.entries, stats.retained_ast_nodes, stats.hits),
                (0, 0, 0)
            );
            assert_eq!((stats.bypasses, stats.misses), (2, 2));
        } else {
            assert_eq!(
                (stats.entries, stats.retained_ast_nodes, stats.hits),
                (1, nodes, 1)
            );
            assert_eq!((stats.bypasses, stats.misses), (0, 1));
        }
    }
}

#[test]
fn binding_quota_counts_structural_annotation() {
    check_quota(r#"bind x: tuple<integer, integer> = (1, 2);"#, 7);
}

#[test]
fn typed_empty_array_quota_counts_nested_element_type() {
    check_quota(r#"bind x = [array: <list<integer>>];"#, 4);
}

#[test]
fn typed_empty_list_quota_counts_nested_element_type() {
    check_quota(r#"bind x = [list: <array<integer, 0>>];"#, 4);
}

#[test]
fn typed_empty_map_quota_counts_key_and_value_types() {
    check_quota(r#"bind x = [map: <integer, list<integer>>];"#, 5);
}

#[test]
fn record_quota_counts_field_slot_and_type_shape() {
    check_quota(r#"record R { field: list<integer> }"#, 4);
}

#[test]
fn variant_quota_counts_case_slots_and_payload_shape() {
    check_quota(r#"variant V { Empty, One(tuple<integer, integer>) }"#, 6);
}

#[test]
fn function_quota_counts_result_type() {
    check_quota(
        r#"pure funcra f() -> tuple<integer, integer> { return (1, 2); }"#,
        8,
    );
}

#[test]
fn function_quota_counts_parameter_slot_type_and_call_argument() {
    check_quota(
        r#"pure funcra f(items: list<integer>) -> integer { return list_len(items); }"#,
        9,
    );
}

#[test]
fn generic_call_quota_counts_explicit_type_nodes_and_argument_slot() {
    check_quota(r#"bind x = convert::<list<array<integer, 0>>>([]);"#, 7);
}

#[test]
fn function_quota_counts_defaults_and_contract_slots() {
    check_quota(
        r#"pure funcra f(x: integer = 7) -> integer needs x > 0; ensures result > 0; { return x; }"#,
        15,
    );
}

#[test]
fn conditional_expression_quota_counts_branch_slots() {
    check_quota(r#"bind x = if true { 1 } elif false { 2 } else { 3 };"#, 9);
}

#[test]
fn output_quota_counts_direct_text_and_expression_slots() {
    check_quota(r#"print("a", 1, "b");"#, 5);
}

#[test]
fn grouped_statement_does_not_charge_discarded_outer_nodes() {
    check_quota(r#"((f()));"#, 2);
}

#[test]
fn warm_typed_and_grouped_import_rebases_after_unicode_crlf_entry_edit() {
    let entry = r#"import "lib.srp" as lib; ((lib.report(n: 42)));"#;
    let moved = format!("// \u{0915}\u{1f680}\r\n// another line\r\n{entry}");
    let library = "pub funcra report(n: integer, extra: list<integer> = [list: <integer>]) \
                   -> unit { print(n, list_len(extra)); }";
    let old_loader = loader(&[("main.srp", entry), ("lib.srp", library)]);
    let new_loader = loader(&[("main.srp", &moved), ("lib.srp", library)]);
    let mut cache = SyntaxCache::new(Default::default());
    let old = warm(&old_loader, &mut cache);
    let shifted = warm(&new_loader, &mut cache);
    let cold =
        modules::compile_with_loader("main.srp", &new_loader, ModuleLimits::default()).unwrap();
    assert_eq!(cache.stats().hits, 1);
    assert_eq!(cache.stats().misses, 3);
    assert_ne!(
        old.sources().files()[1].range(),
        shifted.sources().files()[1].range()
    );
    assert_eq!(
        shifted.sources().files()[1].range(),
        cold.sources().files()[1].range()
    );
    assert_eq!(shifted.imports(), cold.imports());
    assert_eq!(module_output(&shifted), b"42 0\n");
    assert_eq!(module_output(&shifted), module_output(&cold));
}

#[test]
fn reduced_exact_quota_evicts_an_existing_typed_module() {
    let source = loader(&[("main.srp", "bind x = [map: <integer, list<integer>>];")]);
    let mut cache = SyntaxCache::new(SyntaxCacheLimits {
        max_ast_nodes: 5,
        ..Default::default()
    });
    modules::load_with_syntax_cache("main.srp", &source, ModuleLimits::default(), &mut cache)
        .unwrap();
    assert_eq!(cache.stats().retained_ast_nodes, 5);
    cache.set_limits(SyntaxCacheLimits {
        max_ast_nodes: 4,
        ..Default::default()
    });
    assert_eq!(
        (
            cache.stats().entries,
            cache.stats().retained_ast_nodes,
            cache.stats().evictions
        ),
        (0, 0, 1)
    );
    modules::load_with_syntax_cache("main.srp", &source, ModuleLimits::default(), &mut cache)
        .unwrap();
    assert_eq!((cache.stats().entries, cache.stats().bypasses), (0, 1));
}
