use scarp::{
    diagnostics::{Diagnostic, DiagnosticKind as Kind},
    modules::{
        self,
        cache::{SyntaxCache, SyntaxCacheLimits},
        MemorySourceLoader, ModuleLimits,
    },
    parser::{MAX_BLOCK_DEPTH, MAX_EXPRESSION_DEPTH},
    ExecutionOptions, InputLimits, RunError,
};

fn run(source: &str) -> String {
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    String::from_utf8(out).unwrap()
}

fn selected<'a>(source: &'a str, diagnostic: &Diagnostic) -> &'a str {
    &source[diagnostic.span.start..diagnostic.span.end]
}

fn runtime_error(source: &str, options: ExecutionOptions, kind: Kind) -> Diagnostic {
    let mut out = Vec::new();
    let mut err = Vec::new();
    let RunError::Diagnostic(diagnostic) =
        scarp::run_with_io_and_options(source, &mut out, &mut err, options).unwrap_err()
    else {
        panic!("expected a runtime diagnostic")
    };
    assert_eq!(diagnostic.kind, kind, "{diagnostic:?}");
    assert!(out.is_empty() && err.is_empty());
    diagnostic
}

#[test]
fn values_work_in_bindings_updates_operators_and_tuple_projections() {
    let source = r#"
        bind rating = 76;
        bind label = if rating >= 80 { "excellent" } elif rating >= 50 { "passed" } else { "failed" };
        var total = 10 + if true { 1 + 2 } else { 0 } * 3;
        total += if false { 100 } else { 1 };
        bind pair = if true { ("नमस्ते", (1, true)) } else { ("bye", (2, false)) };
        print(label, total, pair[0], pair[1][0]);
        print(if false { (1, "one") } else { (2, "two") }[1]);
        if if false { true } else { false } { print("wrong"); }
        elif if true { true } else { false } { print("statement"); }
        if true { print(-if true { 2 } else { 1 }); }
    "#;
    assert_eq!(run(source), "passed 20 नमस्ते 1\ntwo\nstatement\n-2\n");
}

#[test]
fn calls_defaults_contracts_and_return_values_use_normal_expression_rules() {
    let source = r#"
        pure funcra pick(enabled: boolean, n: integer = if enabled { 10 } else { 20 }) -> integer
            needs if enabled { n > 0 } else { true };
            ensures if true { result > 0 } else { false };
        {
            return if n < 12 { n + 1 } elif n > 15 { n - 1 } else { 12 };
        }
        print(pick(if false { false } else { if true { true } else { false } }), pick(false));
        print(if false { 0 } else { pick(enabled: true, n: 12) });
    "#;
    assert_eq!(run(source), "11 19\n12\n");
}

#[test]
fn only_reached_conditions_and_results_use_input_and_call_frames() {
    let source = r#"
        funcra line() -> string { return read_line(); }
        print(if line() == "ready" { line() } elif line() == "unreached" { line() } else { "wrong" },
              if false { line() } else { read_line() });
    "#;
    scarp::compile(source).unwrap();
    let mut input = std::io::Cursor::new("ready\nपहला\r\nदूसरा\n".as_bytes());
    let mut out = Vec::new();
    let mut err = Vec::new();
    scarp::run_with_input_and_options(
        source,
        &mut input,
        &mut out,
        &mut err,
        ExecutionOptions::default(),
        InputLimits {
            max_reads: 3,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(out, "पहला दूसरा\n".as_bytes());
    assert!(err.is_empty());
    assert_eq!(
        run("print(if true { \"safe\" } else { read_line() });"),
        "safe\n"
    );
}

#[test]
fn short_circuiting_preserves_selected_errors_and_output_atomicity() {
    let source = "print(if false and 1 / 0 == 0 { 1 / 0 } elif true { 7 } elif 1 / 0 == 0 { 1 / 0 } else { 1 / 0 });";
    assert_eq!(run(source), "7\n");
    for conditional in [
        "if true { 1 / 0 } else { 7 }",
        "if false { 7 } elif 1 / 0 == 0 { 8 } else { 9 }",
        "if false { 7 } else { 1 / 0 }",
    ] {
        let source = format!("print(\"पहले\"); eprint(\"before\"); print({conditional});");
        scarp::compile(&source).unwrap();
        let error = runtime_error(&source, ExecutionOptions::default(), Kind::DivisionByZero);
        assert_eq!(selected(&source, &error), "/");
    }
}

#[test]
fn syntax_requires_one_value_per_branch_and_a_final_else() {
    for (source, token, expected) in [
        ("print(if true { 1 });", ")", "'else'"),
        ("print(if false { 1 } elif true { 2 });", ")", "'else'"),
        (
            "print(if true { 1; } else { 2 });",
            ";",
            "one conditional result",
        ),
        (
            "print(if true { 1 2 } else { 3 });",
            "2",
            "one conditional result",
        ),
        ("print(if true {} else { 2 });", "}", "a literal"),
        ("print(if true { 1 } else 2);", "2", "'{'"),
        (
            "print(if true { bind x = 1; } else { 2 });",
            "x",
            "one conditional result",
        ),
    ] {
        let error = scarp::parse(source).unwrap_err();
        assert_eq!(error.kind, Kind::UnexpectedToken, "{source}: {error:?}");
        assert_eq!(selected(source, &error), token);
        assert!(error.message.contains(expected), "{source}: {error:?}");
    }
}

#[test]
fn static_resolution_checks_unreached_conditions_results_and_effects() {
    for (source, kind, token) in [
        ("print(if 1 { 2 } else { 3 });", Kind::TypeMismatch, "1"),
        ("print(if true { 2 } elif \"नहीं\" { 3 } else { 4 });", Kind::TypeMismatch, "\"नहीं\""),
        ("print(if true { 1 } else { missing });", Kind::UnknownName, "missing"),
        ("print(if false { 1 } elif true { 2.0 } else { 3 });", Kind::TypeMismatch, "2.0"),
        ("print(if true { (1, (true,)) } else { (2, (false, 1)) });", Kind::TypeMismatch, "(2, (false, 1))"),
        ("funcra f()->unit {} print(if true { f() } else { f() });", Kind::InvalidReturn, "f()"),
        ("pure funcra f()->string { return if true { \"ok\" } else { read_line() }; }", Kind::ImpureFunction, "read_line"),
        ("funcra g()->integer { return 1; } funcra f(n: integer = if true { 2 } else { g() }) -> unit {}", Kind::ImpureFunction, "g"),
        ("funcra f()->unit needs if true { true } else { read_line() == \"ok\" }; {}", Kind::ImpureFunction, "read_line"),
    ] {
        let error = scarp::compile(source).unwrap_err();
        assert_eq!(error.kind, kind, "{source}: {error:?}");
        assert_eq!(selected(source, &error), token, "{source}: {error:?}");
    }

    let source = "// 🌍\r\nprint(if false { \"हिन्दी\" } else { 1 });";
    let error = scarp::compile(source).unwrap_err();
    assert_eq!(error.kind, Kind::TypeMismatch);
    assert_eq!(selected(source, &error), "1");
    let first = error.related[0].span;
    assert_eq!(&source[first.start..first.end], "\"हिन्दी\"");
}

#[test]
fn unselected_allocations_and_long_elif_chains_do_not_consume_runtime_quotas() {
    let source = format!(
        "print(if true {{ \"\" }} {} else {{ \"unreached\" }});",
        "elif false { \"blocked\" } ".repeat(256)
    );
    let mut options = ExecutionOptions {
        max_text_bytes: 0,
        ..Default::default()
    };
    options.limits.max_steps = 32;
    let mut out = Vec::new();
    scarp::run_with_options(&source, &mut out, options).unwrap();
    assert_eq!(out, b"\n");
    runtime_error(
        &source.replacen("if true", "if false", 1),
        options,
        Kind::ExecutionLimit,
    );
    let error = runtime_error(
        "print(if false { \"\" } else { \"chosen\" });",
        options,
        Kind::TextConstruction,
    );
    assert_eq!(
        selected("print(if false { \"\" } else { \"chosen\" });", &error),
        "\"chosen\""
    );
}

#[test]
fn conditional_nesting_shares_the_expression_limit_on_small_host_stacks() {
    let programs = std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(|| {
            [false, true].map(|mixed| {
                let mut expression = "1".to_string();
                for level in 0..MAX_EXPRESSION_DEPTH {
                    expression = if mixed && level % 2 == 1 {
                        format!("({expression})")
                    } else {
                        format!("if true {{ {expression} }} else {{ 0 }}")
                    };
                }
                let blocks_open = "{".repeat(MAX_BLOCK_DEPTH);
                let blocks_close = "}".repeat(MAX_BLOCK_DEPTH);
                let source = format!("{blocks_open}print({expression});{blocks_close}");
                let program = scarp::parse(&source).unwrap();
                let too_deep = format!(
                    "{blocks_open}print(if true {{ {expression} }} else {{ 0 }});{blocks_close}"
                );
                assert_eq!(
                    scarp::parse(&too_deep).unwrap_err().kind,
                    Kind::ExpressionNesting
                );
                program
            })
        })
        .unwrap()
        .join()
        .unwrap();
    for program in programs {
        let program = scarp::resolver::resolve(program).unwrap();
        let mut out = Vec::new();
        scarp::interpreter::execute(&program, &mut out).unwrap();
        assert_eq!(out, b"1\n");
    }
}

#[test]
fn imported_functions_and_cached_module_diagnostics_keep_source_spans() {
    let mut loader = MemorySourceLoader::new();
    loader
        .insert(
            "main.srp",
            "import \"lib.srp\" as lib; print(lib.pick(false));",
        )
        .unwrap();
    loader.insert("lib.srp", "pub pure funcra pick(b: boolean)->string { return if b { \"yes\" } else { \"नहीं\" }; }").unwrap();
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let mut out = Vec::new();
    program
        .execute(&mut out, &mut Vec::new(), ExecutionOptions::default())
        .unwrap();
    assert_eq!(out, "नहीं\n".as_bytes());

    let mut cache = SyntaxCache::new(SyntaxCacheLimits::default());
    let library =
        "// café\r\npub pure funcra pick()->integer { return if true { 1 } else { \"त्रुटि\" }; }";
    for prefix in ["", "// more bytes 🌍\r\n"] {
        let mut loader = MemorySourceLoader::new();
        loader
            .insert("main.srp", format!("{prefix}import \"lib.srp\" as lib;"))
            .unwrap();
        loader.insert("lib.srp", library).unwrap();
        let parsed = modules::load_with_syntax_cache(
            "main.srp",
            &loader,
            ModuleLimits::default(),
            &mut cache,
        )
        .unwrap();
        let Err(error) = modules::resolve(parsed) else {
            panic!("expected a type diagnostic");
        };
        assert_eq!(error.diagnostic.kind, Kind::TypeMismatch);
        let location = error.sources.locate_span(error.diagnostic.span).unwrap();
        assert_eq!(&library[location.span.start..location.span.end], "\"त्रुटि\"");
        assert_eq!(location.start.line, 2);
        assert_eq!(error.diagnostic.related.len(), 1);
        let sibling = error
            .sources
            .locate_span(error.diagnostic.related[0].span)
            .unwrap();
        assert_eq!(sibling.source, location.source);
        assert_eq!(&library[sibling.span.start..sibling.span.end], "1");
        assert!(error
            .diagnostic
            .help
            .as_deref()
            .unwrap()
            .contains("same result type"));
    }
}

#[test]
fn binding_only_elf64_rejects_conditional_expressions() {
    let expression = "if true { 1 } else { 2 }";
    let source = format!("bind number = {expression}; print(number);");
    let error = scarp::native_object::emit_elf64_integer_kernel(&source).unwrap_err();
    assert_eq!(error.kind, Kind::NativeUnsupported);
    assert_eq!(selected(&source, &error), expression);
}

#[test]
fn output_statements_as_conditional_results_point_at_the_keywords() {
    for output in ["print", "println", "write", "eprint", "ewrite"] {
        let source = format!(r#"bind answer = if false {{ 7 }} else {{ {output}("message"); }};"#);
        let error = scarp::parse(&source).unwrap_err();
        assert_eq!(error.kind, Kind::UnexpectedToken);
        assert_eq!(selected(&source, &error), output);
        assert!(error.message.contains("cannot be a conditional result"));
        let help = error.help.as_deref().unwrap();
        assert!(help.contains("if/else statement"));
        assert!(help.contains("option<T>-returning helper"));
    }
}

#[test]
fn unselected_and_nested_output_results_are_statically_diagnosed() {
    for (source, keyword) in [
        (
            r#"bind value = if true { 7 } else { write("unselected") };"#,
            "write",
        ),
        (
            r#"print(if true { if false { 1 } else { eprint("nested"); } } else { 2 });"#,
            "eprint",
        ),
        (
            r#"bind value = if true { 1 } elif false { println("skipped"); } else { 2 };"#,
            "println",
        ),
    ] {
        let error = scarp::parse(source).unwrap_err();
        assert_eq!(error.kind, Kind::UnexpectedToken);
        assert_eq!(selected(source, &error), keyword);
        assert!(error.help.as_deref().unwrap().contains("option<T>"));
    }
}

#[test]
fn statement_if_can_choose_integer_output_or_message_without_a_result() {
    let source = r#"
        if 7 > 9 { print(7); } else { print("9 is greater than 7."); }
        if 9 > 7 { print(9); } else { print("not selected"); }
    "#;
    assert_eq!(run(source), "9 is greater than 7.\n9\n");
}

#[test]
fn typed_option_helper_can_output_and_return_no_value_only_when_selected() {
    let source = r#"
        funcra report_missing() -> option<integer> {
            print("9 is greater than 7.");
            return new option<integer>::None();
        }
        bind present = if 9 > 7 {
            new option<integer>::Some(9)
        } else {
            report_missing()
        };
        match on present {
            case Some(value) { print(value); }
            case None { print("unexpected absence"); }
        }
        bind missing = if 7 > 9 {
            new option<integer>::Some(7)
        } else {
            report_missing()
        };
        match on missing {
            case Some(value) { print(value); }
            case None {}
        }
    "#;
    assert_eq!(run(source), "9\n9 is greater than 7.\n");
}

#[test]
fn malformed_conditional_result_closers_point_to_the_exact_branch_opening() {
    let cases = [
        ("bind value = if true { 7 } else { 9", "", None),
        ("bind value = if true { 7 } else { 9 ];", "]", None),
        (
            "bind value = if true { 7 } else { 9; };",
            ";",
            Some("remove ';' after the conditional result expression"),
        ),
        (
            "bind value = if true { if false { 7 } else { \"क\" ]; } else { \"ख\" };",
            "]",
            None,
        ),
    ];
    for (source, unexpected, wanted_help) in cases {
        let diagnostic = scarp::parse(source).unwrap_err();
        let (start, end) = (diagnostic.span.start, diagnostic.span.end);
        assert_eq!(diagnostic.kind, Kind::UnexpectedToken, "{source}");
        let primary = if unexpected.is_empty() {
            source.len()
        } else {
            source.find(unexpected).unwrap()
        };
        assert_eq!(
            (start, end),
            (primary, primary + unexpected.len()),
            "{source}"
        );
        let opening = source[..start].rfind('{').unwrap();
        assert_eq!(diagnostic.related.len(), 1, "{source}");
        assert_eq!(
            diagnostic.related[0].span,
            scarp::diagnostics::Span::new(opening, opening + 1)
        );
        if let Some(help) = wanted_help {
            assert_eq!(diagnostic.help.as_deref(), Some(help), "{source}");
        }
    }
}

#[test]
fn valid_conditional_result_and_non_closing_diagnostics_retain_their_behavior() {
    let valid = "bind value = if true { 7 } elif false { 8 } else { (9) };";
    assert!(scarp::parse(valid).is_ok());
    let missing_call_closer = "bind value = if true { 7 } else { f(9 };";
    let diagnostic = scarp::parse(missing_call_closer).unwrap_err();
    assert!(diagnostic.message.contains("')' to close the call"));
    assert_eq!(
        diagnostic.help.as_deref(),
        Some("check that the closing delimiter matches the corresponding opening delimiter")
    );
    let wrong_closer = missing_call_closer.rfind('}').unwrap();
    assert_eq!(
        diagnostic.span,
        scarp::diagnostics::Span::new(wrong_closer, wrong_closer + 1)
    );
    let call_open = missing_call_closer.rfind('(').unwrap();
    assert_eq!(diagnostic.related.len(), 1);
    assert_eq!(
        diagnostic.related[0].span,
        scarp::diagnostics::Span::new(call_open, call_open + 1)
    );
    assert_eq!(
        diagnostic.related[0].message,
        "this opens the call arguments"
    );
    let no_value = "bind value = if true { 7 } else { print(9); };";
    let diagnostic = scarp::parse(no_value).unwrap_err();
    assert!(diagnostic
        .message
        .contains("cannot be a conditional result"));
    assert!(diagnostic.related.is_empty());
}

#[test]
fn invalid_if_and_elif_guards_explain_the_boolean_requirement() {
    for source in [
        "bind value = if true { 1 } elif 42 { 2 } else { 3 };",
        "if false { print(1); } elif 42 { print(2); }",
        "bind value = if (if false { 0 } else { 42 }) { 1 } else { 2 };",
    ] {
        let error = scarp::compile(source).unwrap_err();
        assert_eq!(error.kind, Kind::TypeMismatch);
        assert!(
            error.message.contains("expected boolean"),
            "{source}: {error:?}"
        );
        let span = selected(source, &error);
        assert!(
            span == "42" || span == "(if false { 0 } else { 42 })",
            "{span:?}"
        );
        assert!(error.help.as_deref().unwrap().contains("Boolean guard"));
        assert!(error.related.is_empty());
    }
}

#[test]
fn conditional_mismatch_locates_both_inferred_generic_results() {
    let source = r#"
        pure funcra identify<T>(value: T) -> T { return value; }
        bind value = if false { identify(1) } else { identify("word") };
    "#;
    let error = scarp::compile(source).unwrap_err();
    assert_eq!(error.kind, Kind::TypeMismatch);
    assert_eq!(selected(source, &error), "identify(\"word\")");
    assert!(error.message.contains("expected integer, found string"));
    assert_eq!(error.related.len(), 1);
    let first = error.related[0].span;
    assert_eq!(&source[first.start..first.end], "identify(1)");
    assert!(error.help.as_deref().unwrap().contains("one named variant"));

    let source = r#"
        variant Answer { Number(integer), Word(string) }
        bind answer = if false { new Answer::Number(1) } else { new Answer::Word("word") };
        match on answer {
            case Number(value) { print(value); }
            case Word(value) { print(value); }
        }
    "#;
    assert_eq!(run(source), "word\n");
}
