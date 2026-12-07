use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionOptions, RunError};

fn run(source: &str) -> String {
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    String::from_utf8(out).unwrap()
}

#[test]
fn fill_supports_typed_empty_and_full_length_arrays() {
    let source = r#"
        bind empty: array<string, 0> = array_fill("नमस्ते", 0);
        bind repeated: array<integer, 4096> = array_fill(42, 4096);
        print(array_len(empty), array_len(repeated), repeated[0], repeated[4095]);
        print(array_get_or(empty, 0, "नमस्ते"));
    "#;
    assert_eq!(run(source), "0 4096 42 42\nनमस्ते\n");
}

#[test]
fn grouped_lengths_keep_the_same_static_shape_and_single_evaluation() {
    let source = r#"
        funcra ingredient() -> integer { print("once"); return 7; }
        bind empty: array<integer, 0> = array_fill(0, ((0)));
        bind values: array<integer, 3> = array_fill(ingredient(), (((3))));
        print(array_len(empty), values[2]);
    "#;
    assert_eq!(run(source), "once\n0 7\n");
}

#[test]
fn composite_elements_remain_immutable_snapshots() {
    let source = r#"
        bind seed = [array: "नमस्ते", "Scarp"];
        bind repeated: array<array<string, 2>, 2> = array_fill(seed, 2);
        bind changed = array_set(repeated, 0, array_set(repeated[0], 0, "बदल"));
        print(seed[0], repeated[0][0], changed[0][0], changed[1][0]);
    "#;
    assert_eq!(run(source), "नमस्ते नमस्ते बदल नमस्ते\n");
}

#[test]
fn ingredient_is_evaluated_once_even_when_result_is_empty() {
    let source = r#"
        funcra ingredient() -> integer { print("once"); return 7; }
        bind one = array_fill(ingredient(), 3);
        bind zero = array_fill(ingredient(), 0);
        print(one[0], one[2], array_len(zero));
    "#;
    assert_eq!(run(source), "once\nonce\n7 7 0\n");
}

#[test]
fn count_checks_precede_execution_and_preserve_source_spans() {
    for (count, kind) in [
        ("4097", Kind::ArrayLimit),
        ("-1", Kind::ArrayLimit),
        ("1 + 1", Kind::ArrayLimit),
        ("size", Kind::ArrayLimit),
        ("true", Kind::TypeMismatch),
        ("((4097))", Kind::ArrayLimit),
        ("((-1))", Kind::ArrayLimit),
        ("((1 + 1))", Kind::ArrayLimit),
        ("((size))", Kind::ArrayLimit),
        ("((true))", Kind::TypeMismatch),
    ] {
        let source = format!("// नमस्ते\r\nbind size = 1; bind a = array_fill(0, {count});");
        let diagnostic = scarp::compile(&source).unwrap_err();
        assert_eq!(diagnostic.kind, kind, "{source}");
        assert_eq!(&source[diagnostic.span.start..diagnostic.span.end], count);
    }
    let err = scarp::compile("bind a = array_fill(0, 1, 2);").unwrap_err();
    assert_eq!(err.kind, Kind::CallArguments);
    let err = scarp::compile("bind a = array_fill(array_fill(0, 4096), 16);").unwrap_err();
    assert_eq!(err.kind, Kind::ArrayLimit);
}

#[test]
fn accumulated_allocations_are_not_waived_for_repeat_fill() {
    let source = "print(3); bind a = array_fill(0, 1); bind b = array_fill(0, 1);";
    let bytes = (0..512)
        .find(|&max_array_bytes| {
            scarp::check_with_options(
                "bind a = array_fill(0, 1);",
                ExecutionOptions {
                    max_array_bytes,
                    ..ExecutionOptions::default()
                },
            )
            .is_ok()
        })
        .expect("one element requires a small finite backing");
    assert!(bytes > 0);
    let options = ExecutionOptions {
        max_array_bytes: bytes,
        ..ExecutionOptions::default()
    };
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let RunError::Diagnostic(error) =
        scarp::run_with_io_and_options(source, &mut out, &mut err, options).unwrap_err()
    else {
        panic!("expected second allocation to fail");
    };
    assert_eq!(error.kind, Kind::ArrayAllocation);
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
    assert!(out.is_empty() && err.is_empty());
}

#[test]
fn generic_fill_specializes_the_exact_element_type() {
    let source = r#"
        pure funcra mirror<T>(value: T) -> array<T, 2> {
            return array_fill(value, 2);
        }
        bind a: array<integer, 2> = mirror(3);
        bind b: array<string, 2> = mirror("x");
        print(a[1], b[0]);
    "#;
    assert_eq!(run(source), "3 x\n");
}
