use scarp::diagnostics::DiagnosticKind;

const ITEM: &str = "pure funcra item<T>(xs:list<T>=[list:<T>])->T { return xs[0]; }";

fn run(source: &str) -> Vec<u8> {
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    out
}

#[test]
fn fixed_and_variadic_builtin_arguments_contextualize_nested_return_only_calls() {
    let source = format!(
        "{ITEM}
        print(integer_abs(if true {{ -12 }} else {{ item() }}));
        print(decimal(if true {{ \"0.375\" }} else {{ item() }}));
        print(integer_gcd(18, (if true {{ 12 }} else {{ item() }}), 30));
        print(sum(scale([2.0], if true {{ 2.5 }} else {{ item() }})));
        print(len(if true {{ [1.0] }} else {{ item() }}));"
    );
    assert_eq!(run(&source), b"12\n0.375\n6\n5.0\n1\n");
}

#[test]
fn source_function_parameters_win_over_a_shadowed_builtin_signature() {
    let source = format!(
        "{ITEM}
        pure funcra integer_abs(value: string) -> string {{ return value; }}
        print(integer_abs(if true {{ \"user signature\" }} else {{ item() }}));"
    );
    assert_eq!(run(&source), b"user signature\n");
}

#[test]
fn overloads_do_not_impose_one_of_several_possible_argument_types() {
    for expression in [
        "to_integer(item())",
        "bits_count_ones(item())",
        "matmul(item(), item())",
    ] {
        let source = format!("{ITEM}\nprint({expression});");
        let error = scarp::compile(&source).unwrap_err();
        assert_eq!(error.kind, DiagnosticKind::GenericArguments, "{error}");
        assert_eq!(&source[error.span.start..error.span.end], "item");
    }

    let output = run("print(to_integer(to_i8(9)), bits_count_ones(to_i8(3)));\n\
         bind a = [tensor: <float,1,1> [[2.0]]];\n\
         print(tensor_sum(matmul(a, a)));");
    assert_eq!(output, b"9 2\n4.0\n");
}

#[test]
fn malformed_intrinsic_calls_and_explicit_types_keep_normal_validation() {
    for (expression, kind) in [
        ("integer_gcd(9)", DiagnosticKind::CallArguments),
        ("integer_abs(n: -3)", DiagnosticKind::CallArguments),
        (
            "integer_abs::<integer>(-3)",
            DiagnosticKind::GenericArguments,
        ),
        ("integer_abs(1.5)", DiagnosticKind::TypeMismatch),
        ("item()", DiagnosticKind::GenericArguments),
    ] {
        let source = format!("{ITEM}\nprint({expression});");
        assert_eq!(scarp::compile(&source).unwrap_err().kind, kind);
    }
}
