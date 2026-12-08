use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionOptions, RunError};

fn output(source: &str) -> String {
    let mut bytes = Vec::new();
    scarp::run(source, &mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

fn numbers(source: &str) -> Vec<f64> {
    output(source)
        .split_whitespace()
        .map(|part| part.parse::<f64>().unwrap())
        .collect()
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
        "{actual} != {expected}"
    );
}

#[test]
fn source_exact_math_operations_preserve_shape() {
    let source = r#"
        bind x: tensor<float, 4> = [-4.0, -1.0, 0.0, 9.0];
        print(tensor_abs(x));
        print(tensor_cbrt([tensor: <float, 3> [-8.0, 0.0, 27.0]]));
        print(tensor_sqrt([tensor: <float, 3> [0.0, 1.0, 4.0]]));
        print(tensor_reciprocal([tensor: <float, 2> [2.0, -4.0]]));
    "#;
    let actual = output(source);
    let lines = actual.lines().collect::<Vec<_>>();
    assert_eq!(lines.len(), 4);
    assert_eq!(lines[0], "tensor<float, 4> [4.0, 1.0, 0.0, 9.0]");
    assert_eq!(lines[2], "tensor<float, 3> [0.0, 1.0, 2.0]");
    assert_eq!(lines[3], "tensor<float, 2> [0.5, -0.25]");
    let cbrt = lines[1]
        .strip_prefix("tensor<float, 3> [")
        .unwrap()
        .strip_suffix(']')
        .unwrap()
        .split(", ")
        .map(|value| value.parse::<f64>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(cbrt.len(), 3);
    for (actual, expected) in cbrt.into_iter().zip([-2.0, 0.0, 3.0]) {
        close(actual, expected, 2e-15);
    }
}

#[test]
fn source_activation_like_math_has_expected_exact_branches() {
    let source = r#"
        bind x: tensor<float, 5> = [-10.0, -2.0, 0.0, 2.0, 10.0];
        print(tensor_leaky_relu(x));
        print(tensor_elu(x));
        print(tensor_gelu([tensor: <float, 2> [-10.0, 10.0]]));
        print(tensor_softsign([tensor: <float, 3> [-1.0, 0.0, 1.0]]));
    "#;
    let text = output(source);
    assert!(text.starts_with("tensor<float, 5> [-0.1, -0.02, 0.0, 2.0, 10.0]\n"));
    assert!(text.contains("tensor<float, 2> [0.0, 10.0]"));
    assert!(text.ends_with("tensor<float, 3> [-0.5, 0.0, 0.5]\n"));
}

#[test]
fn source_trigonometric_and_inverse_functions_match_rust_references() {
    let values = numbers(
        r#"
        bind x: tensor<float, 1> = [0.75];
        print(tensor_sin(x)[0]);
        print(tensor_cos(x)[0]);
        print(tensor_atan(x)[0]);
        print(tensor_asinh(x)[0]);
        print(tensor_expm1(x)[0]);
        print(tensor_ln1p(x)[0]);
        print(tensor_log2([tensor: <float, 1> [8.0]])[0]);
        print(tensor_log10([tensor: <float, 1> [1000.0]])[0]);
    "#,
    );
    let x = 0.75_f64;
    let expected = [
        x.sin(),
        x.cos(),
        x.atan(),
        x.asinh(),
        x.exp_m1(),
        x.ln_1p(),
        3.0,
        3.0,
    ];
    assert_eq!(values.len(), expected.len());
    for (actual, expected) in values.into_iter().zip(expected) {
        close(actual, expected, 2e-14);
    }
}

#[test]
fn explicit_math_backward_preserves_shape_and_multiplies_upstream() {
    let source = r#"
        bind x: tensor<float, 3> = [-2.0, 0.0, 4.0];
        bind g: tensor<float, 3> = [3.0, 5.0, -2.0];
        print(tensor_abs_backward(x,g));
        print(tensor_leaky_relu_backward(x,g));
        print(tensor_sqrt_backward(
            [tensor: <float, 3> [1.0,4.0,9.0]],
            [tensor: <float, 3> [2.0,4.0,6.0]]
        ));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 3> [-3.0, 0.0, -2.0]\n\
         tensor<float, 3> [0.03, 5.0, -2.0]\n\
         tensor<float, 3> [1.0, 1.0, 1.0]\n"
    );
}

#[test]
fn zero_cotangent_suppresses_sqrt_and_cbrt_derivative_singularities() {
    let source = r#"
        bind zero: tensor<float, 1> = [0.0];
        print(tensor_sqrt_backward(zero,zero));
        print(tensor_cbrt_backward(zero,zero));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 1> [0.0]\ntensor<float, 1> [0.0]\n"
    );

    for source in [
        "bind z:tensor<float,1>=[0.0]; bind g:tensor<float,1>=[1.0]; print(tensor_sqrt_backward(z,g));",
        "bind z:tensor<float,1>=[0.0]; bind g:tensor<float,1>=[1.0]; print(tensor_cbrt_backward(z,g));",
    ] {
        assert_eq!(scarp::check(source).unwrap_err().kind, Kind::NumericDomain);
    }
}

#[test]
fn invalid_forward_domains_are_reported_at_the_math_call() {
    let cases = [
        "bind x:tensor<float,1>=[-1.0]; print(tensor_sqrt(x));",
        "bind x:tensor<float,1>=[-1.0]; print(tensor_ln1p(x));",
        "bind x:tensor<float,1>=[0.0]; print(tensor_log2(x));",
        "bind x:tensor<float,1>=[-2.0]; print(tensor_log10(x));",
        "bind x:tensor<float,1>=[0.0]; print(tensor_reciprocal(x));",
    ];
    for source in cases {
        assert_eq!(scarp::check(source).unwrap_err().kind, Kind::NumericDomain);
    }
}

#[test]
fn tensor_value_grad_uses_advanced_math_vjps() {
    let source = r#"
        bind x: tensor<float, 3> = [0.0, 0.5, 1.0];
        bind result = tensor_value_grad(x, tensor_sum(tensor_sin(x)));
        print(result[0]);
        print(result[1][0]);
        print(result[1][1]);
        print(result[1][2]);
    "#;
    let values = numbers(source);
    let x = [0.0_f64, 0.5, 1.0];
    close(values[0], x.iter().map(|v| v.sin()).sum(), 2e-14);
    for (actual, point) in values[1..].iter().copied().zip(x) {
        close(actual, point.cos(), 2e-14);
    }
}

#[test]
fn tensor_value_grad_composes_multiple_advanced_operations() {
    let source = r#"
        bind x: tensor<float, 2> = [0.5, 2.0];
        bind result = tensor_value_grad(
            x,
            tensor_sum(tensor_ln1p(tensor_sqrt(tensor_abs(x))))
        );
        print(result[0]);
        print(result[1][0]);
        print(result[1][1]);
    "#;
    let values = numbers(source);
    let reference = |x: f64| x.abs().sqrt().ln_1p();
    let h = 1e-6;
    let points = [0.5_f64, 2.0];
    close(values[0], points.into_iter().map(reference).sum(), 2e-14);
    for (index, point) in points.into_iter().enumerate() {
        let expected = (reference(point + h) - reference(point - h)) / (2.0 * h);
        close(values[index + 1], expected, 2e-9);
    }
}

#[test]
fn advanced_math_works_in_typed_functions_and_generic_identity() {
    let source = r#"
        pure funcra wave(x: tensor<float, 2>) -> tensor<float, 2> {
            return tensor_sin(x);
        }
        pure funcra identity<T>(x: T) -> T { return x; }
        bind x: tensor<float, 2> = [0.0, 1.0];
        print(identity::<tensor<float,2>>(wave(x)));
    "#;
    let text = output(source);
    assert!(text.starts_with("tensor<float, 2> [0.0, "));
    let second: f64 = text
        .trim()
        .trim_start_matches("tensor<float, 2> [0.0, ")
        .trim_end_matches(']')
        .parse()
        .unwrap();
    close(second, 1.0_f64.sin(), 2e-14);
}

#[test]
fn advanced_math_rejects_wrong_types_and_arity_statically() {
    for (source, kind) in [
        ("print(tensor_sin(1.0));", Kind::TypeMismatch),
        (
            "bind x:tensor<float,1>=[1.0]; print(tensor_sin(x,x));",
            Kind::CallArguments,
        ),
        (
            "bind x:tensor<float,1>=[1.0]; print(tensor_sin_backward(x));",
            Kind::CallArguments,
        ),
        (
            "bind x:tensor<float,1>=[1.0]; bind g:tensor<float,1,1>=[[1.0]]; print(tensor_sin_backward(x,g));",
            Kind::TensorShape,
        ),
    ] {
        assert_eq!(scarp::compile(source).unwrap_err().kind, kind, "{source}");
    }
}

#[test]
fn advanced_math_uses_the_shared_vector_payload_budget() {
    let source = r#"
        bind x: tensor<float, 4> = [0.0,0.5,1.0,1.5];
        bind a = tensor_sin(x);
        bind b = tensor_cos(a);
        print(b);
    "#;
    let mut options = ExecutionOptions {
        max_vector_bytes: 12 * std::mem::size_of::<scarp::value::FiniteFloat>(),
        ..ExecutionOptions::default()
    };
    scarp::check_with_options(source, options).unwrap();
    options.max_vector_bytes -= 1;
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err().kind,
        Kind::VectorBudget
    );
}

#[test]
fn advanced_math_runtime_failure_discards_queued_output() {
    let source = r#"
        print("queued");
        bind x: tensor<float, 1> = [-1.0];
        print(tensor_sqrt(x));
    "#;
    let mut bytes = Vec::new();
    let RunError::Diagnostic(error) = scarp::run(source, &mut bytes).unwrap_err() else {
        panic!("expected diagnostic");
    };
    assert_eq!(error.kind, Kind::NumericDomain);
    assert!(bytes.is_empty());
}

#[test]
fn empty_tensors_flow_through_all_new_math_calls() {
    let source = r#"
        bind empty: tensor<float, 0> = [];
        print(tensor_abs(empty));
        print(tensor_sqrt(empty));
        print(tensor_sin(empty));
        print(tensor_reciprocal(empty));
        print(tensor_gelu(empty));
    "#;
    assert_eq!(output(source), "tensor<float, 0> []\n".repeat(5));
}

#[test]
fn source_extreme_finite_inputs_do_not_create_nan_for_saturating_operations() {
    let source = r#"
        bind x: tensor<float, 2> = [-1.7976931348623157e308, 1.7976931348623157e308];
        print(tensor_gelu(x));
        print(tensor_softsign(x));
        print(tensor_atan(x));
        print(tensor_asinh(x));
    "#;
    let text = output(source);
    assert!(!text.contains("NaN"));
    assert!(!text.contains("inf"));
}

#[test]
fn user_functions_can_shadow_advanced_math_builtins() {
    let source = r#"
        pure funcra tensor_sin(x: integer) -> integer { return x + 1; }
        pure funcra tensor_gelu(x: integer) -> integer { return x + 2; }
        print(tensor_sin(4), tensor_gelu(4));
    "#;
    assert_eq!(output(source), "5 6\n");
}

#[test]
fn bindings_can_reuse_advanced_math_names_without_calling_them() {
    let source = r#"
        bind tensor_sin = 1;
        bind tensor_cos = 2;
        bind tensor_gelu = 3;
        bind tensor_softsign = 4;
        print(tensor_sin,tensor_cos,tensor_gelu,tensor_softsign);
    "#;
    assert_eq!(output(source), "1 2 3 4\n");
}

#[test]
fn source_activation_tails_do_not_round_away_the_weighted_vjp() {
    let values = numbers(
        r#"
        bind x:tensor<float, 1> = [-746.0];
        bind g:tensor<float, 1> = [1.7976931348623157e308];
        print(tensor_swish(x)[0]);
        print(tensor_swish_backward(x,g)[0]);
        print(tensor_elu_backward(x,g)[0]);
        print(tensor_expm1_backward(x,g)[0]);
        "#,
    );
    assert_eq!(values.len(), 4);
    assert_eq!(values[0].to_bits(), 0x8000_0000_0000_009d);
    for (actual, expected) in values[1..].iter().zip([
        0xbd43_9201_1696_2e2f,
        0x3caa_e63b_e970_9cf1,
        0x3caa_e63b_e970_9cf1,
    ]) {
        assert!(actual.to_bits().abs_diff(expected) <= 4);
    }
}

#[test]
fn logarithm_adjoints_apply_the_cotangent_before_local_range_errors() {
    let actual = numbers(
        r#"
        bind low: tensor<float, 1> = [5e-324];
        bind negative: tensor<float, 1> = [-5e-324];
        bind large: tensor<float, 1> = [1.7976931348623157e308];
        print(tensor_log2_backward(low,low)[0]);
        print(tensor_log10_backward(low,negative)[0]);
        print(tensor_ln1p_backward(large,large)[0]);
        print(tensor_log2_backward(large,large)[0]);
        print(tensor_log10_backward(large,large)[0]);
        "#,
    );
    let expected = [
        std::f64::consts::LOG2_E,
        -std::f64::consts::LOG10_E,
        1.0,
        std::f64::consts::LOG2_E,
        std::f64::consts::LOG10_E,
    ];
    assert_eq!(actual.len(), expected.len());
    for (value, reference) in actual.into_iter().zip(expected) {
        assert!(
            value.to_bits().abs_diff(reference.to_bits()) <= 1,
            "{value} != {reference}",
        );
    }
}

#[test]
fn logarithm_adjoints_still_reject_true_overflow_without_output() {
    for operation in ["tensor_log2_backward", "tensor_log10_backward"] {
        let source = format!(
            "print(123); bind x:tensor<float,1>=[5e-324]; \
             bind g:tensor<float,1>=[2.0]; print({operation}(x,g));"
        );
        let mut checked = Vec::new();
        let result = scarp::run(&source, &mut checked).unwrap_err();
        let RunError::Diagnostic(error) = result else {
            panic!("expected runtime diagnostic");
        };
        assert_eq!(error.kind, Kind::NonFiniteNumber);
        assert!(checked.is_empty(), "atomic stdout must be empty");
    }
}
