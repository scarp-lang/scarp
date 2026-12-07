use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionOptions, RunError};

fn output(source: &str) -> String {
    let mut bytes = Vec::new();
    scarp::run(source, &mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

fn floats(source: &str) -> Vec<f64> {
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
fn squared_absolute_and_huber_losses_are_source_visible() {
    let source = r#"
        bind p: tensor<float, 3> = [1.0,3.0,-1.0];
        bind y: tensor<float, 3> = [2.0,1.0,-1.0];
        print(tensor_squared_error(p,y));
        print(tensor_absolute_error(p,y));
        print(tensor_huber(p,y));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 3> [1.0, 4.0, 0.0]\n\
         tensor<float, 3> [1.0, 2.0, 0.0]\n\
         tensor<float, 3> [0.5, 1.5, 0.0]\n"
    );
}

#[test]
fn loss_broadcasting_is_inferred_exactly() {
    let source = r#"
        bind p: tensor<float, 2, 3> = [[1.0,2.0,3.0],[4.0,5.0,6.0]];
        bind y: tensor<float, 3> = [1.0,2.0,4.0];
        print(tensor_squared_error(p,y));
        bind g: tensor<float, 2, 3> = [[1.0,1.0,1.0],[1.0,1.0,1.0]];
        bind grads = tensor_squared_error_backward(p,y,g);
        print(grads[0]);
        print(grads[1]);
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 2, 3> [0.0, 0.0, 1.0, 9.0, 9.0, 4.0]\n\
         tensor<float, 2, 3> [0.0, 0.0, -2.0, 6.0, 6.0, 4.0]\n\
         tensor<float, 3> [-6.0, -6.0, -2.0]\n"
    );
}

#[test]
fn explicit_squared_loss_backward_accepts_large_difference_with_small_cotangent() {
    let source = r#"
        bind p: tensor<float, 2> = [8.98846567431158e307, -8.98846567431158e307];
        bind y: tensor<float, 2> = [-8.98846567431158e307, 8.98846567431158e307];
        bind g: tensor<float, 2> = [9.332636185032189e-302, 9.332636185032189e-302];
        bind gradients = tensor_squared_error_backward(p,y,g);
        print(gradients[0][0], gradients[0][1], gradients[1][0], gradients[1][1]);
    "#;
    assert_eq!(
        floats(source),
        vec![33554432.0, -33554432.0, -33554432.0, 33554432.0]
    );
}

#[test]
fn bce_logits_stays_finite_for_extreme_logits() {
    let source = r#"
        bind p: tensor<float, 4> = [
            -1.7976931348623157e308,
             1.7976931348623157e308,
            -1000.0,
             1000.0
        ];
        bind y: tensor<float, 4> = [0.0,1.0,1.0,0.0];
        print(tensor_bce_logits(p,y));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 4> [0.0, 0.0, 1000.0, 1000.0]\n"
    );
}

#[test]
fn bce_logits_rejects_targets_outside_probability_domain() {
    for target in ["-0.1", "1.1"] {
        let source = format!(
            "bind p:tensor<float,1>=[0.0]; bind y:tensor<float,1>=[{target}]; print(tensor_bce_logits(p,y));"
        );
        assert_eq!(scarp::check(&source).unwrap_err().kind, Kind::NumericDomain);
    }
}

#[test]
fn explicit_bce_backward_returns_prediction_and_target_gradients() {
    let source = r#"
        bind p: tensor<float, 1> = [0.0];
        bind y: tensor<float, 1> = [0.25];
        bind g: tensor<float, 1> = [2.0];
        bind grads = tensor_bce_logits_backward(p,y,g);
        print(grads[0]);
        print(grads[1]);
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 1> [0.5]\ntensor<float, 1> [0.0]\n"
    );
}

#[test]
fn log_cosh_matches_stable_scalar_reference() {
    let values = floats(
        r#"
        bind p: tensor<float, 3> = [-20.0, 0.5, 20.0];
        bind y: tensor<float, 3> = [0.0,0.0,0.0];
        bind loss = tensor_log_cosh(p,y);
        print(loss[0]);
        print(loss[1]);
        print(loss[2]);
    "#,
    );
    let reference = |x: f64| x.abs() + (-2.0 * x.abs()).exp().ln_1p() - std::f64::consts::LN_2;
    for (actual, point) in values.into_iter().zip([-20.0_f64, 0.5, 20.0]) {
        close(actual, reference(point), 2e-14);
    }
}

#[test]
fn tensor_value_grad_differentiates_squared_error() {
    let source = r#"
        bind p: tensor<float, 3> = [1.0,2.0,4.0];
        bind y: tensor<float, 3> = [0.0,1.0,2.0];
        print(tensor_value_grad(p, tensor_sum(tensor_squared_error(p,y))));
    "#;
    assert_eq!(output(source), "(6.0, tensor<float, 3> [2.0, 2.0, 4.0])\n");
}

#[test]
fn tensor_value_grad_accumulates_broadcast_target_gradient() {
    let source = r#"
        bind p: tensor<float, 2, 2> = [[1.0,2.0],[3.0,4.0]];
        bind y: tensor<float, 2> = [0.0,1.0];
        print(tensor_value_grad(y, tensor_sum(tensor_squared_error(p,y))));
    "#;
    assert_eq!(output(source), "(20.0, tensor<float, 2> [-8.0, -8.0])\n");
}

#[test]
fn tensor_value_grad_composes_huber_with_advanced_math() {
    let source = r#"
        bind p: tensor<float, 2> = [0.5,2.0];
        bind y: tensor<float, 2> = [0.0,0.0];
        print(tensor_value_grad(
            p,
            tensor_sum(tensor_huber(tensor_sin(p),y))
        ));
    "#;
    let text = output(source);
    assert!(text.starts_with('('));
    assert!(text.contains("tensor<float, 2>"));
}

#[test]
fn loss_calls_check_arity_types_and_upstream_shape() {
    for (source, kind) in [
        (
            "bind p:tensor<float,1>=[1.0]; print(tensor_squared_error(p));",
            Kind::CallArguments,
        ),
        (
            "bind p:tensor<float,1>=[1.0]; print(tensor_squared_error(p,1.0));",
            Kind::TypeMismatch,
        ),
        (
            "bind p:tensor<float,2>=[1.0,2.0]; bind y:tensor<float,2>=[0.0,0.0]; bind g:tensor<float,1>=[1.0]; print(tensor_squared_error_backward(p,y,g));",
            Kind::TensorShape,
        ),
    ] {
        assert_eq!(scarp::compile(source).unwrap_err().kind, kind, "{source}");
    }
}

#[test]
fn loss_results_work_in_typed_functions_and_generics() {
    let source = r#"
        pure funcra loss(
            p: tensor<float, 2>,
            y: tensor<float, 2>
        ) -> tensor<float, 2> {
            return tensor_huber(p,y);
        }
        pure funcra identity<T>(x: T) -> T { return x; }
        bind p: tensor<float, 2> = [1.0,3.0];
        bind y: tensor<float, 2> = [0.0,1.0];
        print(identity::<tensor<float,2>>(loss(p,y)));
    "#;
    assert_eq!(output(source), "tensor<float, 2> [0.5, 1.5]\n");
}

#[test]
fn losses_share_the_execution_vector_budget() {
    let source = r#"
        bind p: tensor<float, 4> = [1.0,2.0,3.0,4.0];
        bind y: tensor<float, 4> = [0.0,0.0,0.0,0.0];
        print(tensor_squared_error(p,y));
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
fn loss_failure_discards_pending_output() {
    let source = r#"
        print("queued");
        bind p: tensor<float, 1> = [0.0];
        bind y: tensor<float, 1> = [2.0];
        print(tensor_bce_logits(p,y));
    "#;
    let mut bytes = Vec::new();
    let RunError::Diagnostic(error) = scarp::run(source, &mut bytes).unwrap_err() else {
        panic!("expected diagnostic");
    };
    assert_eq!(error.kind, Kind::NumericDomain);
    assert!(bytes.is_empty());
}

#[test]
fn user_functions_can_shadow_loss_builtin_names() {
    let source = r#"
        pure funcra tensor_huber(x: integer) -> integer { return x + 1; }
        pure funcra tensor_bce_logits(x: integer) -> integer { return x + 2; }
        print(tensor_huber(4), tensor_bce_logits(4));
    "#;
    assert_eq!(output(source), "5 6\n");
}

#[test]
fn empty_loss_output_preserves_static_broadcast_shape() {
    let source = r#"
        bind p: tensor<float, 0, 3> = [];
        bind y: tensor<float, 3> = [0.0,1.0,0.0];
        print(tensor_squared_error(p,y));
    "#;
    assert_eq!(output(source), "tensor<float, 0, 3> []\n");
}
