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

fn atomic_failure(source: &str, kind: Kind) {
    let expected = scarp::check(source).unwrap_err();
    assert_eq!(expected.kind, kind, "{source}: {expected:?}");
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let RunError::Diagnostic(actual) =
        scarp::run_with_io(source, &mut stdout, &mut stderr).unwrap_err()
    else {
        panic!("expected diagnostic failure");
    };
    assert_eq!(actual, expected);
    assert!(stdout.is_empty());
    assert!(stderr.is_empty());
}

#[test]
fn momentum_source_state_and_update_are_typed_and_immutable() {
    let source = r#"
        bind w: tensor<float, 2> = [2.0, -3.0];
        bind g: tensor<float, 2> = [4.0, -8.0];
        bind state = tensor_momentum_init(w, 0.75, 0.25, false);
        bind update = tensor_momentum(w, g, state, 0.05);
        print(state[0][0], state[0][1], state[1], state[2], state[3]);
        print(w[0], w[1], update[0][0], update[0][1]);
        print(update[1][0][0], update[1][0][1]);
    "#;
    assert_eq!(
        output(source),
        "0.0 0.0 0.75 0.25 false\n2.0 -3.0 1.85 -2.7\n3.0 -6.0\n"
    );
}

#[test]
fn momentum_source_matches_multistep_reference() {
    let source = r#"
        var w: tensor<float, 2> = [2.0, -3.0];
        bind g: tensor<float, 2> = [4.0, -8.0];
        var state = tensor_momentum_init(w, 0.5, 0.0, false);
        repeat 4 as i {
            bind update = tensor_momentum(w, g, state, 0.05);
            w = update[0];
            state = update[1];
            print(w[0], w[1], state[0][0], state[0][1]);
        }
    "#;
    let actual = numbers(source);
    let mut weights = [2.0, -3.0];
    let mut velocity = [0.0, 0.0];
    for step in 0..4 {
        for i in 0..2 {
            let gradient = [4.0, -8.0][i];
            velocity[i] = 0.5 * velocity[i] + gradient;
            weights[i] -= 0.05 * velocity[i];
        }
        let row = &actual[step * 4..step * 4 + 4];
        for (actual, expected) in row
            .iter()
            .zip([weights[0], weights[1], velocity[0], velocity[1]])
        {
            assert!((actual - expected).abs() < 1e-12);
        }
    }
}

#[test]
fn source_nesterov_uses_checked_configuration() {
    let source = r#"
        bind w: tensor<float, 1> = [10.0];
        bind g: tensor<float, 1> = [4.0];
        bind state = tensor_momentum_init(w, 0.5, 0.0, true);
        bind update = tensor_momentum(w, g, state, 0.25);
        print(update[0][0], update[1][0][0]);
    "#;
    // Initial velocity is zero, v'=4, direction=4+.5*4=6.
    assert_eq!(output(source), "8.5 4.0\n");
    for call in [
        "tensor_momentum_init(w, 0.0, 0.0, true)",
        "tensor_momentum_init(w, 0.5, 0.1, true)",
        "tensor_momentum_init(w, 1.0, 0.0, false)",
        "tensor_momentum_init(w, 0.5, -0.1, false)",
    ] {
        let program = format!("bind w: tensor<float, 1> = [1.0]; print(1); print({call});");
        atomic_failure(&program, Kind::NumericDomain);
    }
}

#[test]
fn adagrad_source_matches_independent_reference() {
    let source = r#"
        var w: tensor<float, 2> = [2.0, -3.0];
        bind g: tensor<float, 2> = [4.0, -8.0];
        var state = tensor_adagrad_init(w, 0.125);
        repeat 4 as i {
            bind update = tensor_adagrad(w, g, state, 0.2);
            w = update[0];
            state = update[1];
            print(w[0], w[1], state[0][0], state[0][1], state[1]);
        }
    "#;
    let actual = numbers(source);
    let mut weights = [2.0, -3.0];
    let mut squares: [f64; 2] = [0.0, 0.0];
    for step in 1..=4 {
        for i in 0..2 {
            let gradient: f64 = [4.0, -8.0][i];
            squares[i] += gradient * gradient;
            weights[i] -= 0.2 * gradient / (squares[i].sqrt() + 0.125);
        }
        let row = &actual[(step - 1) * 5..step * 5];
        for (actual, expected) in
            row.iter()
                .zip([weights[0], weights[1], squares[0], squares[1], step as f64])
        {
            assert!((actual - expected).abs() < 1e-12);
        }
    }
}

#[test]
fn rmsprop_source_matches_independent_reference() {
    let source = r#"
        var w: tensor<float, 2> = [2.0, -3.0];
        bind g: tensor<float, 2> = [4.0, -8.0];
        var state = tensor_rmsprop_init(w, 0.75, 0.125);
        repeat 4 as i {
            bind update = tensor_rmsprop(w, g, state, 0.1);
            w = update[0];
            state = update[1];
            print(w[0], w[1], state[0][0], state[0][1], state[1]);
        }
    "#;
    let actual = numbers(source);
    let mut weights = [2.0, -3.0];
    let mut average: [f64; 2] = [0.0, 0.0];
    for step in 1..=4 {
        for i in 0..2 {
            let gradient: f64 = [4.0, -8.0][i];
            average[i] = 0.75 * average[i] + 0.25 * gradient * gradient;
            weights[i] -= 0.1 * gradient / (average[i].sqrt() + 0.125);
        }
        let row = &actual[(step - 1) * 5..step * 5];
        for (actual, expected) in
            row.iter()
                .zip([weights[0], weights[1], average[0], average[1], step as f64])
        {
            assert!((actual - expected).abs() < 1e-12);
        }
    }
}

#[test]
fn lion_source_matches_independent_reference() {
    let source = r#"
        var w: tensor<float, 2> = [2.0, -3.0];
        bind g: tensor<float, 2> = [4.0, -8.0];
        var state = tensor_lion_init(w, 0.75, 0.5);
        repeat 4 as i {
            bind update = tensor_lion(w, g, state, 0.1);
            w = update[0];
            state = update[1];
            print(w[0], w[1], state[0][0], state[0][1], state[1]);
        }
    "#;
    let actual = numbers(source);
    let mut weights = [2.0, -3.0];
    let mut momentum = [0.0, 0.0];
    for step in 1..=4 {
        for i in 0..2 {
            let gradient: f64 = [4.0, -8.0][i];
            let direction = 0.75 * momentum[i] + 0.25 * gradient;
            weights[i] -= 0.1 * if direction > 0.0 { 1.0 } else { -1.0 };
            momentum[i] = 0.5 * momentum[i] + 0.5 * gradient;
        }
        let row = &actual[(step - 1) * 5..step * 5];
        for (actual, expected) in row.iter().zip([
            weights[0],
            weights[1],
            momentum[0],
            momentum[1],
            step as f64,
        ]) {
            assert!((actual - expected).abs() < 1e-12);
        }
    }
}

#[test]
fn lion_zero_direction_is_a_noop_at_source_level() {
    let source = r#"
        bind w: tensor<float, 2> = [2.0, -3.0];
        bind g: tensor<float, 2> = [0.0, -0.0];
        bind state = tensor_lion_init(w, 0.75, 0.5);
        bind update = tensor_lion(w, g, state, 1.0);
        print(update[0][0], update[0][1], update[1][0][0], update[1][0][1]);
    "#;
    assert_eq!(output(source), "2.0 -3.0 0.0 0.0\n");
}

#[test]
fn source_optimizer_type_errors_are_compile_time_diagnostics() {
    let cases = [
        (
            "bind w: tensor<float, 2>=[1.0,2.0]; bind g: tensor<float, 1,2>=[[1.0,2.0]]; print(tensor_momentum(w,g,tensor_momentum_init(w,0.5,0.0,false),0.1));",
            Kind::TypeMismatch,
        ),
        (
            "bind w: tensor<float, 2>=[1.0,2.0]; print(tensor_momentum_init(w,0.5,0.0,1));",
            Kind::TypeMismatch,
        ),
        (
            "bind w: tensor<float, 2>=[1.0,2.0]; print(tensor_adagrad_init(w,true));",
            Kind::TypeMismatch,
        ),
        (
            "bind w: tensor<float, 2>=[1.0,2.0]; print(tensor_rmsprop_init(w,0.9,true));",
            Kind::TypeMismatch,
        ),
        (
            "bind w: tensor<float, 2>=[1.0,2.0]; print(tensor_lion_init(w,true,0.9));",
            Kind::TypeMismatch,
        ),
    ];
    for (source, kind) in cases {
        assert_eq!(scarp::compile(source).unwrap_err().kind, kind, "{source}");
    }
}

#[test]
fn source_optimizer_arity_and_named_arguments_are_rejected() {
    let declarations = "bind w: tensor<float,1>=[1.0]; bind g: tensor<float,1>=[1.0];";
    for expression in [
        "tensor_momentum_init(w,0.5,0.0)",
        "tensor_momentum_init(w,0.5,0.0,false,1.0)",
        "tensor_adagrad_init(w)",
        "tensor_rmsprop_init(w,0.9)",
        "tensor_lion_init(w,0.9)",
        "tensor_momentum(w,g,0.1)",
        "tensor_adagrad(w,g,0.1)",
        "tensor_rmsprop(w,g,0.1)",
        "tensor_lion(w,g,0.1)",
        "tensor_adagrad_init(weights: w, epsilon: 1e-8)",
    ] {
        let source = format!("{declarations} print({expression});");
        assert_eq!(
            scarp::compile(&source).unwrap_err().kind,
            Kind::CallArguments,
            "{expression}"
        );
    }
}

#[test]
fn tampered_source_checkpoints_are_runtime_diagnostics_and_atomic() {
    let prefix = r#"
        bind w: tensor<float, 1> = [1.0];
        bind g: tensor<float, 1> = [1.0];
        print(99);
    "#;
    for expression in [
        "tensor_adagrad(w,g,([tensor: <float, 1> [1.0]],0,0.1),0.1)",
        "tensor_rmsprop(w,g,([tensor: <float, 1> [1.0]],0,0.9,0.1),0.1)",
        "tensor_lion(w,g,([tensor: <float, 1> [1.0]],0,0.9,0.99),0.1)",
        "tensor_adagrad(w,g,([tensor: <float, 1> [0.0]],9223372036854775807,0.1),0.1)",
        "tensor_rmsprop(w,g,([tensor: <float, 1> [0.0]],9223372036854775807,0.9,0.1),0.1)",
        "tensor_lion(w,g,([tensor: <float, 1> [0.0]],9223372036854775807,0.9,0.99),0.1)",
    ] {
        let source = format!("{prefix} print({expression});");
        atomic_failure(&source, Kind::NumericDomain);
    }
}

#[test]
fn negative_learning_rates_are_runtime_domain_errors() {
    let source = r#"
        bind w: tensor<float, 1> = [1.0];
        bind g: tensor<float, 1> = [1.0];
        bind m = tensor_momentum_init(w,0.5,0.0,false);
        bind a = tensor_adagrad_init(w,0.1);
        bind r = tensor_rmsprop_init(w,0.9,0.1);
        bind l = tensor_lion_init(w,0.9,0.99);
    "#;
    for expression in [
        "tensor_momentum(w,g,m,-0.1)",
        "tensor_adagrad(w,g,a,-0.1)",
        "tensor_rmsprop(w,g,r,-0.1)",
        "tensor_lion(w,g,l,-0.1)",
    ] {
        atomic_failure(
            &format!("{source} print(1); print({expression});"),
            Kind::NumericDomain,
        );
    }
}

#[test]
fn source_states_preserve_tensor_shapes() {
    let source = r#"
        bind w: tensor<float, 2, 2> = [[1.0,2.0],[3.0,4.0]];
        bind g: tensor<float, 2, 2> = [[0.1,0.2],[0.3,0.4]];
        bind m = tensor_momentum(w,g,tensor_momentum_init(w,0.5,0.0,false),0.1);
        bind a = tensor_adagrad(w,g,tensor_adagrad_init(w,0.1),0.1);
        bind r = tensor_rmsprop(w,g,tensor_rmsprop_init(w,0.9,0.1),0.1);
        bind l = tensor_lion(w,g,tensor_lion_init(w,0.9,0.99),0.1);
        print(m[0], m[1][0]);
        print(a[0], a[1][0]);
        print(r[0], r[1][0]);
        print(l[0], l[1][0]);
    "#;
    let text = output(source);
    assert_eq!(text.lines().count(), 4);
    for line in text.lines() {
        assert_eq!(line.matches("tensor<float, 2, 2>").count(), 2, "{line}");
    }
}

#[test]
fn old_state_snapshots_survive_new_source_updates() {
    let source = r#"
        bind w: tensor<float, 1> = [1.0];
        bind g: tensor<float, 1> = [2.0];
        bind state = tensor_adagrad_init(w,0.1);
        bind first = tensor_adagrad(w,g,state,0.1);
        bind second = tensor_adagrad(first[0],g,first[1],0.1);
        print(state[0][0], state[1]);
        print(first[1][0][0], first[1][1]);
        print(second[1][0][0], second[1][1]);
    "#;
    assert_eq!(output(source), "0.0 0\n4.0 1\n8.0 2\n");
}

#[test]
fn source_optimizer_vector_budget_counts_new_numeric_buffers() {
    let source = r#"
        bind w: tensor<float, 2> = [1.0,2.0];
        bind g: tensor<float, 2> = [3.0,4.0];
        bind state = tensor_adagrad_init(w,0.1);
        bind update = tensor_adagrad(w,g,state,0.1);
        print(update[0][0]);
    "#;
    let generous = ExecutionOptions {
        max_vector_bytes: 1024,
        ..ExecutionOptions::default()
    };
    scarp::check_with_options(source, generous).unwrap();
    // Tighten to a deliberately tiny cumulative budget. The source literals
    // and optimizer state/output buffers together cannot fit.
    let error = scarp::check_with_options(
        source,
        ExecutionOptions {
            max_vector_bytes: 15,
            ..generous
        },
    )
    .unwrap_err();
    assert_eq!(error.kind, Kind::VectorBudget);
}

#[test]
fn optimizer_source_calls_can_live_inside_typed_functions() {
    let source = r#"
        pure funcra update(
            w: tensor<float, 2>,
            g: tensor<float, 2>,
            state: tuple<tensor<float, 2>, integer, float>
        ) -> tuple<tensor<float, 2>, tuple<tensor<float, 2>, integer, float>> {
            return tensor_adagrad(w,g,state,0.1);
        }
        bind w: tensor<float, 2> = [1.0,2.0];
        bind g: tensor<float, 2> = [2.0,4.0];
        bind state = tensor_adagrad_init(w,0.1);
        bind next = update(w,g,state);
        print(next[1][1], next[0][0]);
    "#;
    assert!(output(source).starts_with("1 "));
}

#[test]
fn optimizer_states_pass_through_generic_identity_without_shape_loss() {
    let source = r#"
        pure funcra identity<T>(x: T) -> T { return x; }
        bind w: tensor<float, 2> = [1.0,2.0];
        bind state = identity::<tuple<tensor<float, 2>, integer, float>>(
            tensor_adagrad_init(w,0.1)
        );
        print(state[0], state[1], state[2]);
    "#;
    assert_eq!(output(source), "tensor<float, 2> [0.0, 0.0] 0 0.1\n");
}

#[test]
fn source_momentum_converges_on_quadratic() {
    let source = r#"
        var w: tensor<float, 1> = [-8.0];
        var state = tensor_momentum_init(w,0.8,0.0,false);
        repeat 300 as i {
            bind g = (w - [tensor: <float> 3.0]) * [tensor: <float> 2.0];
            bind update = tensor_momentum(w,g,state,0.02);
            w = update[0];
            state = update[1];
        }
        print(w[0]);
    "#;
    let value: f64 = output(source).trim().parse().unwrap();
    assert!((value - 3.0).abs() < 1e-5);
}

#[test]
fn source_adagrad_converges_on_quadratic() {
    let source = r#"
        var w: tensor<float, 1> = [-8.0];
        var state = tensor_adagrad_init(w,1e-8);
        repeat 1200 as i {
            bind g = (w - [tensor: <float> 3.0]) * [tensor: <float> 2.0];
            bind update = tensor_adagrad(w,g,state,0.5);
            w = update[0];
            state = update[1];
        }
        print(w[0]);
    "#;
    let value: f64 = output(source).trim().parse().unwrap();
    assert!((value - 3.0).abs() < 0.01);
}

#[test]
fn source_rmsprop_reduces_quadratic_loss() {
    let source = r#"
        var w: tensor<float, 1> = [-8.0];
        var state = tensor_rmsprop_init(w,0.9,1e-8);
        repeat 500 as i {
            bind g = (w - [tensor: <float> 3.0]) * [tensor: <float> 2.0];
            bind update = tensor_rmsprop(w,g,state,0.03);
            w = update[0];
            state = update[1];
        }
        print(w[0]);
    "#;
    let value: f64 = output(source).trim().parse().unwrap();
    assert!((value - 3.0).abs() < 0.5);
}

#[test]
fn source_lion_moves_toward_quadratic_minimum() {
    let source = r#"
        var w: tensor<float, 1> = [-8.0];
        var state = tensor_lion_init(w,0.9,0.99);
        repeat 400 as i {
            bind g = (w - [tensor: <float> 3.0]) * [tensor: <float> 2.0];
            bind update = tensor_lion(w,g,state,0.02);
            w = update[0];
            state = update[1];
        }
        print(w[0]);
    "#;
    let value: f64 = output(source).trim().parse().unwrap();
    assert!((value - 3.0).abs() < 6.0);
}

#[test]
fn optimizer_shadowing_by_user_functions_remains_legal() {
    let source = r#"
        pure funcra tensor_lion(x: integer) -> integer { return x + 1; }
        pure funcra tensor_adagrad_init(x: integer) -> integer { return x + 2; }
        print(tensor_lion(4), tensor_adagrad_init(5));
    "#;
    assert_eq!(output(source), "5 7\n");
}

#[test]
fn optimizer_names_can_be_local_bindings_when_not_called() {
    let source = r#"
        bind tensor_momentum = 1;
        bind tensor_adagrad = 2;
        bind tensor_rmsprop = 3;
        bind tensor_lion = 4;
        print(tensor_momentum, tensor_adagrad, tensor_rmsprop, tensor_lion);
    "#;
    assert_eq!(output(source), "1 2 3 4\n");
}

#[test]
fn zero_length_tensor_optimizer_states_are_supported() {
    let source = r#"
        bind w: tensor<float, 0> = [];
        bind g: tensor<float, 0> = [];
        bind m = tensor_momentum(w,g,tensor_momentum_init(w,0.5,0.0,false),0.1);
        bind a = tensor_adagrad(w,g,tensor_adagrad_init(w,0.1),0.1);
        bind r = tensor_rmsprop(w,g,tensor_rmsprop_init(w,0.9,0.1),0.1);
        bind l = tensor_lion(w,g,tensor_lion_init(w,0.9,0.99),0.1);
        print(m[0], a[0], r[0], l[0]);
        print(a[1][1], r[1][1], l[1][1]);
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 0> [] tensor<float, 0> [] tensor<float, 0> [] tensor<float, 0> []\n1 1 1\n"
    );
}

#[test]
fn representable_large_values_do_not_create_nonfinite_state() {
    let source = r#"
        bind w: tensor<float, 1> = [0.0];
        bind g: tensor<float, 1> = [1e155];
        bind r = tensor_rmsprop(w,g,tensor_rmsprop_init(w,0.99,1.0),0.0);
        print(r[1][0][0], r[0][0]);
    "#;
    let values = numbers(source);
    assert!(values[0].is_finite());
    assert_eq!(values[1], 0.0);
}

#[test]
fn nonfinite_updates_discard_all_queued_output() {
    let common = r#"
        bind w: tensor<float, 1> = [-1e308];
        bind g: tensor<float, 1> = [1e308];
        print(123);
    "#;
    for expression in [
        "tensor_momentum(w,g,tensor_momentum_init(w,0.9,0.0,false),1e308)",
        "tensor_adagrad(w,g,tensor_adagrad_init(w,0.1),1e308)",
        "tensor_lion(w,g,tensor_lion_init(w,0.9,0.99),1e308)",
    ] {
        let source = format!("{common} print({expression});");
        let error = scarp::check(&source).unwrap_err();
        assert!(matches!(
            error.kind,
            Kind::NonFiniteNumber | Kind::NumericDomain
        ));
        let mut out = Vec::new();
        assert!(scarp::run(&source, &mut out).is_err());
        assert!(out.is_empty());
    }
}
