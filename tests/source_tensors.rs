use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionOptions, RunError};

fn output(source: &str) -> String {
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    String::from_utf8(output).unwrap()
}

#[test]
fn source_tensor_training_and_scalar_gradient_example() {
    assert_eq!(
        output(include_str!("../examples/tensor_learning.srp")),
        include_str!("../examples/tensor_learning.stdout"),
    );
}

#[test]
fn shapes_are_exact_and_zero_axes_are_preserved() {
    let source = "
        bind data: tensor<float, 2, 0> = [];
        bind scalar = [tensor: <float> 3.0];
        print(data[1], tensor_sum_axis(data, 1), tensor_item(scalar));
        print(tensor_transpose(data), tensor_reshape(data, 0, 7));
        print(tensor_broadcast(scalar, 2, 2));
        print(tensor_sum(data), data == data);
    ";
    assert_eq!(
        output(source),
        "tensor<float, 0> [] tensor<float, 2> [0.0, 0.0] 3.0\n\
         tensor<float, 0, 2> [] tensor<float, 0, 7> []\n\
         tensor<float, 2, 2> [3.0, 3.0, 3.0, 3.0]\n\
         0.0 true\n",
    );
}

#[test]
fn source_shape_and_numeric_errors_are_precise() {
    let compile_cases = [
        (
            "bind x: tensor<float, 2, 2> = [[1.0], [2.0]];",
            Kind::TensorShape,
        ),
        ("bind x: tensor<int, 2> = [];", Kind::TensorShape),
        ("bind x: tensor<float, 300, 300> = [];", Kind::TensorShape),
        ("bind x: tensor<float, 0, 65537> = [];", Kind::TensorShape),
        ("bind x: tensor<float, 1> = [1];", Kind::TypeMismatch),
        ("print([tensor: <float> 1.0][0]);", Kind::TensorIndex),
        (
            "print(matmul([tensor: <float, 1> [1.0]], [tensor: <float, 1> [1.0]]));",
            Kind::TensorShape,
        ),
        (
            "bind n = 1; print(tensor_reshape([tensor: <float> 1.0], n));",
            Kind::TensorShape,
        ),
        (
            "print(tensor_sum_axis([tensor: <float, 1> [1.0]], 1));",
            Kind::TensorShape,
        ),
        (
            "print(tensor_broadcast([tensor: <float, 0> []], 1));",
            Kind::TensorShape,
        ),
        (
            "print(tensor_square_backward([tensor: <float> 1.0], [tensor: <float, 1> [1.0]]));",
            Kind::TensorShape,
        ),
    ];
    for (source, kind) in compile_cases {
        assert_eq!(scarp::compile(source).unwrap_err().kind, kind, "{source}");
    }
    for source in [
        "bind data: tensor<float, 2> = [1.0, 2.0]; print(data[2]);",
        "bind data: tensor<float, 2> = [1.0, 2.0]; print(data[-1]);",
    ] {
        let error = scarp::check(source).unwrap_err();
        assert_eq!(error.kind, Kind::TensorIndex);
        assert!(["2", "-1"].contains(&&source[error.span.start..error.span.end]));
    }
    let source = "print(9); print([tensor: <float> 1.0] / [tensor: <float> 0.0]);";
    let mut captured = Vec::new();
    assert!(scarp::run(source, &mut captured).is_err());
    assert_eq!(scarp::check(source).unwrap_err().kind, Kind::NumericDomain);
    assert!(captured.is_empty());
}

#[test]
fn reshape_and_index_share_storage_and_reassignment_keeps_snapshots() {
    let source = "
        var matrix: tensor<float, 2, 2> = [[1.0, 2.0], [3.0, 4.0]];
        bind selected = tensor_reshape(matrix[1], 2, 1);
        print(selected);
        matrix = [tensor: <float, 2, 2> [[9.0, 9.0], [9.0, 9.0]]];
        print(selected, matrix[1]);
    ";
    let mut bytes = Vec::new();
    let mut options = ExecutionOptions {
        max_vector_bytes: 64,
        ..ExecutionOptions::default()
    };
    scarp::run_with_options(source, &mut bytes, options).unwrap();
    assert_eq!(
        String::from_utf8(bytes).unwrap(),
        "tensor<float, 2, 1> [3.0, 4.0]\ntensor<float, 2, 1> [3.0, 4.0] tensor<float, 2> [9.0, 9.0]\n",
    );
    options.max_vector_bytes -= 1;
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err().kind,
        Kind::VectorBudget
    );
}

#[test]
fn tensor_kernels_debit_one_cumulative_execution_budget() {
    let source = "
        bind x: tensor<float, 2> = [1.0, 2.0];
        bind y = tensor_square(x);
        bind z = x + y;
        print(z);
    ";
    let mut options = ExecutionOptions {
        max_vector_bytes: 48,
        ..ExecutionOptions::default()
    };
    scarp::check_with_options(source, options).unwrap();
    options.max_vector_bytes -= 1;
    let error = scarp::check_with_options(source, options).unwrap_err();
    assert_eq!(error.kind, Kind::VectorBudget);
    assert_eq!(&source[error.span.start..error.span.end], "+");
    options.max_vector_bytes += 1;
    options.max_capture_bytes = 103;
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err().kind,
        Kind::CaptureLimit
    );
    options.max_capture_bytes = 104;
    scarp::check_with_options(source, options).unwrap();
    options.limits.max_steps = 21;
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err().kind,
        Kind::ExecutionLimit
    );
}

#[test]
fn tensor_shape_survives_module_signatures_and_generic_specialization() {
    let directory =
        std::env::temp_dir().join(format!("scarp-source-tensors-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(directory.clone());
    std::fs::write(
        directory.join("net.srp"),
        "
        pub pure funcra bias(x: tensor<float, 2>) -> tensor<float, 2> {
            return x + [tensor: <float> 1.0];
        }
    ",
    )
    .unwrap();
    let main = directory.join("main.srp");
    std::fs::write(
        &main,
        "
        import \"net.srp\" as net;
        pure funcra identity<T>(x: T) -> T { return x; }
        print(identity::<tensor<float, 2>>(net.bias([tensor: <float, 2> [2.0, 4.0]])));
    ",
    )
    .unwrap();
    let result = std::process::Command::new(env!("CARGO_BIN_EXE_scarp"))
        .arg("exec")
        .arg(main)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{:?}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(result.stdout, b"tensor<float, 2> [3.0, 5.0]\n");
}

#[test]
fn scalar_source_graph_reuses_plan_with_new_inputs_and_respects_limits() {
    let source = "
        var x = 2.0;
        bind b = 3.0;
        repeat 3 as i {
            print(value_grad(x, x * x + x * b));
            x = x + 1.0;
        }
        print(value_grad(x, b * b));
    ";
    assert_eq!(
        output(source),
        "(10.0, 7.0)\n(18.0, 9.0)\n(28.0, 11.0)\n(9.0, 0.0)\n"
    );
    let options = ExecutionOptions {
        max_vector_bytes: 50,
        ..ExecutionOptions::default()
    };
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err().kind,
        Kind::VectorBudget
    );
    for rejected in [
        "bind x = 2.0; print(value_grad(x + x, x * x));",
        "bind x = 2.0; print(value_grad(x, if true { x } else { 0.0 }));",
        "pure funcra f(x: float) -> float { return x; } bind x = 2.0; print(value_grad(x, f(x)));",
    ] {
        assert_eq!(
            scarp::compile(rejected).unwrap_err().kind,
            Kind::AutoDiffExpression
        );
    }
}

#[test]
fn source_gradient_matches_independent_centered_differences() {
    let reference = |x: f64| x.exp() / (1.0 + x * x);
    for x in [-1.5_f64, -0.25, 0.0, 0.5, 2.0] {
        let source =
            format!("bind x = {x:.9}; print(value_grad(x, scalar_exp(x) / (1.0 + x * x))[1]);");
        let actual: f64 = output(&source).trim().parse().unwrap();
        let h = 1e-5;
        let expected = (reference(x + h) - reference(x - h)) / (2.0 * h);
        assert!(
            (actual - expected).abs() < 2e-9,
            "{x}: {actual} vs {expected}"
        );
    }
}

#[test]
fn tensor_graph_accumulates_shared_edges_and_handles_disconnected_parameters() {
    let source = "
        bind x: tensor<float, 2> = [1.5, -2.0];
        bind other: tensor<float, 2> = [1.0, 2.0];
        print(tensor_value_grad(x, tensor_sum(x * x + x)));
        print(tensor_value_grad(x, tensor_sum(other)));
        print(tensor_value_grad(x, tensor_sum(x)));
    ";
    assert_eq!(
        output(source),
        "(5.75, tensor<float, 2> [4.0, -3.0])\n\
         (3.0, tensor<float, 2> [0.0, 0.0])\n\
         (-0.5, tensor<float, 2> [1.0, 1.0])\n",
    );
}

#[test]
fn tensor_graph_matmul_broadcast_and_reduction_match_finite_differences() {
    let program = "
        bind row: tensor<float, 1, 2> = [[1.0, -2.0]];
        var w: tensor<float, 2, 1> = [[0.25], [0.75]];
        bind scalar = [tensor: <float> 0.5];
        bind result = tensor_value_grad(w, tensor_sum(tensor_sum_axis(
            tensor_square(tensor_transpose(matmul(row, w)) + tensor_broadcast(scalar, 2, 1)), 0)));
        print(result[0], result[1][0][0], result[1][1][0]);
    ";
    let values: Vec<f64> = output(program)
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    let reference = |w: [f64; 2]| 2.0 * (w[0] - 2.0 * w[1] + 0.5).powi(2);
    let point = [0.25, 0.75];
    assert_eq!(values[0], reference(point));
    for axis in 0..2 {
        let mut plus = point;
        let mut minus = point;
        let h = 1e-5;
        plus[axis] += h;
        minus[axis] -= h;
        let expected = (reference(plus) - reference(minus)) / (2.0 * h);
        assert!((values[axis + 1] - expected).abs() < 1e-9);
    }
    let options = ExecutionOptions {
        max_vector_bytes: 100,
        ..ExecutionOptions::default()
    };
    let error = scarp::check_with_options(program, options).unwrap_err();
    assert_eq!(error.kind, Kind::VectorBudget);
    let unsupported = "
        bind x: tensor<float, 1> = [1.0];
        print(tensor_value_grad(x, tensor_sum(x) + 1.0));
    ";
    assert_eq!(
        scarp::compile(unsupported).unwrap_err().kind,
        Kind::AutoDiffExpression
    );
}

#[test]
fn graph_adjoint_of_a_broadcast_reduces_to_the_original_shape() {
    let source = "
        bind x: tensor<float, 2, 1> = [[1.0], [3.0]];
        bind row: tensor<float, 3> = [10.0, 20.0, 30.0];
        print(tensor_value_grad(x, tensor_sum(tensor_reshape(x + row, 6))));
        bind empty: tensor<float, 2, 0> = [];
        print(tensor_value_grad(empty, tensor_sum(tensor_square(empty))));
    ";
    assert_eq!(
        output(source),
        "(132.0, tensor<float, 2, 1> [3.0, 3.0])\n(0.0, tensor<float, 2, 0> [])\n",
    );
}

#[test]
fn tensor_gradient_tuple_keeps_selection_order_and_takes_fresh_bindings() {
    let program = "
        var x: tensor<float, 2> = [1.0, 2.0];
        bind b = [tensor: <float> 3.0];
        bind idle: tensor<float, 2, 0> = [];
        repeat 2 as i {
            bind (loss, (db, unused, dx)) =
                tensor_value_grad((b, idle, x), tensor_sum(x * x + b));
            print(loss, db, unused, dx);
            x += b;
        }
        print(tensor_value_grad((b,), tensor_sum(b)));
    ";
    assert_eq!(
        output(program),
        "11.0 tensor<float> [2.0] tensor<float, 2, 0> [] tensor<float, 2> [2.0, 4.0]\n\
         47.0 tensor<float> [2.0] tensor<float, 2, 0> [] tensor<float, 2> [8.0, 10.0]\n\
         (3.0, (tensor<float> [1.0],))\n",
    );
}

#[test]
fn tensor_vjp_returns_the_primal_and_matches_weighted_finite_differences() {
    let program = "
        bind row: tensor<float, 2, 2> = [[1.0, -2.0], [0.5, 3.0]];
        bind w: tensor<float, 2, 1> = [[0.25], [0.75]];
        bind b: tensor<float, 1, 1> = [[0.5]];
        bind upstream: tensor<float, 2, 1> = [[2.0], [-1.0]];
        bind (primal, (db, dw)) = tensor_vjp((b, w),
            tensor_square(matmul(row, w) + b), upstream);
        print(primal[0][0], primal[1][0], db[0][0], dw[0][0], dw[1][0]);
    ";
    let actual: Vec<f64> = output(program)
        .split_whitespace()
        .map(|value| value.parse().unwrap())
        .collect();
    let forward = |[b, w0, w1]: [f64; 3]| {
        [
            (w0 - 2.0 * w1 + b).powi(2),
            (0.5 * w0 + 3.0 * w1 + b).powi(2),
        ]
    };
    let weighted = |point| {
        let [a, b] = forward(point);
        2.0 * a - b
    };
    let point = [0.5, 0.25, 0.75];
    assert_eq!(actual[..2], forward(point));
    for axis in 0..point.len() {
        let mut plus = point;
        let mut minus = point;
        let h = 1e-5;
        plus[axis] += h;
        minus[axis] -= h;
        let expected = (weighted(plus) - weighted(minus)) / (2.0 * h);
        assert!((actual[axis + 2] - expected).abs() < 1e-9);
    }
}

#[test]
fn seeded_tensor_graph_can_resume_a_call_and_evaluate_nested_upstream_once() {
    let program = r#"
        funcra upstream() -> tensor<float, 2> {
            print("seed");
            return [tensor: <float, 2> [2.0, 3.0]];
        }
        bind x: tensor<float, 2> = [1.0, 4.0];
        print(tensor_vjp(x, x, tensor_vjp(x, -x, upstream())[1]));
    "#;
    assert_eq!(
        output(program),
        "seed\n(tensor<float, 2> [1.0, 4.0], tensor<float, 2> [-2.0, -3.0])\n",
    );
}

#[test]
fn tensor_gradient_selectors_and_upstream_shapes_have_local_diagnostics() {
    let declarations = "
        bind x: tensor<float, 2> = [1.0, 2.0];
        bind scalar = [tensor: <float> 1.0];
        bind args = (x, scalar);
    ";
    for (expression, kind, site) in [
        (
            "tensor_value_grad((x, (x)), tensor_sum(x))",
            Kind::AutoDiffExpression,
            "x",
        ),
        (
            "tensor_value_grad((x, 1.0), tensor_sum(x))",
            Kind::AutoDiffExpression,
            "1.0",
        ),
        (
            "tensor_value_grad(args, tensor_sum(x))",
            Kind::AutoDiffExpression,
            "args",
        ),
        ("tensor_vjp(x, x, scalar)", Kind::TensorShape, "scalar"),
        ("tensor_vjp(x, x, 2.0)", Kind::TypeMismatch, "2.0"),
        (
            "tensor_vjp(x, tensor_sum(x), scalar)",
            Kind::AutoDiffExpression,
            "tensor_sum(x)",
        ),
        ("tensor_vjp(x, x)", Kind::CallArguments, "tensor_vjp"),
    ] {
        let source = format!("{declarations}print({expression});");
        let error = scarp::compile(&source).unwrap_err();
        assert_eq!(error.kind, kind, "{error:?}");
        assert_eq!(&source[error.span.start..error.span.end], site);
    }
}

#[test]
fn tensor_gradient_tuple_passes_a_budget_that_rejects_two_passes() {
    let declarations = "
        bind v = [tensor: <float> 2.0];
        bind a = tensor_broadcast(v, 16, 16);
        bind b = tensor_broadcast(v, 16, 16);
    ";
    let combined = format!(
        "{declarations}
        bind (loss, (da, db)) = tensor_value_grad((a, b), tensor_sum(matmul(a, b)));
        print(loss, da[0][0], db[0][0]);
    "
    );
    let separate = format!(
        "{declarations}
        bind (loss, da) = tensor_value_grad(a, tensor_sum(matmul(a, b)));
        bind (_, db) = tensor_value_grad(b, tensor_sum(matmul(a, b)));
        print(loss, da[0][0], db[0][0]);
    "
    );
    assert_eq!(output(&combined), "16384.0 32.0 32.0\n");
    assert_eq!(output(&combined), output(&separate));
    let mut options = ExecutionOptions::default();
    options.limits.max_steps = 70_000;
    scarp::check_with_options(&combined, options).unwrap();
    assert_eq!(
        scarp::check_with_options(&separate, options)
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit,
    );
}

#[test]
fn multi_tensor_gradient_respects_tuple_budget_before_exposing_output() {
    let program = "
        bind x = [tensor: <float> 2.0];
        bind y = [tensor: <float> 3.0];
        print(1);
        print(tensor_value_grad((x, y), tensor_sum(x * y)));
    ";
    let options = ExecutionOptions {
        max_tuple_bytes: 0,
        ..ExecutionOptions::default()
    };
    let mut printed = Vec::new();
    let Err(RunError::Diagnostic(error)) = scarp::run_with_options(program, &mut printed, options)
    else {
        panic!("expected a tuple budget diagnostic");
    };
    assert_eq!(error.kind, Kind::TupleAllocation);
    assert_eq!(
        scarp::check_with_options(program, options).unwrap_err(),
        error
    );
    assert!(printed.is_empty());
}

#[test]
fn tensor_compound_assignment_checks_the_result_shape_and_preserves_aliases() {
    let source = "
        var w: tensor<float, 2> = [1.0, 2.0];
        bind initial = w;
        w += [tensor: <float> 2.0];
        print(initial[0], w[0], tensor_sum(-w));
        print(tensor_value_grad(w, tensor_sum(-w))[1]);
    ";
    assert_eq!(
        output(source),
        "1.0 3.0 -7.0\ntensor<float, 2> [-1.0, -1.0]\n"
    );
    let changed_shape = "
        var w: tensor<float, 1> = [1.0];
        w += [tensor: <float, 2> [2.0, 3.0]];
    ";
    assert_eq!(
        scarp::compile(changed_shape).unwrap_err().kind,
        Kind::TypeMismatch
    );
}

#[test]
fn tensor_tape_keeps_inactive_primal_operands_needed_by_the_reverse_pass() {
    let program = "
        bind x: tensor<float, 2> = [2.0, 3.0];
        bind scale: tensor<float, 2> = [4.0, 5.0];
        bind upstream: tensor<float, 2> = [1.0, -2.0];
        bind (value, gradient) = tensor_vjp(x, (x + x) * (scale + scale) - x, upstream);
        print(value, gradient);
        print(tensor_vjp(x, tensor_reshape(x, 1, 2), tensor_reshape(upstream, 1, 2)));
    ";
    assert_eq!(
        output(program),
        "tensor<float, 2> [30.0, 57.0] tensor<float, 2> [15.0, -38.0]\n\
         (tensor<float, 1, 2> [2.0, 3.0], tensor<float, 2> [1.0, -2.0])\n",
    );
}
