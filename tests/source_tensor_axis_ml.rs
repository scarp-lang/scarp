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
        panic!("expected diagnostic");
    };
    assert_eq!(actual, expected);
    assert!(stdout.is_empty());
    assert!(stderr.is_empty());
}

#[test]
fn source_axis_reductions_have_exact_static_shapes() {
    let source = r#"
        bind x: tensor<float, 2, 3> = [[1.0,2.0,3.0],[4.0,5.0,6.0]];
        print(tensor_mean_axis(x,0));
        print(tensor_mean_axis(x,1));
        print(tensor_variance_axis(x,1));
        print(tensor_rms_axis(x,1));
        print(tensor_logsumexp_axis(x,1));
    "#;
    let text = output(source);
    let lines: Vec<&str> = text.lines().collect();
    assert!(lines[0].starts_with("tensor<float, 3> "));
    assert!(lines[1].starts_with("tensor<float, 2> "));
    assert!(lines[2].starts_with("tensor<float, 2> "));
    assert!(lines[3].starts_with("tensor<float, 2> "));
    assert!(lines[4].starts_with("tensor<float, 2> "));
}

#[test]
fn source_mean_variance_and_rms_values_are_correct() {
    let source = r#"
        bind x: tensor<float, 2, 3> = [[1.0,2.0,3.0],[4.0,5.0,6.0]];
        bind mean = tensor_mean_axis(x,1);
        bind variance = tensor_variance_axis(x,1);
        bind rms = tensor_rms_axis(x,1);
        print(mean[0], mean[1]);
        print(variance[0], variance[1]);
        print(rms[0], rms[1]);
    "#;
    let actual = numbers(source);
    assert_eq!(actual[0], 2.0);
    assert_eq!(actual[1], 5.0);
    assert!((actual[2] - 2.0 / 3.0).abs() < 1e-12);
    assert!((actual[3] - 2.0 / 3.0).abs() < 1e-12);
    assert!((actual[4] - (14.0_f64 / 3.0).sqrt()).abs() < 1e-12);
    assert!((actual[5] - (77.0_f64 / 3.0).sqrt()).abs() < 1e-12);
}

#[test]
fn source_mean_preserves_cancellation_residual() {
    let source = r#"
        bind x: tensor<float, 3> = [1e16,1.0,-1e16];
        print(tensor_item(tensor_mean_axis(x,0)));
    "#;
    let value: f64 = output(source).trim().parse().unwrap();
    assert_eq!(value, 1.0 / 3.0);
}

#[test]
fn source_logsumexp_is_stable_for_large_logits() {
    let source = r#"
        bind x: tensor<float, 2> = [1000.0,1000.0];
        print(tensor_item(tensor_logsumexp_axis(x,0)));
    "#;
    let value: f64 = output(source).trim().parse().unwrap();
    assert!((value - (1000.0 + 2.0_f64.ln())).abs() < 1e-12);
}

#[test]
fn source_softmax_and_logsoftmax_are_normalized() {
    let source = r#"
        bind x: tensor<float, 2, 3> = [[-2.0,0.0,2.0],[1000.0,1000.0,1000.0]];
        bind p = tensor_softmax_axis(x,1);
        bind lp = tensor_logsoftmax_axis(x,1);
        print(tensor_sum_axis(p,1)[0], tensor_sum_axis(p,1)[1]);
        print(p[1][0], p[1][1], p[1][2]);
        print(lp[0][0], lp[0][1], lp[0][2]);
    "#;
    let actual = numbers(source);
    assert!((actual[0] - 1.0).abs() < 1e-12);
    assert!((actual[1] - 1.0).abs() < 1e-12);
    for value in &actual[2..5] {
        assert!((*value - 1.0 / 3.0).abs() < 1e-12);
    }
    let exp_sum: f64 = actual[5..8].iter().map(|value| value.exp()).sum();
    assert!((exp_sum - 1.0).abs() < 1e-12);
}

#[test]
fn source_normalize_has_unit_group_norms() {
    let source = r#"
        bind x: tensor<float, 2, 2> = [[3.0,4.0],[5.0,12.0]];
        bind y = tensor_normalize_axis(x,1);
        print(y[0][0], y[0][1], y[1][0], y[1][1]);
    "#;
    let actual = numbers(source);
    assert!((actual[0] - 0.6).abs() < 1e-12);
    assert!((actual[1] - 0.8).abs() < 1e-12);
    assert!((actual[2] - 5.0 / 13.0).abs() < 1e-12);
    assert!((actual[3] - 12.0 / 13.0).abs() < 1e-12);
}

#[test]
fn source_normalize_handles_maximum_finite_scale() {
    let source = r#"
        bind x: tensor<float, 2> = [1.7976931348623157e308,1.7976931348623157e308];
        bind y = tensor_normalize_axis(x,0);
        print(y[0],y[1]);
    "#;
    let actual = numbers(source);
    let expected = 1.0 / 2.0_f64.sqrt();
    assert!((actual[0] - expected).abs() < 1e-12);
    assert!((actual[1] - expected).abs() < 1e-12);
}

#[test]
fn source_reverse_slice_permute_and_cumsum_layouts() {
    let source = r#"
        bind x: tensor<float, 2, 3> = [[1.0,2.0,3.0],[4.0,5.0,6.0]];
        print(tensor_reverse_axis(x,1));
        print(tensor_slice_axis(x,1,1,3));
        print(tensor_permute(x,1,0));
        print(tensor_cumsum_axis(x,1));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 2, 3> [3.0, 2.0, 1.0, 6.0, 5.0, 4.0]\n\
         tensor<float, 2, 2> [2.0, 3.0, 5.0, 6.0]\n\
         tensor<float, 3, 2> [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]\n\
         tensor<float, 2, 3> [1.0, 3.0, 6.0, 4.0, 9.0, 15.0]\n"
    );
}

#[test]
fn source_slice_supports_empty_ranges() {
    let source = r#"
        bind x: tensor<float, 2, 3> = [[1.0,2.0,3.0],[4.0,5.0,6.0]];
        print(tensor_slice_axis(x,1,2,2));
    "#;
    assert_eq!(output(source), "tensor<float, 2, 0> []\n");
}

#[test]
fn source_axes_and_slice_bounds_are_compile_time_literals() {
    for source in [
        "bind x: tensor<float,2>=[1.0,2.0]; bind axis=0; print(tensor_mean_axis(x,axis));",
        "bind x: tensor<float,2>=[1.0,2.0]; bind axis=0; print(tensor_softmax_axis(x,axis));",
        "bind x: tensor<float,2>=[1.0,2.0]; bind start=0; print(tensor_slice_axis(x,0,start,1));",
        "bind x: tensor<float,2>=[1.0,2.0]; bind end=1; print(tensor_slice_axis(x,0,0,end));",
        "bind x: tensor<float,1,2>=[[1.0,2.0]]; bind axis=0; print(tensor_permute(x,axis,1));",
    ] {
        assert_eq!(
            scarp::compile(source).unwrap_err().kind,
            Kind::TensorShape,
            "{source}"
        );
    }
}

#[test]
fn source_invalid_axes_and_permutations_are_compile_time_errors() {
    let cases = [
        "bind x: tensor<float,2>=[1.0,2.0]; print(tensor_mean_axis(x,1));",
        "bind x: tensor<float,2>=[1.0,2.0]; print(tensor_softmax_axis(x,1));",
        "bind x: tensor<float,2>=[1.0,2.0]; print(tensor_slice_axis(x,0,2,1));",
        "bind x: tensor<float,2>=[1.0,2.0]; print(tensor_slice_axis(x,0,0,3));",
        "bind x: tensor<float,1,2>=[[1.0,2.0]]; print(tensor_permute(x,1,1));",
        "bind x: tensor<float,1,2>=[[1.0,2.0]]; print(tensor_permute(x,0,0));",
        "bind x: tensor<float,1,2>=[[1.0,2.0]]; print(tensor_permute(x,0,2));",
    ];
    for source in cases {
        assert_eq!(
            scarp::compile(source).unwrap_err().kind,
            Kind::TensorShape,
            "{source}"
        );
    }
}

#[test]
fn source_empty_reduction_axis_is_rejected_statically() {
    for operation in [
        "tensor_mean_axis",
        "tensor_variance_axis",
        "tensor_rms_axis",
        "tensor_logsumexp_axis",
        "tensor_softmax_axis",
        "tensor_logsoftmax_axis",
        "tensor_normalize_axis",
    ] {
        let source = format!("bind x: tensor<float,2,0>=[]; print({operation}(x,1));");
        assert_eq!(scarp::compile(&source).unwrap_err().kind, Kind::TensorShape);
    }
}

#[test]
fn source_zero_norm_normalization_fails_atomically() {
    let source = r#"
        bind x: tensor<float, 2> = [0.0,0.0];
        print(1);
        print(tensor_normalize_axis(x,0));
    "#;
    atomic_failure(source, Kind::NumericDomain);
}

#[test]
fn explicit_mean_backward_matches_expected_broadcast() {
    let source = r#"
        bind x: tensor<float, 2, 3> = [[1.0,2.0,3.0],[4.0,5.0,6.0]];
        bind g: tensor<float, 2> = [3.0,6.0];
        print(tensor_mean_axis_backward(x,1,g));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 2, 3> [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]\n"
    );
}

#[test]
fn explicit_variance_backward_has_zero_group_sum() {
    let source = r#"
        bind x: tensor<float, 2, 3> = [[1.0,2.0,4.0],[10.0,12.0,18.0]];
        bind g: tensor<float, 2> = [1.0,2.0];
        bind dx = tensor_variance_axis_backward(x,1,g);
        print(dx[0][0]+dx[0][1]+dx[0][2]);
        print(dx[1][0]+dx[1][1]+dx[1][2]);
    "#;
    let actual = numbers(source);
    assert!(actual[0].abs() < 1e-12);
    assert!(actual[1].abs() < 1e-12);
}

#[test]
fn rms_source_and_graph_gradients_survive_a_forward_root_rounded_to_zero() {
    let source = r#"
        bind x:tensor<float,5> = [5e-324,0.0,0.0,0.0,0.0];
        bind unit:tensor<float,1> = [1.0];
        bind g = tensor_reshape(unit);
        bind explicit = tensor_rms_axis_backward(x,0,g);
        bind automatic = tensor_value_grad(x,tensor_sum(tensor_rms_axis(x,0)));
        print(tensor_item(tensor_rms_axis(x,0)), explicit[0], automatic[1][0]);
    "#;
    let actual = numbers(source);
    assert_eq!(actual.len(), 3);
    assert_eq!(actual[0], 0.0);
    let expected = 1.0 / 5.0_f64.sqrt();
    for value in &actual[1..] {
        assert!((value - expected).abs() <= 2e-16, "{value} != {expected}");
    }
}

#[test]
fn explicit_softmax_backward_annihilates_constant_upstream() {
    let source = r#"
        bind x: tensor<float, 3> = [1.0,2.0,3.0];
        bind g: tensor<float, 3> = [7.0,7.0,7.0];
        print(tensor_softmax_axis_backward(x,0,g));
    "#;
    let text = output(source);
    let cells = text
        .trim()
        .trim_start_matches("tensor<float, 3> [")
        .trim_end_matches(']')
        .split(", ")
        .map(|value| value.parse::<f64>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(cells.len(), 3);
    assert!(cells.iter().all(|value| value.abs() < 1e-12));
}

#[test]
fn explicit_logsoftmax_backward_matches_closed_form() {
    let source = r#"
        bind x: tensor<float, 2> = [0.0,0.0];
        bind g: tensor<float, 2> = [1.0,-1.0];
        print(tensor_logsoftmax_axis_backward(x,0,g));
    "#;
    assert_eq!(output(source), "tensor<float, 2> [1.0, -1.0]\n");
}

#[test]
fn explicit_reverse_backward_is_reverse() {
    let source = r#"
        bind x: tensor<float, 3> = [1.0,2.0,3.0];
        bind g: tensor<float, 3> = [10.0,20.0,30.0];
        print(tensor_reverse_axis_backward(x,0,g));
    "#;
    assert_eq!(output(source), "tensor<float, 3> [30.0, 20.0, 10.0]\n");
}

#[test]
fn explicit_slice_backward_scatter_is_exact() {
    let source = r#"
        bind x: tensor<float, 2, 4> = [[0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0]];
        bind g: tensor<float, 2, 2> = [[10.0,20.0],[30.0,40.0]];
        print(tensor_slice_axis_backward(x,1,1,3,g));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 2, 4> [0.0, 10.0, 20.0, 0.0, 0.0, 30.0, 40.0, 0.0]\n"
    );
}

#[test]
fn explicit_permutation_backward_applies_inverse_axes() {
    let source = r#"
        bind x: tensor<float, 2, 3> = [[0.0,0.0,0.0],[0.0,0.0,0.0]];
        bind g: tensor<float, 3, 2> = [[1.0,4.0],[2.0,5.0],[3.0,6.0]];
        print(tensor_permute_backward(x,1,0,g));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 2, 3> [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]\n"
    );
}

#[test]
fn explicit_cumsum_backward_is_suffix_sum() {
    let source = r#"
        bind x: tensor<float, 2, 3> = [[0.0,0.0,0.0],[0.0,0.0,0.0]];
        bind g: tensor<float, 2, 3> = [[1.0,2.0,3.0],[4.0,5.0,6.0]];
        print(tensor_cumsum_axis_backward(x,1,g));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 2, 3> [6.0, 5.0, 3.0, 15.0, 11.0, 6.0]\n"
    );
}

#[test]
fn explicit_backward_shapes_are_checked_at_compile_time() {
    let cases = [
        "bind x:tensor<float,2,3>=[[1.0,2.0,3.0],[4.0,5.0,6.0]]; bind g:tensor<float,2,1>=[[1.0],[2.0]]; print(tensor_mean_axis_backward(x,1,g));",
        "bind x:tensor<float,2>=[1.0,2.0]; bind g:tensor<float,1,2>=[[1.0,2.0]]; print(tensor_softmax_axis_backward(x,0,g));",
        "bind x:tensor<float,2,4>=[[0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0]]; bind g:tensor<float,2,3>=[[1.0,2.0,3.0],[4.0,5.0,6.0]]; print(tensor_slice_axis_backward(x,1,1,3,g));",
        "bind x:tensor<float,2,3>=[[0.0,0.0,0.0],[0.0,0.0,0.0]]; bind g:tensor<float,2,3>=[[1.0,2.0,3.0],[4.0,5.0,6.0]]; print(tensor_permute_backward(x,1,0,g));",
    ];
    for source in cases {
        assert_eq!(
            scarp::compile(source).unwrap_err().kind,
            Kind::TensorShape,
            "{source}"
        );
    }
}

#[test]
fn tensor_value_grad_supports_mean_reduction() {
    let source = r#"
        bind x: tensor<float, 3> = [1.0,2.0,3.0];
        print(tensor_value_grad(x, tensor_sum(tensor_mean_axis(tensor_square(x),0))));
    "#;
    let text = output(source);
    assert!(text.starts_with("(4.666666666666667, tensor<float, 3> ["));
    let values: Vec<f64> = text
        .split(['[', ']'])
        .nth(1)
        .unwrap()
        .split(',')
        .map(|part| part.trim().parse().unwrap())
        .collect();
    for (actual, expected) in values.iter().zip([2.0 / 3.0, 4.0 / 3.0, 2.0]) {
        assert!((actual - expected).abs() < 1e-12);
    }
}

#[test]
fn tensor_value_grad_supports_variance_reduction() {
    let source = r#"
        bind x: tensor<float, 3> = [1.0,2.0,4.0];
        bind result = tensor_value_grad(x, tensor_sum(tensor_variance_axis(x,0)));
        print(result[0]);
        print(result[1][0]+result[1][1]+result[1][2]);
    "#;
    let actual = numbers(source);
    assert!((actual[0] - 14.0 / 9.0).abs() < 1e-12);
    assert!(actual[1].abs() < 1e-12);
}

#[test]
fn tensor_value_grad_of_softmax_sum_is_zero() {
    let source = r#"
        bind x: tensor<float, 3> = [1.0,2.0,3.0];
        bind result = tensor_value_grad(x, tensor_sum(tensor_softmax_axis(x,0)));
        print(result[0]);
        print(result[1]);
    "#;
    let text = output(source);
    let primal: f64 = text.lines().next().unwrap().parse().unwrap();
    assert!((primal - 1.0).abs() < 1e-12);
    let line = text.lines().nth(1).unwrap();
    let cells = line
        .trim_start_matches("tensor<float, 3> [")
        .trim_end_matches(']')
        .split(", ")
        .map(|value| value.parse::<f64>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(cells.len(), 3);
    assert!(cells.iter().all(|value| value.abs() < 1e-12));
}

#[test]
fn tensor_value_grad_tracks_slice_scatter() {
    let source = r#"
        bind x: tensor<float, 4> = [1.0,2.0,3.0,4.0];
        bind result = tensor_value_grad(x, tensor_sum(tensor_slice_axis(x,0,1,3)));
        print(result[0],result[1]);
    "#;
    assert_eq!(
        output(source),
        "5.0 tensor<float, 4> [0.0, 1.0, 1.0, 0.0]\n"
    );
}

#[test]
fn tensor_value_grad_tracks_permutation_and_reverse() {
    let source = r#"
        bind x: tensor<float, 2, 2> = [[1.0,2.0],[3.0,4.0]];
        bind result = tensor_value_grad(
            x,
            tensor_sum(tensor_square(tensor_reverse_axis(tensor_permute(x,1,0),0)))
        );
        print(result[0],result[1]);
    "#;
    assert_eq!(
        output(source),
        "30.0 tensor<float, 2, 2> [2.0, 4.0, 6.0, 8.0]\n"
    );
}

#[test]
fn tensor_value_grad_tracks_cumulative_sum() {
    let source = r#"
        bind x: tensor<float, 3> = [1.0,2.0,3.0];
        bind result = tensor_value_grad(x, tensor_sum(tensor_cumsum_axis(x,0)));
        print(result[0],result[1]);
    "#;
    assert_eq!(output(source), "10.0 tensor<float, 3> [3.0, 2.0, 1.0]\n");
}

#[test]
fn tensor_value_grad_tracks_normalization_with_weighted_objective() {
    let source = r#"
        bind x: tensor<float, 2> = [3.0,4.0];
        bind weights: tensor<float, 2> = [2.0,-1.0];
        bind result = tensor_value_grad(x, tensor_sum(tensor_normalize_axis(x,0) * weights));
        print(result[0],result[1][0],result[1][1]);
    "#;
    let actual = numbers(source);
    assert!((actual[0] - 0.4).abs() < 1e-12);
    // y=[.6,.8], dot(y,g)=.4, dx=(g-y*.4)/5.
    assert!((actual[1] - (2.0 - 0.24) / 5.0).abs() < 1e-12);
    assert!((actual[2] - (-1.0 - 0.32) / 5.0).abs() < 1e-12);
}

#[test]
fn source_axis_operations_work_in_typed_functions() {
    let source = r#"
        pure funcra row_mean(x: tensor<float, 2, 3>) -> tensor<float, 2> {
            return tensor_mean_axis(x,1);
        }
        pure funcra transpose(x: tensor<float, 2, 3>) -> tensor<float, 3, 2> {
            return tensor_permute(x,1,0);
        }
        bind x: tensor<float, 2, 3> = [[1.0,2.0,3.0],[4.0,5.0,6.0]];
        print(row_mean(x));
        print(transpose(x));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 2> [2.0, 5.0]\n\
         tensor<float, 3, 2> [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]\n"
    );
}

#[test]
fn tensor_axis_results_pass_through_generic_identity() {
    let source = r#"
        pure funcra identity<T>(x: T) -> T { return x; }
        bind x: tensor<float, 2, 2> = [[1.0,3.0],[5.0,7.0]];
        bind y = identity::<tensor<float, 2>>(tensor_mean_axis(x,1));
        print(y);
    "#;
    assert_eq!(output(source), "tensor<float, 2> [2.0, 6.0]\n");
}

#[test]
fn source_tensor_axis_work_respects_vector_budget() {
    let source = r#"
        bind x: tensor<float, 4> = [1.0,2.0,3.0,4.0];
        bind y = tensor_softmax_axis(x,0);
        print(y[0]);
    "#;
    let generous = ExecutionOptions {
        max_vector_bytes: 1024,
        ..ExecutionOptions::default()
    };
    scarp::check_with_options(source, generous).unwrap();
    assert_eq!(
        scarp::check_with_options(
            source,
            ExecutionOptions {
                max_vector_bytes: 31,
                ..generous
            },
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget
    );
}

#[test]
fn failed_axis_kernel_discards_previous_output() {
    let source = r#"
        bind x: tensor<float, 2> = [0.0,0.0];
        print(123);
        eprint(456);
        print(tensor_normalize_axis(x,0));
    "#;
    let expected = scarp::check(source).unwrap_err();
    assert_eq!(expected.kind, Kind::NumericDomain);
    let mut out = Vec::new();
    let mut err = Vec::new();
    assert!(scarp::run_with_io(source, &mut out, &mut err).is_err());
    assert!(out.is_empty());
    assert!(err.is_empty());
}

#[test]
fn axis_builtin_names_can_be_shadowed_by_user_functions() {
    let source = r#"
        pure funcra tensor_mean_axis(x: integer) -> integer { return x + 1; }
        pure funcra tensor_softmax_axis(x: integer) -> integer { return x + 2; }
        print(tensor_mean_axis(4),tensor_softmax_axis(4));
    "#;
    assert_eq!(output(source), "5 6\n");
}

#[test]
fn axis_builtin_names_can_be_plain_bindings_when_not_called() {
    let source = r#"
        bind tensor_mean_axis = 1;
        bind tensor_softmax_axis = 2;
        bind tensor_permute = 3;
        print(tensor_mean_axis,tensor_softmax_axis,tensor_permute);
    "#;
    assert_eq!(output(source), "1 2 3\n");
}

#[test]
fn autodiff_variance_retains_an_adjacent_large_float_spread() {
    let source = r#"
        bind x: tensor<float, 2> = [1099511627776.0,1099511627776.0002];
        bind result = tensor_value_grad(x, tensor_sum(tensor_variance_axis(x,0)));
        print(result[0]);
        print(result[1][0]);
        print(result[1][1]);
    "#;
    assert_eq!(
        numbers(source),
        [2.0_f64.powi(-26), -2.0_f64.powi(-13), 2.0_f64.powi(-13)]
    );
}
