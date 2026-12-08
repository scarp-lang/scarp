use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionOptions, RunError};

fn output(source: &str) -> String {
    let mut bytes = Vec::new();
    scarp::run(source, &mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

fn error(source: &str) -> scarp::diagnostics::Diagnostic {
    scarp::compile(source).unwrap_err()
}

#[test]
fn source_conv1d_infers_shape_and_executes_cross_correlation() {
    let source = r#"
        bind x: tensor<float, 5> = [1.0, 2.0, 3.0, 4.0, 5.0];
        bind k: tensor<float, 3> = [1.0, 0.0, -1.0];
        bind y = tensor_conv1d(x, k, 1, 1, 1, 1);
        print(y);
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 5> [-2.0, -2.0, -2.0, -2.0, 4.0]\n"
    );
}

#[test]
fn source_conv1d_supports_stride_dilation_and_batches() {
    let source = r#"
        bind x: tensor<float, 2, 6> = [
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
        ];
        bind k: tensor<float, 2> = [2.0, -1.0];
        print(tensor_conv1d(x, k, 2, 2, 0, 0));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 2, 2> [-1.0, 1.0, -10.0, 10.0]\n"
    );
}

#[test]
fn source_conv1d_backward_returns_input_and_kernel_gradients() {
    let source = r#"
        bind x: tensor<float, 3> = [1.0, 2.0, 3.0];
        bind k: tensor<float, 2> = [2.0, -1.0];
        bind g: tensor<float, 2> = [4.0, 5.0];
        bind grads = tensor_conv1d_backward(x, k, 1, 1, 0, 0, g);
        print(grads[0]);
        print(grads[1]);
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 3> [8.0, 6.0, -5.0]\n\
         tensor<float, 2> [14.0, 23.0]\n"
    );
}

#[test]
fn source_transposed_conv1d_is_forward_input_adjoint() {
    let source = r#"
        bind g: tensor<float, 2> = [4.0, 5.0];
        bind k: tensor<float, 2> = [2.0, -1.0];
        print(tensor_conv_transpose1d(g, k, 3, 1, 1, 0, 0));
    "#;
    assert_eq!(output(source), "tensor<float, 3> [8.0, 6.0, -5.0]\n");
}

#[test]
fn source_conv2d_infers_final_spatial_axes() {
    let source = r#"
        bind image: tensor<float, 3, 3> = [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0]
        ];
        bind kernel: tensor<float, 2, 2> = [[1.0, 0.0], [0.0, -1.0]];
        print(tensor_conv2d(image, kernel, 1, 1, 1, 1, 0, 0, 0, 0));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 2, 2> [-4.0, -4.0, -4.0, -4.0]\n"
    );
}

#[test]
fn source_conv2d_preserves_leading_batch_axes() {
    let source = r#"
        bind image: tensor<float, 2, 2, 2> = [
            [[1.0, 2.0], [3.0, 4.0]],
            [[10.0, 20.0], [30.0, 40.0]]
        ];
        bind kernel: tensor<float, 1, 1> = [[2.0]];
        print(tensor_conv2d(image, kernel, 1, 1, 1, 1, 0, 0, 0, 0));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 2, 2, 2> [2.0, 4.0, 6.0, 8.0, 20.0, 40.0, 60.0, 80.0]\n"
    );
}

#[test]
fn source_conv2d_backward_returns_both_exact_shapes() {
    let source = r#"
        bind image: tensor<float, 2, 2> = [[1.0, 2.0], [3.0, 4.0]];
        bind kernel: tensor<float, 1, 1> = [[2.0]];
        bind g: tensor<float, 2, 2> = [[1.0, 2.0], [3.0, 4.0]];
        bind grads = tensor_conv2d_backward(
            image, kernel, 1, 1, 1, 1, 0, 0, 0, 0, g
        );
        print(grads[0]);
        print(grads[1]);
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 2, 2> [2.0, 4.0, 6.0, 8.0]\n\
         tensor<float, 1, 1> [30.0]\n"
    );
}

#[test]
fn source_average_pool1d_and_backward_use_fixed_padding_denominator() {
    let source = r#"
        bind x: tensor<float, 4> = [1.0, 3.0, 5.0, 7.0];
        bind y = tensor_avg_pool1d(x, 3, 1, 1, 1);
        print(y);
        bind g: tensor<float, 4> = [3.0, 6.0, 9.0, 12.0];
        print(tensor_avg_pool1d_backward(x, 3, 1, 1, 1, g));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 4> [1.3333333333333333, 3.0, 5.0, 4.0]\n\
         tensor<float, 4> [3.0, 6.0, 9.0, 7.0]\n"
    );
}

#[test]
fn source_max_pool1d_backward_uses_first_maximum_and_accumulates() {
    let source = r#"
        bind x: tensor<float, 4> = [4.0, 4.0, 1.0, 3.0];
        bind y = tensor_max_pool1d(x, 2, 1);
        bind g: tensor<float, 3> = [1.0, 2.0, 3.0];
        print(y);
        print(tensor_max_pool1d_backward(x, 2, 1, g));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 3> [4.0, 4.0, 3.0]\n\
         tensor<float, 4> [1.0, 2.0, 0.0, 3.0]\n"
    );
}

#[test]
fn source_average_pool2d_and_backward_preserve_shapes() {
    let source = r#"
        bind x: tensor<float, 3, 3> = [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0]
        ];
        bind y = tensor_avg_pool2d(x, 2, 2, 1, 1, 0, 0, 0, 0);
        print(y);
        bind g: tensor<float, 2, 2> = [[4.0, 8.0], [12.0, 16.0]];
        print(tensor_avg_pool2d_backward(x, 2, 2, 1, 1, 0, 0, 0, 0, g));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 2, 2> [3.0, 4.0, 6.0, 7.0]\n\
         tensor<float, 3, 3> [1.0, 3.0, 2.0, 4.0, 10.0, 6.0, 3.0, 7.0, 4.0]\n"
    );
}

#[test]
fn source_max_pool2d_and_backward_are_deterministic() {
    let source = r#"
        bind x: tensor<float, 3, 3> = [
            [5.0, 5.0, 1.0],
            [2.0, 4.0, 8.0],
            [3.0, 8.0, 8.0]
        ];
        bind g: tensor<float, 2, 2> = [[1.0, 2.0], [3.0, 4.0]];
        print(tensor_max_pool2d(x, 2, 2, 1, 1));
        print(tensor_max_pool2d_backward(x, 2, 2, 1, 1, g));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 2, 2> [5.0, 8.0, 8.0, 8.0]\n\
         tensor<float, 3, 3> [1.0, 0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 3.0, 0.0]\n"
    );
}

#[test]
fn convolution_geometry_must_be_compile_time_nonnegative_integer_literals() {
    for source in [
        "bind x:tensor<float,3>=[1.0,2.0,3.0]; bind k:tensor<float,1>=[1.0]; bind s=1; print(tensor_conv1d(x,k,s,1,0,0));",
        "bind x:tensor<float,3>=[1.0,2.0,3.0]; bind k:tensor<float,1>=[1.0]; print(tensor_conv1d(x,k,1,-1,0,0));",
        "bind x:tensor<float,2,2>=[[1.0,2.0],[3.0,4.0]]; bind k:tensor<float,1,1>=[[1.0]]; bind p=0; print(tensor_conv2d(x,k,1,1,1,1,p,0,0,0));",
    ] {
        assert_eq!(error(source).kind, Kind::TensorShape, "{source}");
    }
}

#[test]
fn pooling_geometry_must_be_static_and_valid() {
    for source in [
        "bind x:tensor<float,3>=[1.0,2.0,3.0]; bind n=2; print(tensor_avg_pool1d(x,n,1,0,0));",
        "bind x:tensor<float,3>=[1.0,2.0,3.0]; print(tensor_max_pool1d(x,0,1));",
        "bind x:tensor<float,2,2>=[[1.0,2.0],[3.0,4.0]]; print(tensor_avg_pool2d(x,2,2,0,1,0,0,0,0));",
    ] {
        assert_eq!(error(source).kind, Kind::TensorShape, "{source}");
    }
}

#[test]
fn convolution_rejects_wrong_kernel_rank_and_backward_shape() {
    let cases = [
        "bind x:tensor<float,3>=[1.0,2.0,3.0]; bind k:tensor<float,1,1>=[[1.0]]; print(tensor_conv1d(x,k,1,1,0,0));",
        "bind x:tensor<float,2,2>=[[1.0,2.0],[3.0,4.0]]; bind k:tensor<float,1>=[1.0]; print(tensor_conv2d(x,k,1,1,1,1,0,0,0,0));",
        "bind x:tensor<float,3>=[1.0,2.0,3.0]; bind k:tensor<float,2>=[1.0,1.0]; bind g:tensor<float,1>=[1.0]; print(tensor_conv1d_backward(x,k,1,1,0,0,g));",
    ];
    for source in cases {
        assert_eq!(error(source).kind, Kind::TensorShape, "{source}");
    }
}

#[test]
fn convolution_and_pooling_arity_is_checked() {
    let cases = [
        "bind x:tensor<float,1>=[1.0]; bind k:tensor<float,1>=[1.0]; print(tensor_conv1d(x,k,1,1,0));",
        "bind x:tensor<float,1>=[1.0]; print(tensor_avg_pool1d(x,1,1,0));",
        "bind x:tensor<float,1>=[1.0]; print(tensor_max_pool1d(x,1));",
        "bind x:tensor<float,1,1>=[[1.0]]; print(tensor_max_pool2d(x,1,1,1));",
    ];
    for source in cases {
        assert_eq!(error(source).kind, Kind::CallArguments, "{source}");
    }
}

#[test]
fn convolution_argument_tensor_types_are_checked() {
    let cases = [
        "bind x:tensor<float,3>=[1.0,2.0,3.0]; print(tensor_conv1d(x,1.0,1,1,0,0));",
        "bind k:tensor<float,1>=[1.0]; print(tensor_conv1d(1.0,k,1,1,0,0));",
        "bind x:tensor<float,2,2>=[[1.0,2.0],[3.0,4.0]]; print(tensor_conv2d(x,1.0,1,1,1,1,0,0,0,0));",
    ];
    for source in cases {
        assert_eq!(error(source).kind, Kind::TypeMismatch, "{source}");
    }
}

#[test]
fn tensor_value_grad_differentiates_conv1d_with_respect_to_input() {
    let source = r#"
        bind x: tensor<float, 3> = [1.0, 2.0, 3.0];
        bind k: tensor<float, 1> = [2.0];
        print(tensor_value_grad(
            x,
            tensor_sum(tensor_square(tensor_conv1d(x,k,1,1,0,0)))
        ));
    "#;
    assert_eq!(
        output(source),
        "(56.0, tensor<float, 3> [8.0, 16.0, 24.0])\n"
    );
}

#[test]
fn tensor_value_grad_differentiates_conv1d_shared_kernel() {
    let source = r#"
        bind x: tensor<float, 3> = [1.0, 2.0, 3.0];
        bind k: tensor<float, 1> = [2.0];
        print(tensor_value_grad(
            k,
            tensor_sum(tensor_square(tensor_conv1d(x,k,1,1,0,0)))
        ));
    "#;
    assert_eq!(output(source), "(56.0, tensor<float, 1> [56.0])\n");
}

#[test]
fn tensor_value_grad_differentiates_conv2d_kernel() {
    let source = r#"
        bind x: tensor<float, 2, 2> = [[1.0,2.0],[3.0,4.0]];
        bind k: tensor<float, 1, 1> = [[2.0]];
        print(tensor_value_grad(
            k,
            tensor_sum(tensor_square(tensor_conv2d(x,k,1,1,1,1,0,0,0,0)))
        ));
    "#;
    assert_eq!(output(source), "(120.0, tensor<float, 1, 1> [120.0])\n");
}

#[test]
fn tensor_value_grad_differentiates_average_pooling() {
    let source = r#"
        bind x: tensor<float, 3> = [1.0, 3.0, 5.0];
        print(tensor_value_grad(
            x,
            tensor_sum(tensor_square(tensor_avg_pool1d(x,2,1,0,0)))
        ));
    "#;
    assert_eq!(output(source), "(20.0, tensor<float, 3> [2.0, 6.0, 4.0])\n");
}

#[test]
fn tensor_value_grad_differentiates_max_pooling_with_deterministic_subgradient() {
    let source = r#"
        bind x: tensor<float, 3> = [1.0, 5.0, 3.0];
        print(tensor_value_grad(
            x,
            tensor_sum(tensor_square(tensor_max_pool1d(x,2,1)))
        ));
    "#;
    assert_eq!(
        output(source),
        "(50.0, tensor<float, 3> [0.0, 20.0, 0.0])\n"
    );
}

#[test]
fn convolution_and_pooling_fit_typed_functions() {
    let source = r#"
        pure funcra edge(
            x: tensor<float, 4>,
            k: tensor<float, 2>
        ) -> tensor<float, 3> {
            return tensor_conv1d(x,k,1,1,0,0);
        }
        pure funcra down(x: tensor<float, 4>) -> tensor<float, 2> {
            return tensor_avg_pool1d(x,2,2,0,0);
        }
        print(edge([tensor: <float,4> [1.0,2.0,4.0,8.0]], [tensor: <float,2> [1.0,-1.0]]));
        print(down([tensor: <float,4> [1.0,3.0,5.0,7.0]]));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 3> [-1.0, -2.0, -4.0]\n\
         tensor<float, 2> [2.0, 6.0]\n"
    );
}

#[test]
fn convolution_results_survive_generic_identity_specialization() {
    let source = r#"
        pure funcra identity<T>(x: T) -> T { return x; }
        bind x: tensor<float, 3> = [1.0,2.0,3.0];
        bind k: tensor<float, 1> = [2.0];
        print(identity::<tensor<float,3>>(tensor_conv1d(x,k,1,1,0,0)));
    "#;
    assert_eq!(output(source), "tensor<float, 3> [2.0, 4.0, 6.0]\n");
}

#[test]
fn source_convolution_respects_shared_vector_allocation_budget() {
    let source = r#"
        bind x: tensor<float, 4> = [1.0,2.0,3.0,4.0];
        bind k: tensor<float, 2> = [1.0,-1.0];
        bind y = tensor_conv1d(x,k,1,1,0,0);
        print(y);
    "#;
    let mut options = ExecutionOptions {
        max_vector_bytes: 9 * std::mem::size_of::<scarp::value::FiniteFloat>(),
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
fn source_pooling_failure_is_transactional() {
    let source = r#"
        print("queued");
        bind x: tensor<float, 2> = [1.0,2.0];
        print(tensor_avg_pool1d(x, 0, 1, 0, 0));
    "#;
    let mut stdout = Vec::new();
    let RunError::Diagnostic(diagnostic) = scarp::run(source, &mut stdout).unwrap_err() else {
        panic!("expected compiler/runtime diagnostic");
    };
    assert_eq!(diagnostic.kind, Kind::TensorShape);
    assert!(stdout.is_empty());
}

#[test]
fn user_functions_can_shadow_new_tensor_builtin_names() {
    let source = r#"
        pure funcra tensor_conv1d(x: integer) -> integer { return x + 10; }
        pure funcra tensor_max_pool2d(x: integer) -> integer { return x + 20; }
        print(tensor_conv1d(1), tensor_max_pool2d(2));
    "#;
    assert_eq!(output(source), "11 22\n");
}

#[test]
fn bindings_can_reuse_new_builtin_spellings_when_not_called() {
    let source = r#"
        bind tensor_conv1d = 1;
        bind tensor_conv2d = 2;
        bind tensor_avg_pool1d = 3;
        bind tensor_max_pool2d = 4;
        print(tensor_conv1d, tensor_conv2d, tensor_avg_pool1d, tensor_max_pool2d);
    "#;
    assert_eq!(output(source), "1 2 3 4\n");
}

#[test]
fn conv1d_can_produce_an_empty_tensor_with_static_shape() {
    let source = r#"
        bind x: tensor<float, 2> = [1.0,2.0];
        bind k: tensor<float, 4> = [1.0,1.0,1.0,1.0];
        print(tensor_conv1d(x,k,1,1,0,0));
    "#;
    assert_eq!(output(source), "tensor<float, 0> []\n");
}

#[test]
fn average_pool_padding_only_output_is_zero_and_shape_checked() {
    let source = r#"
        bind x: tensor<float, 0> = [];
        print(tensor_avg_pool1d(x,3,1,2,2));
    "#;
    assert_eq!(output(source), "tensor<float, 2> [0.0, 0.0]\n");
}

#[test]
fn two_dimensional_pooling_can_preserve_empty_spatial_axes() {
    let source = r#"
        bind x: tensor<float, 0, 3> = [];
        print(tensor_avg_pool2d(x,2,2,1,1,0,0,0,0));
    "#;
    assert_eq!(output(source), "tensor<float, 0, 2> []\n");
}

#[test]
fn average_pool_overflow_fallback_keeps_the_full_padding_denominator() {
    let source = r#"
        bind line: tensor<float, 2> = [1.7976931348623157e308, 1.7976931348623157e308];
        bind grid: tensor<float, 1, 2> = [[1.7976931348623157e308, 1.7976931348623157e308]];
        print(tensor_avg_pool1d(line, 3, 1, 1, 1)[0]);
        print(tensor_avg_pool2d(grid, 2, 2, 1, 1, 1, 0, 0, 0)[0][0]);
    "#;
    let result = output(source);
    let actual: Vec<_> = result
        .lines()
        .map(|line| line.parse::<f64>().unwrap())
        .collect();
    assert_eq!(actual, [2.0 * (f64::MAX / 3.0), f64::MAX / 2.0]);
}

#[test]
fn average_pool_backward_preserves_subnormal_cotangents_in_overlapping_windows() {
    let source = r#"
        bind x:tensor<float, 2> = [0.0, 0.0];
        bind g:tensor<float, 3> = [5.0e-324, 5.0e-324, 5.0e-324];
        bind dx = tensor_avg_pool1d_backward(x, 2, 1, 1, 1, g);
        print(dx[0]);
        print(dx[1]);
    "#;
    let result = output(source);
    let cells: Vec<_> = result
        .lines()
        .map(|line| line.parse::<f64>().unwrap())
        .collect();
    assert_eq!(cells, [f64::from_bits(1); 2]);
}
