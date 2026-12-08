use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionOptions};

fn output(source: &str) -> String {
    let mut bytes = Vec::new();
    scarp::run(source, &mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

#[test]
fn source_pad_repeat_and_roll_preserve_static_shapes() {
    let source = r#"
        bind x: tensor<float, 2, 2> = [[1.0, 2.0], [3.0, 4.0]];
        print(tensor_pad_axis(x, 0, 1, 1, 0.0));
        print(tensor_pad_axis(x, 1, 1, 0, -1.0));
        print(tensor_repeat_axis(x, 0, 2));
        print(tensor_repeat_axis(x, 1, 2));
        print(tensor_roll_axis(x, 0, 1));
        print(tensor_roll_axis(x, 1, -1));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 4, 2> [0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0]\n\
         tensor<float, 2, 3> [-1.0, 1.0, 2.0, -1.0, 3.0, 4.0]\n\
         tensor<float, 4, 2> [1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0]\n\
         tensor<float, 2, 4> [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]\n\
         tensor<float, 2, 2> [3.0, 4.0, 1.0, 2.0]\n\
         tensor<float, 2, 2> [2.0, 1.0, 4.0, 3.0]\n",
    );
}

#[test]
fn source_explicit_shape_transform_vjps_match_expected_values() {
    let source = r#"
        bind x: tensor<float, 2> = [1.0, 2.0];
        bind gp: tensor<float, 5> = [9.0, 1.0, 2.0, 8.0, 7.0];
        bind gr: tensor<float, 6> = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        bind go: tensor<float, 2> = [10.0, 20.0];
        print(tensor_pad_axis_backward(x, 0, 1, 2, gp));
        print(tensor_repeat_axis_backward(x, 0, 3, gr));
        print(tensor_roll_axis_backward(x, 0, 1, go));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 2> [1.0, 2.0]\n\
         tensor<float, 2> [6.0, 15.0]\n\
         tensor<float, 2> [20.0, 10.0]\n",
    );
}

#[test]
fn source_repeat_and_roll_participate_in_tensor_value_grad() {
    let source = r#"
        bind x: tensor<float, 3> = [1.0, -2.0, 4.0];
        print(tensor_value_grad(x, tensor_sum(tensor_repeat_axis(x, 0, 3))));
        print(tensor_value_grad(x, tensor_sum(tensor_roll_axis(x, 0, -1))));
        print(tensor_value_grad(
            x,
            tensor_sum(tensor_roll_axis(tensor_repeat_axis(x, 0, 2), 0, 3))
        ));
    "#;
    assert_eq!(
        output(source),
        "(9.0, tensor<float, 3> [3.0, 3.0, 3.0])\n\
         (3.0, tensor<float, 3> [1.0, 1.0, 1.0])\n\
         (6.0, tensor<float, 3> [2.0, 2.0, 2.0])\n",
    );
}

#[test]
fn source_roll_accepts_signed_integer_literals_but_not_dynamic_shift() {
    let source = r#"
        bind x: tensor<float, 4> = [1.0, 2.0, 3.0, 4.0];
        print(tensor_roll_axis(x, 0, -3));
        print(tensor_roll_axis(x, 0, 5));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 4> [4.0, 1.0, 2.0, 3.0]\n\
         tensor<float, 4> [4.0, 1.0, 2.0, 3.0]\n",
    );

    let dynamic = r#"
        bind x: tensor<float, 2> = [1.0, 2.0];
        bind shift = 1;
        print(tensor_roll_axis(x, 0, shift));
    "#;
    assert_eq!(scarp::compile(dynamic).unwrap_err().kind, Kind::TensorShape);
}

#[test]
fn source_pad_fill_is_float_typed_without_implicit_integer_coercion() {
    let accepted = r#"
        bind x: tensor<float, 1> = [2.0];
        print(tensor_pad_axis(x, 0, 1, 1, 0.5));
    "#;
    assert_eq!(output(accepted), "tensor<float, 3> [0.5, 2.0, 0.5]\n");

    let rejected = r#"
        bind x: tensor<float, 1> = [2.0];
        print(tensor_pad_axis(x, 0, 1, 1, 0));
    "#;
    assert_eq!(
        scarp::compile(rejected).unwrap_err().kind,
        Kind::TypeMismatch
    );
}

#[test]
fn source_shape_parameters_must_be_nonnegative_integer_literals() {
    let cases = [
        "bind x: tensor<float, 1>=[1.0]; bind a=0; print(tensor_pad_axis(x,a,1,1,0.0));",
        "bind x: tensor<float, 1>=[1.0]; bind n=2; print(tensor_repeat_axis(x,0,n));",
        "bind x: tensor<float, 1>=[1.0]; print(tensor_repeat_axis(x,-1,2));",
        "bind x: tensor<float, 1>=[1.0]; print(tensor_pad_axis(x,0,-1,0,0.0));",
    ];
    for source in cases {
        assert_eq!(
            scarp::compile(source).unwrap_err().kind,
            Kind::TensorShape,
            "{source}",
        );
    }
}

#[test]
fn source_shape_overflow_is_a_compile_time_tensor_error() {
    for source in [
        "bind x: tensor<float, 1>=[1.0]; print(tensor_pad_axis(x,0,65536,0,0.0));",
        "bind x: tensor<float, 256, 0>=[]; print(tensor_repeat_axis(x,0,257));",
    ] {
        assert_eq!(
            scarp::compile(source).unwrap_err().kind,
            Kind::TensorShape,
            "{source}",
        );
    }
}

#[test]
fn source_backward_calls_require_exact_forward_output_shapes() {
    let cases = [
        r#"
            bind x: tensor<float, 2> = [1.0, 2.0];
            bind g: tensor<float, 2> = [1.0, 2.0];
            print(tensor_pad_axis_backward(x, 0, 1, 0, g));
        "#,
        r#"
            bind x: tensor<float, 2> = [1.0, 2.0];
            bind g: tensor<float, 3> = [1.0, 2.0, 3.0];
            print(tensor_repeat_axis_backward(x, 0, 2, g));
        "#,
        r#"
            bind x: tensor<float, 2> = [1.0, 2.0];
            bind g: tensor<float, 1, 2> = [[1.0, 2.0]];
            print(tensor_roll_axis_backward(x, 0, 1, g));
        "#,
    ];
    for source in cases {
        assert_eq!(
            scarp::compile(source).unwrap_err().kind,
            Kind::TensorShape,
            "{source}",
        );
    }
}

#[test]
fn zero_repeat_is_typed_as_an_empty_axis_and_has_zero_gradient() {
    let source = r#"
        bind x: tensor<float, 2, 3> = [[1.0,2.0,3.0],[4.0,5.0,6.0]];
        bind empty = tensor_repeat_axis(x, 0, 0);
        print(empty);
        print(tensor_repeat_axis_backward(x, 0, 0, empty));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 0, 3> []\n\
         tensor<float, 2, 3> [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]\n",
    );
}

#[test]
fn pad_can_materialize_an_originally_empty_axis() {
    let source = r#"
        bind x: tensor<float, 2, 0, 2> = [];
        print(tensor_pad_axis(x, 1, 1, 2, 3.5));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 2, 3, 2> [3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5]\n",
    );
}

#[test]
fn padding_tape_primal_and_adjoint_include_only_original_cells() {
    let source = r#"
        bind x: tensor<float, 2> = [1.0, 2.0];
        bind (value, gradient) = tensor_value_grad(x, tensor_sum(tensor_pad_axis(x, 0, 1, 1, 4.0)));
        print(value);
        print(gradient);
    "#;
    assert_eq!(output(source), "11.0\ntensor<float, 2> [1.0, 1.0]\n");
}

#[test]
fn source_transform_allocations_obey_the_shared_vector_budget() {
    let source = r#"
        bind x: tensor<float, 2> = [1.0, 2.0];
        bind a = tensor_pad_axis(x, 0, 1, 1, 0.0);
        bind b = tensor_repeat_axis(x, 0, 2);
        bind c = tensor_roll_axis(x, 0, 1);
        print(a, b, c);
    "#;
    let exact = ExecutionOptions {
        // x=16, pad=32, repeat=32, roll=16 bytes.
        max_vector_bytes: 96,
        ..ExecutionOptions::default()
    };
    scarp::check_with_options(source, exact).unwrap();
    let error = scarp::check_with_options(
        source,
        ExecutionOptions {
            max_vector_bytes: 95,
            ..exact
        },
    )
    .unwrap_err();
    assert_eq!(error.kind, Kind::VectorBudget);
}

#[test]
fn transforms_flow_through_typed_functions_and_generic_identity() {
    let source = r#"
        pure funcra keep<T>(value: T) -> T { return value; }
        pure funcra twice_rows(x: tensor<float, 2, 2>) -> tensor<float, 4, 2> {
            return tensor_repeat_axis(x, 0, 2);
        }
        pure funcra shifted(x: tensor<float, 4, 2>) -> tensor<float, 4, 2> {
            return tensor_roll_axis(x, 0, -1);
        }
        bind x: tensor<float, 2, 2> = [[1.0,2.0],[3.0,4.0]];
        print(keep::<tensor<float, 4, 2>>(shifted(twice_rows(x))));
    "#;
    assert_eq!(
        output(source),
        "tensor<float, 4, 2> [1.0, 2.0, 3.0, 4.0, 3.0, 4.0, 1.0, 2.0]\n",
    );
}
