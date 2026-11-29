use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{concatenate, concatenate_backward, TensorLimits},
    value::{NumericTensor, MAX_TENSOR_RANK, MAX_VECTOR_LENGTH},
    ExecutionOptions, RunError,
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 4_000_000,
    max_vector_bytes: 8 * MAX_VECTOR_LENGTH,
};
const ZERO: TensorLimits = TensorLimits {
    max_steps: 0,
    max_vector_bytes: 0,
};

fn make(shape: &[usize], first: f64) -> NumericTensor {
    let cells: Vec<_> = (0..shape.iter().product::<usize>())
        .map(|i| first + i as f64)
        .collect();
    NumericTensor::new(&cells, shape).unwrap()
}

fn coordinates(shape: &[usize]) -> impl Iterator<Item = Vec<usize>> + '_ {
    (0..shape.iter().product::<usize>()).map(move |mut index| {
        let mut point = vec![0; shape.len()];
        for (coordinate, &width) in point.iter_mut().zip(shape).rev() {
            *coordinate = index % width;
            index /= width;
        }
        point
    })
}

#[test]
fn kernel_and_adjoint_match_coordinate_oracles_at_every_supported_rank_and_axis() {
    for rank in 1..=MAX_TENSOR_RANK {
        for axis in 0..rank {
            for (a, b) in [(0, 0), (0, 3), (2, 0), (1, 3), (2, 1), (4, 4)] {
                let mut left_shape: Vec<_> = (0..rank).map(|i| 1 + i % 2).collect();
                let mut right_shape = left_shape.clone();
                left_shape[axis] = a;
                right_shape[axis] = b;
                let mut joined = left_shape.clone();
                joined[axis] = a + b;
                let left = make(&left_shape, 10.0);
                let right = make(&right_shape, 1000.0);
                let forward = concatenate(&left, &right, axis, LIMITS).unwrap();
                assert_eq!(forward.shape(), joined);
                for mut point in coordinates(&joined) {
                    let expected = if point[axis] < a {
                        left.get(&point)
                    } else {
                        point[axis] -= a;
                        let value = right.get(&point);
                        point[axis] += a;
                        value
                    };
                    assert_eq!(forward.get(&point), expected, "{rank}/{axis} at {point:?}");
                }

                let upstream = make(&joined, -300.0);
                let (left_grad, right_grad) =
                    concatenate_backward(&left_shape, &right_shape, axis, &upstream, LIMITS)
                        .unwrap();
                for (shape, gradient, offset) in
                    [(&left_shape, left_grad, 0), (&right_shape, right_grad, a)]
                {
                    assert_eq!(gradient.shape(), shape);
                    for mut point in coordinates(shape) {
                        let value = gradient.get(&point);
                        point[axis] += offset;
                        assert_eq!(value, upstream.get(&point), "{rank}/{axis} at {point:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn empty_and_contiguous_results_share_buffers_when_possible() {
    let empty = make(&[2, 0, 3], 0.0);
    let right = make(&[2, 2, 3], 1.0);
    let joined = concatenate(&empty, &right, 1, ZERO).unwrap();
    assert_eq!(joined, right);
    assert_eq!(joined.cells().as_ptr(), right.cells().as_ptr());
    let (a, b) = concatenate_backward(empty.shape(), right.shape(), 1, &joined, ZERO).unwrap();
    assert_eq!((a.shape(), a.len()), (empty.shape(), 0));
    assert_eq!(b.cells().as_ptr(), joined.cells().as_ptr());

    let upstream = make(&[1, 3, 4], 1.0);
    let (a, b) = concatenate_backward(&[1, 2, 4], &[1, 1, 4], 1, &upstream, ZERO).unwrap();
    assert_eq!(a.cells().as_ptr(), upstream.cells().as_ptr());
    assert_eq!(b.cells().as_ptr(), upstream.cells()[8..].as_ptr());

    let left = make(&[4, 0, MAX_VECTOR_LENGTH], 0.0);
    let right = make(&[1, 0, MAX_VECTOR_LENGTH], 0.0);
    let result = concatenate(&left, &right, 0, ZERO).unwrap();
    assert!(result.is_empty());
    assert_eq!(result.shape(), &[5, 0, MAX_VECTOR_LENGTH]);
    let (a, b) = concatenate_backward(left.shape(), right.shape(), 0, &result, ZERO).unwrap();
    assert_eq!((a, b), (left, right));
}

#[test]
fn copied_cells_are_charged_exactly_and_bad_shapes_fail_before_copying() {
    let a = make(&[2, 2, 3], 1.0);
    let b = make(&[2, 1, 3], 11.0);
    let exact = TensorLimits {
        max_steps: 18,
        max_vector_bytes: 18 * 8,
    };
    let joined = concatenate(&a, &b, 1, exact).unwrap();
    let split = |limit| concatenate_backward(a.shape(), b.shape(), 1, &joined, limit);
    assert_eq!(split(exact).unwrap(), (a.clone(), b.clone()));
    for (limit, kind) in [
        (
            TensorLimits {
                max_steps: 17,
                ..exact
            },
            Kind::ExecutionLimit,
        ),
        (
            TensorLimits {
                max_vector_bytes: 143,
                ..exact
            },
            Kind::VectorBudget,
        ),
    ] {
        assert_eq!(concatenate(&a, &b, 1, limit).unwrap_err().kind, kind);
        assert_eq!(split(limit).unwrap_err().kind, kind);
    }

    for (left, right, axis, expected) in [
        (&[2, 2, 3][..], &[2, 1][..], 1, "equal ranks"),
        (&[2, 2, 3], &[1, 1, 3], 1, "matching non-join axes"),
        (&[], &[], 0, "outside the input rank"),
        (
            &[0, MAX_VECTOR_LENGTH],
            &[0, 1],
            1,
            "exceeds axis or cell limits",
        ),
        (&[usize::MAX, 0], &[1, 0], 0, "overflows"),
        (&[2, 2, 3], &[2, 2, 3], 1, "gradient shape does not match"),
    ] {
        let error = concatenate_backward(left, right, axis, &joined, ZERO).unwrap_err();
        assert_eq!(error.kind, Kind::VectorLength);
        assert!(error.message.contains(expected), "{error:?}");
    }
}

#[test]
fn source_shape_inference_and_adjoints_accumulate_both_edges_to_one_binding() {
    let source = r#"
        bind x: tensor<float, 2, 1> = [[2.0], [-3.0]];
        bind y: tensor<float, 2, 2> = [[5.0, 7.0], [11.0, 13.0]];
        bind joined: tensor<float, 2, 3> = tensor_concat(x, y, 1);
        print(joined, tensor_concat_backward(x, y, 1, joined));
        bind gradient = tensor_value_grad(x, tensor_sum(tensor_square(tensor_concat(x, x, 1))));
        print(gradient);
        bind empty: tensor<float, 2, 0> = [];
        print(tensor_concat(empty, x, 1), tensor_concat(empty, empty, 1));
    "#;
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    assert_eq!(
        String::from_utf8(output).unwrap(),
        "tensor<float, 2, 3> [2.0, 5.0, 7.0, -3.0, 11.0, 13.0] (tensor<float, 2, 1> [2.0, -3.0], tensor<float, 2, 2> [5.0, 7.0, 11.0, 13.0])\n\
         (26.0, tensor<float, 2, 1> [8.0, -12.0])\n\
         tensor<float, 2, 1> [2.0, -3.0] tensor<float, 2, 0> []\n"
    );
}

#[test]
fn source_errors_report_the_invalid_shape_or_axis_and_output_remains_transactional() {
    let declarations = r#"
        bind a: tensor<float, 2, 1> = [[1.0], [2.0]];
        bind b: tensor<float, 1, 1> = [[3.0]];
        bind n = 0;
    "#;
    for (expression, kind, site) in [
        ("tensor_concat(a, b, n)", Kind::TensorShape, "n"),
        ("tensor_concat(a, b, -1)", Kind::TensorShape, "-1"),
        ("tensor_concat(a, b, 2)", Kind::TensorShape, "tensor_concat"),
        ("tensor_concat(a, b, 1)", Kind::TensorShape, "tensor_concat"),
        ("tensor_concat(a, 2, 0)", Kind::TypeMismatch, "2"),
        ("tensor_concat(a, b)", Kind::CallArguments, "tensor_concat"),
        (
            "tensor_concat_backward(a, b, 0, a)",
            Kind::TensorShape,
            "tensor_concat_backward",
        ),
    ] {
        let input = format!("{declarations}print({expression});");
        let error = scarp::compile(&input).unwrap_err();
        assert_eq!(error.kind, kind, "{error:?}");
        assert_eq!(&input[error.span.start..error.span.end], site);
    }
    let script = format!("{declarations}print(1); print(tensor_concat(a, b, 0));");
    let options = ExecutionOptions {
        max_vector_bytes: 47,
        ..ExecutionOptions::default()
    };
    let mut output = Vec::new();
    let Err(RunError::Diagnostic(error)) = scarp::run_with_options(&script, &mut output, options)
    else {
        panic!("expected tensor allocation diagnostic");
    };
    assert_eq!(error.kind, Kind::VectorBudget);
    assert_eq!(
        &script[error.span.start..error.span.end],
        "tensor_concat(a, b, 0)"
    );
    assert_eq!(
        scarp::check_with_options(&script, options).unwrap_err(),
        error
    );
    assert!(output.is_empty());
}

#[test]
fn two_layer_or_training_example_runs_with_default_budgets() {
    let source = include_str!("../examples/tensor_or_network.srp");
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    assert_eq!(
        output,
        include_bytes!("../examples/tensor_or_network.stdout")
    );
}
