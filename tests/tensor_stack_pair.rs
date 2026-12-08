use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{stack_pair, stack_pair_backward, TensorLimits},
    value::{NumericTensor, MAX_TENSOR_RANK, MAX_VECTOR_LENGTH},
};

fn t(values: &[f64], shape: &[usize]) -> NumericTensor {
    NumericTensor::new(values, shape).unwrap()
}
fn limits(steps: u64, bytes: usize) -> TensorLimits {
    TensorLimits {
        max_steps: steps,
        max_vector_bytes: bytes,
    }
}

#[test]
fn stack_every_axis_and_the_inverse_split_match_an_independent_coordinate_oracle() {
    for shape in [
        vec![],
        vec![3],
        vec![2, 3],
        vec![2, 3, 2],
        vec![2, 0, 3],
        vec![1, 1, 4],
        vec![2, 1, 2, 2],
    ] {
        let n = shape.iter().product::<usize>();
        let a: Vec<_> = (0..n).map(|i| i as f64).collect();
        let b: Vec<_> = (0..n).map(|i| -(i as f64 + 1.0)).collect();
        let left = t(&a, &shape);
        let right = t(&b, &shape);
        for axis in 0..=shape.len() {
            let mut expected_shape = shape.clone();
            expected_shape.insert(axis, 2);
            let actual = stack_pair(&left, &right, axis, limits(1_000, 1_000)).unwrap();
            assert_eq!(actual.shape(), expected_shape);
            let mut expected = Vec::new();
            for flat in 0..2 * n {
                let mut rest = flat;
                let mut coordinates = vec![0; expected_shape.len()];
                for i in (0..coordinates.len()).rev() {
                    coordinates[i] = rest % expected_shape[i];
                    rest /= expected_shape[i];
                }
                let chosen = coordinates.remove(axis);
                let index = coordinates
                    .iter()
                    .zip(&shape)
                    .fold(0, |out, (at, extent)| out * extent + at);
                expected.push([&a, &b][chosen][index]);
            }
            assert_eq!(actual, t(&expected, &expected_shape));
            assert_eq!(
                stack_pair_backward(&shape, axis, &actual, limits(1_000, 1_000)).unwrap(),
                (left.clone(), right.clone())
            );
        }
    }
}

#[test]
fn leading_splits_are_views_and_interior_splits_obey_exact_budget() {
    let a = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let leading = stack_pair(&a, &a, 0, limits(8, 64)).unwrap();
    let (left, right) = stack_pair_backward(&[2, 2], 0, &leading, limits(0, 0)).unwrap();
    assert!(std::ptr::eq(
        left.cells().as_ptr(),
        leading.cells().as_ptr()
    ));
    assert!(std::ptr::eq(
        right.cells().as_ptr(),
        leading.cells()[4..].as_ptr()
    ));
    let last = stack_pair(&a, &a, 2, limits(8, 64)).unwrap();
    assert!(stack_pair_backward(&[2, 2], 2, &last, limits(8, 64)).is_ok());
    assert_eq!(
        stack_pair_backward(&[2, 2], 2, &last, limits(7, 64))
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        stack_pair_backward(&[2, 2], 2, &last, limits(8, 63))
            .unwrap_err()
            .kind,
        Kind::VectorBudget
    );
}

#[test]
fn shape_gates_precede_work_for_wrong_axes_ranks_and_total_extent() {
    let a = t(&[0.0], &[1]);
    let b = t(&[0.0], &[]);
    assert_eq!(
        stack_pair(&a, &b, 0, limits(0, 0)).unwrap_err().kind,
        Kind::VectorLength
    );
    assert_eq!(
        stack_pair(&a, &a, 2, limits(0, 0)).unwrap_err().kind,
        Kind::VectorLength
    );
    let high = t(&[], &[0; MAX_TENSOR_RANK]);
    assert_eq!(
        stack_pair(&high, &high, 0, limits(0, 0)).unwrap_err().kind,
        Kind::VectorLength
    );
    let too_wide = t(
        &vec![0.0; MAX_VECTOR_LENGTH / 2 + 1],
        &[MAX_VECTOR_LENGTH / 2 + 1],
    );
    assert_eq!(
        stack_pair(&too_wide, &too_wide, 0, limits(0, 0))
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn source_stack_tape_distinguishes_new_axis_and_accumulates_shared_inputs() {
    let program = r#"
        bind a:tensor<float,2>=[1.0,2.0];
        bind b:tensor<float,2>=[3.0,4.0];
        bind seed:tensor<float,2,2>=[[1.0,3.0],[5.0,7.0]];
        bind stacked:tensor<float,2,2>=tensor_stack(a,b,1);
        bind (p,g)=tensor_vjp((a,b),tensor_stack(a,b,1),seed);
        print(stacked);print(p==stacked);print(g==tensor_stack_backward(a,b,1,seed));
        bind (v,d)=tensor_value_grad(a,tensor_sum(tensor_stack(a,a,0)));
        print(v);print(d);
    "#;
    let mut bytes = Vec::new();
    scarp::run(program, &mut bytes).unwrap();
    assert_eq!(
        bytes,
        b"tensor<float, 2, 2> [1.0, 3.0, 2.0, 4.0]\ntrue\ntrue\n6.0\ntensor<float, 2> [2.0, 2.0]\n"
    );
}
