use scarp::value::{IntegerVector, NumericTensor, NumericTile, NumericVector};

#[test]
fn integer_windows_compare_visible_values_even_for_the_same_backing() {
    let all = IntegerVector::new(&[4, 5, 4, 5, 6, 7]).unwrap();
    let first = all.window(0, 2).unwrap();
    let second = all.window(2, 2).unwrap();
    let overlap = all.window(1, 2).unwrap();
    assert_eq!(first, all.window(0, 4).unwrap().window(0, 2).unwrap());
    assert_eq!(first, second);
    assert_ne!(first, overlap);
    assert_ne!(first, all.window(0, 3).unwrap());
    assert_eq!(first, IntegerVector::new(&[4, 5]).unwrap());
    assert_eq!(all.window(6, 0).unwrap(), IntegerVector::new(&[]).unwrap());
}

#[test]
fn float_windows_remain_numerically_equal_across_signed_zero_and_backings() {
    let all = NumericVector::new(&[1.0, -0.0, 1.0, 0.0, 2.0, 0.0]).unwrap();
    let first = all.window(0, 2).unwrap();
    let opposite_zero = all.window(2, 2).unwrap();
    assert_eq!(first, first.clone());
    assert_ne!(
        first.as_slice()[1].get().to_bits(),
        opposite_zero.as_slice()[1].get().to_bits()
    );
    assert_eq!(first, opposite_zero);
    assert_ne!(first, all.window(1, 2).unwrap());
    assert_ne!(first, all.window(0, 1).unwrap());
    assert_eq!(first, NumericVector::new(&[1.0, 0.0]).unwrap());
    assert_eq!(all.window(3, 0).unwrap(), NumericVector::new(&[]).unwrap());
}

#[test]
fn equal_payload_identity_does_not_erase_tile_and_tensor_shape() {
    let cells = NumericVector::new(&[2.0, 3.0, 5.0, 7.0]).unwrap();
    assert_eq!(
        NumericTile::from_vector(cells.clone(), 2, 2).unwrap(),
        NumericTile::new(&[2.0, 3.0, 5.0, 7.0], 2, 2).unwrap()
    );
    assert_ne!(
        NumericTile::from_vector(cells.clone(), 2, 2).unwrap(),
        NumericTile::from_vector(cells.clone(), 4, 1).unwrap()
    );
    assert_ne!(
        NumericTensor::from_vector(cells.clone(), &[1, 4]).unwrap(),
        NumericTensor::from_vector(cells, &[1, 4, 1]).unwrap()
    );
    assert_ne!(
        NumericTensor::new(&[], &[0, 2]).unwrap(),
        NumericTensor::new(&[], &[2, 0]).unwrap()
    );
}

#[test]
fn same_tensor_cell_window_and_equal_distinct_rows_are_both_equal_in_source() {
    let source = r#"
        bind tensor_value: tensor<float, 3, 2> = [[1.0, -0.0], [1.0, 0.0], [2.0, 0.0]];
        bind same1 = tensor_value[0];
        bind same2 = tensor_value[0];
        bind equal_values = tensor_value[1];
        bind different = tensor_value[2];
        print(same1 == same2, same1 == equal_values, same1 != different);
        print(same1, equal_values);
    "#;
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    assert_eq!(
        out,
        b"true true true\ntensor<float, 2> [1.0, -0.0] tensor<float, 2> [1.0, 0.0]\n"
    );
    scarp::check(source).unwrap();
}

#[test]
fn host_callable_preserves_metered_vector_equality_and_atomic_output() {
    use scarp::{
        diagnostics::DiagnosticKind,
        limits::ExecutionUsage,
        resolver::{CallableCatalog, CallableSlotInvokeError, HostArguments},
        value::Value,
        ExecutionLimits, ExecutionOptions, RunError,
    };
    let source = r#"
        funcra compare() -> boolean {
            println("pending");
            bind left = fill(-0.0, 8);
            bind same = left;
            bind separate = fill(0.0, 8);
            assert(left == same);
            return left == separate;
        }
    "#;
    let program = scarp::compile(source).unwrap();
    let signature = program.function_type_id(0).unwrap();
    let slot = CallableCatalog::from_program(program)
        .slot_bound(signature, 0)
        .unwrap();
    let mut first_success = None;
    for max_steps in 0..256 {
        let mut usage = ExecutionUsage::default();
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let result = slot.invoke_with_usage_and_options(
            HostArguments::positional(Vec::new()),
            &mut out,
            &mut err,
            ExecutionOptions {
                limits: ExecutionLimits {
                    max_steps,
                    ..ExecutionLimits::default()
                },
                max_vector_bytes: 128,
                ..ExecutionOptions::default()
            },
            &mut usage,
        );
        assert!(err.is_empty());
        match result {
            Ok(value) => {
                assert_eq!(value, Value::Boolean(true));
                assert_eq!(out, b"pending\n");
                assert_eq!(usage.vector_bytes, 128);
                assert_eq!(usage.steps, max_steps);
                first_success = Some(max_steps);
                break;
            }
            Err(CallableSlotInvokeError::Runtime(RunError::Diagnostic(error))) => {
                assert_eq!(error.kind, DiagnosticKind::ExecutionLimit);
                assert!(out.is_empty());
            }
            Err(error) => panic!("unexpected host error: {error:?}"),
        }
    }
    assert_eq!(first_success, Some(62));
}
