use scarp::{
    diagnostics::DiagnosticKind,
    numeric::tensor::{math_unary_backward, TensorLimits, TensorMathUnary},
    value::NumericTensor,
};

fn run(xs: &[f64], gs: &[f64], max_steps: u64) -> Result<Vec<f64>, DiagnosticKind> {
    let x = NumericTensor::new(xs, &[xs.len()]).unwrap();
    let g = NumericTensor::new(gs, &[gs.len()]).unwrap();
    math_unary_backward(
        TensorMathUnary::Swish,
        &x,
        &g,
        TensorLimits {
            max_steps,
            max_vector_bytes: 2048,
        },
    )
    .map(|out| out.cells().iter().map(|v| v.get()).collect())
    .map_err(|err| err.kind)
}

#[test]
fn swish_retains_the_small_positive_slope_correction() {
    let actual = run(&[38.0, 40.0, 42.0, 38.0], &[1., 1., 1., -1.], 1000).unwrap();
    assert_eq!(
        actual,
        [
            1.000_000_000_000_001,
            1.000_000_000_000_000_2,
            1.,
            -1.000_000_000_000_001
        ]
    );
}

#[test]
fn swish_large_finite_weights_recover_but_overflow_keeps_the_old_path() {
    let max = f64::MAX.to_bits();
    let far = f64::from_bits(max - 11);
    let edge = f64::from_bits(max - 10);
    let overflow = f64::from_bits(max - 9);
    let actual = run(
        &[38.0; 6],
        &[far, edge, overflow, -far, -edge, -overflow],
        1000,
    )
    .unwrap();
    assert_eq!(
        actual,
        [
            f64::from_bits(max - 1),
            f64::MAX,
            overflow,
            -f64::from_bits(max - 1),
            -f64::MAX,
            -overflow
        ]
    );
}

#[test]
fn swish_ordinary_zero_and_tiny_weight_controls_are_unchanged() {
    let tiny = f64::from_bits(1);
    let actual = run(
        &[36., 38., 38., 38., 44.1, f64::MAX],
        &[1., -0., tiny, -tiny, 2., 3.],
        1000,
    )
    .unwrap();
    let q = 1.0 / (1.0 + (-36.0_f64).exp());
    assert_eq!(actual, [q + 36.0 * q * (1.0 - q), 0., tiny, -tiny, 2., 3.]);
    assert_eq!(actual[1].to_bits(), 0);
}

#[test]
fn swish_charges_only_the_positive_transition() {
    let old = (1..200)
        .find(|work| run(&[35.], &[1.], *work).is_ok())
        .unwrap();
    assert!(run(&[45.], &[1.], old).is_ok());
    assert!(run(&[38.], &[0.], old).is_ok());
    assert_eq!(
        run(&[38.], &[1.], old + 9),
        Err(DiagnosticKind::ExecutionLimit)
    );
    assert!(run(&[38.], &[1.], old + 10).is_ok());
}

#[test]
fn swish_source_direct_and_graph_values_agree() {
    let src = r#"
bind x: tensor<float, 3> = [38.0, 40.0, 42.0];
bind g: tensor<float, 3> = [1.0, 1.0, 1.0];
bind d = tensor_swish_backward(x, g);
bind a = tensor_value_grad(x, tensor_sum(tensor_swish(x)));
print(d[0], d[1], d[2]);
print(a[1][0], a[1][1], a[1][2]);
"#;
    let mut out = Vec::new();
    scarp::run(src, &mut out).unwrap();
    assert_eq!(
        String::from_utf8(out).unwrap(),
        "1.000000000000001 1.0000000000000002 1.0\n1.000000000000001 1.0000000000000002 1.0\n"
    );
}
