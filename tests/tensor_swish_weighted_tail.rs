use scarp::{
    diagnostics::DiagnosticKind,
    numeric::tensor::{math_unary_backward, TensorLimits, TensorMathUnary},
    value::NumericTensor,
};

fn backward(xs: &[f64], gs: &[f64], max_steps: u64) -> Result<Vec<f64>, DiagnosticKind> {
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
    .map_err(|error| error.kind)
}

#[test]
fn swish_recovers_both_signs_with_a_large_cotangent() {
    let out = backward(&[-760.0; 2], &[1e300, -1e300], 10_000).unwrap();
    let want: f64 = 6.552_930_010_305_34e-28;
    assert!(out[0].is_sign_negative());
    assert!(out[1].is_sign_positive());
    for value in out {
        assert!(value.abs().to_bits().abs_diff(want.to_bits()) <= 3);
    }
}

#[test]
fn swish_true_underflow_and_zero_cotangents_preserve_conventions() {
    let out = backward(
        &[-f64::MAX, -1501.0, -760.0, -760.0],
        &[f64::MAX, -f64::MAX, -0.0, 0.0],
        10_000,
    )
    .unwrap();
    assert_eq!(out[0].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(out[1].to_bits(), 0);
    assert_eq!(out[2].to_bits(), 0);
    assert_eq!(out[3].to_bits(), 0);
}

#[test]
fn swish_uncertain_half_minimum_ties_are_not_claimed_as_recoveries() {
    let out = backward(
        &[-708.3965, -720.0, -1205.4154593462897, -1205.4154593462897],
        &[
            1.5695772818576585e-19,
            -1.6906462330336678e-14,
            6.565393107630936e196,
            6.5653931076311e196,
        ],
        10_000,
    )
    .unwrap();
    assert_eq!(out[0].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(out[1].to_bits(), 0);
    assert_eq!(out[2].to_bits(), 0);
    assert_eq!(out[3].to_bits(), (-f64::from_bits(1)).to_bits());
}

#[test]
fn swish_mixed_lanes_preserve_the_ordinary_formula() {
    let xs = [-650.0, -6.0, 0.0, 45.0];
    let gs = [1e20, -2.0, 1.0, -1.0];
    let out = backward(&xs, &gs, 10_000).unwrap();
    for ((x, g), actual) in xs.into_iter().zip(gs).zip(out) {
        let s = if x < 0.0 {
            let e = x.exp();
            e / (1.0 + e)
        } else {
            1.0 / (1.0 + (-x).exp())
        };
        assert_eq!(actual.to_bits(), (g * (s + x * s * (1.0 - s))).to_bits());
    }
}

#[test]
fn swish_tail_is_prepayed_without_charging_the_ordinary_lane() {
    let ord = (1..200)
        .find(|n| backward(&[-6.0], &[1.0], *n).is_ok())
        .unwrap();
    assert!(backward(&[-760.0], &[0.0], ord).is_ok());
    assert_eq!(
        backward(&[-760.0], &[1e300], ord + 9),
        Err(DiagnosticKind::ExecutionLimit)
    );
    assert!(backward(&[-760.0], &[1e300], ord + 10).is_ok());
}

#[test]
fn swish_source_direct_and_graph_paths_recover_the_same_value() {
    let src = r#"
bind x: tensor<float, 1> = [-760.0];
bind g: tensor<float, 1> = [1e300];
print(tensor_swish_backward(x, g)[0]);
bind a = tensor_value_grad(x, tensor_sum(tensor_swish(x) * g));
print(a[1][0]);
"#;
    let mut out = Vec::new();
    scarp::run(src, &mut out).unwrap();
    let out = String::from_utf8(out).unwrap();
    let actual: Vec<f64> = out.lines().map(|line| line.parse().unwrap()).collect();
    assert_eq!(actual.len(), 2);
    assert_eq!(actual[0].to_bits(), actual[1].to_bits());
    assert!(actual[0] < -6.55e-28 && actual[0] > -6.56e-28);
}
