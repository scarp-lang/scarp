use scarp::{
    diagnostics::DiagnosticKind,
    numeric::tensor::{cumulative_sum_axis, cumulative_sum_axis_backward, TensorLimits},
    value::NumericTensor,
    RunError,
};

const MAX: f64 = f64::MAX;
const QUARTER_ULP: f64 = 4.989_600_773_836_8e291;
const HALF_ULP: f64 = 9.979_201_547_673_6e291;
const LIMITS: TensorLimits = TensorLimits {
    max_steps: 2000,
    max_vector_bytes: 2000,
};

fn tensor(values: &[f64], shape: &[usize]) -> NumericTensor {
    NumericTensor::new(values, shape).unwrap()
}

fn values(t: &NumericTensor) -> Vec<f64> {
    t.cells().iter().map(|v| v.get()).collect()
}

#[test]
fn scan_recovers_signed_max_on_noncontiguous_lanes() {
    let input = tensor(
        &[MAX, -MAX, -QUARTER_ULP, QUARTER_ULP, HALF_ULP, -HALF_ULP],
        &[3, 2],
    );
    let out = cumulative_sum_axis(&input, 0, LIMITS).unwrap();
    assert_eq!(out.shape(), &[3, 2]);
    assert_eq!(values(&out), [MAX, -MAX, MAX, -MAX, MAX, -MAX]);
    let reversed = tensor(
        &[HALF_ULP, -HALF_ULP, -QUARTER_ULP, QUARTER_ULP, MAX, -MAX],
        &[3, 2],
    );
    let out = cumulative_sum_axis_backward(&[3, 2], 0, &reversed, LIMITS).unwrap();
    assert_eq!(out.shape(), &[3, 2]);
    assert_eq!(values(&out), [MAX, -MAX, MAX, -MAX, MAX, -MAX]);
}

#[test]
fn an_exact_retry_keeps_the_residual_past_the_rescue() {
    let tiny = f64::from_bits(1);
    let input = tensor(
        &[MAX, -QUARTER_ULP, HALF_ULP, -MAX, -QUARTER_ULP, tiny],
        &[6],
    );
    let out = cumulative_sum_axis(&input, 0, LIMITS).unwrap();
    assert_eq!(values(&out), [MAX, MAX, MAX, QUARTER_ULP, 0.0, tiny]);
    let input = tensor(
        &[tiny, -QUARTER_ULP, -MAX, HALF_ULP, -QUARTER_ULP, MAX],
        &[6],
    );
    let out = cumulative_sum_axis_backward(&[6], 0, &input, LIMITS).unwrap();
    assert_eq!(values(&out), [tiny, 0.0, QUARTER_ULP, MAX, MAX, MAX]);
}

#[test]
fn true_prefix_and_suffix_overflow_are_atomic() {
    let both = [
        "bind t: tensor<float, 4> = [1.7976931348623157e308, -4.9896007738368e291, 9.9792015476736e291, 4.9896007738368e291]; print(tensor_cumsum_axis(t,0));",
        "bind t: tensor<float, 4> = [4.9896007738368e291, 9.9792015476736e291, -4.9896007738368e291, 1.7976931348623157e308]; print(tensor_cumsum_axis_backward(t,0,t));",
    ];
    for source in both {
        let program = format!("print(17); {source}");
        let mut out = Vec::new();
        let Err(RunError::Diagnostic(diagnostic)) = scarp::run(&program, &mut out) else {
            panic!("a true half-ulp overflow should fail");
        };
        assert_eq!(diagnostic.kind, DiagnosticKind::NonFiniteNumber);
        assert!(out.is_empty());
    }
}

#[test]
fn ordinary_compensation_and_empty_axes_keep_the_old_budget() {
    let empty = tensor(&[], &[2, 0, 3]);
    let no_budget = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    assert_eq!(cumulative_sum_axis(&empty, 1, no_budget).unwrap(), empty);
    assert_eq!(
        cumulative_sum_axis_backward(&[2, 0, 3], 1, &empty, no_budget).unwrap(),
        empty
    );
    let ordinary = tensor(&[1e16, 1.0, -1e16], &[3]);
    let tight = TensorLimits {
        max_steps: 18,
        ..LIMITS
    };
    assert_eq!(
        values(&cumulative_sum_axis(&ordinary, 0, tight).unwrap()),
        [1e16, 1e16, 1.0]
    );
    let large = tensor(&[MAX, -QUARTER_ULP, HALF_ULP], &[3]);
    let exact = TensorLimits {
        max_steps: 18 + 3 * 248,
        ..LIMITS
    };
    let one_below = TensorLimits {
        max_steps: exact.max_steps - 1,
        ..LIMITS
    };
    assert!(cumulative_sum_axis(&large, 0, exact).is_ok());
    assert_eq!(
        cumulative_sum_axis(&large, 0, one_below).unwrap_err().kind,
        DiagnosticKind::ExecutionLimit
    );
}

#[test]
fn cli_prefix_suffix_and_shared_vector_sum_agree() {
    let source = "bind a: tensor<float, 3> = [1.7976931348623157e308, -4.9896007738368e291, 9.9792015476736e291]; bind b: tensor<float, 3> = [9.9792015476736e291, -4.9896007738368e291, 1.7976931348623157e308]; bind f = tensor_cumsum_axis(a, 0); bind r = tensor_cumsum_axis_backward(a, 0, b); print(f[2], r[0], sum([1.7976931348623157e308, -4.9896007738368e291, 9.9792015476736e291]));";
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    assert_eq!(
        String::from_utf8(out).unwrap(),
        format!("{MAX:e} {MAX:e} {MAX:e}\n")
    );
}
