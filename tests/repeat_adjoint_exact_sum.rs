use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{repeat_axis_backward, TensorLimits},
    value::NumericTensor,
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 10_000_000,
    max_vector_bytes: 1_000_000,
};

fn sum(terms: &[f64], limits: TensorLimits) -> Result<f64, Kind> {
    let upstream = NumericTensor::new(terms, &[terms.len()]).unwrap();
    repeat_axis_backward(&[1], 0, terms.len(), &upstream, limits)
        .map(|value| value.cells()[0].get())
        .map_err(|error| error.kind)
}

#[test]
fn overflowed_prefix_preserves_the_finite_sum_and_tiny_residuals() {
    let large = f64::MAX;
    let tiny = f64::from_bits(1);
    assert_eq!(sum(&[large, large, -large], LIMITS), Ok(large));
    assert_eq!(sum(&[-large, -large, large], LIMITS), Ok(-large));
    assert_eq!(sum(&[large, large, -large, -large, tiny], LIMITS), Ok(tiny));
    assert_eq!(
        sum(&[-large, -large, large, large, -tiny], LIMITS),
        Ok(-tiny)
    );
    assert_eq!(
        sum(&[large, large, -large, -large], LIMITS)
            .unwrap()
            .to_bits(),
        0
    );
}

#[test]
fn exact_retry_rounds_once_at_the_overflow_midpoint() {
    let large = f64::MAX;
    let half_ulp = f64::from_bits((1023_u64 + 970) << 52);
    let below = f64::from_bits(half_ulp.to_bits() - 1);
    for sign in [1.0, -1.0] {
        assert_eq!(
            sum(
                &[large * sign, large * sign, -large * sign, below * sign],
                LIMITS
            ),
            Ok(large * sign)
        );
        assert_eq!(
            sum(
                &[large * sign, large * sign, -large * sign, half_ulp * sign],
                LIMITS
            ),
            Err(Kind::NonFiniteNumber)
        );
    }
}

#[test]
fn only_the_affected_strided_lanes_retry_and_add_work() {
    let large = f64::MAX;
    let upstream = NumericTensor::new(&[large, 1.0, large, 2.0, -large, 4.0], &[3, 2]).unwrap();
    let work = 2 * (3 + 2) + 3 * 40 + 112;
    let run = |max_steps| {
        repeat_axis_backward(
            &[1, 2],
            0,
            3,
            &upstream,
            TensorLimits {
                max_steps,
                max_vector_bytes: 16,
            },
        )
    };
    let out = run(work).unwrap();
    assert_eq!(out, NumericTensor::new(&[large, 7.0], &[1, 2]).unwrap());
    assert_eq!(run(work - 1).unwrap_err().kind, Kind::ExecutionLimit);
    assert_eq!(
        sum(
            &[1.0, 2.0, 4.0],
            TensorLimits {
                max_steps: 5,
                max_vector_bytes: 8
            }
        ),
        Ok(7.0)
    );
}
