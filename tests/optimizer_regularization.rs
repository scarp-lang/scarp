use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::optimizer::{
        regularization::{
            clip_global_norm, gradient_l2_norm, gradient_unit_vector, weight_decay_gradient,
        },
        OptimizerLimits,
    },
    value::NumericVector,
};

const LIMITS: OptimizerLimits = OptimizerLimits {
    max_steps: 1_000_000,
    max_vector_bytes: 1_000_000,
};

fn v(values: &[f64]) -> NumericVector {
    NumericVector::new(values).unwrap()
}

fn values(vector: &NumericVector) -> Vec<f64> {
    vector.as_slice().iter().map(|v| v.get()).collect()
}

#[test]
fn weight_decay_adds_scaled_weights_without_mutating_inputs() {
    let gradient = v(&[1.0, -2.0]);
    let weights = v(&[4.0, 8.0]);
    let before = gradient.clone();
    assert_eq!(
        values(&weight_decay_gradient(&gradient, &weights, 0.25, LIMITS).unwrap()),
        vec![2.0, 0.0]
    );
    assert_eq!(gradient, before);
}

#[test]
fn zero_decay_shares_the_original_gradient() {
    let gradient = v(&[1.0, 2.0]);
    let result = weight_decay_gradient(&gradient, &v(&[9.0, 9.0]), 0.0, LIMITS).unwrap();
    assert_eq!(result, gradient);
}

#[test]
fn global_norm_combines_multiple_vectors() {
    let a = v(&[3.0, 4.0]);
    let b = v(&[0.0, 12.0]);
    assert_eq!(gradient_l2_norm(&[&a, &b], LIMITS).unwrap(), 13.0);
    assert_eq!(gradient_l2_norm(&[], LIMITS).unwrap(), 0.0);
}

#[test]
fn global_norm_handles_extreme_finite_components() {
    let a = v(&[f64::MAX / 2.0, f64::MAX / 2.0]);
    let norm = gradient_l2_norm(&[&a], LIMITS).unwrap();
    assert!(norm.is_finite());
    assert!((norm / (f64::MAX / 2.0) - 2.0_f64.sqrt()).abs() < 1e-15);
}

#[test]
fn global_clipping_scales_every_vector_by_one_factor() {
    let a = v(&[3.0, 4.0]);
    let b = v(&[0.0, 12.0]);
    let result = clip_global_norm(&[&a, &b], 6.5, LIMITS).unwrap();
    assert_eq!(values(&result[0]), vec![1.5, 2.0]);
    assert_eq!(values(&result[1]), vec![0.0, 6.0]);
}

#[test]
fn unclipped_global_norm_preserves_values() {
    let a = v(&[1.0, 2.0]);
    let b = v(&[3.0]);
    let result = clip_global_norm(&[&a, &b], 100.0, LIMITS).unwrap();
    assert_eq!(result, vec![a, b]);
}

#[test]
fn zero_maximum_maps_nonzero_gradients_to_zero() {
    let a = v(&[1.0, -2.0]);
    let result = clip_global_norm(&[&a], 0.0, LIMITS).unwrap();
    assert_eq!(values(&result[0]), vec![0.0, -0.0]);
}

#[test]
fn unit_vector_uses_epsilon_floor() {
    let a = v(&[3.0, 4.0]);
    assert_eq!(
        values(&gradient_unit_vector(&a, 1e-12, LIMITS).unwrap()),
        vec![0.6, 0.8]
    );
    let tiny = v(&[3e-20, 4e-20]);
    let result = gradient_unit_vector(&tiny, 1e-10, LIMITS).unwrap();
    for (actual, expected) in values(&result).into_iter().zip([3e-10, 4e-10]) {
        assert!((actual - expected).abs() <= 1e-24);
    }
}

#[test]
fn zero_gradient_unit_vector_is_stable() {
    let zero = v(&[0.0, -0.0]);
    assert_eq!(gradient_unit_vector(&zero, 1e-8, LIMITS).unwrap(), zero);
}

#[test]
fn invalid_domains_and_lengths_precede_work() {
    let zero = OptimizerLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    assert_eq!(
        weight_decay_gradient(&v(&[1.0]), &v(&[]), 0.1, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        weight_decay_gradient(&v(&[1.0]), &v(&[1.0]), -1.0, zero)
            .unwrap_err()
            .kind,
        Kind::NumericDomain
    );
    assert_eq!(
        clip_global_norm(&[&v(&[1.0])], -1.0, zero)
            .unwrap_err()
            .kind,
        Kind::NumericDomain
    );
    assert_eq!(
        gradient_unit_vector(&v(&[1.0]), 0.0, zero)
            .unwrap_err()
            .kind,
        Kind::NumericDomain
    );
}

#[test]
fn payload_and_work_budgets_are_independent() {
    let gradient = v(&[3.0, 4.0]);
    let weights = v(&[1.0, 1.0]);
    assert_eq!(
        weight_decay_gradient(
            &gradient,
            &weights,
            0.1,
            OptimizerLimits {
                max_steps: 0,
                max_vector_bytes: 1000
            }
        )
        .unwrap_err()
        .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        weight_decay_gradient(
            &gradient,
            &weights,
            0.1,
            OptimizerLimits {
                max_steps: 1000,
                max_vector_bytes: 0
            }
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget
    );
}

#[test]
fn generated_global_clips_respect_requested_bound() {
    for count in 1..8 {
        let vectors: Vec<NumericVector> = (0..count)
            .map(|row| {
                v(&(0..row + 1)
                    .map(|i| i as f64 - row as f64 / 2.0)
                    .collect::<Vec<_>>())
            })
            .collect();
        let refs: Vec<&NumericVector> = vectors.iter().collect();
        for maximum in [0.1, 1.0, 10.0] {
            let clipped = clip_global_norm(&refs, maximum, LIMITS).unwrap();
            let clipped_refs: Vec<&NumericVector> = clipped.iter().collect();
            assert!(gradient_l2_norm(&clipped_refs, LIMITS).unwrap() <= maximum * (1.0 + 1e-12));
        }
    }
}
