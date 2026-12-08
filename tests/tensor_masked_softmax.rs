use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{
        masked_softmax::{masked_softmax, masked_softmax_backward},
        TensorLimits,
    },
    value::NumericTensor,
    RunError,
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 1_000_000,
    max_vector_bytes: 1_000_000,
};

fn t(x: &[f64], shape: &[usize]) -> NumericTensor {
    NumericTensor::new(x, shape).unwrap()
}

#[test]
fn masked_columns_do_not_contribute_to_maximum_or_gradients() {
    let x = t(&[0.0, f64::MAX, 0.0, -f64::MAX, f64::MAX, 0.0], &[2, 3]);
    let g = t(&[2.0, f64::MAX, -4.0, 9.0, -f64::MAX, -7.0], &[2, 3]);
    let mask = [true, false, true];
    assert_eq!(
        masked_softmax(&x, &mask, LIMITS).unwrap(),
        t(&[0.5, 0.0, 0.5, 0.0, 0.0, 1.0], &[2, 3])
    );
    let grad = masked_softmax_backward(&x, &mask, &g, LIMITS).unwrap();
    assert_eq!(grad, t(&[1.5, 0.0, -1.5, 0.0, 0.0, 0.0], &[2, 3]));
    for i in [1, 3, 4] {
        assert_eq!(grad.cells()[i].get().to_bits(), 0);
    }
}

#[test]
fn masked_adjoint_recovers_finite_weights_when_raw_difference_overflows() {
    let x = t(&[3.0_f64.ln(), 0.0, 0.0], &[3]);
    let g = t(&[f64::MAX, f64::MAX, -f64::MAX], &[3]);
    let d = masked_softmax_backward(&x, &[true, false, true], &g, LIMITS).unwrap();
    let expected = 0.375 * f64::MAX;
    assert!((d.cells()[0].get() / expected - 1.0).abs() < 2e-15);
    assert_eq!(d.cells()[1].get().to_bits(), 0);
    assert!((d.cells()[2].get() / -expected - 1.0).abs() < 2e-15);
}

#[test]
fn mask_width_shapes_and_buffer_limits_are_checked() {
    let x = t(&[3.0, 1.0, -1.0], &[3]);
    let m = [true, false, true];
    let quota = |steps, bytes| TensorLimits {
        max_steps: steps,
        max_vector_bytes: bytes,
    };
    assert!(masked_softmax(&x, &m, quota(30, 24)).is_ok());
    assert_eq!(
        masked_softmax(&x, &m, quota(29, 24)).unwrap_err().kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        masked_softmax(&x, &m, quota(30, 23)).unwrap_err().kind,
        Kind::VectorBudget
    );
    assert!(masked_softmax_backward(&x, &m, &x, quota(54, 48)).is_ok());
    assert_eq!(
        masked_softmax_backward(&x, &m, &x, quota(53, 48))
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        masked_softmax_backward(&x, &m, &x, quota(54, 47))
            .unwrap_err()
            .kind,
        Kind::VectorBudget
    );
    assert_eq!(
        masked_softmax(&x, &[false; 3], LIMITS).unwrap_err().kind,
        Kind::NumericDomain
    );
    assert_eq!(
        masked_softmax(&x, &[true; 2], LIMITS).unwrap_err().kind,
        Kind::VectorLength
    );
    assert_eq!(
        masked_softmax(&t(&[0.0], &[]), &[true], LIMITS)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    let empty = t(&[], &[0, 3]);
    assert_eq!(
        masked_softmax(&empty, &[false; 3], quota(0, 0)).unwrap(),
        empty
    );
    assert_eq!(
        masked_softmax_backward(&empty, &[false; 3], &empty, quota(0, 0)).unwrap(),
        empty
    );
}

#[test]
fn source_masked_softmax_tape_and_explicit_have_exact_forward_and_backward_contracts() {
    let program = r#"
        bind x:tensor<float,2,3>=[[0.0,100.0,0.0],[0.0,200.0,0.0]];
        bind mask:array<boolean,3>=[array:true,false,true];
        bind g:tensor<float,2,3>=[[2.0,500.0,-4.0],[8.0,600.0,2.0]];
        bind (p,grad)=tensor_vjp(x,tensor_masked_softmax(x,mask),g);
        print(p); print(grad);
        print(grad==tensor_masked_softmax_backward(x,mask,g));
    "#;
    let mut bytes = Vec::new();
    scarp::run(program, &mut bytes).unwrap();
    assert_eq!(bytes,b"tensor<float, 2, 3> [0.5, 0.0, 0.5, 0.5, 0.0, 0.5]\ntensor<float, 2, 3> [1.5, 0.0, -1.5, 1.5, 0.0, -1.5]\ntrue\n");
}

#[test]
fn source_mask_shapes_and_domain_diagnostics_are_precise_and_atomic() {
    let prefix = "bind x:tensor<float,2>=[0.0,1.0];";
    for (call, expected) in [
        ("tensor_masked_softmax(x,[array:true])", Kind::TensorShape),
        ("tensor_masked_softmax(x,[array:0,1])", Kind::TypeMismatch),
        (
            "tensor_value_grad(x,tensor_sum(tensor_masked_softmax(x,[array:true,false])))",
            Kind::AutoDiffExpression,
        ),
    ] {
        let program = format!("{prefix} print({call});");
        assert_eq!(scarp::compile(&program).unwrap_err().kind, expected);
    }
    let program =
        format!("{prefix} print(7); print(tensor_masked_softmax(x,[array:false,false]));");
    let mut bytes = Vec::new();
    let RunError::Diagnostic(error) = scarp::run(&program, &mut bytes).unwrap_err() else {
        panic!("expected domain failure");
    };
    assert_eq!(error.kind, Kind::NumericDomain);
    assert!(bytes.is_empty());
}

#[test]
fn constant_wide_seed_has_exact_zero_gradient_despite_probability_rounding() {
    let x = t(&[0.0, 0.125, 0.75], &[3]);
    let seed = t(&[f64::MAX; 3], &[3]);
    let grad = masked_softmax_backward(&x, &[true; 3], &seed, LIMITS).unwrap();
    assert_eq!(grad, t(&[0.0; 3], &[3]));

    let x = t(&[0.0, f64::MAX, 0.125, 0.75], &[4]);
    let seed = t(&[f64::MAX, -f64::MAX, f64::MAX, f64::MAX], &[4]);
    let grad = masked_softmax_backward(&x, &[true, false, true, true], &seed, LIMITS).unwrap();
    assert_eq!(grad, t(&[0.0; 4], &[4]));
}
