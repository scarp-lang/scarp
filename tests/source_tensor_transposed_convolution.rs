use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{conv_transpose1d, conv_transpose1d_backward, TensorLimits},
    value::NumericTensor,
};
const LIMITS: TensorLimits = TensorLimits {
    max_steps: 1_000_000,
    max_vector_bytes: 1_000_000,
};

#[test]
fn source_tape_transposed_conv_matches_explicit_input_and_kernel_derivatives() {
    let program = r#"
        bind x:tensor<float,2>=[2.0,3.0];
        bind k:tensor<float,2>=[4.0,5.0];
        bind g:tensor<float,3>=[1.0,2.0,3.0];
        bind (p,grads)=tensor_vjp((x,k),tensor_conv_transpose1d(x,k,3,2,1,1,0),g);
        bind (dx,dk)=grads;
        bind explicit:tuple<tensor<float,2>,tensor<float,2>>=
            tensor_conv_transpose1d_backward(x,k,3,2,1,1,0,g);
        print(p); print(dx); print(dk); print(grads==explicit);
    "#;
    let mut output = Vec::new();
    scarp::run(program, &mut output).unwrap();
    assert_eq!(output,b"tensor<float, 3> [10.0, 12.0, 15.0]\ntensor<float, 2> [5.0, 23.0]\ntensor<float, 2> [6.0, 11.0]\ntrue\n");
}

#[test]
fn source_transposed_conv_requires_exact_seed_shape_and_static_geometry() {
    let prefix = "bind a:tensor<float,2>=[2.0,3.0]; bind k:tensor<float,2>=[4.0,5.0]; bind n=3;";
    for call in [
        "tensor_conv_transpose1d_backward(a,k,3,2,1,1,0,a)",
        "tensor_conv_transpose1d_backward(a,k,5,2,1,1,0,a)",
        "tensor_conv_transpose1d_backward(a,k,n,2,1,1,0,a)",
    ] {
        let source = format!("{prefix} print({call});");
        assert_eq!(scarp::compile(&source).unwrap_err().kind, Kind::TensorShape);
    }
}

#[test]
fn host_transposed_conv_gradients_match_centered_differences_with_batch_and_dilation() {
    let size = 6;
    let input = [0.5, -1.5, 2.0, -0.75, 1.25, 3.0];
    let kernel = [1.5, -0.25, 0.5];
    let seed = [
        1.0, 0.25, 1.5, -1.0, 0.0, 0.5, 2.5, 0.75, 1.0, 0.0, -1.25, -2.0,
    ];
    let t = |cells: &[f64]| NumericTensor::new(cells, &[2, 3]).unwrap();
    let k = |cells: &[f64]| NumericTensor::new(cells, &[3]).unwrap();
    let g = NumericTensor::new(&seed, &[2, size]).unwrap();
    let (dx, dk) =
        conv_transpose1d_backward(&t(&input), &k(&kernel), size, 2, 2, 1, 2, &g, LIMITS).unwrap();
    let objective = |x: &[f64], w: &[f64]| {
        conv_transpose1d(&t(x), &k(w), size, 2, 2, 1, 2, LIMITS)
            .unwrap()
            .cells()
            .iter()
            .zip(seed)
            .map(|(a, b)| a.get() * b)
            .sum::<f64>()
    };
    let step = 1e-6;
    for i in 0..input.len() {
        let mut plus = input;
        let mut minus = input;
        plus[i] += step;
        minus[i] -= step;
        assert!(
            (dx.cells()[i].get()
                - (objective(&plus, &kernel) - objective(&minus, &kernel)) / (step * 2.0))
                .abs()
                < 2e-8
        );
    }
    for i in 0..kernel.len() {
        let mut plus = kernel;
        let mut minus = kernel;
        plus[i] += step;
        minus[i] -= step;
        assert!(
            (dk.cells()[i].get()
                - (objective(&input, &plus) - objective(&input, &minus)) / (step * 2.0))
                .abs()
                < 2e-8
        );
    }
}

#[test]
fn host_transposed_conv_checks_seed_before_quota_and_uses_bounded_pair_storage() {
    let x = NumericTensor::new(&[2.0, 3.0], &[2]).unwrap();
    let k = NumericTensor::new(&[4.0, 5.0], &[2]).unwrap();
    let seed = NumericTensor::new(&[1.0, 2.0, 3.0], &[3]).unwrap();
    let limits = |steps, bytes| TensorLimits {
        max_steps: steps,
        max_vector_bytes: bytes,
    };
    let run = |s, l| conv_transpose1d_backward(&x, &k, 3, 2, 1, 1, 0, s, l);
    assert_eq!(run(&x, limits(0, 0)).unwrap_err().kind, Kind::VectorLength);
    assert_eq!(
        run(&seed, limits(55, 32)).unwrap_err().kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        run(&seed, limits(56, 31)).unwrap_err().kind,
        Kind::VectorBudget
    );
    assert!(run(&seed, limits(56, 32)).is_ok());
}
