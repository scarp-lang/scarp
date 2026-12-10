use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{
        resample::{resize_bilinear_backward, resize_linear_backward},
        TensorLimits,
    },
    value::{NumericTensor, MAX_VECTOR_LENGTH},
};

fn output(source: &str) -> String {
    let mut bytes = Vec::new();
    scarp::run(source, &mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

#[test]
fn source_linear_resize_uses_a_typed_coordinate_flag_and_exact_adjoint() {
    let actual = output(
        r#"
        bind input:tensor<float,2>=[2.0,4.0];
        bind seed:tensor<float,3>=[1.0,2.0,3.0];
        bind align=true;
        bind (resized,gradient)=tensor_vjp(input,tensor_resize_linear(input,3,align),seed);
        print(resized); print(gradient);
        print(gradient==tensor_resize_linear_backward(input,3,align,seed));
        print(tensor_resize_linear(input,0,false));
    "#,
    );
    assert_eq!(actual,"tensor<float, 3> [2.0, 3.0, 4.0]\ntensor<float, 2> [2.0, 4.0]\ntrue\ntensor<float, 0> []\n");
}

#[test]
fn source_bilinear_resize_keeps_geometry_and_explicit_gradient_parity() {
    let actual = output(
        r#"
        bind x:tensor<float,2,2>=[[1.0,2.0],[3.0,4.0]];
        bind g:tensor<float,3,3>=[[1.0,1.0,1.0],[1.0,1.0,1.0],[1.0,1.0,1.0]];
        bind (p,dx)=tensor_vjp(x,tensor_resize_bilinear(x,3,3,true),g);
        print(p);print(dx);
        print(dx==tensor_resize_bilinear_backward(x,3,3,true,g));
    "#,
    );
    assert_eq!(actual,"tensor<float, 3, 3> [1.0, 1.5, 2.0, 2.0, 2.5, 3.0, 3.0, 3.5, 4.0]\ntensor<float, 2, 2> [2.25, 2.25, 2.25, 2.25]\ntrue\n");
}

#[test]
fn reshape_dimensions_and_seed_are_exact_and_boolean_graph_configuration_is_bounded() {
    let prefix = "bind x:tensor<float,2>=[2.0,4.0]; bind n=3;";
    for (call, kind) in [
        ("tensor_resize_linear(x,n,true)", Kind::TensorShape),
        ("tensor_resize_linear(x,3,0)", Kind::TypeMismatch),
        ("tensor_resize_bilinear(x,3,3,true)", Kind::TensorShape),
        (
            "tensor_resize_linear_backward(x,3,true,x)",
            Kind::TensorShape,
        ),
        (
            "tensor_vjp(x,tensor_resize_linear(x,2,1<2),x)",
            Kind::AutoDiffExpression,
        ),
    ] {
        let program = format!("{prefix} print({call});");
        assert_eq!(scarp::compile(&program).unwrap_err().kind, kind, "{call}");
    }
}

#[test]
fn empty_upstream_can_produce_zero_extents_without_traversing_inactive_planes() {
    let n = MAX_VECTOR_LENGTH;
    let old_linear = [n, n, 0];
    let old_bilinear = [n, n, 0, 2];
    let budget = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    let g = NumericTensor::new(&[], &[n, n, 0]).unwrap();
    assert_eq!(
        resize_linear_backward(&old_linear, 0, false, &g, budget)
            .unwrap()
            .shape(),
        &old_linear
    );
    let g = NumericTensor::new(&[], &[n, n, 4, 0]).unwrap();
    assert_eq!(
        resize_bilinear_backward(&old_bilinear, 4, 0, false, &g, budget)
            .unwrap()
            .shape(),
        &old_bilinear
    );

    let g = NumericTensor::new(&[], &[4, 0]).unwrap();
    assert_eq!(
        resize_bilinear_backward(&[0, 2], 4, 0, false, &g, budget)
            .unwrap()
            .shape(),
        &[0, 2]
    );
    let exact = TensorLimits {
        max_steps: 4,
        max_vector_bytes: 32,
    };
    assert_eq!(
        resize_bilinear_backward(&[2, 2], 4, 0, false, &g, exact).unwrap(),
        NumericTensor::new(&[0.0; 4], &[2, 2]).unwrap()
    );
    assert_eq!(
        resize_bilinear_backward(
            &[2, 2],
            4,
            0,
            false,
            &g,
            TensorLimits {
                max_steps: 3,
                ..exact
            }
        )
        .unwrap_err()
        .kind,
        Kind::ExecutionLimit
    );
}
