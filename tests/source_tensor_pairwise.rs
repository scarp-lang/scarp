use scarp::{diagnostics::DiagnosticKind as Kind, RunError};

fn output(source: &str) -> String {
    let mut bytes = Vec::new();
    scarp::run(source, &mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

#[test]
fn source_pairwise_forward_and_two_sided_adjoint_shapes_are_exact() {
    let actual = output(
        r#"
        bind a:tensor<float,2,2>=[[0.0,0.0],[3.0,4.0]];
        bind b:tensor<float,1,2>=[[0.0,4.0]];
        bind g:tensor<float,2,1>=[[1.0],[2.0]];
        bind squared:tensor<float,2,1>=tensor_pairwise_sq_l2(a,b);
        bind norms:tensor<float,2,1>=tensor_pairwise_l2(a,b);
        bind gradients:tuple<tensor<float,2,2>,tensor<float,1,2>>=tensor_pairwise_sq_l2_backward(a,b,g);
        bind (da,db)=gradients;
        print(squared); print(norms); print(da); print(db);
    "#,
    );
    assert_eq!(
        actual,
        concat!(
            "tensor<float, 2, 1> [16.0, 9.0]\n",
            "tensor<float, 2, 1> [4.0, 3.0]\n",
            "tensor<float, 2, 2> [0.0, -8.0, 12.0, 0.0]\n",
            "tensor<float, 1, 2> [-12.0, 8.0]\n",
        )
    );
}

#[test]
fn source_pairwise_graph_reuses_exact_explicit_cosine_and_distance_kernels() {
    let actual = output(
        r#"
        bind a:tensor<float,2,2>=[[2.0,0.0],[0.0,2.0]];
        bind b:tensor<float,1,2>=[[0.0,3.0]];
        bind g:tensor<float,2,1>=[[2.0],[-3.0]];
        bind (cos,dc)=tensor_vjp((a,b),tensor_pairwise_cosine(a,b),g);
        bind (dist,dl)=tensor_vjp((a,b),tensor_pairwise_l2(a,b),g);
        print(cos); print(dc==tensor_pairwise_cosine_backward(a,b,g));
        print(dist==tensor_pairwise_l2(a,b));
        print(dl==tensor_pairwise_l2_backward(a,b,g));
    "#,
    );
    assert_eq!(actual, "tensor<float, 2, 1> [0.0, 1.0]\ntrue\ntrue\ntrue\n");
}

#[test]
fn pairwise_tape_accumulates_left_and_right_roles_for_same_tensor() {
    let text = output(
        r#"
        bind a:tensor<float,2,1>=[[1.0],[3.0]];
        bind seed:tensor<float,2,2>=[[1.0,1.0],[1.0,1.0]];
        bind (value,gradient)=tensor_value_grad(a,tensor_sum(tensor_pairwise_sq_l2(a,a)));
        bind (dl,dr)=tensor_pairwise_sq_l2_backward(a,a,seed);
        print(value); print(gradient); print(gradient==dl+dr);
    "#,
    );
    assert_eq!(text, "8.0\ntensor<float, 2, 1> [-8.0, 8.0]\ntrue\n");
}

#[test]
fn pairwise_rejects_shapes_or_preserves_empty_dimensions_and_atomic_domain() {
    let prefix = r#"
        bind a:tensor<float,1,2>=[[0.0,0.0]];
        bind b:tensor<float,2,2>=[[1.0,2.0],[3.0,4.0]];
        bind too_small:tensor<float,1,1>=[[1.0]];
        bind rank_one:tensor<float,2>=[1.0,2.0];
    "#;
    for (call, kind) in [
        ("tensor_pairwise_l2(a,rank_one)", Kind::TensorShape),
        ("tensor_pairwise_l2(a,too_small)", Kind::TensorShape),
        (
            "tensor_pairwise_l2_backward(a,b,too_small)",
            Kind::TensorShape,
        ),
        ("tensor_pairwise_l2(a)", Kind::CallArguments),
    ] {
        let program = format!("{prefix} print({call});");
        assert_eq!(scarp::compile(&program).unwrap_err().kind, kind);
    }
    let program = format!("{prefix} print(99); print(tensor_pairwise_cosine(a,b));");
    let mut bytes = Vec::new();
    let RunError::Diagnostic(error) = scarp::run(&program, &mut bytes).unwrap_err() else {
        panic!("cosine has no direction for a zero vector");
    };
    assert_eq!(error.kind, Kind::NumericDomain);
    assert!(bytes.is_empty());
    assert_eq!(
        output(&format!(
            "{prefix} bind empty:tensor<float,0,2>=[]; print(tensor_pairwise_l2(empty,b));"
        )),
        "tensor<float, 0, 2> []\n"
    );
}

#[test]
fn host_pairwise_rejects_an_oversized_inferred_matrix_before_work_or_allocation() {
    use scarp::numeric::tensor::{
        pairwise::{pairwise, PairwiseMetric},
        TensorLimits,
    };
    use scarp::value::NumericTensor;
    let t = NumericTensor::new(&[], &[257, 0]).unwrap();
    let error = pairwise(
        PairwiseMetric::SquaredEuclidean,
        &t,
        &t,
        TensorLimits {
            max_steps: 0,
            max_vector_bytes: 0,
        },
    )
    .unwrap_err();
    assert_eq!(error.kind, Kind::VectorLength);
    assert!(error.message.contains("output exceeds tensor bounds"));
}
