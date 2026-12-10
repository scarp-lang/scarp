use scarp::{diagnostics::DiagnosticKind as Kind, RunError};

fn output(source: &str) -> String {
    let mut bytes = Vec::new();
    scarp::run(source, &mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

#[test]
fn source_segment_reductions_keep_stable_assignments_empty_rows_and_tape_parity() {
    let actual = output(
        r#"
        bind a:tensor<float,4,2>=[[1.0,3.0],[8.0,5.0],[2.0,1.0],[8.0,4.0]];
        bind ids=[array:1,0,1,0];
        bind seed:tensor<float,3,2>=[[2.0,4.0],[1.0,3.0],[7.0,7.0]];
        bind sum:tensor<float,3,2>=tensor_segment_sum(a,ids,3);
        bind (mean,dm)=tensor_vjp(a,tensor_segment_mean(a,ids,3),seed);
        bind seed2:tensor<float,2,2>=[[2.0,4.0],[1.0,3.0]];
        bind (top,dt)=tensor_vjp(a,tensor_segment_max(a,ids,2),seed2);
        print(sum); print(mean); print(top); print(dt);
        print(dm==tensor_segment_mean_backward(a,ids,3,seed));
        print(dt==tensor_segment_max_backward(a,ids,2,seed2));
    "#,
    );
    assert_eq!(
        actual,
        concat!(
            "tensor<float, 3, 2> [16.0, 9.0, 3.0, 4.0, 0.0, 0.0]\n",
            "tensor<float, 3, 2> [8.0, 4.5, 1.5, 2.0, 0.0, 0.0]\n",
            "tensor<float, 2, 2> [8.0, 5.0, 2.0, 3.0]\n",
            "tensor<float, 4, 2> [0.0, 3.0, 2.0, 4.0, 1.0, 0.0, 0.0, 0.0]\n",
            "true\ntrue\n",
        )
    );
}

#[test]
fn segment_source_rejects_wrong_id_types_or_static_output_dimensions() {
    let base = "bind x:tensor<float,2,1>=[[2.0],[3.0]]; bind count=2;";
    for (call, kind) in [
        ("tensor_segment_sum(x,[array:0],2)", Kind::TensorShape),
        ("tensor_segment_sum(x,[integer:0,1],2)", Kind::TypeMismatch),
        (
            "tensor_segment_sum(x,[array:0.0,1.0],2)",
            Kind::TypeMismatch,
        ),
        ("tensor_segment_sum(x,[array:0,1],count)", Kind::TensorShape),
        (
            "tensor_segment_mean_backward(x,[array:0,1],3,x)",
            Kind::TensorShape,
        ),
    ] {
        let source = format!("{base} print({call});");
        assert_eq!(scarp::compile(&source).unwrap_err().kind, kind);
    }
}

#[test]
fn invalid_runtime_segments_fail_atomically_without_partial_rows() {
    let base = "bind x:tensor<float,2,1>=[[2.0],[3.0]]; print(7);";
    for (call, kind, detail) in [
        (
            "tensor_segment_sum(x,[array:-1,1],2)",
            Kind::VectorIndex,
            "-1",
        ),
        (
            "tensor_segment_mean(x,[array:0,9223372036854775807],2)",
            Kind::VectorIndex,
            "9223372036854775807",
        ),
        (
            "tensor_segment_max(x,[array:0,0],2)",
            Kind::NumericDomain,
            "every output segment",
        ),
    ] {
        let program = format!("{base} print({call});");
        let mut bytes = Vec::new();
        let RunError::Diagnostic(error) = scarp::run(&program, &mut bytes).unwrap_err() else {
            panic!("expected segment error");
        };
        assert_eq!(error.kind, kind);
        assert!(error.message.contains(detail));
        assert!(bytes.is_empty());
    }
}
