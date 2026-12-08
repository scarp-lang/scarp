use scarp::{diagnostics::DiagnosticKind as Kind, RunError};

fn output(source: &str) -> String {
    let mut bytes = Vec::new();
    scarp::run(source, &mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

#[test]
fn typed_embedding_lookup_and_reverse_copy_rows_and_accumulate_repeats() {
    let actual = output(
        r#"
        bind table:tensor<float,3,2>=[[1.0,2.0],[3.0,4.0],[5.0,6.0]];
        bind indices:array<integer,3>=[array:2,0,2];
        bind upstream:tensor<float,3,2>=[[1.0,2.0],[3.0,4.0],[6.0,8.0]];
        bind rows:tensor<float,3,2>=tensor_embedding_lookup(table,indices);
        bind adj:tensor<float,3,2>=tensor_embedding_lookup_backward(table,indices,upstream);
        bind (value,gradient)=tensor_vjp(table,tensor_embedding_lookup(table,(indices)),upstream);
        print(rows); print(adj);
        print(value==rows); print(gradient==adj);
    "#,
    );
    assert_eq!(
        actual,
        concat!(
            "tensor<float, 3, 2> [5.0, 6.0, 1.0, 2.0, 5.0, 6.0]\n",
            "tensor<float, 3, 2> [3.0, 4.0, 0.0, 0.0, 7.0, 10.0]\n",
            "true\ntrue\n",
        )
    );
}

#[test]
fn embedding_lookup_preserves_nested_row_shapes_zero_extents_and_input_snapshot() {
    let actual = output(
        r#"
        bind table:tensor<float,2,2,1>=[[[1.0],[2.0]],[[3.0],[4.0]]];
        bind first:array<integer,1>=[array:1];
        bind with_none:array<integer,0>=[array:<integer>];
        print(tensor_embedding_lookup(table,first));
        print(tensor_embedding_lookup(table,with_none));
        bind none:tensor<float,0,2,1>=[];
        print(tensor_embedding_lookup_backward(table,with_none,none));
        print(table);
    "#,
    );
    assert_eq!(
        actual,
        concat!(
            "tensor<float, 1, 2, 1> [3.0, 4.0]\n",
            "tensor<float, 0, 2, 1> []\n",
            "tensor<float, 2, 2, 1> [0.0, 0.0, 0.0, 0.0]\n",
            "tensor<float, 2, 2, 1> [1.0, 2.0, 3.0, 4.0]\n",
        )
    );
}

#[test]
fn embedding_validates_shapes_and_rejects_atomic_runtime_bad_indices() {
    let prefix = r#"
        bind table:tensor<float,2,2>=[[1.0,2.0],[3.0,4.0]];
        bind wrong:tensor<float,2,2>=[[1.0,1.0],[1.0,1.0]];
    "#;
    for (call, kind) in [
        (
            "tensor_embedding_lookup(table,[integer:0])",
            Kind::TypeMismatch,
        ),
        (
            "tensor_embedding_lookup(table,[array:0.0])",
            Kind::TypeMismatch,
        ),
        (
            "tensor_embedding_lookup_backward(table,[array:0],wrong)",
            Kind::TensorShape,
        ),
        (
            "tensor_value_grad(table,tensor_sum(tensor_embedding_lookup(table,[array:0])))",
            Kind::AutoDiffExpression,
        ),
    ] {
        let source = format!("{prefix} print({call});");
        assert_eq!(scarp::compile(&source).unwrap_err().kind, kind, "{call}");
    }
    for bad in [-1, 2, 9_223_372_036_854_775_807_i64] {
        let source =
            format!("{prefix} print(7); print(tensor_embedding_lookup(table,[array:{bad}]));");
        let mut bytes = Vec::new();
        let RunError::Diagnostic(error) = scarp::run(&source, &mut bytes).unwrap_err() else {
            panic!("checked bounds must fail");
        };
        assert_eq!(error.kind, Kind::VectorIndex);
        assert!(error.message.contains(&bad.to_string()));
        assert!(bytes.is_empty());
    }
}

#[test]
fn empty_host_embedding_does_not_materialize_an_unused_oversized_row_shape() {
    use scarp::numeric::tensor::{
        embedding::{embedding_lookup, embedding_lookup_backward},
        TensorLimits,
    };
    use scarp::value::{NumericTensor, MAX_VECTOR_LENGTH};
    let length = MAX_VECTOR_LENGTH;
    let shape = [0, length, length];
    let table = NumericTensor::new(&[], &shape).unwrap();
    let limits = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    let empty = embedding_lookup(&table, &[], limits).unwrap();
    assert_eq!(empty.shape(), &shape);
    assert_eq!(
        embedding_lookup_backward(&shape, &[], &empty, limits).unwrap(),
        table
    );
}
