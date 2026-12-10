use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{classification::class_topk, TensorLimits},
    value::NumericTensor,
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 10_000_000,
    max_vector_bytes: 4_000_000,
};

#[test]
fn ranking_matches_independent_stable_full_row_sort() {
    for rows in 1..=6 {
        for classes in 1..=23 {
            let input: Vec<_> = (0..rows * classes)
                .map(|i| match (i * 19 + i / 3) % 13 {
                    0 => -0.0,
                    1 => 0.0,
                    2 => f64::MAX,
                    3 => -f64::MAX,
                    other => other as f64 - 8.0,
                })
                .collect();
            let logits = NumericTensor::new(&input, &[rows, classes]).unwrap();
            for count in 0..=classes {
                let (indices, scores) = class_topk(&logits, count, LIMITS).unwrap();
                assert_eq!(scores.shape(), &[rows, count]);
                let mut expected_indices = Vec::new();
                let mut expected_bits = Vec::new();
                for row in input.chunks_exact(classes) {
                    let mut expected: Vec<_> = row.iter().copied().enumerate().collect();
                    // Stable sort deliberately has no index tie comparator.
                    expected.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                    for (class, value) in expected.into_iter().take(count) {
                        expected_indices.push(class as i64);
                        expected_bits.push(value.to_bits());
                    }
                }
                assert_eq!(indices.as_slice(), expected_indices);
                assert_eq!(
                    scores
                        .cells()
                        .iter()
                        .map(|x| x.get().to_bits())
                        .collect::<Vec<_>>(),
                    expected_bits
                );
            }
        }
    }
}

#[test]
fn ranking_respects_exact_work_output_and_reused_scratch_limits() {
    let logits = NumericTensor::new(&[1.0, 3.0, 2.0, 4.0, 0.0, 1.0, 2.0, 3.0], &[2, 4]).unwrap();
    let limits = |steps, bytes| TensorLimits {
        max_steps: steps,
        max_vector_bytes: bytes,
    };
    let (indices, scores) = class_topk(&logits, 2, limits(24, 80)).unwrap();
    assert_eq!(indices.as_slice(), [3, 1, 3, 2]);
    assert_eq!(
        scores,
        NumericTensor::new(&[4.0, 3.0, 3.0, 2.0], &[2, 2]).unwrap()
    );
    assert_eq!(
        class_topk(&logits, 2, limits(23, 80)).unwrap_err().kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        class_topk(&logits, 2, limits(24, 79)).unwrap_err().kind,
        Kind::VectorBudget
    );
    let (indices, scores) = class_topk(&logits, 0, limits(0, 0)).unwrap();
    assert!(indices.is_empty());
    assert_eq!(scores.shape(), &[2, 0]);
    let potential = NumericTensor::new(&[], &[0, 65_536]).unwrap();
    let (indices, scores) = class_topk(&potential, 65_536, limits(0, 0)).unwrap();
    assert!(indices.is_empty());
    assert_eq!(scores.shape(), &[0, 65_536]);
    let empty_classes = NumericTensor::new(&[], &[2, 0]).unwrap();
    assert!(class_topk(&empty_classes, 0, limits(0, 0)).is_ok());
    assert_eq!(
        class_topk(&empty_classes, 1, limits(0, 0))
            .unwrap_err()
            .kind,
        Kind::VectorIndex
    );
}

#[test]
fn source_classifier_ranking_returns_row_major_indices_and_typed_scores() {
    let mut bytes = Vec::new();
    scarp::run(
        r#"
        bind logits:tensor<float,2,4>=[[1.0,4.0,4.0,0.0],[0.0,1.0,-0.0,1.0]];
        bind out:tuple<integers,tensor<float,2,3>>=tensor_class_topk(logits,3);
        bind (ids,scores)=out;
        print(ids);print(scores);
        bind (none,no_scores)=tensor_class_topk(logits,0);
        print(none); print(no_scores);
    "#,
        &mut bytes,
    )
    .unwrap();
    assert_eq!(bytes,b"[integer: 1, 2, 0, 1, 3, 0]\ntensor<float, 2, 3> [4.0, 4.0, 1.0, 1.0, 1.0, 0.0]\n[integer:]\ntensor<float, 2, 0> []\n");
}

#[test]
fn source_rank_count_is_checked_as_static_shape_geometry() {
    let prefix = "bind x:tensor<float,1,2>=[[0.0,1.0]]; bind k=1;";
    for call in [
        "tensor_class_topk(x,3)",
        "tensor_class_topk(x,-1)",
        "tensor_class_topk(x,k)",
    ] {
        let program = format!("{prefix} print({call});");
        assert_eq!(
            scarp::compile(&program).unwrap_err().kind,
            Kind::TensorShape
        );
    }
}
