use scarp::{diagnostics::DiagnosticKind as Kind, RunError};

fn output(source: &str) -> String {
    let mut bytes = Vec::new();
    scarp::run(source, &mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

#[test]
fn source_classification_tensors_have_precise_forward_and_backward_shapes() {
    let actual = output(
        r#"
        bind x:tensor<float,2,2>=[[0.0,0.0],[0.0,0.0]];
        bind labels=[integer:0,1];
        bind g:tensor<float,2>=[2.0,4.0];
        bind loss:tensor<float,2>=tensor_softmax_cross_entropy(x,labels,0.0);
        bind dx:tensor<float,2,2>=tensor_softmax_cross_entropy_backward(x,labels,0.0,g);
        print(loss[0]==loss[1]); print(dx);
        print(tensor_softmax_cross_entropy_backward(x,labels,0.25,g));
    "#,
    );
    assert_eq!(actual, "true\ntensor<float, 2, 2> [-1.0, 1.0, 2.0, -2.0]\ntensor<float, 2, 2> [-0.75, 0.75, 1.5, -1.5]\n");
}

#[test]
fn source_classifier_validates_runtime_integer_labels_before_output() {
    let prefix = r#"
        bind x:tensor<float,2,2>=[[0.0,0.0],[0.0,0.0]];
        bind g:tensor<float,2>=[1.0,1.0];
        print(7);
    "#;
    for (label, smoothing, kind, fragment) in [
        ("-1,0", "0.0", Kind::VectorIndex, "target -1"),
        (
            "9223372036854775807,0",
            "0.0",
            Kind::VectorIndex,
            "9223372036854775807",
        ),
        ("0,2", "0.0", Kind::VectorIndex, "target 2"),
        ("0", "0.0", Kind::VectorLength, "match the logits batch"),
        ("0,1", "1.0", Kind::NumericDomain, "label smoothing"),
    ] {
        for backward in [false, true] {
            let (suffix, tail) = if backward {
                ("_backward", ",g")
            } else {
                ("", "")
            };
            let call = format!(
                "tensor_softmax_cross_entropy{suffix}(x,[integer:{label}],{smoothing}{tail})"
            );
            let source = format!("{prefix} print({call});");
            let mut bytes = Vec::new();
            let RunError::Diagnostic(error) = scarp::run(&source, &mut bytes).unwrap_err() else {
                panic!("expected checked diagnostic");
            };
            assert_eq!(error.kind, kind);
            assert!(error.message.contains(fragment), "{error:?}");
            assert_eq!(&source[error.span.start..error.span.end], call);
            assert!(bytes.is_empty());
        }
    }
}

#[test]
fn classifier_rejects_wrong_label_types_or_upstream_shapes_at_compile_time() {
    let prefix = r#"
        bind x:tensor<float,2,2>=[[0.0,0.0],[0.0,0.0]];
        bind g:tensor<float,1>=[1.0];
    "#;
    for (call, kind) in [
        (
            "tensor_softmax_cross_entropy(g,[integer:0],0.0)",
            Kind::TensorShape,
        ),
        (
            "tensor_softmax_cross_entropy(x,[array:0,1],0.0)",
            Kind::TypeMismatch,
        ),
        (
            "tensor_softmax_cross_entropy(x,[integer:0,1],0)",
            Kind::TypeMismatch,
        ),
        (
            "tensor_softmax_cross_entropy_backward(x,[integer:0,1],0.0,g)",
            Kind::TensorShape,
        ),
    ] {
        let program = format!("{prefix} print({call});");
        let error = scarp::compile(&program).unwrap_err();
        assert_eq!(error.kind, kind, "{call}: {error:?}");
        assert!(error.span.start >= prefix.len());
    }
}

#[test]
fn empty_classification_batches_and_extreme_calibrated_logits_are_finite() {
    let actual = output(
        r#"
        bind empty:tensor<float,0,3>=[];
        bind none:tensor<float,0>=[];
        print(tensor_softmax_cross_entropy(empty,[integer:],0.0));
        print(tensor_softmax_cross_entropy_backward(empty,[integer:],0.0,none));
        bind x:tensor<float,1,2>=[[0.0,-40.0]];
        bind g:tensor<float,1>=[1.0];
        bind grad=tensor_softmax_cross_entropy_backward(x,[integer:0],0.0,g);
        print(tensor_softmax_cross_entropy(x,[integer:0],0.0)[0]>0.0);
        print(grad[0][0]<0.0); print(grad[0][0]+grad[0][1]==0.0);
    "#,
    );
    assert_eq!(
        actual,
        "tensor<float, 0> []\ntensor<float, 0, 3> []\ntrue\ntrue\ntrue\n"
    );
}

#[test]
fn classification_vjp_and_sum_loss_match_explicit_source_kernels() {
    let text = output(
        r#"
        bind x:tensor<float,2,2>=[[1.25,-1.0],[2.0,0.25]];
        bind labels=[integer:0,1];
        bind rate=0.125;
        bind seed:tensor<float,2>=[0.5,-2.0];
        bind ones:tensor<float,2>=[1.0,1.0];
        bind (p,dx)=tensor_vjp(x,tensor_softmax_cross_entropy(x,labels,rate),seed);
        print(p==tensor_softmax_cross_entropy(x,labels,rate));
        print(dx==tensor_softmax_cross_entropy_backward(x,labels,rate,seed));
        bind (loss,grad)=tensor_value_grad(x,tensor_sum(tensor_softmax_cross_entropy(x,labels,-(0.0))));
        print(loss==tensor_sum(tensor_softmax_cross_entropy(x,labels,0.0)));
        print(grad==tensor_softmax_cross_entropy_backward(x,labels,0.0,ones));
    "#,
    );
    assert_eq!(text, "true\ntrue\ntrue\ntrue\n");
}

#[test]
fn classification_graph_reports_configuration_that_would_require_evaluation() {
    let prefix = r#"
        bind x:tensor<float,1,2>=[[2.0,3.0]];
        bind labels=[integer:0];
    "#;
    for (config, highlight) in [
        ("[integer:0],0.0", "[integer:0]"),
        ("labels,0.0+0.1", "0.0+0.1"),
    ] {
        let source=format!("{prefix} print(tensor_value_grad(x,tensor_sum(tensor_softmax_cross_entropy(x,{config}))));");
        let error = scarp::compile(&source).unwrap_err();
        assert_eq!(error.kind, Kind::AutoDiffExpression);
        assert_eq!(&source[error.span.start..error.span.end], highlight);
    }
}
