use scarp::{diagnostics::DiagnosticKind, ExecutionLimits, ExecutionOptions, RunError};

fn output(source: &str) -> String {
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    String::from_utf8(output).unwrap()
}

#[test]
fn attention_primal_and_explicit_gradients_have_precise_source_types() {
    let actual = output(
        r#"
        bind q:tensor<float,1,1>=[[0.0]];
        bind k:tensor<float,2,1>=[[0.0],[0.0]];
        bind v:tensor<float,2,1>=[[2.0],[6.0]];
        bind g:tensor<float,1,1>=[[1.0]];
        bind primal:tensor<float,1,1>=tensor_attention(q,k,v,false);
        bind gradients:tuple<tensor<float,1,1>,tensor<float,2,1>,tensor<float,2,1>> =
            tensor_attention_backward(q,k,v,false,g);
        bind (dq,dk,dv)=gradients;
        print(primal); print(dq); print(dk); print(dv);
        "#,
    );
    assert_eq!(
        actual,
        "tensor<float, 1, 1> [4.0]\ntensor<float, 1, 1> [0.0]\n\
         tensor<float, 2, 1> [0.0, 0.0]\ntensor<float, 2, 1> [0.5, 0.5]\n"
    );
}

#[test]
fn causal_configuration_can_be_selected_inside_typed_functions() {
    let actual = output(
        r#"
        pure funcra read_scores(mask:boolean)->tensor<float,2,1> {
            bind q:tensor<float,2,1>=[[0.0],[0.0]];
            bind v:tensor<float,2,1>=[[2.0],[6.0]];
            return tensor_attention(q,q,v,mask);
        }
        print(read_scores(false)); print(read_scores(true));
        "#,
    );
    assert_eq!(
        actual,
        "tensor<float, 2, 1> [4.0, 4.0]\ntensor<float, 2, 1> [2.0, 4.0]\n"
    );
}

#[test]
fn source_geometry_and_mask_errors_are_detected_at_the_right_layer() {
    let source = r#"
        bind q:tensor<float,1,1>=[[0.0]];
        bind k:tensor<float,2,1>=[[0.0],[0.0]];
        bind v:tensor<float,2,2>=[[2.0,3.0],[6.0,7.0]];
        bind g:tensor<float,1,1>=[[1.0]];
        bind a:tensor<float,1>=[1.0];
    "#;
    for (expression, kind) in [
        ("tensor_attention(a,k,v,false)", DiagnosticKind::TensorShape),
        ("tensor_attention(q,v,v,false)", DiagnosticKind::TensorShape),
        ("tensor_attention(q,k,q,false)", DiagnosticKind::TensorShape),
        ("tensor_attention(q,k,v,0)", DiagnosticKind::TypeMismatch),
        ("tensor_attention(q,k,v)", DiagnosticKind::CallArguments),
        (
            "tensor_attention_backward(q,k,v,false,g)",
            DiagnosticKind::TensorShape,
        ),
    ] {
        let program = format!("{source} print({expression});");
        let error = scarp::compile(&program).unwrap_err();
        assert_eq!(error.kind, kind, "{expression}: {error:?}");
        assert!(error.span.start >= source.len());
    }
    let program = format!("{source} print(7); print(tensor_attention(q,k,v,true));");
    let mut bytes = Vec::new();
    let RunError::Diagnostic(error) = scarp::run(&program, &mut bytes).unwrap_err() else {
        panic!("expected causal geometry diagnostic");
    };
    assert!(error.message.contains("equal query and key row counts"));
    assert!(bytes.is_empty());
}

#[test]
fn attention_source_quota_failure_does_not_publish_queued_output() {
    let program = r#"
        bind q:tensor<float,1,1>=[[0.0]];
        bind k:tensor<float,2,1>=[[0.0],[0.0]];
        bind v:tensor<float,2,1>=[[2.0],[6.0]];
        print(7);
        print(tensor_attention(q,k,v,false));
    "#;
    assert!(output(program).starts_with("7\n"));
    let limits = ExecutionLimits {
        max_steps: 24,
        ..ExecutionLimits::default()
    };
    let options = ExecutionOptions {
        limits,
        ..ExecutionOptions::default()
    };
    let mut bytes = Vec::new();
    let RunError::Diagnostic(error) =
        scarp::run_with_options(program, &mut bytes, options).unwrap_err()
    else {
        panic!("expected execution quota diagnostic");
    };
    assert_eq!(error.kind, DiagnosticKind::ExecutionLimit);
    assert!(bytes.is_empty());
}

#[test]
fn attention_tape_vjp_matches_three_explicit_gradients() {
    let actual = output(
        r#"
        bind q:tensor<float,2,2>=[[0.75,-0.50],[1.50,0.25]];
        bind k:tensor<float,2,2>=[[-0.75,1.00],[1.25,0.50]];
        bind v:tensor<float,2,1>=[[3.0],[-2.0]];
        bind g:tensor<float,2,1>=[[2.0],[0.5]];
        bind mask=true;
        bind (actual,gradients)=tensor_vjp((q,k,v),tensor_attention(q,k,v,mask),g);
        print(actual==tensor_attention(q,k,v,mask));
        print(gradients==tensor_attention_backward(q,k,v,mask,g));
        "#,
    );
    assert_eq!(actual, "true\ntrue\n");
}

#[test]
fn attention_tape_accumulates_when_one_binding_occupies_three_roles() {
    let actual = output(
        r#"
        bind a:tensor<float,2,2>=[[0.25,-0.50],[1.0,0.25]];
        bind g:tensor<float,2,2>=[[1.0,1.0],[1.0,1.0]];
        bind (p,da)=tensor_value_grad(a,tensor_sum(tensor_attention(a,a,a,(false))));
        bind (dq,dk,dv)=tensor_attention_backward(a,a,a,false,g);
        print(p==tensor_sum(tensor_attention(a,a,a,false)));
        print(da==(dq+dk)+dv);
        "#,
    );
    assert_eq!(actual, "true\ntrue\n");
}

#[test]
fn attention_tape_refuses_arbitrary_boolean_evaluation_at_the_mask_span() {
    let source = r#"
        bind a:tensor<float,1,1>=[[0.25]];
        print(tensor_value_grad(a,tensor_sum(tensor_attention(a,a,a,1<2))));
    "#;
    let error = scarp::compile(source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::AutoDiffExpression);
    assert_eq!(&source[error.span.start..error.span.end], "1<2");
}

#[test]
fn batched_attention_has_typed_primal_and_graph_adjoint_outputs() {
    let actual = output(
        r#"
        bind q:tensor<float,2,2,1>=[[[0.0],[0.0]],[[0.0],[0.0]]];
        bind v:tensor<float,2,2,1>=[[[1.0],[3.0]],[[5.0],[9.0]]];
        bind g:tensor<float,2,2,1>=[[[1.0],[1.0]],[[1.0],[1.0]]];
        bind (p,dv)=tensor_vjp(v,tensor_attention(q,q,v,true),g);
        print(p); print(dv);
    "#,
    );
    assert_eq!(actual, "tensor<float, 2, 2, 1> [1.0, 2.0, 5.0, 7.0]\ntensor<float, 2, 2, 1> [1.5, 0.5, 1.5, 0.5]\n");
}

#[test]
fn source_rejects_a_seed_with_the_wrong_batch_count() {
    let program = r#"
        bind q:tensor<float,2,1,1>=[[[0.0]],[[0.0]]];
        bind g:tensor<float,1,1,1>=[[[1.0]]];
        print(tensor_attention_backward(q,q,q,false,g));
    "#;
    let error = scarp::compile(program).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::TensorShape);
    assert!(error.message.contains("[2, 1, 1]"));
}

#[test]
fn selecting_only_values_skips_unrepresentable_score_gradients() {
    let prefix = r#"
        bind huge:float=1.7976931348623157e308;
        bind q:tensor<float,1,1>=[[0.0]];
        bind k:tensor<float,2,1>=[[0.0],[0.0]];
        bind v:tensor<float,2,1>=[[huge],[huge]];
        bind g:tensor<float,1,1>=[[huge]];
    "#;
    let only_values = format!(
        "{prefix}
        bind (p,dv)=tensor_vjp(v,tensor_attention(q,k,v,false),g);
        print(p[0][0]==huge); print(dv[0][0]==huge*0.5); print(dv[1][0]==huge*0.5);
    "
    );
    assert_eq!(output(&only_values), "true\ntrue\ntrue\n");
    let all = format!("{prefix} print(7); print(tensor_attention_backward(q,k,v,false,g));");
    let mut bytes = Vec::new();
    let RunError::Diagnostic(err) = scarp::run(&all, &mut bytes).unwrap_err() else {
        panic!("explicit all-gradient operation should retain numeric failure");
    };
    assert_eq!(err.kind, DiagnosticKind::NonFiniteNumber);
    assert!(bytes.is_empty());
}

#[test]
fn selecting_only_queries_or_keys_skips_unrepresentable_value_accumulation() {
    let prefix = r#"
        bind huge:float=1.7976931348623157e308;
        bind q:tensor<float,2,1>=[[1.0],[2.0]];
        bind k:tensor<float,1,1>=[[3.0]];
        bind v:tensor<float,1,1>=[[0.0]];
        bind g:tensor<float,2,1>=[[huge],[huge]];
    "#;
    let program = format!(
        "{prefix}
        bind (p,dq)=tensor_vjp(q,tensor_attention(q,k,v,false),g);
        bind (other,dk)=tensor_vjp(k,tensor_attention(q,k,v,false),g);
        print(p==other);
        print(dq[0][0]==0.0); print(dq[1][0]==0.0); print(dk[0][0]==0.0);
    "
    );
    assert_eq!(output(&program), "true\ntrue\ntrue\ntrue\n");
    let all = format!("{prefix} print(7); print(tensor_attention_backward(q,k,v,false,g));");
    let mut bytes = Vec::new();
    let RunError::Diagnostic(err) = scarp::run(&all, &mut bytes).unwrap_err() else {
        panic!("explicit all-gradient operation should retain numeric failure");
    };
    assert_eq!(err.kind, DiagnosticKind::NonFiniteNumber);
    assert!(bytes.is_empty());
}
