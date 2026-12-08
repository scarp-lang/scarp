use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionLimits, ExecutionOptions, RunError};

fn output(source: &str) -> String {
    let mut bytes = Vec::new();
    scarp::run(source, &mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

#[test]
fn source_linear_builtins_preserve_vector_matrix_and_scalar_shapes() {
    let actual = output(
        r#"
        bind a: tensor<float,2,2> = [[2.0,0.0],[0.0,4.0]];
        bind b: tensor<float,2> = [4.0,8.0];
        bind c: tensor<float,2,2> = [[4.0,6.0],[8.0,12.0]];
        bind y: tensor<float,2> = tensor_solve(a,b);
        bind z: tensor<float,2,2> = tensor_solve(a,c);
        print(y); print(z); print(tensor_inverse(a)); print(tensor_determinant(a));
        "#,
    );
    assert_eq!(
        actual,
        concat!(
            "tensor<float, 2> [2.0, 2.0]\n",
            "tensor<float, 2, 2> [2.0, 3.0, 2.0, 3.0]\n",
            "tensor<float, 2, 2> [0.5, 0.0, 0.0, 0.25]\n",
            "8.0\n",
        )
    );
}

#[test]
fn source_solve_adjoint_has_exact_input_shapes() {
    let actual = output(
        r#"
        bind a: tensor<float,2,2> = [[2.0,0.0],[0.0,4.0]];
        bind rhs: tensor<float,2> = [4.0,8.0];
        bind g: tensor<float,2> = [2.0,8.0];
        bind (matrix_grad,rhs_grad) = tensor_solve_backward(a,rhs,g);
        print(matrix_grad); print(rhs_grad);
        "#,
    );
    assert_eq!(
        actual,
        concat!(
            "tensor<float, 2, 2> [-2.0, -2.0, -4.0, -4.0]\n",
            "tensor<float, 2> [1.0, 2.0]\n",
        )
    );
}

#[test]
fn source_linear_shapes_and_arity_are_rejected_statically() {
    let prefix = r#"
        bind a:tensor<float,2,2>=[[1.0,0.0],[0.0,1.0]];
        bind b:tensor<float,2>=[1.0,2.0];
        bind wrong:tensor<float,3>=[1.0,2.0,3.0];
        bind rect:tensor<float,2,1>=[[1.0],[2.0]];
    "#;
    for (expression, kind) in [
        ("tensor_solve(a,wrong)", Kind::TensorShape),
        ("tensor_solve(a,b,b)", Kind::CallArguments),
        ("tensor_solve_backward(a,b,rect)", Kind::TensorShape),
        ("tensor_inverse(rect)", Kind::TensorShape),
        ("tensor_determinant(b)", Kind::TensorShape),
        ("tensor_determinant(a,b)", Kind::CallArguments),
    ] {
        let source = format!("{prefix} print({expression});");
        let error = scarp::compile(&source).unwrap_err();
        assert_eq!(error.kind, kind, "{expression}: {error:?}");
        assert!(error.span.start >= prefix.len(), "{error:?}");
    }
}

#[test]
fn source_solve_reports_singular_failures_atomically_and_shares_work_quota() {
    let source = r#"
        bind a:tensor<float,2,2>=[[1.0,2.0],[2.0,4.0]];
        bind b:tensor<float,2>=[1.0,2.0];
        print(17);
        print(tensor_solve(a,b));
    "#;
    let mut bytes = Vec::new();
    let RunError::Diagnostic(error) = scarp::run(source, &mut bytes).unwrap_err() else {
        panic!("expected singularity diagnostic");
    };
    assert_eq!(error.kind, Kind::NumericDomain);
    assert!(error.message.contains("singular"));
    assert!(bytes.is_empty());
    let capped = ExecutionOptions {
        limits: ExecutionLimits {
            max_steps: 15,
            ..ExecutionLimits::default()
        },
        ..ExecutionOptions::default()
    };
    let RunError::Diagnostic(error) =
        scarp::run_with_options(source, &mut bytes, capped).unwrap_err()
    else {
        panic!("expected work-limit diagnostic");
    };
    assert_eq!(error.kind, Kind::ExecutionLimit);
    assert!(bytes.is_empty());
}

#[test]
fn source_solve_and_determinant_rescue_finite_wide_results() {
    let actual = output(
        r#"
        bind maxfloat:float=1.7976931348623157e308;
        bind a:tensor<float,2,2>=[[maxfloat,maxfloat],[-maxfloat,maxfloat]];
        bind b:tensor<float,2>=[0.0,maxfloat];
        print(tensor_solve(a,b));
        bind empty:tensor<float,0,0>=[tensor:<float,0,0> []];
        print(tensor_determinant(empty));
        "#,
    );
    assert_eq!(actual, "tensor<float, 2> [-0.5, 0.5]\n1.0\n");
}

#[test]
fn source_graph_solve_reuses_the_primal_for_value_grad_and_vjp() {
    let actual = output(
        r#"
        bind a:tensor<float,2,2>=[[2.0,0.0],[0.0,4.0]];
        bind b:tensor<float,2>=[4.0,8.0];
        bind g:tensor<float,2>=[2.0,8.0];
        bind (value,(da,db))=tensor_value_grad((a,b),tensor_sum(tensor_solve(a,b)));
        bind (primal,(va,vb))=tensor_vjp((a,b),tensor_solve(a,b),g);
        print(value); print(da); print(db); print(primal); print(va); print(vb);
        "#,
    );
    assert_eq!(
        actual,
        concat!(
            "4.0\n",
            "tensor<float, 2, 2> [-1.0, -1.0, -0.5, -0.5]\n",
            "tensor<float, 2> [0.5, 0.25]\n",
            "tensor<float, 2> [2.0, 2.0]\n",
            "tensor<float, 2, 2> [-2.0, -2.0, -4.0, -4.0]\n",
            "tensor<float, 2> [1.0, 2.0]\n",
        ),
    );
}

#[test]
fn source_inverse_adjoint_matches_the_explicit_operation_and_tape_vjp() {
    let actual = output(
        r#"
        bind a:tensor<float,2,2>=[[2.0,0.0],[0.0,4.0]];
        bind seed:tensor<float,2,2>=[[1.0,2.0],[3.0,4.0]];
        bind (inverse,gradient)=tensor_vjp(a,tensor_inverse(a),seed);
        print(inverse); print(gradient); print(tensor_inverse_backward(a,seed));
        "#,
    );
    assert_eq!(
        actual,
        concat!(
            "tensor<float, 2, 2> [0.5, 0.0, 0.0, 0.25]\n",
            "tensor<float, 2, 2> [-0.25, -0.25, -0.375, -0.25]\n",
            "tensor<float, 2, 2> [-0.25, -0.25, -0.375, -0.25]\n",
        ),
    );
}

#[test]
fn source_diagonal_supports_rectangular_offsets_and_exact_tape_transposes() {
    let actual = output(
        r#"
        bind matrix:tensor<float,2,3>=[[1.0,2.0,3.0],[4.0,5.0,6.0]];
        bind seed:tensor<float,2>=[7.0,8.0];
        bind (primal,vjp)=tensor_vjp(matrix,tensor_diagonal(matrix,1),seed);
        print(primal); print(vjp);
        bind (sum,grad)=tensor_value_grad(seed,tensor_sum(tensor_diagonal_embed(seed,2,3,1)));
        print(sum); print(grad);
        bind (nested,identity)=tensor_vjp(seed,tensor_diagonal(tensor_diagonal_embed(seed,2,3,1),1),seed);
        print(nested); print(identity);
        print(tensor_diagonal(matrix,-1));
        print(tensor_diagonal(matrix,-9223372036854775808));
        "#,
    );
    assert_eq!(
        actual,
        concat!(
            "tensor<float, 2> [2.0, 6.0]\n",
            "tensor<float, 2, 3> [0.0, 7.0, 0.0, 0.0, 0.0, 8.0]\n",
            "15.0\n",
            "tensor<float, 2> [1.0, 1.0]\n",
            "tensor<float, 2> [7.0, 8.0]\n",
            "tensor<float, 2> [7.0, 8.0]\n",
            "tensor<float, 1> [4.0]\n",
            "tensor<float, 0> []\n",
        ),
    );
}

#[test]
fn source_diagonal_rejects_incorrect_ranks_and_seed_shapes_before_evaluation() {
    let prefix = r#"
        bind m:tensor<float,2,2>=[[1.0,2.0],[3.0,4.0]];
        bind short:tensor<float,1>=[3.0];
        bind fixed=1;
    "#;
    for (expression, expected) in [
        ("tensor_diagonal(short,0)", Kind::TensorShape),
        ("tensor_diagonal_embed(short,2,2,0)", Kind::TensorShape),
        ("tensor_diagonal_embed(m,2,2,0)", Kind::TensorShape),
        ("tensor_diagonal_embed(short,0,2,0)", Kind::TensorShape),
        (
            "tensor_vjp(m,tensor_diagonal(m,0),short)",
            Kind::TensorShape,
        ),
        ("tensor_diagonal(m)", Kind::CallArguments),
    ] {
        let source = format!("{prefix} print({expression});");
        let diagnostic = scarp::compile(&source).unwrap_err();
        assert_eq!(diagnostic.kind, expected, "{expression}: {diagnostic:?}");
    }
    let source = format!("{prefix} print(tensor_diagonal(m,fixed));");
    let diagnostic = scarp::compile(&source).unwrap_err();
    assert!(diagnostic.span.start > prefix.len());
}

#[test]
fn empty_diagonal_still_backpropagates_a_shaped_zero_matrix() {
    let actual = output(
        r#"
        bind m:tensor<float,1,3>=[[2.0,3.0,4.0]];
        bind (sum,gradient)=tensor_value_grad(m,tensor_sum(tensor_diagonal(m,7)));
        print(sum); print(gradient);
        "#,
    );
    assert_eq!(actual, "0.0\ntensor<float, 1, 3> [0.0, 0.0, 0.0]\n");
}

#[test]
fn padding_in_the_tape_treats_literal_and_named_fill_as_constants() {
    let actual = output(
        r#"
        bind x:tensor<float,2,1>=[[1.0],[2.0]];
        bind fill:float=9.0;
        bind seed:tensor<float,2,3>=[[3.0,4.0,5.0],[6.0,7.0,8.0]];
        bind (primal, gradient)=tensor_vjp(x,tensor_pad_axis(x,1,1,1,fill),seed);
        print(primal); print(gradient);
        bind (l, g)=tensor_value_grad(x,tensor_sum(tensor_pad_axis(x,1,1,1,-(0.5))));
        print(l); print(g);
        "#,
    );
    assert_eq!(
        actual,
        concat!(
            "tensor<float, 2, 3> [9.0, 1.0, 9.0, 9.0, 2.0, 9.0]\n",
            "tensor<float, 2, 1> [4.0, 7.0]\n",
            "1.0\n",
            "tensor<float, 2, 1> [1.0, 1.0]\n",
        ),
    );
}

#[test]
fn padding_in_the_tape_rejects_unmodeled_float_computations() {
    let source = r#"
        bind x:tensor<float,1>=[1.0];
        bind (value, grad)=tensor_value_grad(x,tensor_sum(tensor_pad_axis(x,0,1,1,0.0+1.0)));
        print(value); print(grad);
    "#;
    let error = scarp::compile(source).unwrap_err();
    assert_eq!(error.kind, Kind::AutoDiffExpression);
    assert!(error
        .message
        .contains("padding fill must be a float literal"));
}

#[test]
fn source_scaled_and_log_determinant_return_typed_tuples_without_range_loss() {
    let text = output(
        r#"
        bind tiny:float=5.0e-324;
        bind huge:float=1.7976931348623157e308;
        bind a:tensor<float,2,2>=[[huge,0.0],[0.0,tiny]];
        bind s:tuple<integer,float,integer>=tensor_determinant_scaled(a);
        print(s);
        bind b:tensor<float,2,2>=[[huge,0.0],[0.0,huge]];
        bind (mag_sign,log)=tensor_slogdet(b);
        print(mag_sign); print(log > 1400.0);
        bind zero:tensor<float,2,2>=[[1.0,1.0],[1.0,1.0]];
        print(tensor_determinant_scaled(zero));
    "#,
    );
    assert!(text.starts_with("(1, 1.9999999999999998, -51)\n"), "{text}");
    assert!(text.ends_with("1\ntrue\n(0, 0.0, 0)\n"), "{text}");
}

#[test]
fn source_singular_log_keeps_queued_output_private_and_rectangles_fail_statically() {
    let source = r#"
        bind singular:tensor<float,2,2>=[[1.0,2.0],[2.0,4.0]];
        print(83); print(tensor_slogdet(singular));
    "#;
    let mut bytes = Vec::new();
    let RunError::Diagnostic(error) = scarp::run(source, &mut bytes).unwrap_err() else {
        panic!("expected a domain diagnostic");
    };
    assert_eq!(error.kind, Kind::NumericDomain);
    assert!(bytes.is_empty());
    for operation in ["tensor_determinant_scaled", "tensor_slogdet"] {
        let source = format!("bind a:tensor<float,1,2>=[[1.0,2.0]]; print({operation}(a));");
        assert_eq!(scarp::compile(&source).unwrap_err().kind, Kind::TensorShape);
    }
}

#[test]
fn source_log_determinant_backward_preserves_shape_and_handles_subnormal_scale() {
    let actual = output(
        r#"
        bind tiny:float=5.0e-324;
        bind a:tensor<float,1,1>=[[tiny]];
        bind grad:tensor<float,1,1>=tensor_slogdet_backward(a,tiny);
        print(grad);
        bind b:tensor<float,2,2>=[[2.0,1.0],[0.0,2.0]];
        print(tensor_slogdet_backward(b,4.0));
    "#,
    );
    assert_eq!(
        actual,
        "tensor<float, 1, 1> [1.0]\ntensor<float, 2, 2> [2.0, 0.0, -1.0, 2.0]\n"
    );
}
