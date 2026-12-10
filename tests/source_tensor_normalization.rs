use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionOptions, RunError};

const INPUTS: &str = r#"
bind x:tensor<float,2,2>=[[1.0,3.0],[5.0,7.0]];
bind one:tensor<float,1>=[1.0];
bind scale:tensor<float,2>=[2.0,2.0];
bind bias:tensor<float,2>=[3.0,-1.0];
bind g:tensor<float,2,2>=[[1.0,0.0],[-1.0,0.0]];
"#;

fn execute(source: &str) -> String {
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    String::from_utf8(output).unwrap()
}

#[test]
fn pure_source_calls_resolve_the_axes_and_all_three_typed_adjoints() {
    let program = format!(
        r#"{INPUTS}
        pure funcra transform(a:tensor<float,2,2>,m:tensor<float,2>,b:tensor<float,2>,
                             e:float) -> tensor<float,2,2> {{
            return tensor_layer_norm(a,m,b,e);
        }}
        bind l=transform(x,scale,bias,3.0);
        bind b=tensor_batch_norm(x,scale,bias,12.0);
        print(l); print(b);
        bind lg:tuple<tensor<float,2,2>,tensor<float,2>,tensor<float,2>> =
            tensor_layer_norm_backward(x,scale,bias,3.0,g);
        bind bg:tuple<tensor<float,2,2>,tensor<float,2>,tensor<float,2>> =
            tensor_batch_norm_backward(x,scale,bias,12.0,g);
        bind (lx,ls,lb)=lg;
        bind (bx,bs,bb)=bg;
        print(lx); print(ls); print(lb); print(bx); print(bs); print(bb);
        "#
    );
    assert_eq!(
        execute(&program),
        "tensor<float, 2, 2> [2.0, 0.0, 2.0, 0.0]\n\
         tensor<float, 2, 2> [2.0, -2.0, 4.0, 0.0]\n\
         tensor<float, 2, 2> [0.375, -0.375, -0.375, 0.375]\n\
         tensor<float, 2> [0.0, 0.0]\n\
         tensor<float, 2> [0.0, 0.0]\n\
         tensor<float, 2, 2> [0.375, 0.0, -0.375, 0.0]\n\
         tensor<float, 2> [-1.0, 0.0]\n\
         tensor<float, 2> [0.0, 0.0]\n"
    );
}

#[test]
fn shape_arguments_and_seed_are_validated_at_their_source_sites() {
    for (call, expected, fragment) in [
        (
            "tensor_batch_norm(one,scale,bias,1.0)",
            Kind::TensorShape,
            "",
        ),
        (
            "tensor_layer_norm(x,one,bias,1.0)",
            Kind::TensorShape,
            "one",
        ),
        (
            "tensor_batch_norm(x,scale,one,1.0)",
            Kind::TensorShape,
            "one",
        ),
        ("tensor_layer_norm(x,scale,bias,1)", Kind::TypeMismatch, "1"),
        (
            "tensor_batch_norm_backward(x,scale,bias,1.0,one)",
            Kind::TensorShape,
            "one",
        ),
        ("tensor_layer_norm(x,scale,bias)", Kind::CallArguments, ""),
    ] {
        let p = format!("{INPUTS} print({call});");
        let d = scarp::compile(&p).unwrap_err();
        assert_eq!(d.kind, expected, "{call}: {d:?}");
        assert!(d.span.start >= INPUTS.len());
        if !fragment.is_empty() {
            assert_eq!(&p[d.span.start..d.span.end], fragment);
        }
    }
}

#[test]
fn supported_empty_shapes_keep_precise_affine_adjoint_types() {
    let source = r#"
        bind empty_rows:tensor<float,0,2>=[];
        bind empty_features:tensor<float,2,0>=[];
        bind a:tensor<float,2>=[1.0,0.0];
        bind b:tensor<float,0>=[];
        bind left:tuple<tensor<float,0,2>,tensor<float,2>,tensor<float,2>> =
            tensor_layer_norm_backward(empty_rows,a,a,1.0,empty_rows);
        bind right:tuple<tensor<float,2,0>,tensor<float,0>,tensor<float,0>> =
            tensor_batch_norm_backward(empty_features,b,b,1.0,empty_features);
        print(left); print(right);
    "#;
    let actual = execute(source);
    assert!(actual.contains("tensor<float, 0, 2> []"));
    assert!(actual.contains("tensor<float, 2, 0> []"));
    assert!(actual.contains("tensor<float, 2> [0.0, 0.0]"));
    for expression in [
        "tensor_batch_norm(empty_rows,a,a,1.0)",
        "tensor_layer_norm(empty_features,b,b,1.0)",
    ] {
        let p = format!("{source} print({expression});");
        assert_eq!(scarp::compile(&p).unwrap_err().kind, Kind::TensorShape);
    }
}

#[test]
fn source_domain_and_tuple_quota_errors_are_atomic() {
    for epsilon in ["0.0", "-1.0", "1.0"] {
        let call = format!("tensor_layer_norm_backward(x,scale,bias,{epsilon},g)");
        let source = format!("{INPUTS} print(123); print({call});");
        let expected = if epsilon == "1.0" {
            Kind::TupleAllocation
        } else {
            Kind::NumericDomain
        };
        let options = ExecutionOptions {
            max_tuple_bytes: 0,
            ..ExecutionOptions::default()
        };
        let mut output = Vec::new();
        let Err(RunError::Diagnostic(error)) =
            scarp::run_with_options(&source, &mut output, options)
        else {
            panic!("invalid normalization resource or epsilon");
        };
        assert_eq!(error.kind, expected);
        assert_eq!(&source[error.span.start..error.span.end], call);
        assert!(output.is_empty());
        assert_eq!(
            scarp::check_with_options(&source, options).unwrap_err(),
            error
        );
    }
}

#[test]
fn source_gradients_recover_finite_values_after_wide_centering() {
    let source = r#"
        bind x:tensor<float,2,1>=[[0.0],[0.0]];
        bind gain:tensor<float,1>=[1.0];
        bind zero:tensor<float,1>=[0.0];
        bind seed:tensor<float,2,1>=[[1e308],[-1e308]];
        bind (dx,ds,db)=tensor_batch_norm_backward(x,gain,zero,4.0,seed);
        print(dx[0][0]==5e307); print(dx[1][0]==-5e307);
        print(ds[0]==0.0); print(db[0]==0.0);
    "#;
    assert_eq!(execute(source), "true\n".repeat(4));
}
