use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionOptions, RunError};

const SETUP: &str = r#"
bind x:tensor<float,2,3>=[[1.0,2.0,3.0],[4.0,5.0,6.0]];
bind ids:array<integer,3>=[array:2,0,2];
bind g:tensor<float,2,3>=[[1.0,2.0,3.0],[4.0,5.0,6.0]];
bind v:tensor<float,2>=[10.0,20.0];
"#;

fn run(body: &str) -> String {
    let mut out = Vec::new();
    scarp::run(&format!("{SETUP}{body}"), &mut out).unwrap();
    String::from_utf8(out).unwrap()
}

#[test]
fn typed_gather_and_scatter_preserve_shape_and_selection_order() {
    assert_eq!(
        run(r#"
          pure funcra select(a:tensor<float,2,3>,i:array<integer,3>) -> tensor<float,2,3> {
              return tensor_take_axis(a,1,i);
          }
          print(select(x,ids));
          print(tensor_take_axis_backward(x,1,ids,g));
          bind reorder:array<integer,2>=[array:1,0];
          print(tensor_take_axis(x,0,reorder));
        "#),
        "tensor<float, 2, 3> [3.0, 1.0, 3.0, 6.0, 4.0, 6.0]\n\
         tensor<float, 2, 3> [2.0, 0.0, 4.0, 5.0, 0.0, 10.0]\n\
         tensor<float, 2, 3> [4.0, 5.0, 6.0, 1.0, 2.0, 3.0]\n",
    );
}

#[test]
fn diagonal_and_trace_use_the_final_two_axes_and_exact_seeds() {
    assert_eq!(
        run(r#"
          print(tensor_diagonal(x,1));
          print(tensor_diagonal(x,-1));
          print(tensor_diagonal_backward(x,1,v));
          bind scalar:tensor<float>=tensor_trace(x,1);
          print(tensor_item(scalar));
          print(tensor_trace_backward(x,1,scalar));
          bind b:tensor<float,2,2,2>=[[[1.0,2.0],[3.0,4.0]],[[5.0,6.0],[7.0,8.0]]];
          print(tensor_trace(b,0));
          print(tensor_trace_backward(b,-1,v));
        "#),
        "tensor<float, 2> [2.0, 6.0]\n\
         tensor<float, 1> [4.0]\n\
         tensor<float, 2, 3> [0.0, 10.0, 0.0, 0.0, 0.0, 20.0]\n\
         8.0\n\
         tensor<float, 2, 3> [0.0, 8.0, 0.0, 0.0, 0.0, 8.0]\n\
         tensor<float, 2> [5.0, 13.0]\n\
         tensor<float, 2, 2, 2> [0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 20.0, 0.0]\n",
    );
}

#[test]
fn empty_selection_far_offsets_and_empty_batch_are_well_defined() {
    assert_eq!(
        run(r#"
          bind empty:array<integer,0>=[array:<integer>];
          bind z:tensor<float,2,0>=tensor_take_axis(x,1,empty);
          print(z); print(tensor_take_axis_backward(x,1,empty,z));
          print(tensor_diagonal(x,99999999));
          print(tensor_item(tensor_trace(x,-99999999)));
          bind no_batch:tensor<float,0,65536,65536>=[];
          print(tensor_diagonal(no_batch,0));
          print(tensor_trace(no_batch,0));
        "#),
        "tensor<float, 2, 0> []\n\
         tensor<float, 2, 3> [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]\n\
         tensor<float, 0> []\n\
         0.0\n\
         tensor<float, 0, 65536> []\n\
         tensor<float, 0> []\n",
    );
}

#[test]
fn invalid_types_axes_and_adjoints_are_rejected_at_the_argument_site() {
    for (call, kind, fragment) in [
        ("tensor_take_axis(x,2,ids)", Kind::TensorShape, "2"),
        ("tensor_take_axis(x,1,v)", Kind::TypeMismatch, "v"),
        (
            "tensor_take_axis(x,1,[array:true])",
            Kind::TypeMismatch,
            "[array:true]",
        ),
        (
            "tensor_take_axis_backward(x,1,ids,v)",
            Kind::TensorShape,
            "v",
        ),
        ("tensor_diagonal(v,0)", Kind::TensorShape, "v"),
        ("tensor_diagonal(x,ids)", Kind::TensorShape, "ids"),
        ("tensor_diagonal_backward(x,-1,v)", Kind::TensorShape, "v"),
        ("tensor_trace_backward(x,0,v)", Kind::TensorShape, "v"),
    ] {
        let program = format!("{SETUP} print({call});");
        let diagnostic = scarp::compile(&program).unwrap_err();
        assert_eq!(diagnostic.kind, kind, "{call}: {diagnostic:?}");
        assert_eq!(
            &program[diagnostic.span.start..diagnostic.span.end],
            fragment
        );
    }
}

#[test]
fn bad_dynamic_indices_and_budget_fail_without_publishing_output() {
    for bad in [-1, 3, i64::MAX] {
        let mut output = Vec::new();
        let program = format!(
            "{SETUP} bind ii:array<integer,1>=[array:{bad}]; print(100); print(tensor_take_axis(x,1,ii));"
        );
        let err = scarp::run(&program, &mut output).unwrap_err();
        assert!(
            matches!(err, RunError::Diagnostic(d) if d.kind == Kind::VectorIndex && d.message.contains(&bad.to_string()))
        );
        assert!(output.is_empty());
    }
    let mut options = ExecutionOptions::default();
    options.limits.max_steps = 0;
    let mut out = Vec::new();
    let err = scarp::run_with_options(
        &format!("{SETUP} print(tensor_take_axis(x,1,ids));"),
        &mut out,
        options,
    );
    assert!(matches!(err, Err(RunError::Diagnostic(d)) if d.kind == Kind::ExecutionLimit));
    assert!(out.is_empty());
}
