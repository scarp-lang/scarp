use scarp::{
    diagnostics::DiagnosticKind,
    modules::{self, MemorySourceLoader, ModuleLimits},
    ExecutionOptions,
};

const INFER: &str = "pure funcra infer_cell<T>(xs:list<T>=[list:<T>])->T { return xs[0]; }\n";

fn run(source: &str) -> Vec<u8> {
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    out
}

#[test]
fn vector_integer_vector_and_tensor_cells_provide_intrinsic_scalar_types() {
    let source = format!("{INFER}
        bind vector_values = [if true {{ 2.0 }} else {{ infer_cell() }}];
        bind integer_values = [integer: if true {{ 3 }} else {{ infer_cell() }}];
        bind tensor_values = [tensor:<float,1> [if true {{ 4.0 }} else {{ infer_cell() }}]];
        bind scalar_value = [tensor:<float> if true {{ 5.0 }} else {{ infer_cell() }}];
        print(vector_values[0], integer_values[0], tensor_sum(tensor_values), tensor_item(scalar_value));
    ");
    assert_eq!(run(&source), b"2.0 3 4.0 5.0\n");
}

#[test]
fn multiple_bare_tensor_axes_propagate_float_context_in_row_major_order() {
    let source = format!(
        "{INFER}
        bind x:tensor<float,2,2>=[
            [if true {{ 1.0 }} else {{ infer_cell() }}, 2.0],
            [3.0, if true {{ 4.0 }} else {{ infer_cell() }}]
        ];
        print(x);
    "
    );
    assert_eq!(run(&source), b"tensor<float, 2, 2> [1.0, 2.0, 3.0, 4.0]\n");
}

#[test]
fn scalar_cell_inference_honors_imports() {
    let mut loader = MemorySourceLoader::new();
    loader.insert("cells.srp", format!("pub {INFER}")).unwrap();
    loader
        .insert(
            "main.srp",
            r#"
        import "cells.srp" as cells;
        bind values = [if true { 6.0 } else { cells.infer_cell() }];
        print(values[0]);
    "#,
        )
        .unwrap();
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    program
        .execute(&mut out, &mut err, ExecutionOptions::default())
        .unwrap();
    assert_eq!(out, b"6.0\n");
    assert!(err.is_empty());
}

#[test]
fn list_cells_use_concrete_conditional_peers_but_do_not_invent_a_type() {
    // Unlike infer_cell, empty_cells is safe to execute when the false
    // result is selected. Check both results, not just static acceptance.
    let source = r#"
        pure funcra empty_cells<T>() -> list<T> { return [list: <T>]; }
        pure funcra cell_count(use_value: boolean) -> integer {
            bind values = [list: if use_value { [list: 4] } else { empty_cells() }];
            return list_len(values[0]);
        }
        print(cell_count(true), cell_count(false));
    "#;
    assert_eq!(run(source), b"1 0\n");

    let unconstrained =
        format!("{INFER}bind values = [list: if true {{ infer_cell() }} else {{ infer_cell() }}];");
    let error = scarp::compile(&unconstrained).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::GenericArguments);
    assert!(error.message.contains("cannot infer type parameter T"));
}

#[test]
fn scalar_cell_context_does_not_coerce_explicit_generic_results() {
    let wrong_float =
        format!("{INFER}bind x = [if true {{ 2.0 }} else {{ infer_cell::<integer>() }}];");
    let wrong_integer =
        format!("{INFER}bind x = [integer: if true {{ 3 }} else {{ infer_cell::<float>() }}];");
    for source in [&wrong_float, &wrong_integer] {
        assert_eq!(
            scarp::compile(source).unwrap_err().kind,
            DiagnosticKind::TypeMismatch
        );
    }
}
