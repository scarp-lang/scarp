use scarp::{
    diagnostics::DiagnosticKind as Kind,
    modules::{self, MemorySourceLoader},
    ExecutionOptions, RunError,
};
use std::io::Cursor;

fn output(source: &str) -> String {
    let mut bytes = Vec::new();
    scarp::run(source, &mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

#[test]
fn fixed_array_writes_evaluate_independent_index_and_replacement_once() {
    let source = r#"
        funcra pick() -> integer { print("index"); return 1; }
        funcra value() -> integer { print("value"); return 99; }
        var items=[array: 10,20,30];
        bind before=items;
        items[pick()] = value();
        items[((0))] = items[1]+1;
        print(before,items);
    "#;
    assert_eq!(
        output(source),
        "index\nvalue\n[array: 10, 20, 30] [array: 100, 99, 30]\n"
    );
}

#[test]
fn nested_array_elements_and_forwarded_functions_keep_independent_snapshots() {
    let source = r#"
        record Cell { n:integer }
        pure funcra same<T>(x:T) -> T { return x; }
        pure funcra read() -> integer { return 1; }
        pure funcra make() -> record Cell { return new Cell {n:7}; }
        pure funcra update(original:array<record Cell,2>) -> array<record Cell,2> {
            var copy=original;
            copy[read()] = same(make());
            return copy;
        }
        bind a=[array: new Cell {n:1},new Cell {n:2}];
        bind b=update(a);
        print(a[0]->n,a[1]->n,b[0]->n,b[1]->n);
    "#;
    assert_eq!(output(source), "1 2 1 7\n");
    let compiled = scarp::compile(source).unwrap();
    let functions = compiled.functions();
    let updated = functions.iter().find(|f| f.name == "update").unwrap();
    let called: Vec<_> = updated.callees.iter().map(String::as_str).collect();
    for name in ["read", "same", "make"] {
        assert!(called.contains(&name), "{name} not among {called:?}");
    }
}

#[test]
fn index_failure_is_prior_to_rhs_io_and_rolls_back_queued_prints() {
    for (init, index) in [
        (r#"[array: "keep"]"#, "-1"),
        (r#"[array: "keep"]"#, "1"),
        ("[array: <string>]", "0"),
        (r#"[array: "keep"]"#, "9223372036854775807"),
    ] {
        let source = format!(
            r#"
            var values={init};
            print("queued");
            values[{index}] = read_line();
        "#
        );
        let mut input = Cursor::new(b"not consumed\n");
        let mut out = Vec::new();
        let mut err = Vec::new();
        let RunError::Diagnostic(d) =
            scarp::run_with_input(&source, &mut input, &mut out, &mut err).unwrap_err()
        else {
            panic!("expected index failure");
        };
        assert_eq!(d.kind, Kind::ArrayIndex);
        assert_eq!(&source[d.span.start..d.span.end], index);
        assert_eq!(input.position(), 0);
        assert!(out.is_empty() && err.is_empty());
    }

    let source = r#"var values=[array: "old"]; values[0]=read_line(); print(values[0]);"#;
    let mut input = Cursor::new(b"new\nleft over\n");
    let mut out = Vec::new();
    scarp::run_with_input(source, &mut input, &mut out, &mut Vec::new()).unwrap();
    assert_eq!(out, b"new\n");
    assert_eq!(input.position(), 4);
}

#[test]
fn tuple_literal_policy_and_typed_array_errors_keep_exact_source_spans() {
    for (statement, selected, kind) in [
        ("var a=[array: 1,2]; a[true]=4;", "true", Kind::TypeMismatch),
        (
            "var a=[array: 1,2]; a[0]=false;",
            "false",
            Kind::TypeMismatch,
        ),
        (
            "bind a=[array: 1,2]; a[0]=3;",
            "a",
            Kind::ImmutableAssignment,
        ),
        ("var a=(1,2); bind i=0; a[i]=3;", "i", Kind::TupleIndex),
        ("var a=[list: 1,2]; a[0]=3;", "0", Kind::TypeMismatch),
    ] {
        let source = format!("// नमस्ते\n{statement}");
        let error = scarp::compile(&source).unwrap_err();
        assert_eq!(error.kind, kind, "{source}: {error:?}");
        assert_eq!(&source[error.span.start..error.span.end], selected);
    }
}

#[test]
fn module_constant_folding_does_not_turn_tuple_assignment_into_literal_syntax() {
    let mut loader = MemorySourceLoader::new();
    loader.insert("index.srp", "pub bind position=1;").unwrap();
    loader
        .insert(
            "main.srp",
            r#"
        import "index.srp" as i;
        var items=[array: 1,2];
        items[i.position] = 8;
        print(items);
    "#,
        )
        .unwrap();
    let program = modules::compile_with_loader("main.srp", &loader, Default::default()).unwrap();
    let mut out = Vec::new();
    program
        .execute(&mut out, &mut Vec::new(), Default::default())
        .unwrap();
    assert_eq!(out, b"[array: 1, 8]\n");

    loader
        .insert(
            "tuple.srp",
            r#"
        import "index.srp" as i;
        var items=(1,2);
        items[i.position] = 8;
    "#,
        )
        .unwrap();
    let error = modules::compile_with_loader("tuple.srp", &loader, Default::default()).unwrap_err();
    assert_eq!(error.diagnostic.kind, Kind::TupleIndex);
}

#[test]
fn array_assignment_consumes_one_full_snapshot_with_no_refund() {
    let baseline = r#"var items=[array: 1,2,3]; print(items);"#;
    let written = r#"var items=[array: 1,2,3]; print("queued"); items[1]=99; print(items);"#;
    let function =
        r#"var items=[array: 1,2,3]; print("queued"); items=array_set(items,1,99); print(items);"#;
    let run = |source: &str, max_array_bytes| {
        let options = ExecutionOptions {
            max_array_bytes,
            ..ExecutionOptions::default()
        };
        let mut out = Vec::new();
        match scarp::run_with_options(source, &mut out, options) {
            Ok(()) => true,
            Err(RunError::Diagnostic(d)) => {
                assert_eq!(d.kind, Kind::ArrayAllocation);
                assert!(out.is_empty());
                false
            }
            Err(other) => panic!("unexpected result {other:?}"),
        }
    };
    let needed = |source| (0..2048).find(|&bytes| run(source, bytes)).unwrap();
    assert_eq!(needed(written), 2 * needed(baseline));
    assert_eq!(needed(written), needed(function));
    assert!(!run(written, needed(written) - 1));
}

#[test]
fn direct_fixed_array_assignment_does_not_expand_native_profiles() {
    let source = r#"
        pure funcra entry(n:integer) -> integer {
            var items=[array: 1,2];
            items[0]=n;
            return items[0];
        }
    "#;
    let error = scarp::native_object::emit_elf64_bounded_integer_function(source, 100).unwrap_err();
    assert_eq!(error.kind, Kind::NativeUnsupported);
}
