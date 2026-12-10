use scarp::{
    diagnostics::DiagnosticKind as Kind,
    modules::{self, MemorySourceLoader},
    ExecutionOptions, RunError,
};

fn output(source: &str) -> String {
    let mut bytes = Vec::new();
    scarp::run(source, &mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

#[test]
fn replacement_fields_keep_nominal_identity_and_original_snapshot() {
    let source = r#"
        record Task { title: string, done: boolean, priority: integer }
        var task = new Task { title:"Draft", done:false, priority:2 };
        bind saved=task;
        task=new Task(task) { priority:11, done:true };
        print(saved);
        print(task);
        print(task == new Task { title:"Draft", priority:11, done:true });
    "#;
    assert_eq!(
        output(source),
        concat!(
            "new Task {title: \"Draft\", done: false, priority: 2}\n",
            "new Task {title: \"Draft\", done: true, priority: 11}\n",
            "true\n"
        )
    );
    let program = scarp::compile(source).unwrap();
    assert_eq!(program.binding_type_ids()[0], program.binding_type_ids()[1]);
}

#[test]
fn evaluating_base_then_replacements_is_once_only_and_in_written_order() {
    let source = r#"
        record Sample { first: integer, second: integer, third: integer }
        funcra snapshot() -> record Sample {
            print("base");
            return new Sample { first:1, second:2, third:3 };
        }
        funcra marked(value:integer) -> integer {
            print(value);
            return value;
        }
        bind revised=new Sample(snapshot()) { third:marked(30), first:marked(10) };
        print(revised);
    "#;
    assert_eq!(
        output(source),
        "base\n30\n10\nnew Sample {first: 10, second: 2, third: 30}\n"
    );
}

#[test]
fn nested_updates_follow_expression_order_and_preserve_the_checked_layout() {
    let source = r#"
        record Shade { hue: string }
        record Surface { shade: record Shade, label: string }
        pure funcra choose<T>(value:T) -> T { return value; }
        bind a=new Surface { shade:new Shade {hue:"red"}, label:"canvas" };
        bind b=new Surface(choose(a)) { shade:new Shade((a->shade)) {hue:"blue"} };
        bind c=new Surface(new Surface(b) {label:"paint"}) {label:"frame"};
        print(a->shade->hue,b->shade->hue,b->label,c->shade->hue,c->label);
    "#;
    assert_eq!(output(source), "red blue canvas blue frame\n");
}

#[test]
fn mismatches_are_local_and_updates_do_not_reinterpret_structurally_equal_records() {
    let prefix = "record A { n:integer, flag:boolean } record B { n:integer, flag:boolean }\n                  bind a=new A {n:1,flag:false}; bind b=new B {n:1,flag:false};\n";
    for (form, selected, kind) in [
        ("new A(b) {n:2}", "b", Kind::TypeMismatch),
        ("new A(4) {n:2}", "4", Kind::TypeMismatch),
        ("new A(a) {n:false}", "false", Kind::TypeMismatch),
        ("new A(a) {missing:2}", "missing", Kind::RecordField),
        ("new A(a) {}", "new A(a) {}", Kind::RecordField),
        ("new A {n:2}", "new A {n:2}", Kind::RecordField),
    ] {
        let source = format!("// नमस्ते\n{prefix}print({form});");
        let error = scarp::compile(&source).unwrap_err();
        assert_eq!(error.kind, kind, "{form}: {error:?}");
        assert_eq!(
            &source[error.span.start..error.span.end],
            selected,
            "{form}"
        );
    }

    let source = format!("{prefix}print(new A(a) {{n:2,n:3}});");
    let error = scarp::compile(&source).unwrap_err();
    assert_eq!(error.kind, Kind::RecordField);
    assert_eq!(error.related.len(), 1);
    let related = error.related[0].span;
    assert_eq!(&source[related.start..related.end], "n");
    assert!(error.span.start > related.end);
}

#[test]
fn exported_qualified_record_update_reuses_its_type_and_module_linking() {
    let mut loader = MemorySourceLoader::new();
    loader
        .insert(
            "task.srp",
            r#"
        pub record Task { n: integer, title: string }
        pub pure funcra initial() -> record Task { return new Task {n:1,title:"ready"}; }
    "#,
        )
        .unwrap();
    loader
        .insert(
            "main.srp",
            r#"
        import "task.srp" as t;
        bind revised=new t.Task(t.initial()) {n:7};
        print(revised->title,revised->n);
    "#,
        )
        .unwrap();
    let program = modules::compile_with_loader("main.srp", &loader, Default::default()).unwrap();
    let mut bytes = Vec::new();
    program
        .execute(&mut bytes, &mut Vec::new(), Default::default())
        .unwrap();
    assert_eq!(bytes, b"ready 7\n");
}

#[test]
fn updates_debit_a_full_record_and_keep_queued_output_private_on_budget_exhaustion() {
    let prefix = r#"
        record Pair { a:integer, b:integer }
        bind base=new Pair {a:1,b:2};
        print("queued");
    "#;
    let direct = format!("{prefix}bind next=new Pair {{a:2,b:9}}; print(next->a);");
    let update = format!("{prefix}bind next=new Pair(base) {{a:2}}; print(next->a);");
    let original = format!("{prefix}print(base->a);");
    let run = |source: &str, max_tuple_bytes| {
        let mut bytes = Vec::new();
        let options = ExecutionOptions {
            max_tuple_bytes,
            ..ExecutionOptions::default()
        };
        match scarp::run_with_options(source, &mut bytes, options) {
            Ok(()) => true,
            Err(RunError::Diagnostic(error)) => {
                assert_eq!(error.kind, Kind::RecordAllocation);
                assert!(bytes.is_empty());
                false
            }
            Err(error) => panic!("unexpected result: {error:?}"),
        }
    };
    let threshold = |source| (0..1024).find(|&limit| run(source, limit)).unwrap();
    let single = threshold(&original);
    assert!(single > 0);
    assert_eq!(threshold(&direct), 2 * single);
    assert_eq!(threshold(&update), 2 * single);
    assert!(!run(&update, 2 * single - 1));
}

#[test]
fn ordinary_bounded_native_record_support_is_not_expanded_or_revoked() {
    let source = r#"
        record Pair { a:integer, b:integer }
        pure funcra entry(n:integer) -> integer {
            bind base=new Pair {a:n,b:2};
            bind next=new Pair(base) {b:9};
            return next->a + next->b;
        }
    "#;
    assert_eq!(
        scarp::native_object::emit_elf64_bounded_integer_function(source, 100)
            .unwrap_err()
            .kind,
        Kind::NativeUnsupported
    );
    let ordinary = source.replace("new Pair(base) {b:9}", "new Pair {a:n,b:9}");
    assert!(scarp::native_object::emit_elf64_bounded_integer_function(&ordinary, 100).is_ok());
}
