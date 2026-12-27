use scarp::{
    diagnostics::DiagnosticKind,
    modules::{self, MemorySourceLoader},
};

const MAKERS: &str = r#"
    pub pure funcra absent<T>() -> option<T> { return new option<T>::None(); }
    pub pure funcra blank<T>() -> array<T, 0> { return [array: <T>]; }
    pub pure funcra ready<T, E>(payload: T) -> result<T, E> {
        return new result<T, E>::Ok(payload);
    }
    pure funcra hidden<T>() -> option<T> { return new option<T>::None(); }
"#;

const MODEL: &str = r#"pub record Entry { text: string }"#;

fn loader(main: &str) -> MemorySourceLoader {
    let mut loader = MemorySourceLoader::new();
    for (path, text) in [
        ("main.srp", main),
        ("makers.srp", MAKERS),
        ("entry.srp", MODEL),
        ("different.srp", MODEL),
    ] {
        loader.insert(path, text).unwrap();
    }
    loader
}

#[test]
fn alias_qualified_producers_infer_from_the_exported_nominal_return_layout() {
    let source = r#"
        import "makers.srp" as make;
        import "entry.srp" as one;
        import "entry.srp" as two;
        pure funcra sample(ready: boolean) ->
            result<tuple<option<record one.Entry>, array<record one.Entry, 0>>, string> {
            return make.ready((
                if ready { new option<record two.Entry>::Some(new two.Entry { text: "ready" }) }
                else { make.absent() },
                (make.blank())
            ));
        }
        funcra print_sample(ready: boolean) -> unit {
            match on sample(ready) {
                case Ok((value, rows)) {
                    print(array_len(rows));
                    match on value {
                        case None { print("none"); }
                        case Some(entry) { print(entry->text); }
                    }
                }
                case Err(reason) { print(reason); }
            }
        }
        print_sample(false);
        print_sample(true);
    "#;
    let program =
        modules::compile_with_loader("main.srp", &loader(source), Default::default()).unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    program
        .execute(&mut out, &mut err, Default::default())
        .unwrap();
    assert!(err.is_empty());
    assert_eq!(out, b"0\nnone\n0\nready\n");
}

#[test]
fn structurally_identical_records_from_different_files_do_not_coalesce() {
    let source = r#"
        import "makers.srp" as make;
        import "entry.srp" as one;
        import "different.srp" as two;
        bind rows: array<record one.Entry, 0> = make.blank::<record two.Entry>();
    "#;
    let error =
        modules::compile_with_loader("main.srp", &loader(source), Default::default()).unwrap_err();
    assert_eq!(error.diagnostic.kind, DiagnosticKind::TypeMismatch);
}

#[test]
fn an_expected_type_cannot_make_a_private_generic_visible() {
    let source = r#"
        import "makers.srp" as make;
        import "entry.srp" as one;
        bind value: option<record one.Entry> = make.hidden();
    "#;
    let error =
        modules::compile_with_loader("main.srp", &loader(source), Default::default()).unwrap_err();
    assert_eq!(error.diagnostic.kind, DiagnosticKind::ModuleVisibility);
}
