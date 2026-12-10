use scarp::{diagnostics::DiagnosticKind, ExecutionOptions, RunError};

const FIXTURE: &str = r#"
record Row { text: string, tags: list<string>, visible: boolean }
pure funcra fresh() -> record Row {
    return new Row {text:"α", tags:[list: "first", "旧"], visible:false};
}
"#;

#[test]
fn unique_and_shared_record_updates_keep_exact_nested_output() {
    let source = format!(
        "{FIXTURE}
         print(new Row(new Row(fresh()) {{visible:true, text:\"♬ 雪\"}}) {{tags:[list: \"Ω\"]}});
         bind previous=fresh();
         print(new Row(new Row(previous) {{text:\"♬ 雪\", visible:true}}) {{tags:[list: \"Ω\"]}});
         print(previous);"
    );
    let mut out = Vec::new();
    scarp::run(&source, &mut out).unwrap();
    let updated = "new Row {text: \"♬ 雪\", tags: [list: \"Ω\"], visible: true}\n";
    assert_eq!(
        String::from_utf8(out).unwrap(),
        format!("{updated}{updated}new Row {{text: \"α\", tags: [list: \"first\", \"旧\"], visible: false}}\n")
    );
}

#[test]
fn reused_record_updates_still_charge_full_logical_snapshot() {
    let fixture = "record Entry {label:string, priority:integer}
        pure funcra fresh() -> record Entry {return new Entry {label:\"α\",priority:2};}
        print(\"pending\");";
    let unique = format!("{fixture} print(new Entry(fresh()) {{label:\"♬ 雪\"}});");
    let shared = format!(
        "{fixture} bind original=fresh(); print(new Entry(original) {{label:\"♬ 雪\"}});
         assert(original->label==\"α\");"
    );
    let options = |max_tuple_bytes| ExecutionOptions {
        max_tuple_bytes,
        ..ExecutionOptions::default()
    };
    let threshold = |program: &str| {
        let (mut low, mut high) = (0, 16_384);
        assert!(scarp::check_with_options(program, options(high)).is_ok());
        while low < high {
            let mid = low + (high - low) / 2;
            if scarp::check_with_options(program, options(mid)).is_ok() {
                high = mid;
            } else {
                low = mid + 1;
            }
        }
        low
    };
    let exact = threshold(&unique);
    assert_eq!(threshold(&shared), exact);
    assert_ne!(exact, 0);
    let mut out = Vec::new();
    let result = scarp::run_with_options(&unique, &mut out, options(exact - 1));
    let Err(RunError::Diagnostic(error)) = result else {
        panic!("expected exact snapshot allocation limit")
    };
    assert_eq!(error.kind, DiagnosticKind::RecordAllocation);
    assert!(out.is_empty());
}
