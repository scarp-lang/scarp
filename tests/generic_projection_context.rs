use scarp::diagnostics::DiagnosticKind;

const DEFINITIONS: &str = r#"
pure funcra vacant<T>() -> list<T> { return [list:<T>]; }
pure funcra same<T>(a: T, b: T) -> boolean { return a == b; }
record Metadata { notes: list<string>, marks: list<integer> }
record Bundle { metadata: record Metadata }
"#;

fn run(source: &str) -> String {
    let mut output = Vec::new();
    scarp::run(&format!("{DEFINITIONS}{source}"), &mut output).unwrap();
    String::from_utf8(output).unwrap()
}

fn compile_error(source: &str) -> DiagnosticKind {
    scarp::compile(&format!("{DEFINITIONS}{source}"))
        .unwrap_err()
        .kind
}

#[test]
fn fields_admit_projected_facts_from_lexical_nested_or_constructed_records() {
    assert_eq!(
        run(r#"
            bind m = new Metadata { notes: [list:<string>], marks: [list: 1] };
            bind b = new Bundle { metadata: m };
            print(same(vacant(), b->metadata->notes), same(a: b->metadata->marks, b: vacant()));
            print(same(vacant(), (new Metadata { notes: [list:"x"], marks: [list: 2] })->notes));
        "#),
        "true false\nfalse\n"
    );
}

#[test]
fn projections_from_exact_collection_receivers_supply_nested_call_context() {
    assert_eq!(
        run(r#"
            bind row = (3, [list:<string>]);
            bind cells: array<list<integer>, 1> = [array: [list:<integer>]];
            bind rows: list<list<boolean>> = [list: [list:<boolean>]];
            bind i = 0;
            print(same(vacant(), row[(1)]), same(cells[i], vacant()), same(vacant(), rows[i]));
        "#),
        "true true true\n"
    );
}

#[test]
fn projections_preserve_runtime_evaluation_and_static_rejection() {
    assert_eq!(
        run(r#"
            funcra next() -> list<list<string>> {
                print("receiver");
                return [list: [list:<string>]];
            }
            funcra position() -> integer {
                print("index");
                return 0;
            }
            print(same(vacant(), next()[position()]));
        "#),
        "receiver\nindex\ntrue\n"
    );
    assert_eq!(
        compile_error(
            "bind row = (0, [list:<string>]); bind i = 1; print(same(row[i], vacant()));"
        ),
        DiagnosticKind::TupleIndex
    );
    assert_eq!(
        compile_error("bind row = (0, [list:<string>]); print(same(row[3], vacant()));"),
        DiagnosticKind::TupleIndex
    );
    assert_eq!(
        compile_error("bind row = new Metadata { notes: [list:<string>], marks: [list:<integer>] }; print(same(row->missing, vacant()));"),
        DiagnosticKind::RecordField
    );
}

#[test]
fn expected_element_alone_does_not_invent_a_receiver_type() {
    assert_eq!(
        compile_error("pure funcra identity<T>(v: list<T> = [list:<T>]) -> T { return v[0]; } bind x: integer = identity()[0];"),
        DiagnosticKind::GenericArguments
    );
}
