use scarp::{compile, interpreter::execute};

#[test]
fn snapshot_updates_copy_only_the_current_members_and_preserve_old_aliases() {
    let source = r#"
        bind original_array = [array: [array: "début"], [array: "middle"], [array: "अंत"]];
        bind original_list = [list: [list: "début"], [list: "middle"], [list: "अंत"]];
        bind new_array = array_set(array_set(original_array, 0, [array: "first"]), 2, [array: "last"]);
        bind new_list = list_set(list_set(original_list, 0, [list: "first"]), 2, [list: "last"]);
        print(new_array[0][0], new_array[1][0], new_array[2][0]);
        print(new_list[0][0], new_list[1][0], new_list[2][0]);
        print(original_array[0][0], original_list[2][0]);
    "#;
    let checked = compile(source).unwrap();
    let mut stdout = Vec::new();
    execute(&checked, &mut stdout).unwrap();
    assert_eq!(
        stdout,
        "first middle last\nfirst middle last\ndébut अंत\n".as_bytes()
    );
}

#[test]
fn map_updates_preserve_sorted_prefix_suffix_and_previous_same_key_payload() {
    let source = r#"
        bind original = [map: 20: [array: "twenty"], 40: [array: "forty"]];
        bind first = map_set(original, 10, [array: "ten"]);
        bind middle = map_set(first, 30, [array: "thirty"]);
        bind last = map_set(middle, 50, [array: "fifty"]);
        bind changed = map_set(last, 30, [array: "changed"]);
        bind ordered = map_keys(changed);
        print(ordered[0], ordered[1], ordered[2], ordered[3], ordered[4]);
        bind old_payload = map_get_or(last, 30, [array: "missing"]);
        bind new_payload = map_get_or(changed, 30, [array: "missing"]);
        print(old_payload[0], new_payload[0], map_len(original), map_len(changed));
    "#;
    let checked = compile(source).unwrap();
    let mut stdout = Vec::new();
    execute(&checked, &mut stdout).unwrap();
    assert_eq!(stdout, b"10 20 30 40 50\nthirty changed 2 5\n");
}

fn source_map_literal(mut keys: impl Iterator<Item = i32>) -> String {
    let mut source = String::from("[map: ");
    let first = keys.next().unwrap();
    source.push_str(&format!("{first}: [array: {first}]"));
    for key in keys {
        source.push_str(&format!(", {key}: [array: {key}]"));
    }
    source.push(']');
    source
}

#[test]
fn large_indirect_order_preserves_every_key_payload_association_and_parent_operand() {
    let entries = source_map_literal((0..65).map(|i| (i * 17) % 65));
    let source = format!(
        "print(100 + map_get_or({entries}, 17, [array: -1])[0]); \
         bind original = {entries}; \
         bind keys = map_keys(original); bind values = map_values(original); \
         repeat 65 as index {{ assert(keys[index] == values[index][0]); print(keys[index]); }}"
    );
    let checked = compile(&source).unwrap();
    let mut stdout = Vec::new();
    execute(&checked, &mut stdout).unwrap();
    let expected: String = std::iter::once(117)
        .chain(0..65)
        .map(|value| format!("{value}\n"))
        .collect();
    assert_eq!(stdout, expected.as_bytes());
}

#[test]
fn large_literal_still_reports_original_duplicate_and_discards_output() {
    let entries = source_map_literal((0..38).rev().chain(std::iter::once(2)));
    let source = format!("print(\"pending\"); bind duplicate = {entries};");
    let checked = compile(&source).unwrap();
    let mut stdout = Vec::new();
    let scarp::RunError::Diagnostic(error) = execute(&checked, &mut stdout).unwrap_err() else {
        panic!("expected duplicate-key diagnostic");
    };
    assert_eq!(error.kind, scarp::diagnostics::DiagnosticKind::MapKey);
    assert_eq!(&source[error.span.start..error.span.end], entries);
    assert!(stdout.is_empty());
    assert_eq!(scarp::check(&source).unwrap_err(), error);
}

#[test]
fn identity_reorders_preserve_typed_empty_snapshots_and_signed_value_order() {
    let source = r#"
        bind a = [array: -0.0, 0.0];
        bind l = [list: -0.0, 0.0];
        print(array_swap(a, 1, 1), list_swap(l, 0, 0));
        print(array_swap(a, 1, 0), list_swap(l, 0, 1));
        print(array_reverse([array: -0.0]), list_reverse([list: -0.0]));
        print(array_reverse([array: <float>]), list_reverse([list: <float>]));
        print(a, l);
    "#;
    let checked = compile(source).unwrap();
    let mut stdout = Vec::new();
    execute(&checked, &mut stdout).unwrap();
    assert_eq!(
        stdout,
        b"[array: -0.0, 0.0] [list: -0.0, 0.0]\n\
          [array: 0.0, -0.0] [list: 0.0, -0.0]\n\
          [array: -0.0] [list: -0.0]\n\
          [array: <float>] [list: <float>]\n\
          [array: -0.0, 0.0] [list: -0.0, 0.0]\n"
    );
}

#[test]
fn matching_invalid_indices_are_not_identity_shortcuts() {
    for (expression, kind) in [
        (
            "array_swap([array: 1], 2, 2)",
            scarp::diagnostics::DiagnosticKind::ArrayIndex,
        ),
        (
            "list_swap([list: 1], 2, 2)",
            scarp::diagnostics::DiagnosticKind::ListIndex,
        ),
    ] {
        let source = format!("print(\"pending\"); print({expression});");
        let checked = compile(&source).unwrap();
        let mut stdout = Vec::new();
        let scarp::RunError::Diagnostic(error) = execute(&checked, &mut stdout).unwrap_err() else {
            panic!("expected runtime bounds diagnostic");
        };
        assert_eq!(error.kind, kind);
        assert_eq!(&source[error.span.start..error.span.end], "2");
        assert!(stdout.is_empty());
        assert_eq!(scarp::check(&source).unwrap_err(), error);
    }
}
