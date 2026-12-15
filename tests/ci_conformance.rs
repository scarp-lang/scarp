fn assert_output(source: &str, expected: &str) {
    let mut output = Vec::new();
    scarp::run(source, &mut output).expect("conformance program must execute");
    assert_eq!(output, expected.as_bytes(), "source: {source}");
}

#[test]
fn arithmetic_precedence_and_signed_division() {
    assert_output(
        "print(1 + 2 * 3); print((1 + 2) * 3); print(-7 / 2);",
        "7\n9\n-3\n",
    );
}

#[test]
fn lexical_scope_and_mutation() {
    assert_output(include_str!("../examples/scopes.srp"), "11\n23\n11\n3\n");
}

#[test]
fn tuple_and_array_projection() {
    assert_output(
        "bind t = (7, 9); print(t[0]); bind a = [array: 3, 4]; print(a[1]);",
        "7\n4\n",
    );
}

#[test]
fn rejected_source_never_produces_output() {
    for source in ["print(1); print(unknown_name);", "bind = 1;"] {
        let mut output = Vec::new();
        assert!(scarp::run(source, &mut output).is_err(), "{source}");
        assert!(output.is_empty(), "{source}");
    }
}
