//! Execution checks for the optional ranked literal dispatch tables.

const TEXT_KEYS: [&str; 16] = [
    "🌊",
    "plain",
    "a",
    "",
    "🌻",
    "🌷",
    "planet",
    "नमस्ते",
    "alpha",
    "🌳",
    "é",
    "e\u{301}",
    "long enough to differ from the preceding cases and pay more than one chunk in the meter",
    "ẞ",
    "A",
    "salt",
];

#[test]
fn repeated_text_match_evaluates_subject_once_and_distinguishes_equal_length_keys() {
    let arms = TEXT_KEYS
        .iter()
        .enumerate()
        .map(|(ordinal, key)| format!("case \"{key}\" {{ return {ordinal}; }}"))
        .collect::<Vec<_>>()
        .join(" ");
    let source = format!(
        r#"
        funcra observe(key: string) -> string {{ print(text_len(key)); return key; }}
        funcra route(key: string) -> integer {{
            match on observe(key) {{ {arms} case _ {{ return -1; }} }}
        }}
        print(route("é"), route("é"), route("🌷"), route("🌿"), route(""), route("a"), route("A"));
        "#,
    );
    let mut output = Vec::new();
    scarp::run(&source, &mut output).unwrap();
    assert_eq!(output, b"1\n2\n1\n1\n0\n1\n1\n10 11 5 -1 3 2 14\n");
}

#[test]
fn repeated_sparse_signed_match_selects_extreme_values_and_default_holes() {
    let keys = [
        i64::MAX,
        -4096,
        i64::MIN,
        2300,
        -1700,
        920,
        23,
        0,
        -5,
        1700,
        6,
        4294967296,
        -4294967296,
        -920,
        450,
        130,
    ];
    let arms = keys
        .iter()
        .enumerate()
        .map(|(ordinal, key)| format!("case {key} {{ return {ordinal}; }}"))
        .collect::<Vec<_>>()
        .join(" ");
    let source = format!(
        r#"
        pure funcra route(key: integer) -> integer {{
            match on key {{ {arms} case _ {{ return -1; }} }}
        }}
        print(route(-9223372036854775808), route(9223372036854775807),
              route(-4294967296), route(0), route(450), route(451), route(-1));
        "#,
    );
    let mut output = Vec::new();
    scarp::run(&source, &mut output).unwrap();
    assert_eq!(output, b"2 0 12 7 14 -1 -1\n");
}
