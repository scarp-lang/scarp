use scarp::{
    diagnostics::{DiagnosticKind, Span},
    modules::{self, MemorySourceLoader},
};

fn module_loader(source: &str) -> MemorySourceLoader {
    let mut files = MemorySourceLoader::new();
    files
        .insert(
            "entry.srp",
            &format!("import \"support.srp\" as support;\n{source}"),
        )
        .unwrap();
    files
        .insert(
            "support.srp",
            "pub pure funcra identity(n: integer) -> integer { return n; }",
        )
        .unwrap();
    files
}

#[test]
fn nested_tuple_types_evaluate_in_direct_and_module_execution() {
    for &(label, source, _, _, expected) in CASES {
        let mut direct = Vec::new();
        scarp::run(source, &mut direct).unwrap();
        assert_eq!(direct, expected, "{label}: direct");

        let module =
            modules::compile_with_loader("entry.srp", &module_loader(source), Default::default())
                .unwrap();
        let mut output = Vec::new();
        module
            .execute(&mut output, &mut Vec::new(), Default::default())
            .unwrap();
        assert_eq!(output, direct, "{label}: module");
    }
}

#[test]
fn parenthesized_nested_type_points_to_opener_and_explains_tuple_syntax() {
    for &(label, valid, annotation, malformed, _) in CASES {
        let offset = valid.find(annotation).unwrap();
        let invalid = valid.replacen(annotation, malformed, 1);
        let direct = scarp::compile(&invalid).unwrap_err();
        assert_eq!(direct.kind, DiagnosticKind::UnexpectedToken, "{label}");
        assert_eq!(direct.span, Span::new(offset, offset + 1), "{label}");
        assert_eq!(&invalid[direct.span.start..direct.span.end], "(");
        assert!(direct.message.contains("expected a type name"), "{label}");
        assert_eq!(
            direct.help.as_deref(),
            Some("write tuple<T, U> for a tuple type; parentheses are for tuple values"),
            "{label}",
        );

        let Err(module) =
            modules::compile_with_loader("entry.srp", &module_loader(&invalid), Default::default())
        else {
            panic!("{label}: module accepted parenthesized type");
        };
        let local = module
            .sources
            .locate_span(module.diagnostic.span)
            .expect("type diagnostic points to the entry source");
        let prefix_length = "import \"support.srp\" as support;\n".len();
        assert_eq!(
            local.span,
            Span::new(prefix_length + offset, prefix_length + offset + 1),
            "{label}",
        );
        assert_eq!(module.diagnostic.kind, direct.kind, "{label}");
        assert_eq!(module.diagnostic.message, direct.message, "{label}");
        assert_eq!(module.diagnostic.help, direct.help, "{label}");
    }
}

type Case = (
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    &'static [u8],
);

const CASES: &[Case] = &[
    (
        "variant payload",
        r#"
        variant Packet { Data(tuple<integer, list<integer>>) }
        match on new Packet::Data((4, [list: 8])) {
            case Data(payload) { print(payload[0], payload[1][0]); }
        }
        "#,
        "tuple<integer, list<integer>>",
        "(integer, list<integer>)",
        b"4 8\n",
    ),
    (
        "fixed array element",
        r#"
        bind items: array<tuple<integer, string>, 1> = [array: (7, "ok")];
        print(items[0][0], items[0][1]);
        "#,
        "tuple<integer, string>",
        "(integer, string)",
        b"7 ok\n",
    ),
    (
        "map value and option lookup",
        r#"
        bind items: map<integer, tuple<integer, boolean>> = [map: 1: (7, true)];
        match on map_get(items, 1) {
            case Some(payload) { print(payload[0], payload[1]); }
            case None { assert(false); }
        }
        "#,
        "tuple<integer, boolean>",
        "(integer, boolean)",
        b"7 true\n",
    ),
    (
        "typed empty list",
        r#"
        bind items = [list: <tuple<integer, string>>];
        print(list_len(items));
        "#,
        "tuple<integer, string>",
        "(integer, string)",
        b"0\n",
    ),
];
