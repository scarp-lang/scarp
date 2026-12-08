//! Related spans identify the actual named declarations, even when a
//! mismatched type occurs under user-visible structural containers.

use scarp::{
    diagnostics::DiagnosticKind,
    modules::{self, MemorySourceLoader, ModuleDiagnostic},
};

const IMPORTS: &str = r#"import "a.srp" as a; import "b.srp" as b;"#;
const LEFT: &str = "// पहला module\r\npub record Panel { count: integer }\r\npub variant Mode { Idle, Run(integer) }\r\n";
const RIGHT: &str =
    "// Другой файл 🌍\npub variant Mode { Idle, Run(integer) }\npub record Panel { count: integer }\n";

fn loader(body: &str) -> MemorySourceLoader {
    let mut loader = MemorySourceLoader::new();
    loader
        .insert("main.srp", format!("{IMPORTS}\n{body}"))
        .unwrap();
    loader.insert("a.srp", LEFT).unwrap();
    loader.insert("b.srp", RIGHT).unwrap();
    loader
}

fn failure(body: &str) -> ModuleDiagnostic {
    let error =
        modules::compile_with_loader("main.srp", &loader(body), Default::default()).unwrap_err();
    assert_eq!(
        error.diagnostic.kind,
        DiagnosticKind::TypeMismatch,
        "{error:?}"
    );
    error
}

fn assert_related_declarations(
    error: &ModuleDiagnostic,
    expected: (&str, usize, &str),
    actual: (&str, usize, &str),
) {
    let notes: Vec<_> = error
        .diagnostic
        .related
        .iter()
        .filter_map(|related| {
            if !related.message.contains("type is declared here")
                || related.message.contains("binding's")
            {
                return None;
            }
            let location = error.sources.locate_span(related.span).unwrap();
            let file = &error.sources.files()[location.source];
            let original = error.sources.source(location.source).unwrap();
            let local_span = location.span;
            Some((
                file.name.as_str(),
                location.start.line,
                &original[local_span.start..local_span.end],
            ))
        })
        .collect();
    assert_eq!(notes, [expected, actual], "{error:?}");
}

#[test]
fn declaration_spans_under_tuple_list_and_option_use_each_defining_file() {
    let error = failure(
        r#"bind item: tuple<integer, list<option<record a.Panel>>> =
           (1, [list: <option<record b.Panel>>]);"#,
    );
    assert_related_declarations(&error, ("a.srp", 2, "Panel"), ("b.srp", 3, "Panel"));
}

#[test]
fn result_error_arm_under_empty_array_and_map_retains_variant_identity() {
    let error = failure(
        r#"bind item: map<string, array<result<option<record a.Panel>, variant a.Mode>, 0>> =
           [map: <string, array<result<option<record a.Panel>, variant b.Mode>, 0>>];"#,
    );
    assert_related_declarations(&error, ("a.srp", 3, "Mode"), ("b.srp", 2, "Mode"));
}

#[test]
fn first_differing_nominal_position_is_stable_and_equal_leaves_are_skipped() {
    let error = failure(
        r#"bind item: tuple<record a.Panel, result<variant a.Mode, record b.Panel>> =
           (new a.Panel {count: 7}, new result<variant b.Mode, record a.Panel>::Ok(new b.Mode::Idle()));"#,
    );
    assert_related_declarations(&error, ("a.srp", 3, "Mode"), ("b.srp", 2, "Mode"));
}

#[test]
fn primitive_and_container_shape_mismatches_do_not_claim_nominal_definitions() {
    for source in [
        "bind item: option<integer> = new option<string>::None();",
        "bind item: result<integer, string> = new option<string>::None();",
        r#"bind item: array<record a.Panel, 2> = [array: new b.Panel { count: 1 }];"#,
        r#"bind item: tuple<record a.Panel, integer> = (new b.Panel { count: 1 }, 2, 3);"#,
    ] {
        let err = failure(source);
        assert_eq!(err.diagnostic.related.len(), 1, "{err:?}");
        assert_eq!(
            err.diagnostic.related[0].message,
            "the binding's type is declared here"
        );
    }
}
