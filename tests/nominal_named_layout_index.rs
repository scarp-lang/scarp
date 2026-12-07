use scarp::{
    diagnostics::DiagnosticKind,
    types::{MAX_RECORD_FIELDS, MAX_VARIANT_CASES},
};
use std::fmt::Write as _;

fn run(source: &str) -> String {
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap_or_else(|error| panic!("{error} for {source}"));
    String::from_utf8(output).unwrap()
}

fn names(prefix: &str, length: usize) -> Vec<String> {
    (0..length)
        .map(|i| format!("{prefix}_{:02}", (length + 3 - i) % length))
        .collect()
}

fn record_program(length: usize) -> (String, Vec<String>) {
    let fields = names("common_field_prefix", length);
    let declaration = fields
        .iter()
        .map(|f| format!("{f}: integer"))
        .collect::<Vec<_>>()
        .join(", ");
    let values = fields
        .iter()
        .enumerate()
        .rev()
        .map(|(i, f)| format!("{f}: {i}"))
        .collect::<Vec<_>>()
        .join(", ");
    (
        format!("record Wide {{ {declaration} }}\nbind value = new Wide {{ {values} }};\n"),
        fields,
    )
}

fn variant_program(length: usize) -> (String, Vec<String>) {
    let cases = names("CommonCasePrefix", length);
    let declaration = cases
        .iter()
        .map(|f| format!("{f}(integer)"))
        .collect::<Vec<_>>()
        .join(", ");
    (format!("variant Wide {{ {declaration} }}\n"), cases)
}

#[test]
fn large_record_construction_access_and_destructure_keep_declaration_slots() {
    for length in [3, 6, 7, MAX_RECORD_FIELDS] {
        let (mut source, fields) = record_program(length);
        for field in &fields {
            writeln!(source, "print(value->{field});").unwrap();
        }
        writeln!(
            source,
            "bind {{{}: from_last, {}: from_first}} = value; print(from_last, from_first);",
            fields[length - 1],
            fields[0]
        )
        .unwrap();
        let mut expected = String::new();
        for value in 0..length {
            writeln!(expected, "{value}").unwrap();
        }
        writeln!(expected, "{} 0", length - 1).unwrap();
        assert_eq!(run(&source), expected);
        let kind = scarp::compile(&source).unwrap();
        let layout = kind.binding_types()[0].as_record().unwrap();
        assert_eq!(
            layout.fields().iter().map(|(k, _)| k).collect::<Vec<_>>(),
            fields.iter().collect::<Vec<_>>()
        );
    }
}

#[test]
fn large_variant_matches_indexed_cases_in_written_arm_order() {
    for length in [6, 7, MAX_VARIANT_CASES] {
        let (mut source, cases) = variant_program(length);
        source.push_str("pure funcra dispatch(value: variant Wide) -> tuple<integer, integer> { match on value {\n");
        for (i, tag) in cases.iter().enumerate().rev() {
            writeln!(source, "case {tag}(item) {{ return ({i}, item); }}").unwrap();
        }
        source.push_str("} }\n");
        for (i, tag) in cases.iter().enumerate() {
            writeln!(source, "bind (slot_{i}, pair_{i}) = dispatch(new Wide::{tag}({})); print(slot_{i}, pair_{i});", 3 * i + 1).unwrap();
        }
        let expected = (0..length)
            .map(|i| format!("{i} {}\n", 3 * i + 1))
            .collect::<String>();
        assert_eq!(run(&source), expected);
    }
}

#[test]
fn indexed_name_misses_keep_precise_source_spans() {
    let (record, fields) = record_program(MAX_RECORD_FIELDS);
    let source = format!("// 😀\n{record} print(value->{}_extra);", fields[0]);
    let error = scarp::compile(&source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::RecordField);
    assert_eq!(
        &source[error.span.start..error.span.end],
        format!("{}_extra", fields[0])
    );

    let (variant, _) = variant_program(MAX_VARIANT_CASES);
    let source = format!("// हिन्दी\n{variant} bind value = new Wide::MissingCase(1);");
    let error = scarp::compile(&source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::VariantCase);
    assert_eq!(&source[error.span.start..error.span.end], "MissingCase");
}
