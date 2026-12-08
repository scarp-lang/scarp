use scarp::diagnostics::DiagnosticKind as Kind;

const COMMON: &str = r#"
    pure funcra absent<T>(items: list<T> = [list: <T>]) -> T { return items[0]; }
    pure funcra identity<T>(value: T) -> T { return value; }
"#;

fn source(statement: &str) -> String {
    format!("{COMMON}\n{statement}")
}

#[test]
fn integer_cases_supply_result_context_for_a_nested_generic_subject() {
    let program = source(
        r#"
        match on ((identity(if true { -15 } else { absent() }))) {
            case 15 { print("wrong"); }
            case -0xf { print("radix"); }
            case _ { print("fallback"); }
        }
    "#,
    );
    let mut output = Vec::new();
    scarp::run(&program, &mut output).unwrap();
    assert_eq!(output, b"radix\n");
}

#[test]
fn text_cases_choose_string_and_preserve_lazy_unicode_subject_evaluation() {
    let program = source(
        r#"
        funcra word() -> string { print("once"); return "नमस्ते"; }
        match on if false { absent() } else { word() } {
            case "hello" { print("wrong"); }
            case "नमस्ते" { print("matched"); }
            case _ { print("fallback"); }
        }
    "#,
    );
    let mut output = Vec::new();
    scarp::run(&program, &mut output).unwrap();
    assert_eq!(output, "once\nmatched\n".as_bytes());
}

#[test]
fn direct_result_only_subject_is_typed_but_not_executed_by_check() {
    for cases in [r#"case 1 {} case _ {}"#, r#"case "x" {} case _ {}"#] {
        let program = source(&format!("match on absent() {{ {cases} }}"));
        assert!(
            scarp::compile(&program)
                .unwrap()
                .generic_specialization_count()
                > 0
        );
    }
}

#[test]
fn wildcard_mixed_types_and_nominal_tags_do_not_supply_scalar_context() {
    for cases in [
        "case _ {}",
        r#"case 1 {} case "1" {} case _ {}"#,
        "case Some(_) {} case None {}",
    ] {
        let error =
            scarp::compile(&source(&format!("match on absent() {{ {cases} }}"))).unwrap_err();
        assert_eq!(error.kind, Kind::GenericArguments, "{cases}: {error:?}");
    }
}

#[test]
fn a_contextual_subject_still_obeys_existing_case_coverage_and_type_checks() {
    let duplicate = scarp::compile(&source(
        "match on absent() { case 8 {} case 0x8 {} case _ {} }",
    ))
    .unwrap_err();
    assert_eq!(duplicate.kind, Kind::MatchCoverage);
    assert!(duplicate.message.contains("duplicate"));
    let missing = scarp::compile(&source("match on absent() { case 8 {} }")).unwrap_err();
    assert_eq!(missing.kind, Kind::MatchCoverage);
    assert!(missing.message.contains("requires case _"));
    let wrong = scarp::compile(&source(
        "match on absent::<string>() { case 8 {} case _ {} }",
    ))
    .unwrap_err();
    assert_eq!(wrong.kind, Kind::TypeMismatch);
}
