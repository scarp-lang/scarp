use scarp::diagnostics::DiagnosticKind;

const DEFS: &str = r#"
pure funcra vacancy<T>() -> list<T> { return [list:<T>]; }
pure funcra empty_array<T>() -> array<T, 0> { return [array:<T>]; }
pure funcra empty_map<T>() -> map<string,T> { return [map:<string,T>]; }
pure funcra same<T>(a:T,b:T)->boolean { return a == b; }
pure funcra pick<T>(values:list<T>=[list:<T>])->T { return values[0]; }
"#;

fn run(source: &str) -> String {
    let mut output = Vec::new();
    scarp::run(&format!("{DEFS}{source}"), &mut output).unwrap();
    String::from_utf8(output).unwrap()
}

#[test]
fn annotated_empty_literals_are_closed_type_evidence_without_evaluation() {
    assert_eq!(
        run(r#"
            print(same(vacancy(), [list:<boolean>]), same([array:<integer>], empty_array()));
            print(same(empty_map(), [map:<string, list<array<integer, 0>>>]));
            print(vacancy() == [list:<tuple<string, boolean>>]);
            print(vacancy() == (if false { [list:<integer>] } else { vacancy() }));
        "#),
        "true true\ntrue\ntrue\ntrue\n"
    );
}

#[test]
fn strict_intrinsic_result_and_cast_facts_guide_siblings_and_operators() {
    assert_eq!(
        run(r#"
            funcra hidden() -> unit {
                bind a = integer_abs(-4) + pick();
                bind b = pick() <= to_u32(9);
                bind c = to_u16(4) << pick();
                bind d = pick() == bigint_divmod(bigint("25"), bigint("4"));
            }
            print(if true { integer_abs(-10) } else { pick() });
        "#),
        "10\n"
    );
}

#[test]
fn nominal_applications_still_require_semantic_resolution_and_do_not_supply_fake_facts() {
    let source = format!("{DEFS}print(same(vacancy(), [list:<option<integer>>]));");
    assert_eq!(
        scarp::compile(&source).unwrap_err().kind,
        DiagnosticKind::GenericArguments
    );
    assert_eq!(
        run("print(same(vacancy::<option<integer>>(), [list:<option<integer>>]));"),
        "true\n"
    );
}

#[test]
fn user_shadowing_is_authoritative_and_bad_intrinsics_still_fail() {
    assert_eq!(
        run(r#"
            pure funcra integer_abs(x: integer) -> list<boolean> {
                return [list: x == 0];
            }
            print(vacancy() == integer_abs(0));
        "#),
        "false\n"
    );
    let source = format!("{DEFS}print(to_u32(\"wrong\") << pick());");
    assert_eq!(
        scarp::compile(&source).unwrap_err().kind,
        DiagnosticKind::TypeMismatch
    );
}
