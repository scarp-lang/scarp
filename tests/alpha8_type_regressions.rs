use scarp::{
    diagnostics::{Diagnostic, DiagnosticKind as Kind},
    modules::{self, MemorySourceLoader, ModuleLimits},
    ExecutionOptions,
};

const PRODUCERS: &str = r#"
pure funcra blank<T>() -> list<T> { return [list: <T>]; }
pure funcra singleton<T>(value: T) -> list<T> { return [list: value]; }
"#;
const KEEP_TUPLE: &str = r#"
pure funcra keep<T, U>(pair: tuple<list<T>, U>) -> list<T> { return pair[0]; }
"#;

fn source(declarations: &str, body: &str) -> String {
    format!("{PRODUCERS}\n{declarations}\n{body}")
}

fn runs(declarations: &str, body: &str, expected: &str) {
    let mut output = Vec::new();
    scarp::run(&source(declarations, body), &mut output).unwrap();
    assert_eq!(output, expected.as_bytes());
}

fn rejects(declarations: &str, body: &str, kind: Kind, message: &str) -> Diagnostic {
    let error = scarp::compile(&source(declarations, body)).unwrap_err();
    assert_eq!(error.kind, kind, "{error:?}");
    assert!(error.message.contains(message), "{error:?}");
    error
}

fn span_text(input: &str, span: scarp::diagnostics::Span) -> &str {
    &input[span.start..span.end]
}

#[test]
fn fixed_member_of_open_tuple_guides_nested_producer() {
    runs(
        KEEP_TUPLE,
        "bind value: list<integer> = keep((blank(), true)); print(list_len(value));",
        "0\n",
    );
}

#[test]
fn unbound_first_tuple_member_does_not_hide_known_second_member() {
    runs(
        "pure funcra keep<T, U>(pair: tuple<U, list<T>>) -> list<T> { return pair[1]; }",
        "bind value: list<boolean> = keep((31, blank())); print(list_len(value));",
        "0\n",
    );
}

#[test]
fn concrete_tuple_leaf_is_available_without_any_result_annotation() {
    runs(
        "pure funcra count<U>(pair: tuple<list<integer>, U>) -> integer { return list_len(pair[0]); }",
        "print(count((blank(), false)));",
        "0\n",
    );
}

#[test]
fn contextual_result_flows_through_nested_tuple_and_fixed_array() {
    runs(
        "pure funcra keep<T, U>(pair: tuple<array<list<T>, 2>, U>) -> array<list<T>, 2> { return pair[0]; }",
        "bind value: array<list<integer>, 2> = keep(([array: blank(), singleton(9)], false)); print(list_len(value[0]), value[1][0]);",
        "0 9\n",
    );
}

#[test]
fn partially_known_list_elements_are_projected_as_tuples() {
    runs(
        "pure funcra keep<T, U>(items: list<tuple<U, list<T>>>) -> list<T> { return items[0][1]; }",
        "bind value: list<integer> = keep([list: (true, blank()), (false, singleton(9))]); print(list_len(value));",
        "0\n",
    );
}

#[test]
fn partially_known_array_elements_are_projected_as_tuples() {
    runs(
        "pure funcra keep<T, U>(items: array<tuple<U, list<T>>, 2>) -> list<T> { return items[1][1]; }",
        "bind value: list<integer> = keep([array: (true, singleton(7)), (false, blank())]); print(list_len(value));",
        "0\n",
    );
}

#[test]
fn map_value_keeps_result_context_while_key_type_is_inferred() {
    runs(
        "pure funcra keep<K: MapKey, T>(items: map<K, list<T>>) -> list<T> { return map_values(items)[0]; }",
        "bind value: list<integer> = keep([map: 2: singleton(9), 1: blank()]); print(list_len(value));",
        "0\n",
    );
}

#[test]
fn map_projects_through_a_partially_known_aggregate_value() {
    runs(
        "pure funcra keep<U, T>(items: map<integer, tuple<U, list<T>>>) -> list<T> { return map_values(items)[0][1]; }",
        "bind value: list<integer> = keep([map: 1: (false, blank())]); print(list_len(value));",
        "0\n",
    );
}

#[test]
fn parenthesized_mixed_template_preserves_both_tuple_types() {
    runs(
        KEEP_TUPLE,
        "bind value: list<string> = keep((((blank()), 9))); print(list_len(value));",
        "0\n",
    );
}

#[test]
fn conditional_branches_receive_component_context_before_type_join() {
    runs(
        KEEP_TUPLE,
        r#"bind value: list<integer> = keep(if false { (blank(), true) } elif false { (blank(), true) } else { (singleton(7), false) }); print(value[0]);"#,
        "7\n",
    );
}

#[test]
fn named_argument_reordering_preserves_partially_known_parameter_shape() {
    runs(
        "pure funcra keep<T, U>(label: string, pair: tuple<U, list<T>>) -> list<T> { return pair[1]; }",
        r#"bind value: list<integer> = keep(pair: (true, blank()), label: "tag"); print(list_len(value));"#,
        "0\n",
    );
}

#[test]
fn known_member_flows_to_another_nested_generic_call() {
    runs(
        r#"pure funcra forward<T>(value: list<T>) -> list<T> { return value; }
           pure funcra keep<T, U>(pair: tuple<list<T>, U>) -> list<T> { return pair[0]; }"#,
        "bind value: list<integer> = keep((forward(blank()), true)); print(list_len(value));",
        "0\n",
    );
}

#[test]
fn builtin_variant_payload_supplies_context_to_a_mixed_template_call() {
    runs(
        KEEP_TUPLE,
        "bind result = new option<list<integer>>::Some(keep((blank(), false))); match on result { case None { print(99); } case Some(items) { print(list_len(items)); } }",
        "0\n",
    );
}

#[test]
fn return_annotation_supplies_context_to_mixed_template_in_function_body() {
    runs(
        KEEP_TUPLE,
        r#"pure funcra result_items() -> list<integer> { return keep((blank(), "tag")); }
           print(list_len(result_items()));"#,
        "0\n",
    );
}

#[test]
fn default_parameter_expression_supplies_mixed_template_context() {
    runs(
        KEEP_TUPLE,
        r#"pure funcra use(items: list<integer> = keep((blank(), false))) -> integer { return list_len(items); }
           print(use());"#,
        "0\n",
    );
}

#[test]
fn mixed_template_works_across_qualified_module_calls() {
    let entry = r#"import "lib.srp" as lib;
        bind value: list<integer> = lib.keep((lib.blank(), false));
        print(list_len(value));"#;
    let library = format!(
        "{}\n{}",
        PRODUCERS.replace("pure funcra blank", "pub pure funcra blank"),
        KEEP_TUPLE.replace("pure funcra keep", "pub pure funcra keep"),
    );
    let mut loader = MemorySourceLoader::new();
    loader.insert("main.srp", entry).unwrap();
    loader.insert("lib.srp", library).unwrap();
    let linked =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    linked
        .execute(&mut out, &mut err, ExecutionOptions::default())
        .unwrap();
    assert_eq!(out, b"0\n");
    assert!(err.is_empty());
}

#[test]
fn mixed_template_does_not_guess_an_unbound_member() {
    rejects(
        KEEP_TUPLE,
        "bind value: list<integer> = keep((blank(), blank()));",
        Kind::GenericArguments,
        "cannot infer type parameter T",
    );
}

#[test]
fn wholly_unconstrained_result_does_not_invent_a_context() {
    rejects(
        KEEP_TUPLE,
        "bind value = keep((blank(), true));",
        Kind::GenericArguments,
        "cannot infer type parameter T",
    );
}

#[test]
fn mismatched_fixed_array_length_does_not_project_element_context() {
    rejects(
        "pure funcra keep<T, U>(pair: tuple<array<list<T>, 2>, U>) -> list<T> { return pair[0][0]; }",
        "bind value: list<integer> = keep(([array: blank()], true));",
        Kind::GenericArguments,
        "cannot infer type parameter T",
    );
}

#[test]
fn mismatched_tuple_arity_does_not_project_component_context() {
    rejects(
        KEEP_TUPLE,
        "bind value: list<integer> = keep((blank(), true, false));",
        Kind::GenericArguments,
        "cannot infer type parameter T",
    );
}

#[test]
fn projected_context_does_not_override_explicit_type_arguments() {
    rejects(
        KEEP_TUPLE,
        "bind value: list<integer> = keep((blank::<boolean>(), true));",
        Kind::TypeMismatch,
        "list",
    );
}

#[test]
fn inferred_sibling_still_must_satisfy_constraint() {
    rejects(
        "pure funcra keep<T, U: Numeric>(pair: tuple<list<T>, U>) -> list<T> { return pair[0]; }",
        "bind value: list<integer> = keep((blank(), true));",
        Kind::GenericArguments,
        "U requires Numeric",
    );
}

#[test]
fn invalid_result_context_does_not_supply_a_constrained_parameter() {
    rejects(
        "pure funcra keep<T: Numeric, U>(pair: tuple<list<T>, U>) -> list<T> { return pair[0]; }",
        "bind value: list<boolean> = keep((blank(), true));",
        Kind::GenericArguments,
        "cannot infer type parameter T",
    );
}

#[test]
fn projected_member_does_not_waive_cross_argument_consistency() {
    rejects(
        "pure funcra keep<T, U>(pair: tuple<list<T>, U>, witness: U) -> list<T> { return pair[0]; }",
        "bind value: list<integer> = keep((blank(), true), 7);",
        Kind::GenericArguments,
        "conflicting types for U",
    );
}

#[test]
fn option_exhaustiveness_points_at_subject_not_type_application() {
    let input =
        "bind value = new option<integer>::Some(9); match on value { case Some(n) { print(n); } }";
    let error = scarp::compile(input).unwrap_err();
    assert_eq!(error.kind, Kind::MatchCoverage);
    assert!(error.message.contains("missing None"));
    assert_eq!(error.related.len(), 1);
    assert_eq!(span_text(input, error.related[0].span), "value");
    assert!(error.related[0].message.contains("option<integer>"));
}

#[test]
fn result_exhaustiveness_points_at_inline_subject() {
    let input = r#"match on new result<integer, string>::Ok(4) { case Ok(n) { print(n); } }"#;
    let error = scarp::compile(input).unwrap_err();
    assert_eq!(error.kind, Kind::MatchCoverage);
    assert!(error.message.contains("missing Err"));
    assert_eq!(error.related.len(), 1);
    assert_eq!(
        span_text(input, error.related[0].span),
        "new result<integer, string>::Ok(4)"
    );
    assert!(error.related[0].message.contains("result<integer, string>"));
}

#[test]
fn unknown_builtin_case_cites_subject_at_its_use() {
    let input = "bind value = array_get([array: 5], 0); match on value { case Ready {} case _ {} }";
    let error = scarp::compile(input).unwrap_err();
    assert_eq!(error.kind, Kind::VariantCase);
    assert_eq!(span_text(input, error.span), "Ready");
    assert_eq!(span_text(input, error.related[0].span), "value");
    assert!(error.related[0].message.contains("option<integer>"));
}

#[test]
fn unknown_nominal_case_cites_real_declaration() {
    let input = "variant State { Empty, Count(integer) } bind value = new State::Empty(); match on value { case Ready {} case _ {} }";
    let error = scarp::compile(input).unwrap_err();
    assert_eq!(error.kind, Kind::VariantCase);
    assert_eq!(span_text(input, error.span), "Ready");
    assert!(span_text(input, error.related[0].span).contains("State"));
    assert_eq!(error.related[0].message, "variant declared here");
}

#[test]
fn missing_nominal_case_cites_real_declaration() {
    let input = "variant State { Empty, Count(integer) } bind value = new State::Empty(); match on value { case Empty {} }";
    let error = scarp::compile(input).unwrap_err();
    assert_eq!(error.kind, Kind::MatchCoverage);
    assert!(error.message.contains("missing Count"));
    assert!(span_text(input, error.related[0].span).contains("State"));
    assert_eq!(error.related[0].message, "variant declared here");
}

#[test]
fn builtin_match_coverage_checks_still_accept_an_exhaustive_match() {
    runs(
        "",
        "bind value = new result<integer, boolean>::Err(false); match on value { case Ok(n) { print(n); } case Err(flag) { print(flag); } }",
        "false\n",
    );
}

#[test]
fn duplicate_builtin_case_cites_previous_case_not_subject() {
    let input = "bind value = new option<integer>::None(); match on value { case None {} case None {} case _ {} }";
    let error = scarp::compile(input).unwrap_err();
    assert_eq!(error.kind, Kind::MatchCoverage);
    assert_eq!(span_text(input, error.span), "None");
    assert_eq!(span_text(input, error.related[0].span), "None");
    assert!(error.related[0].span.start < error.span.start);
}

#[test]
fn fill_unit_seed_points_at_the_seed_not_a_valid_count() {
    let input = "funcra no_value() -> unit {} bind item = array_fill(no_value(), 2);";
    let error = scarp::compile(input).unwrap_err();
    assert_eq!(error.kind, Kind::InvalidReturn);
    assert_eq!(span_text(input, error.span), "no_value()");
}

#[test]
fn even_a_zero_length_fill_requires_a_real_element_type() {
    let input = "funcra no_value() -> unit {} bind item = array_fill(no_value(), 0);";
    let error = scarp::compile(input).unwrap_err();
    assert_eq!(error.kind, Kind::InvalidReturn);
    assert_eq!(span_text(input, error.span), "no_value()");
}

#[test]
fn array_fill_shape_diagnostic_records_both_seed_and_call() {
    let input = "bind seed = array_fill(false, 4096); bind nested = array_fill(seed, 16);";
    let error = scarp::compile(input).unwrap_err();
    assert_eq!(error.kind, Kind::ArrayLimit);
    assert_eq!(span_text(input, error.span), "array_fill(seed, 16)");
    assert_eq!(span_text(input, error.related[0].span), "seed");
    assert!(error.message.contains("shape"));
}

#[test]
fn maximum_length_is_accepted_but_next_length_is_diagnosed_at_count() {
    runs("", "print(array_len(array_fill(false, 4096)));", "4096\n");
    let input = "bind item = array_fill(false, 4097);";
    let error = scarp::compile(input).unwrap_err();
    assert_eq!(error.kind, Kind::ArrayLimit);
    assert_eq!(span_text(input, error.span), "4097");
    assert!(error.message.contains("4096"));
    assert!(error.related.is_empty());
}

#[test]
fn huge_nonliteral_count_retains_literal_diagnostic() {
    let input = "bind item = array_fill(0, 9223372036854775807 - 1);";
    let error = scarp::compile(input).unwrap_err();
    assert_eq!(error.kind, Kind::ArrayLimit);
    assert_eq!(span_text(input, error.span), "9223372036854775807 - 1");
    assert!(error.message.contains("literal length"));
}

#[test]
fn array_fill_noninteger_count_keeps_type_mismatch() {
    let input = "bind item = array_fill(0, false);";
    let error = scarp::compile(input).unwrap_err();
    assert_eq!(error.kind, Kind::TypeMismatch);
    assert_eq!(span_text(input, error.span), "false");
}

#[test]
fn legal_zero_length_fill_preserves_nested_element_type() {
    runs(
        "",
        "bind seed = array_fill(false, 4096); bind nested: array<array<boolean, 4096>, 0> = array_fill(seed, 0); print(array_len(nested));",
        "0\n",
    );
}

#[test]
fn homogeneous_collection_siblings_supply_context_without_annotations() {
    runs(
        "",
        "bind values = [list: blank(), [list: 7]]; print(list_len(values[0]), values[1][0]);",
        "0 7\n",
    );
    runs(
        "",
        "bind values = [array: ([list: true], blank()), ([list: false], [list: 9])]; print(list_len(values[0][1]), values[1][1][0]);",
        "0 9\n",
    );
}

#[test]
fn map_keys_and_values_discover_sibling_types_independently() {
    let input = source(
        "pure funcra choose<T: MapKey>(items: list<T>) -> T { return items[0]; }",
        "bind values = [map: choose(blank()): [list: 7], 2: blank()];",
    );
    scarp::compile(&input).expect("key and value have separate sibling witnesses");
    runs(
        "",
        "bind values = [map: 1: [list: 7], 2: blank()]; print(list_len(map_values(values)[1]));",
        "0\n",
    );
}

#[test]
fn explicit_types_and_conflicting_witnesses_remain_strict() {
    runs(
        "",
        "bind values = [array: blank::<integer>(), [list: 7]]; print(list_len(values[0]));",
        "0\n",
    );
    rejects(
        "",
        "bind values = [list: blank(), [list: 7], [list: true]];",
        Kind::GenericArguments,
        "cannot infer type parameter T",
    );
    rejects(
        "",
        "bind values = [list: blank::<boolean>(), [list: 7]];",
        Kind::TypeMismatch,
        "list<integer>",
    );
    rejects(
        "",
        "bind values: list<list<boolean>> = [list: blank(), [list: 7]];",
        Kind::TypeMismatch,
        "list<integer>",
    );
}

#[test]
fn inferred_context_does_not_override_an_incompatible_explicit_sibling() {
    rejects(
        "",
        "bind values = [list: blank(), blank::<boolean>(), [list: 7]];",
        Kind::TypeMismatch,
        "list<boolean>",
    );
}

#[test]
fn a_wide_nested_literal_is_a_witness_for_an_unresolved_generic() {
    let leaf = (0..128).map(|_| "7").collect::<Vec<_>>().join(", ");
    let mut concrete = format!("[list: {leaf}]");
    for _ in 0..5 {
        concrete = format!("[list: {concrete}]");
    }
    runs(
        "",
        &format!("bind values = [list: blank(), {concrete}]; print(list_len(values[0]));"),
        "0\n",
    );
}

#[test]
fn map_siblings_contextualize_named_calls_and_conditional_results() {
    let declarations = r#"
        pure funcra key<K: MapKey>(choices: list<K>, tag: boolean = false) -> K {
            return choices[0];
        }
        pure funcra forward<T>(items: list<T>, tag: boolean = true) -> list<T> {
            return items;
        }
    "#;
    let key = "key(choices: if true { blank() } else { blank() })";
    let value = "forward(items: if false { blank() } else { blank() })";
    let good = format!("bind values = [map: {key}: [list: 7], 2: {value}];");
    scarp::compile(&source(declarations, &good)).expect("both map channels supply context");
    rejects(
        declarations,
        &format!("bind values = [map: {key}: [list: 7]];"),
        Kind::GenericArguments,
        "cannot infer type parameter T",
    );
    rejects(
        declarations,
        &format!("bind values = [map: 2: {value}];"),
        Kind::GenericArguments,
        "cannot infer type parameter T",
    );
}
