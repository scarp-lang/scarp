//! Structural type identity must agree with the semantic registry even when
//! identical nominal definitions arrive via aliases of different lengths.

use scarp::{
    diagnostics::DiagnosticKind,
    modules::{self, MemorySourceLoader, ModuleProgram},
};
use std::{collections::HashSet, hash::Hasher};

const ORIGINAL: &str = r#"
pub record Panel { count: integer }
pub variant Mode { Idle, Run(integer) }
"#;

fn wrapped_type(prefix: &str) -> String {
    format!(
        "tuple<
            tuple<option<record {prefix}.Panel>, integer>,
            array<option<record {prefix}.Panel>, 1>,
            list<option<record {prefix}.Panel>>,
            map<string, result<option<record {prefix}.Panel>, variant {prefix}.Mode>>
        >"
    )
}

fn value(prefix: &str) -> String {
    let none = format!("new option<record {prefix}.Panel>::None()");
    let some =
        format!("new option<record {prefix}.Panel>::Some(new {prefix}.Panel {{ count: 7 }})");
    let mode = format!(
        "new result<option<record {prefix}.Panel>, variant {prefix}.Mode>::Err(new {prefix}.Mode::Idle())"
    );
    format!(r#"(({some}, 3), [array: {none}], [list: {some}], [map: "state": {mode}])"#)
}

fn linked(body: &str, remote_module: &str) -> Result<ModuleProgram, modules::ModuleDiagnostic> {
    let mut loader = MemorySourceLoader::new();
    loader
        .insert(
            "main.srp",
            format!(r#"import "original.srp" as a; import "remote.srp" as remote; {body}"#),
        )
        .unwrap();
    loader.insert("original.srp", ORIGINAL).unwrap();
    loader.insert("remote.srp", remote_module).unwrap();
    modules::compile_with_loader("main.srp", &loader, Default::default())
}

fn remote_same_definition() -> String {
    let shape = wrapped_type("different_alias");
    let value = value("different_alias");
    format!(
        r#"import "original.srp" as different_alias;
        pub pure funcra fetch() -> {shape} {{ return {value}; }}"#
    )
}

#[test]
fn equivalent_wrappers_have_equal_source_and_canonical_registry_identities() {
    let local = value("a");
    let module = linked(
        &format!("bind local = {local}; bind imported = remote.fetch();"),
        &remote_same_definition(),
    )
    .unwrap();
    let program = module.program();
    let [expected, actual] = program.binding_types() else {
        panic!("unexpected top-level bindings");
    };
    assert_ne!(
        expected.to_string().len(),
        actual.to_string().len(),
        "this fixture must exercise different spelling sizes"
    );
    assert_eq!(program.binding_type_ids()[0], program.binding_type_ids()[1]);
    assert_eq!(expected, actual);
    assert_eq!(HashSet::from([expected, actual]).len(), 1);

    let expected_members = expected.tuple_elements().unwrap();
    let actual_members = actual.tuple_elements().unwrap();
    assert_eq!(expected_members.len(), 4);
    for (left, right) in expected_members.iter().zip(actual_members) {
        assert_ne!(left.to_string(), right.to_string());
        assert_eq!(left, right);
        let mut a = std::collections::hash_map::DefaultHasher::new();
        let mut b = std::collections::hash_map::DefaultHasher::new();
        std::hash::Hash::hash(left, &mut a);
        std::hash::Hash::hash(right, &mut b);
        assert_eq!(a.finish(), b.finish());
    }
}

#[test]
fn structural_aliases_agree_at_annotations_runtime_comparisons_and_generic_calls() {
    let local = value("a");
    let shape = wrapped_type("a");
    let module = linked(
        &format!(
            r#"
            pure funcra agree<T>(left: T, right: T) -> boolean {{ return left == right; }}
            bind local = {local};
            bind imported: {shape} = remote.fetch();
            print(local == imported);
            print(agree(local, imported));
            "#
        ),
        &remote_same_definition(),
    )
    .unwrap();
    assert_eq!(module.program().generic_specialization_count(), 1);
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    module
        .execute(&mut stdout, &mut stderr, Default::default())
        .unwrap();
    assert_eq!(stdout, b"true\ntrue\n");
    assert!(stderr.is_empty());
}

#[test]
fn identically_shaped_unrelated_nominal_declarations_stay_distinct_when_wrapped() {
    let local = value("a");
    let shape = wrapped_type("a");
    let remote = format!(
        r#"{ORIGINAL}
        pub pure funcra fetch() ->
            list<result<option<record Panel>, variant Mode>> {{
            return [list: new result<option<record Panel>, variant Mode>::Err(new Mode::Idle())];
        }}"#
    );
    let error = linked(
        "bind mismatch: list<result<option<record a.Panel>, variant a.Mode>> = remote.fetch();",
        &remote,
    )
    .unwrap_err();
    assert_eq!(error.diagnostic.kind, DiagnosticKind::TypeMismatch);

    // Rejected identities still include structural arity and fixed length.
    let fixtures = [
        String::from("bind mismatch: array<option<record a.Panel>, 0> = remote.fetch()[1];"),
        format!("bind mismatch: tuple<integer, {shape}> = {local};"),
        String::from(
            "bind mismatch: map<boolean, result<option<record a.Panel>, variant a.Mode>> = remote.fetch()[3];",
        ),
    ];
    for source in fixtures {
        let error = linked(&source, &remote_same_definition()).unwrap_err();
        assert_eq!(
            error.diagnostic.kind,
            DiagnosticKind::TypeMismatch,
            "{source}"
        );
    }
}
