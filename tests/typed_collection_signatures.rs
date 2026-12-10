use std::collections::BTreeMap;

use scarp::{
    ast::ExpressionKind,
    diagnostics::DiagnosticKind,
    modules::{self, MemorySourceLoader, ModuleLimits},
    resolver::ResolvedProgram,
    types::{FunctionEffect, PrimitiveType, TypeId, TypeKind, TypeLimits},
    ExecutionOptions,
};

fn checked_calls(program: &ResolvedProgram) -> BTreeMap<String, Vec<TypeId>> {
    let registry = program.type_registry();
    let mut signatures = BTreeMap::<String, Vec<TypeId>>::new();
    for expression in program.typed_expressions() {
        let nodes: Vec<_> = expression.nodes().collect();
        for node in &nodes {
            let ExpressionKind::UserCall {
                name, arguments, ..
            } = node.syntax
            else {
                continue;
            };
            if !["array_", "list_", "map_"]
                .iter()
                .any(|prefix| name.starts_with(prefix))
            {
                continue;
            }
            let signature = node.call_signature.expect("collection call has a type");
            let Some(TypeKind::Function {
                parameters,
                result,
                effect,
            }) = registry.get(signature)
            else {
                panic!("{name} must have a function type");
            };
            assert!(
                parameters
                    .iter()
                    .copied()
                    .eq(arguments.iter().map(|arg| nodes[arg.expression].kind)),
                "{name}"
            );
            assert_eq!(*result, node.kind, "{name}");
            assert_eq!(*effect, FunctionEffect::Pure, "{name}");
            signatures.entry(name.clone()).or_default().push(signature);
        }
    }
    signatures
}

#[test]
fn signatures_preserve_exact_shapes_and_optional_return_values() {
    let program = scarp::compile(
        r#"
        bind a = [array: 1,2];
        bind b = [array: 1,2,3];
        bind ar = array_reverse(a);
        bind br = array_reverse(b);
        bind swapped = array_swap(a,0,1);
        bind selected = array_get(a,0);
        bind batch = [list: 7,8];
        bind after = list_push(batch,9);
        bind popped = list_remove(after,1);
        bind replaced = list_set(batch,0,8);
        bind pair = list_swap(batch,0,1);
        bind d = [map: "one": 1, "two": 2];
        bind keys = map_keys(d);
        bind values = map_values(d);
        bind found = map_get(d,"one");
        bind got = map_get_or(d,"missing",0);
        bind updated = map_set(d,"one",7);
    "#,
    )
    .unwrap();
    let calls = checked_calls(&program);
    assert_eq!(calls.len(), 12);
    assert_ne!(calls["array_reverse"][0], calls["array_reverse"][1]);
    assert_eq!(calls["list_push"], calls["list_remove"]);
    assert_eq!(calls["list_set"], calls["list_swap"]);
    assert_ne!(calls["map_keys"], calls["map_values"]);
    assert_ne!(calls["map_set"], calls["map_get_or"]);

    let registry = program.type_registry();
    let Some(TypeKind::Function { result, .. }) = registry.get(calls["map_get"][0]) else {
        unreachable!()
    };
    assert!(matches!(
        registry.get(*result), Some(TypeKind::Applied { arguments, .. })
            if arguments.as_ref() == [PrimitiveType::Integer.id()]
    ));
}

#[test]
fn one_shape_reuses_its_slot_and_distinct_operations_report_budget_at_call() {
    let same = "bind list = [list: 1]; print(list_push(list,2), list_remove(list,0));";
    let distinct = "bind list = [list: 1]; print(list_push(list,2), list_len(list));";
    let bound = scarp::compile(same).unwrap().type_registry().len();
    let limits = TypeLimits {
        max_types: bound,
        ..TypeLimits::default()
    };
    scarp::compile_with_type_limits(same, limits).unwrap();
    let error = scarp::compile_with_type_limits(distinct, limits).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::TypeComplexity);
    assert_eq!(
        &distinct[error.span.start..error.span.end],
        "list_len(list)"
    );

    let source = "bind list = [list: 1]; print(list_set(list,0,2));";
    let error = scarp::compile_with_type_limits(
        source,
        TypeLimits {
            max_arity: 2,
            ..TypeLimits::default()
        },
    )
    .unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::TypeComplexity);
    assert_eq!(
        &source[error.span.start..error.span.end],
        "list_set(list,0,2)"
    );
}

#[test]
fn imported_collection_calls_keep_exact_public_host_and_cli_behavior() {
    let main = r#"import "data.srp" as data;
        bind current = data.entries();
        bind saved = map_set(current, "apricot", 8);
        print(map_get_or(saved,"apricot",0),map_get_or(current,"apricot",0));"#;
    let dependency = r#"pub pure funcra entries() -> map<string,integer> {
        return [map: "apricot": 4]; }"#;
    let mut loader = MemorySourceLoader::new();
    loader.insert("main.srp", main).unwrap();
    loader.insert("data.srp", dependency).unwrap();
    let linked =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    linked
        .execute(&mut out, &mut err, ExecutionOptions::default())
        .unwrap();
    assert!(err.is_empty());
    assert_eq!(out, b"8 4\n");

    let root = std::env::temp_dir().join(format!(
        "scarp-collection-signatures-{}",
        std::process::id()
    ));
    std::fs::create_dir(&root).unwrap();
    std::fs::write(root.join("main.srp"), main).unwrap();
    std::fs::write(root.join("data.srp"), dependency).unwrap();
    let command = std::process::Command::new(env!("CARGO_BIN_EXE_scarp"))
        .arg("exec")
        .arg(root.join("main.srp"))
        .output();
    std::fs::remove_dir_all(root).unwrap();
    let result = command.unwrap();
    assert!(result.status.success(), "{result:?}");
    assert!(result.stderr.is_empty());
    assert_eq!(result.stdout, out);
}
