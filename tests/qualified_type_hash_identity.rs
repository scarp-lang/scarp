use scarp::{
    modules::{self, MemorySourceLoader},
    types::{PrimitiveType, SourceType},
};
use std::collections::HashSet;

fn parameter(program: &modules::ModuleProgram, name: &str) -> SourceType {
    program
        .functions_in(0)
        .unwrap()
        .find(|(symbol, _)| symbol.name == name)
        .unwrap()
        .1
        .parameters[0]
        .kind
        .clone()
}

#[test]
fn hash_lookup_respects_alias_independent_identity_in_every_structural_container() {
    let mut loader = MemorySourceLoader::new();
    loader
        .insert("record.srp", "pub record Item { value: integer }")
        .unwrap();
    loader
        .insert("other.srp", "pub record Item { value: integer }")
        .unwrap();
    loader
        .insert(
            "main.srp",
            r#"
        import "record.srp" as a;
        import "record.srp" as longer_alias;
        import "other.srp" as other;

        pure funcra first(x: option<record a.Item>) -> option<record a.Item> { return x; }
        pure funcra same(x: option<record longer_alias.Item>)
            -> option<record longer_alias.Item> { return x; }
        pure funcra different(x: option<record other.Item>)
            -> option<record other.Item> { return x; }
        "#,
        )
        .unwrap();
    let program = modules::compile_with_loader("main.srp", &loader, Default::default()).unwrap();
    let a = parameter(&program, "first");
    let alias = parameter(&program, "same");
    let other = parameter(&program, "different");

    type Constructor = fn(SourceType) -> Option<SourceType>;
    let shapes: [(&str, Constructor); 4] = [
        ("tuple", |t| {
            SourceType::tuple(vec![t, SourceType::from(PrimitiveType::Boolean)])
        }),
        ("array", |t| SourceType::array(t, 2)),
        ("list", |t| SourceType::list(t)),
        ("map", |t| {
            SourceType::map(SourceType::from(PrimitiveType::String), t)
        }),
    ];
    for (name, make) in shapes {
        let first = make(a.clone()).unwrap();
        let aliased = make(alias.clone()).unwrap();
        let distinct = make(other.clone()).unwrap();
        assert_eq!(first, aliased, "{name}");
        assert_ne!(first, distinct, "{name}");

        let mut set = HashSet::from([first]);
        assert!(
            set.contains(&aliased),
            "equal aliases must hash alike: {name}"
        );
        assert!(!set.insert(aliased), "aliases must deduplicate: {name}");
        assert!(
            set.insert(distinct),
            "distinct nominal values must stay distinct: {name}"
        );
        assert_eq!(set.len(), 2, "{name}");
    }
    assert_ne!(
        SourceType::array(a.clone(), 2).unwrap(),
        SourceType::array(alias.clone(), 3).unwrap(),
        "array lengths are part of identity"
    );
    assert_ne!(
        SourceType::tuple(vec![a, SourceType::from(PrimitiveType::Boolean)]).unwrap(),
        SourceType::tuple(vec![SourceType::from(PrimitiveType::Boolean), alias]).unwrap(),
        "tuple member order is part of identity"
    );
}
