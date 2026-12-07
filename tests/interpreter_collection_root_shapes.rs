use scarp::{compile, interpreter::execute};

#[test]
fn allocation_paths_share_validated_root_types_without_altering_nested_values() {
    let source = r#"
        bind a = [array: "a", "b"];
        bind b = array_fill("c", 2);
        bind c = array_concat(a, b);
        bind values = [list: [array: "left", "right"], array_get_or([array: a, b], 0, b)];
        bind m = [map: 2: [array: "r", "s"], 1: a];
        bind keys = map_keys(m);
        bind ordered = map_values(m);
        print(c[2], values[0][1], values[1][0]);
        print(keys[0], ordered[0][1], ordered[1][1]);
    "#;
    let program = compile(source).unwrap();
    let mut stdout = Vec::new();
    execute(&program, &mut stdout).unwrap();
    assert_eq!(stdout, b"c right a\n1 b s\n");
}

#[test]
fn a_nested_aggregate_does_not_pick_its_parents_resolved_shape() {
    let source = r#"
        bind combined = [list: [array: [list: 9, 10]], [array: [list: 11]]];
        bind mapped = [map: 2: [list: -1, 0], 1: [list: 1]];
        print(combined[0][0][1], combined[1][0][0], map_values(mapped)[0][0]);
    "#;
    let program = compile(source).unwrap();
    let mut stdout = Vec::new();
    execute(&program, &mut stdout).unwrap();
    assert_eq!(stdout, b"10 11 1\n");
}
