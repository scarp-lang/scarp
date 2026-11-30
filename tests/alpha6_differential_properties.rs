use scarp::diagnostics::DiagnosticKind as Kind;

fn output(source: &str) -> String {
    let mut bytes = Vec::new();
    scarp::run(source, &mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

fn output_lines(source: &str) -> Vec<String> {
    output(source).lines().map(str::to_owned).collect()
}

fn parse_i64_lines(source: &str) -> Vec<i64> {
    output(source)
        .split_whitespace()
        .map(|token| token.parse::<i64>().unwrap())
        .collect()
}

#[test]
fn generated_generic_integer_polynomial_matches_rust_oracle() {
    let mut source = String::from(
        r#"
        pure funcra square<T: Numeric>(x: T) -> T { return x * x; }
        pure funcra polynomial<T: Numeric>(x: T, y: T) -> T {
            return square(x) + x * y - square(y);
        }
    "#,
    );
    let mut expected = Vec::new();
    for x in -12_i64..=12 {
        for y in -7_i64..=7 {
            source.push_str(&format!("print(polynomial({x}, {y}));\n"));
            expected.push(x * x + x * y - y * y);
        }
    }
    assert_eq!(parse_i64_lines(&source), expected);
}

#[test]
fn generic_constraint_composition_matches_independent_max_square_reference() {
    let mut source = String::from(
        r#"
        pure funcra maximum<T: Comparable>(a: T, b: T) -> T {
            if a > b { return a; }
            return b;
        }
        pure funcra squared_max<T: Numeric>(a: T, b: T) -> T {
            return maximum(a * a, b * b);
        }
    "#,
    );
    let mut expected = Vec::new();
    for a in -20_i64..=20 {
        let b = 11 - a / 2;
        source.push_str(&format!("print(squared_max({a}, {b}));\n"));
        expected.push((a * a).max(b * b));
    }
    assert_eq!(parse_i64_lines(&source), expected);
}

#[test]
fn tuple_lexicographic_order_matches_rust_pairs_for_small_grid() {
    let mut source = String::new();
    let mut expected = Vec::new();
    for a0 in -2_i64..=2 {
        for a1 in -2_i64..=2 {
            for b0 in -2_i64..=2 {
                let b1 = a0 - a1 + b0;
                source.push_str(&format!(
                    "print(({a0}, {a1}) < ({b0}, {b1}), ({a0}, {a1}) <= ({b0}, {b1}), ({a0}, {a1}) == ({b0}, {b1}));\n"
                ));
                let left = (a0, a1);
                let right = (b0, b1);
                expected.push(format!(
                    "{} {} {}",
                    left < right,
                    left <= right,
                    left == right
                ));
            }
        }
    }
    assert_eq!(output_lines(&source), expected);
}

#[test]
fn nested_numeric_tuple_ordering_uses_first_unequal_leaf() {
    let source = r#"
        print((1, (2, 3)) < (1, (2, 4)));
        print((1, (9, 0)) > (1, (2, 99)));
        print((-1, (5, 5)) <= (-1, (5, 5)));
        print((0.0, (1, 2)) == (-0.0, (1, 2)));
    "#;
    assert_eq!(output(source), "true\ntrue\ntrue\ntrue\n");
}

#[test]
fn persistent_array_updates_match_a_rust_copy_on_write_oracle() {
    for length in 1_usize..=12 {
        let values: Vec<i64> = (0..length).map(|i| i as i64 * 3 - 7).collect();
        let literal = values
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        for (index, &original) in values.iter().enumerate() {
            let replacement = 1000_i64 + index as i64;
            let source = format!(
                r#"
                bind original = [array: {literal}];
                bind changed = array_set(original, {index}, {replacement});
                print(original[{index}], changed[{index}], array_len(original), array_len(changed));
            "#
            );
            let expected = format!("{original} {replacement} {length} {length}\n");
            assert_eq!(output(&source), expected, "length={length} index={index}");
        }
    }
}

#[test]
fn array_reverse_and_concat_match_vec_reference() {
    for length in 0_usize..=16 {
        let values: Vec<i64> = (0..length).map(|i| i as i64 - 8).collect();
        let literal = if values.is_empty() {
            "[array: <integer>]".to_owned()
        } else {
            format!(
                "[array: {}]",
                values
                    .iter()
                    .map(i64::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        let source =
            format!("bind a={literal}; print(array_reverse(a)); print(array_concat(a,a));");
        let lines = output_lines(&source);
        let mut reversed = values.clone();
        reversed.reverse();
        let mut doubled = values.clone();
        doubled.extend_from_slice(&values);
        let render = |items: &[i64]| {
            if items.is_empty() {
                "[array: <integer>]".to_owned()
            } else {
                format!(
                    "[array: {}]",
                    items
                        .iter()
                        .map(i64::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }
        };
        assert_eq!(lines, vec![render(&reversed), render(&doubled)]);
    }
}

#[test]
fn persistent_list_sequence_matches_vec_reference() {
    for length in 1_usize..=10 {
        let values: Vec<i64> = (0..length).map(|i| (i as i64 + 1) * 5).collect();
        let literal = format!(
            "[list: {}]",
            values
                .iter()
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        );
        let changed_index = length / 2;
        let removed_index = length - 1;
        let source = format!(
            r#"
            bind base = {literal};
            bind pushed = list_push(base, 777);
            bind changed = list_set(pushed, {changed_index}, -99);
            bind removed = list_remove(changed, {removed_index});
            bind reversed = list_reverse(removed);
            print(base);
            print(reversed);
            print(list_len(base), list_len(reversed));
        "#
        );
        let lines = output_lines(&source);
        let mut oracle = values.clone();
        oracle.push(777);
        oracle[changed_index] = -99;
        oracle.remove(removed_index);
        oracle.reverse();
        let render = |items: &[i64]| {
            format!(
                "[list: {}]",
                items
                    .iter()
                    .map(i64::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        assert_eq!(lines[0], render(&values));
        assert_eq!(lines[1], render(&oracle));
        assert_eq!(lines[2], format!("{} {}", values.len(), oracle.len()));
    }
}

#[test]
fn map_canonical_order_is_independent_of_literal_insertion_order() {
    let source = r#"
        bind a = [map: 7: "seven", -1: "minus", 2: "two", 0: "zero"];
        bind b = [map: 0: "zero", 2: "two", 7: "seven", -1: "minus"];
        print(a == b);
        print(map_keys(a));
        print(map_values(a));
    "#;
    assert_eq!(
        output(source),
        "true\n[list: -1, 0, 2, 7]\n[list: \"minus\", \"zero\", \"two\", \"seven\"]\n"
    );
}

#[test]
fn generated_map_updates_match_btree_style_snapshot_semantics() {
    let source = r#"
        bind base = [map: 3: 30, 1: 10, 2: 20];
        bind changed = map_set(base, 2, 200);
        bind added = map_set(changed, 4, 40);
        bind removed = map_remove(added, 1);
        print(map_get_or(base, 2, -1), map_get_or(changed, 2, -1));
        print(map_keys(removed));
        print(map_values(removed));
        print(map_len(base), map_len(removed));
    "#;
    assert_eq!(
        output(source),
        "20 200\n[list: 2, 3, 4]\n[list: 200, 30, 40]\n3 3\n"
    );
}

#[test]
fn record_variant_reducer_matches_integer_state_machine_oracle() {
    let mut source = String::from(
        r#"
        record Counter { value: integer }
        variant Event { Add(integer), Sub(integer), Reset }
        pure funcra reduce(state: record Counter, event: variant Event) -> record Counter {
            match on event {
                case Add(amount) { return new Counter { value: state->value + amount }; }
                case Sub(amount) { return new Counter { value: state->value - amount }; }
                case Reset { return new Counter { value: 0 }; }
            }
        }
        var state = new Counter { value: 0 };
    "#,
    );
    let events = [
        ("Add", 5_i64),
        ("Sub", 2),
        ("Add", 11),
        ("Add", -3),
        ("Reset", 0),
        ("Sub", -9),
        ("Add", 4),
    ];
    let mut oracle = 0_i64;
    for (kind, amount) in events {
        match kind {
            "Add" => {
                oracle += amount;
                source.push_str(&format!(
                    "state = reduce(state, new Event::Add({amount})); print(state->value);\n"
                ));
            }
            "Sub" => {
                oracle -= amount;
                source.push_str(&format!(
                    "state = reduce(state, new Event::Sub({amount})); print(state->value);\n"
                ));
            }
            "Reset" => {
                oracle = 0;
                source
                    .push_str("state = reduce(state, new Event::Reset()); print(state->value);\n");
            }
            _ => unreachable!(),
        }
    }
    let actual = parse_i64_lines(&source);
    let mut expected = Vec::new();
    let mut state = 0_i64;
    for (kind, amount) in events {
        state = match kind {
            "Add" => state + amount,
            "Sub" => state - amount,
            "Reset" => 0,
            _ => unreachable!(),
        };
        expected.push(state);
    }
    assert_eq!(actual, expected);
    assert_eq!(actual.last().copied(), Some(oracle));
}

#[test]
fn option_and_result_generic_payloads_round_trip_without_coercion() {
    let source = r#"
        pure funcra keep<T>(value: T) -> T { return value; }
        bind some: option<integer> = keep(new option<integer>::Some(42));
        bind none: option<integer> = keep(new option<integer>::None());
        bind ok: result<string, integer> = keep(new result<string, integer>::Ok("ready"));
        bind err: result<string, integer> = keep(new result<string, integer>::Err(7));
        match on some { case None { print(-1); } case Some(value) { print(value); } }
        match on none { case None { print("none"); } case Some(value) { print(value); } }
        match on ok { case Ok(value) { print(value); } case Err(code) { print(code); } }
        match on err { case Ok(value) { print(value); } case Err(code) { print(code); } }
    "#;
    assert_eq!(output(source), "42\nnone\nready\n7\n");
}

#[test]
fn exact_integer_float_roundtrips_match_binary64_representability() {
    let exact = [
        -9_007_199_254_740_992_i64,
        -1_000_000,
        -1,
        0,
        1,
        42,
        1_000_000,
        9_007_199_254_740_992,
        9_007_199_254_740_994,
    ];
    let mut source = String::new();
    for value in exact {
        source.push_str(&format!("print(to_integer(to_float({value})));\n"));
    }
    assert_eq!(parse_i64_lines(&source), exact);
}

#[test]
fn inexact_integer_to_float_conversion_is_rejected_instead_of_rounded() {
    for value in [
        9_007_199_254_740_993_i64,
        -9_007_199_254_740_993_i64,
        i64::MAX,
    ] {
        let source = format!("print(to_float({value}));");
        assert_eq!(
            scarp::check(&source).unwrap_err().kind,
            Kind::NumericConversion
        );
    }
}

#[test]
fn generated_boolean_composition_matches_rust_precedence_oracle() {
    let mut source = String::new();
    let mut expected = Vec::new();
    for a in -3_i64..=3 {
        for b in -3_i64..=3 {
            for c in -1_i64..=1 {
                source.push_str(&format!("print({a} < {b} and {b} <= {c} or {a} == {c});\n"));
                expected.push(((a < b) && (b <= c)) || (a == c));
            }
        }
    }
    let actual: Vec<bool> = output(&source)
        .split_whitespace()
        .map(|value| value.parse().unwrap())
        .collect();
    assert_eq!(actual, expected);
}

#[test]
fn conditional_expression_differential_covers_all_relative_orderings() {
    let mut source = String::new();
    let mut expected = Vec::new();
    for a in -8_i64..=8 {
        for b in -8_i64..=8 {
            source.push_str(&format!(
                "print(if {a} < {b} {{ -1 }} else {{ if {a} == {b} {{ 0 }} else {{ 1 }} }});\n"
            ));
            expected.push(if a < b {
                -1
            } else if a == b {
                0
            } else {
                1
            });
        }
    }
    assert_eq!(parse_i64_lines(&source), expected);
}

#[test]
fn generic_collection_specializations_remain_distinct_and_reusable() {
    let source = r#"
        pure funcra head<T>(items: list<T>) -> T { return items[0]; }
        pure funcra first_int(items: map<integer, boolean>, key: integer, fallback: boolean) -> boolean {
            return map_get_or(items, key, fallback);
        }
        pure funcra first_text(items: map<string, integer>, key: string, fallback: integer) -> integer {
            return map_get_or(items, key, fallback);
        }
        print(head([list: 1, 2]), head([list: "a", "b"]));
        print(first_int([map: 1: true], 1, false), first_text([map: "x": 7], "x", 0));
        print(head([list: 9, 8]));
    "#;
    let program = scarp::compile(source).unwrap();
    assert_eq!(program.generic_specialization_count(), 2);
    assert_eq!(output(source), "1 a\ntrue 7\n9\n");
    let unsupported = "pure funcra first<K: Comparable, V>(items: map<K, V>, key: K, fallback: V) -> V { return map_get_or(items, key, fallback); }";
    assert_eq!(
        scarp::compile(unsupported).unwrap_err().kind,
        Kind::MapLimit
    );
}

#[test]
fn nested_persistent_aggregates_keep_old_snapshots_across_scope_retirement() {
    let source = r#"
        record Item { name: string, score: integer }
        bind original = [list:
            new Item { name: "a", score: 1 },
            new Item { name: "b", score: 2 },
        ];
        bind snapshots = [array: original, list_set(original, 0, new Item { name: "x", score: 9 })];
        {
            bind temporary = map_set([map: "items": snapshots[1]], "copy", snapshots[0]);
            assert(map_get_or(temporary, "copy", original)[0]->name == "a");
        }
        print(snapshots[0][0]->name, snapshots[1][0]->name);
        print(original[1]->score);
    "#;
    assert_eq!(output(source), "a x\n2\n");
}

#[test]
fn repeated_nested_aggregate_construction_is_semantically_stable() {
    let source = r#"
        record Pair { left: integer, right: integer }
        var total = 0;
        repeat 200 as i {
            bind pair = new Pair { left: i, right: i + 1 };
            bind tuple = (pair, [array: i, i + 1], [list: i + 2]);
            bind map = [map: "tuple": tuple];
            bind restored = map_get_or(map, "tuple", tuple);
            total += restored[0]->left + restored[1][1] + restored[2][0];
        }
        print(total);
    "#;
    let expected: i64 = (0_i64..200).map(|i| i + (i + 1) + (i + 2)).sum();
    assert_eq!(output(source), format!("{expected}\n"));
}

#[test]
fn invalid_generic_nominal_and_collection_mixes_fail_before_execution() {
    for source in [
        r#"
            record A { value: integer }
            record B { value: integer }
            pure funcra same<T>(a:T,b:T)->T{return a;}
            print(same(new A { value: 1 }, new B { value: 1 }));
        "#,
        r#"
            pure funcra same<T>(a:T,b:T)->T{return a;}
            print(same([array: 1], [array: 1.0]));
        "#,
        r#"
            pure funcra same<T>(a:T,b:T)->T{return a;}
            print(same([map: "x": 1], [map: "x": 1.0]));
        "#,
    ] {
        assert_eq!(
            scarp::compile(source).unwrap_err().kind,
            Kind::GenericArguments
        );
    }
}

#[test]
fn array_get_or_fallback_is_selected_only_for_invalid_indices() {
    let source = r#"
        bind values = [array: 10, 20, 30];
        print(array_get_or(values, 0, -1));
        print(array_get_or(values, 2, -1));
        print(array_get_or(values, -1, -1));
        print(array_get_or(values, 3, -1));
    "#;
    assert_eq!(output(source), "10\n30\n-1\n-1\n");
}

#[test]
fn map_get_or_and_array_get_or_preserve_exact_element_types() {
    let source = r#"
        record Item { value: integer }
        bind fallback = new Item { value: -1 };
        bind array = [array: new Item { value: 3 }];
        bind map = [map: "x": new Item { value: 7 }];
        print(array_get_or(array, 9, fallback)->value);
        print(map_get_or(map, "missing", fallback)->value);
        print(array_get_or(array, 0, fallback)->value, map_get_or(map, "x", fallback)->value);
    "#;
    assert_eq!(output(source), "-1\n-1\n3 7\n");
}
