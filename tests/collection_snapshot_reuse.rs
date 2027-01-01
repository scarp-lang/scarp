//! Exercise the evaluator through the same public API as embedded programs.
//! Use Rust's ordered map and plain vectors as independent reference models.

use scarp::{diagnostics::DiagnosticKind, ExecutionOptions, RunError};
use std::{collections::BTreeMap, fmt::Write};

fn run(source: &str) -> String {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    scarp::run_with_io(source, &mut out, &mut err).unwrap_or_else(|e| panic!("{source}\n{e:?}"));
    assert!(err.is_empty());
    String::from_utf8(out).unwrap()
}

fn display(values: &[i64], tag: &str) -> String {
    let body = if values.is_empty() {
        "<integer>".to_owned()
    } else {
        values
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!("[{tag}: {body}]")
}

#[test]
fn temporary_and_aliased_sequence_edits_have_identical_results() {
    for tag in ["list", "array"] {
        for n in 1..=8 {
            let original = (0..n).map(|i| i as i64 - 3).collect::<Vec<_>>();
            let base = display(&original, tag);
            for pos in 0..n {
                let other = (pos * 3 + 1) % n;
                let mut model = original.clone();
                model[pos] = -19;
                model.reverse();
                model.swap(other, pos);
                let mut expr =
                    format!("{tag}_swap({tag}_reverse({tag}_set(seed,{pos},-19)),{other},{pos})");
                if tag == "list" {
                    expr = format!("list_push(list_remove({expr},{pos}),45)");
                    model.remove(pos);
                    model.push(45);
                }
                let expected = display(&model, tag);
                let temporary = expr.replace("seed", &base);
                let src=format!("bind seed = {base}; bind alias = seed; bind result = {expr}; print({temporary}, result, seed, alias);");
                assert_eq!(run(&src), format!("{expected} {expected} {base} {base}\n"));
            }
        }
    }
}

fn render_map(m: &BTreeMap<i32, i32>) -> String {
    if m.is_empty() {
        return "[map: <integer, integer>]".into();
    }
    let body = m
        .iter()
        .map(|(k, v)| format!("{k}: {v}"))
        .collect::<Vec<_>>()
        .join(", ");
    format!("[map: {body}]")
}

#[test]
fn ordered_map_edits_preserve_earlier_snapshots_and_key_order() {
    for offset in 0..7 {
        let mut model = BTreeMap::new();
        let mut src = String::from("bind v0 = [map: <integer, integer>];\n");
        let mut expected = Vec::new();
        expected.push(render_map(&model));
        for i in 0..20 {
            let key = (i * 5 + offset) % 7 - 3;
            let value = i * i - 15;
            let mut expr = format!("map_set(v{i},{key},{value})");
            model.insert(key, value);
            if i % 3 == 0 {
                let remove = (i + offset) % 9 - 4;
                expr = format!("map_remove({expr},{remove})");
                model.remove(&remove);
            }
            writeln!(src, "bind v{} = {expr};", i + 1).unwrap();
            expected.push(render_map(&model));
        }
        // Print only after all edits so every input is still retained.
        for i in 0..expected.len() {
            writeln!(src, "print(v{i});").unwrap();
        }
        assert_eq!(run(&src), expected.join("\n") + "\n");
    }
}

#[test]
fn replacement_does_not_mutate_nested_payloads_or_display_caches() {
    let src = r#"
        bind letters = [list: "red", "blue"];
        bind copies = array_fill(letters, 3);
        bind result = array_set(array_reverse(copies), 1, list_set(copies[1], 0, "amber"));
        print(result[1][0], result[0][0], copies[1][0], letters[0]);
        bind lookup = [map: "first": letters];
        bind next = map_set(map_set(lookup, "last", letters), "first", list_reverse(letters));
        print(map_get_or(next, "first", letters)[0], map_get_or(lookup, "first", letters)[0]);
    "#;
    assert_eq!(run(src), "amber red red red\nblue red\n");
}

#[test]
fn moving_values_out_of_temporaries_keeps_argument_order() {
    let src = r#"
        funcra note(x: integer) -> integer { print(x); return x; }
        print(list_set([list: note(4), note(5)], note(1), note(6)));
        print(array_swap([array: note(9), note(8)], note(0), note(1)));
        print(map_set([map: note(2): note(3)], note(2), note(7)));
    "#;
    assert_eq!(
        run(src),
        "4\n5\n1\n6\n[list: 4, 6]\n9\n8\n0\n1\n[array: 8, 9]\n2\n3\n2\n7\n[map: 2: 7]\n"
    );
}

#[test]
fn bounds_errors_still_point_at_the_offending_argument() {
    for (expr, expected) in [
        (
            "list_swap(list_reverse([list: 7]), 0, 19)",
            DiagnosticKind::ListIndex,
        ),
        (
            "list_set(list_push([list: 1], 3), 19, 4)",
            DiagnosticKind::ListIndex,
        ),
        (
            "list_remove(list_remove([list: 7], 0), 19)",
            DiagnosticKind::ListIndex,
        ),
        (
            "array_set(array_reverse([array: 3]), 19, 4)",
            DiagnosticKind::ArrayIndex,
        ),
        (
            "array_swap(array_fill(9, 2), 19, 1)",
            DiagnosticKind::ArrayIndex,
        ),
    ] {
        let src = format!("print({expr});");
        let mut out = Vec::new();
        let RunError::Diagnostic(e) = scarp::run(&src, &mut out).unwrap_err() else {
            panic!("expected diagnostic")
        };
        assert_eq!(e.kind, expected);
        assert_eq!(&src[e.span.start..e.span.end], "19");
        assert!(out.is_empty());
    }
}

fn minimum_bytes(src: &str, expected: DiagnosticKind) -> usize {
    let accepts = |max_array_bytes| {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let options = ExecutionOptions {
            max_array_bytes,
            ..ExecutionOptions::default()
        };
        match scarp::run_with_io_and_options(src, &mut out, &mut err, options) {
            Ok(()) => true,
            Err(RunError::Diagnostic(e)) => {
                assert_eq!(e.kind, expected, "{src:?}: {e:?}");
                assert!(out.is_empty() && err.is_empty());
                false
            }
            Err(e) => panic!("{e:?}"),
        }
    };
    let (mut lo, mut hi) = (0, 65536);
    assert!(accepts(hi));
    while lo < hi {
        let mid = (lo + hi) / 2;
        if accepts(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

#[test]
fn logical_storage_limits_do_not_depend_on_ownership() {
    for (base, operation, kind) in [
        (
            "[array: 7, 8, 9]",
            "array_reverse(seed)",
            DiagnosticKind::ArrayAllocation,
        ),
        (
            "[array: 7, 8, 9]",
            "array_set(seed,1,5)",
            DiagnosticKind::ArrayAllocation,
        ),
        (
            "[list: 7, 8, 9]",
            "list_swap(seed,0,2)",
            DiagnosticKind::ListAllocation,
        ),
        (
            "[list: 7, 8, 9]",
            "list_remove(seed,0)",
            DiagnosticKind::ListAllocation,
        ),
        (
            "[list: 7, 8, 9]",
            "list_push(seed,10)",
            DiagnosticKind::ListAllocation,
        ),
        (
            "[map: 3: 8, 1: 4]",
            "map_set(seed,1,7)",
            DiagnosticKind::MapAllocation,
        ),
        (
            "[map: 3: 8, 1: 4]",
            "map_set(seed,2,7)",
            DiagnosticKind::MapAllocation,
        ),
        (
            "[map: 3: 8, 1: 4]",
            "map_remove(seed,3)",
            DiagnosticKind::MapAllocation,
        ),
    ] {
        let standalone = minimum_bytes(&format!("print({base});"), kind);
        let unique = format!("print({});", operation.replace("seed", base));
        let shared = format!("bind seed = {base}; print({operation},seed);");
        let cost = minimum_bytes(&unique, kind);
        assert!(cost > standalone, "{base}: update escaped budget");
        assert_eq!(cost, minimum_bytes(&shared, kind));
    }
}
