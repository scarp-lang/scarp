use scarp::{
    diagnostics::DiagnosticKind as Kind,
    modules::{self, MemorySourceLoader, ModuleLimits, ModuleRunError},
    numeric::{self, Builtin},
    value::{FiniteFloat, NumericVector, Value, MAX_VECTOR_LENGTH},
    ExecutionOptions, RunError,
};

fn arguments(values: &[f64], fraction: Option<f64>) -> Vec<Value> {
    let mut args = vec![Value::Vector(NumericVector::new(values).unwrap())];
    if let Some(fraction) = fraction {
        args.push(Value::Float(FiniteFloat::new(fraction).unwrap()));
    }
    args
}

fn result(values: &[f64], fraction: f64) -> f64 {
    numeric::evaluate(
        Builtin::Quantile,
        &arguments(values, Some(fraction)),
        1_500_000,
    )
    .unwrap()
    .as_float()
    .unwrap()
}

fn output(source: &str) -> String {
    scarp::check(source).unwrap();
    let mut stdout = Vec::new();
    scarp::run(source, &mut stdout).unwrap();
    String::from_utf8(stdout).unwrap()
}

fn fails_atomically(source: &str, kind: Kind, argument: &str) {
    let options = ExecutionOptions::default();
    let checked = scarp::check_with_options(source, options).unwrap_err();
    assert_eq!(checked.kind, kind, "{source}");
    assert_eq!(&source[checked.span.start..checked.span.end], argument);
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    let RunError::Diagnostic(executed) =
        scarp::run_with_io_and_options(source, &mut stdout, &mut stderr, options).unwrap_err()
    else {
        panic!("expected a source diagnostic");
    };
    assert_eq!(checked, executed);
    assert!(stdout.is_empty() && stderr.is_empty());
}

#[test]
fn median_and_quantile_are_typed_language_functions() {
    assert_eq!(
        output("print(median([4.0,1.0,3.0,2.0])); print(quantile([4.0,1.0,3.0,2.0],0.25));"),
        "2.5\n1.75\n"
    );
    assert_eq!(
        output("pure funcra middle(v: vector) -> float { return median(v); } pure funcra percentile(v: vector, q: float) -> float { return quantile(v,q); } print(middle([1.0,3.0,2.0])); print(percentile([1.0,2.0,3.0],0.5));"),
        "2.0\n2.0\n"
    );
    assert_eq!(
        output("print(median([9.0])); print(quantile([9.0],1.0));"),
        "9.0\n9.0\n"
    );
    assert_eq!(output("bind median=7; print(median);"), "7\n");
    assert_eq!(
        output(
            "pure funcra median(x:integer)->integer {return x+1;} \
             pure funcra quantile(x:integer)->integer {return median(x)+1;} \
             print(quantile(7));"
        ),
        "9\n"
    );
}

#[test]
fn runnable_example_matches_its_exact_fixture() {
    assert_eq!(
        output(include_str!("../examples/order_statistics.srp")),
        include_str!("../examples/order_statistics.stdout")
    );
}

#[test]
fn endpoints_and_signed_zero_bits_are_deterministic() {
    let data = [-0.0, 0.0, -0.0, 0.0];
    assert_eq!(result(&data, 0.0).to_bits(), (-0.0f64).to_bits());
    assert_eq!(result(&data, 1.0).to_bits(), 0.0f64.to_bits());
    assert_eq!(result(&data, 0.5), 0.0);
    assert_eq!(result(&[-0.0], 0.5).to_bits(), (-0.0f64).to_bits());
    assert_eq!(result(&[-0.0, -0.0], 0.75).to_bits(), (-0.0f64).to_bits());
    assert_eq!(result(&[5.0, 1.0, 4.0, 2.0, 3.0], 0.0), 1.0);
    assert_eq!(result(&[5.0, 1.0, 4.0, 2.0, 3.0], 1.0), 5.0);
}

#[test]
fn extreme_values_interpolate_without_overflow() {
    let largest = f64::MAX;
    assert_eq!(result(&[-largest, largest], 0.5), 0.0);
    assert!((result(&[-largest, largest], 0.25) / largest + 0.5).abs() < 1e-15);
    assert!((result(&[-largest, largest], 0.75) / largest - 0.5).abs() < 1e-15);
    assert_eq!(result(&[largest, largest], 0.5), largest);
    let tiny = f64::from_bits(1);
    assert_eq!(result(&[0.0, tiny], 1.0).to_bits(), tiny.to_bits());
    for nonfinite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(NumericVector::new(&[1.0, nonfinite]).is_none());
        assert!(FiniteFloat::new(nonfinite).is_none());
    }
}

#[test]
fn midpoint_ranks_round_subnormal_pairs_to_nearest_even() {
    let unit = f64::from_bits(1);
    assert_eq!(result(&[unit, 2.0 * unit], 0.5).to_bits(), 2);

    for left in -64..=64_i64 {
        for right in -64..=64_i64 {
            // One signed binary64 subnormal unit is the common denominator.
            let numerator = left + right;
            let half = numerator.unsigned_abs() / 2;
            let odd_tie = numerator % 2 != 0 && half % 2 != 0;
            let expected = (u64::from(numerator < 0) << 63) | (half + u64::from(odd_tie));
            let pair = [left as f64 * unit, right as f64 * unit];
            let median = numeric::evaluate(Builtin::Median, &arguments(&pair, None), 20)
                .unwrap()
                .as_float()
                .unwrap();
            assert_eq!(median.to_bits(), expected, "median of {left}, {right}");
            assert_eq!(
                result(&pair, 0.5).to_bits(),
                expected,
                "quantile of {left}, {right}"
            );
        }
    }

    // A half-rank can occur even when the requested quantile is not 0.5.
    assert_eq!(result(&[unit, 2.0 * unit, 3.0 * unit], 0.25).to_bits(), 2);
    assert_eq!(
        output("print(median([5e-324,1e-323]) == 1e-323); print(quantile([5e-324,1e-323,1.5e-323],0.25) == 1e-323);"),
        "true\ntrue\n"
    );
}

#[test]
fn oversized_midpoint_sum_still_rounds_to_a_finite_result() {
    let maximum = f64::MAX;
    let even_neighbor = f64::from_bits(maximum.to_bits() - 1);
    let odd_neighbor = f64::from_bits(maximum.to_bits() - 2);
    assert_eq!(result(&[maximum, even_neighbor], 0.5), even_neighbor);
    assert_eq!(result(&[-maximum, -even_neighbor], 0.5), -even_neighbor);
    assert_eq!(result(&[maximum, odd_neighbor], 0.5), even_neighbor);
}

#[test]
fn quantiles_respect_visible_windows_and_keep_backing_vectors_unchanged() {
    assert_eq!(
        output("bind all=[100.0,7.0,1.0,3.0,5.0,-100.0]; bind middle=window(all,1,4); print(median(middle)); print(quantile(middle,0.75)); print(all);"),
        "4.0\n5.5\n[100.0, 7.0, 1.0, 3.0, 5.0, -100.0]\n"
    );
    let input = arguments(&[4.0, 1.0, 2.0, 3.0], None);
    let original = input.clone();
    numeric::evaluate(Builtin::Median, &input, 28).unwrap();
    assert_eq!(input, original);
}

#[test]
fn invalid_fraction_empty_input_and_type_errors_never_leak_output() {
    for fraction in ["-0.01", "1.01"] {
        let source = format!("print(\"before\"); print(quantile([1.0,2.0],{fraction}));");
        fails_atomically(&source, Kind::NumericDomain, fraction);
    }
    fails_atomically(
        "print(\"before\"); print(median([]));",
        Kind::NumericDomain,
        "[]",
    );
    fails_atomically(
        "print(\"before\"); print(quantile([],0.5));",
        Kind::NumericDomain,
        "[]",
    );
    for source in [
        "print(median(1.0));",
        "print(quantile([1.0],1));",
        "print(median([1.0],0.5));",
        "print(quantile([1.0]));",
    ] {
        assert!(matches!(
            scarp::compile(source).unwrap_err().kind,
            Kind::TypeMismatch | Kind::CallArguments
        ));
    }
}

#[test]
fn preprocessing_is_charged_for_work_and_one_exact_copy() {
    let values = arguments(&[4.0, 1.0, 3.0, 2.0], Some(0.5));
    // (floor(log2(4)) + 5) * 4 = 28, copy = 8 * 4 = 32 bytes.
    assert_eq!(
        numeric::evaluate_with_vector_limit(Builtin::Quantile, &values, 28, 32)
            .unwrap()
            .as_float(),
        Some(2.5)
    );
    assert_eq!(
        numeric::evaluate_with_vector_limit(Builtin::Quantile, &values, 27, 32)
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        numeric::evaluate_with_vector_limit(Builtin::Quantile, &values, 28, 31)
            .unwrap_err()
            .kind,
        Kind::VectorBudget
    );
    let median_args = arguments(&[4.0, 1.0, 3.0, 2.0], None);
    assert_eq!(
        numeric::evaluate_with_vector_limit(Builtin::Median, &median_args, 28, 32)
            .unwrap()
            .as_float(),
        Some(2.5)
    );
}

#[test]
fn repeated_calls_on_a_shared_view_charge_each_copy() {
    let source = "bind data=[4.0,1.0,3.0,2.0]; bind view=window(data,1,2); \
                  print(median(view)); eprint(quantile(view,0.5));";
    let options = ExecutionOptions {
        // 32 bytes for the vector and 16 for each sorted view.
        max_vector_bytes: 64,
        ..ExecutionOptions::default()
    };
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    scarp::run_with_io_and_options(source, &mut stdout, &mut stderr, options).unwrap();
    assert_eq!(
        (stdout.as_slice(), stderr.as_slice()),
        (&b"2.0\n"[..], &b"2.0\n"[..])
    );
    stdout.clear();
    stderr.clear();

    let options = ExecutionOptions {
        max_vector_bytes: 63,
        ..options
    };
    let checked = scarp::check_with_options(source, options).unwrap_err();
    assert_eq!(checked.kind, Kind::VectorBudget);
    let RunError::Diagnostic(executed) =
        scarp::run_with_io_and_options(source, &mut stdout, &mut stderr, options).unwrap_err()
    else {
        panic!("expected a vector quota diagnostic");
    };
    assert_eq!(checked, executed);
    assert!(stdout.is_empty() && stderr.is_empty());
}

#[test]
fn module_calls_preserve_purity_defaults_and_argument_byte_spans() {
    let mut loader = MemorySourceLoader::new();
    let library = "// नमस्ते\r\n\
        pub pure funcra percentile(v:vector,q:float=0.25)->float { return quantile(v,q); }\r\n\
        pub pure funcra bad()->float { return quantile([1.0],1.01); }\r\n";
    loader.insert("stats.srp", library).unwrap();
    loader
        .insert(
            "main.srp",
            "import \"stats.srp\" as stats; print(stats.percentile(v:[4.0,1.0,3.0,2.0]));",
        )
        .unwrap();
    let options = ExecutionOptions::default();
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    program.execute(&mut stdout, &mut stderr, options).unwrap();
    assert_eq!(stdout, b"1.75\n");
    assert!(stderr.is_empty());
    stdout.clear();

    loader
        .insert(
            "failure.srp",
            "import \"stats.srp\" as stats; print(\"queued\"); eprint(stats.bad());",
        )
        .unwrap();
    let program =
        modules::compile_with_loader("failure.srp", &loader, ModuleLimits::default()).unwrap();
    let checked = program.check(options).unwrap_err();
    assert_eq!(checked.diagnostic.kind, Kind::NumericDomain);
    let location = checked
        .sources
        .locate_span(checked.diagnostic.span)
        .unwrap();
    assert_eq!(checked.sources.files()[location.source].name, "stats.srp");
    let origin = checked.sources.source(location.source).unwrap();
    assert_eq!(&origin[location.span.start..location.span.end], "1.01");
    let ModuleRunError::Diagnostic(executed) = program
        .execute(&mut stdout, &mut stderr, options)
        .unwrap_err()
    else {
        panic!("expected a module runtime diagnostic");
    };
    assert_eq!(checked.diagnostic, executed.diagnostic);
    assert!(stdout.is_empty() && stderr.is_empty());
}

#[test]
fn scalar_native_backends_reject_calls_before_producing_artifacts() {
    for call in ["median([1.0])", "quantile([1.0],0.5)"] {
        let source = format!("bind result=to_integer({call});");
        assert_eq!(
            scarp::c_backend::emit_c(&source).unwrap_err().kind,
            Kind::NativeUnsupported
        );
        assert_eq!(
            scarp::native_object::emit_elf64_integer_kernel(&source)
                .unwrap_err()
                .kind,
            Kind::NativeUnsupported
        );
    }
}

#[test]
fn deterministic_small_integer_reference_matches_linear_rank_quantiles() {
    let mut state = 0xC0FF_EE11_55AA_u64;
    for len in 1..=64 {
        for _ in 0..16 {
            let mut sample = Vec::new();
            for _ in 0..len {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                sample.push(((state >> 32) % 21) as f64 - 10.0);
            }
            let mut sorted = sample.clone();
            sorted.sort_unstable_by(f64::total_cmp);
            for (q, rank) in [
                (0.0, 0.0),
                (0.25, 0.25),
                (0.5, 0.5),
                (0.75, 0.75),
                (1.0, 1.0),
            ] {
                let p = (len - 1) as f64 * rank;
                let lo = p.floor() as usize;
                let hi = (lo + 1).min(len - 1);
                let expected = sorted[lo] * (1.0 - (p - lo as f64)) + sorted[hi] * (p - lo as f64);
                let actual = result(&sample, q);
                assert!(
                    (actual - expected).abs() <= 1.0e-12,
                    "q={q}, sample={sample:?}, expected={expected}, actual={actual}"
                );
            }
        }
    }
}

#[test]
fn maximum_visible_vector_is_bounded_and_deterministic() {
    let sample = vec![7.0; MAX_VECTOR_LENGTH];
    let args = arguments(&sample, None);
    let levels = u64::from(usize::BITS - MAX_VECTOR_LENGTH.leading_zeros());
    let work = MAX_VECTOR_LENGTH as u64 * (levels + 4);
    let bytes = MAX_VECTOR_LENGTH * 8;
    assert_eq!(
        numeric::evaluate_with_vector_limit(Builtin::Median, &args, work, bytes)
            .unwrap()
            .as_float(),
        Some(7.0)
    );
    assert_eq!(
        numeric::evaluate_with_vector_limit(Builtin::Median, &args, work, bytes - 1)
            .unwrap_err()
            .kind,
        Kind::VectorBudget
    );
}

#[test]
fn endpoint_and_singleton_selection_need_no_vector_copy() {
    let values = [4.0, -0.0, 3.0, 0.0];
    for (fraction, expected) in [(0.0, -0.0_f64), (-0.0, -0.0), (1.0, 4.0)] {
        let args = arguments(&values, Some(fraction));
        assert_eq!(
            numeric::evaluate_with_vector_limit(Builtin::Quantile, &args, 4, 0)
                .unwrap()
                .as_float()
                .unwrap()
                .to_bits(),
            expected.to_bits(),
        );
        assert_eq!(
            numeric::evaluate_with_vector_limit(Builtin::Quantile, &args, 3, 0)
                .unwrap_err()
                .kind,
            Kind::ExecutionLimit,
        );
    }
    let single = arguments(&[-0.0], None);
    assert_eq!(
        numeric::evaluate_with_vector_limit(Builtin::Median, &single, 1, 0)
            .unwrap()
            .as_float()
            .unwrap()
            .to_bits(),
        (-0.0_f64).to_bits(),
    );
}

#[test]
fn partial_selection_matches_sorted_reference_for_every_rank_and_half_rank() {
    for len in [5_usize, 17, 33, 65, 129] {
        let unique: Vec<_> = (0..len).map(|n| (n + 1) as f64).collect();
        let mut reverse = unique.clone();
        reverse.reverse();
        let mut even_then_odd = Vec::new();
        even_then_odd.extend(unique.iter().step_by(2).copied());
        even_then_odd.extend(unique.iter().skip(1).step_by(2).copied());
        let duplicates: Vec<_> = even_then_odd.iter().map(|n| *n % 7.0).collect();
        for values in [unique, reverse, even_then_odd, duplicates] {
            let mut sorted = values.clone();
            sorted.sort_by(f64::total_cmp);
            // len - 1 is a power of two, so every tested fraction and rank
            // is an exact binary64 number. Samples are small exact integers.
            for twice_rank in 0..=(len - 1) * 2 {
                let index = twice_rank / 2;
                let expected = if twice_rank % 2 == 0 {
                    sorted[index]
                } else {
                    (sorted[index] + sorted[index + 1]) / 2.0
                };
                let fraction = twice_rank as f64 / ((len - 1) * 2) as f64;
                assert_eq!(
                    result(&values, fraction),
                    expected,
                    "n={len}, rank={twice_rank}/2"
                );
            }
        }
    }
}

#[test]
fn partial_selection_preserves_signed_zeros_at_interior_integer_ranks() {
    let values = [1.0, 0.0, -1.0, -0.0, -0.0];
    assert_eq!(result(&values, 0.25).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(result(&values, 0.5).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(result(&values, 0.75).to_bits(), 0.0_f64.to_bits());
}

#[test]
fn non_midpoint_subnormal_quantiles_round_the_interpolated_value_once() {
    let u = f64::from_bits(1);
    assert_eq!(result(&[u, 3.0 * u], 0.25).to_bits(), 2);
    assert_eq!(result(&[-u, 2.0 * u], 0.25).to_bits(), (-0.0f64).to_bits());
    assert_eq!(result(&[-3.0 * u, u], 0.75).to_bits(), 0);
    assert_eq!(result(&[0.0, 2.0 * u], f64::from_bits(1)).to_bits(), 0);
    assert_eq!(
        result(&[-u, 0.0], f64::from_bits(0.5_f64.to_bits() + 1)).to_bits(),
        (-0.0f64).to_bits()
    );
    assert_eq!(result(&[3.0 * u, u], 0.25).to_bits(), 2);
}

#[test]
fn small_subnormal_quantiles_match_an_exact_signed_integer_reference() {
    let unit = f64::from_bits(1);
    for lower in -18..=18_i64 {
        for upper in lower + 1..=18 {
            for k in (1..16).filter(|&k| k != 8) {
                let numerator = lower * (16 - k) + upper * k;
                let magnitude = numerator.unsigned_abs();
                let rounded = magnitude / 16;
                let tail = magnitude % 16;
                let increment = tail > 8 || (tail == 8 && rounded % 2 == 1);
                let expected = (u64::from(numerator < 0) << 63) | (rounded + u64::from(increment));
                let endpoints = [lower as f64 * unit, upper as f64 * unit];
                assert_eq!(
                    result(&endpoints, k as f64 / 16.0).to_bits(),
                    expected,
                    "{lower}..{upper} at {k}/16",
                );
            }
        }
    }
}
