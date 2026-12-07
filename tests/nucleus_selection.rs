use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::{self, Builtin},
    value::{FiniteFloat, NumericVector, Value, MAX_VECTOR_LENGTH},
    ExecutionOptions, RunError,
};

fn inputs(probabilities: &[f64], mass: f64) -> Vec<Value> {
    vec![
        Value::Vector(NumericVector::new(probabilities).unwrap()),
        Value::Float(FiniteFloat::new(mass).unwrap()),
    ]
}

fn indices(probabilities: &[f64], mass: f64) -> Vec<i64> {
    let result = numeric::evaluate(Builtin::TopP, &inputs(probabilities, mass), 2_500_000).unwrap();
    result.as_integers().unwrap().as_slice().to_vec()
}

fn output(source: &str) -> String {
    scarp::check(source).unwrap();
    let mut stdout = Vec::new();
    scarp::run(source, &mut stdout).unwrap();
    String::from_utf8(stdout).unwrap()
}

fn fails_atomically(source: &str, kind: Kind) -> scarp::diagnostics::Diagnostic {
    let options = ExecutionOptions::default();
    let expected = scarp::check_with_options(source, options).unwrap_err();
    assert_eq!(expected.kind, kind, "{source}");
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    let RunError::Diagnostic(actual) =
        scarp::run_with_io_and_options(source, &mut stdout, &mut stderr, options).unwrap_err()
    else {
        panic!("expected a diagnostic");
    };
    assert_eq!(expected, actual, "{source}");
    assert!(stdout.is_empty() && stderr.is_empty(), "{source}");
    expected
}

#[test]
fn nucleus_does_not_round_a_below_threshold_prefix_up_to_the_cutoff() {
    let quarter_below = f64::from_bits(0.25_f64.to_bits() - 1);
    let eighth_above = f64::from_bits(0.125_f64.to_bits() + 1);
    // Exact dyadic sum is one, but the first two sum to 3/4 - 2^-55.
    let probabilities = [0.5, quarter_below, eighth_above, 0.125];
    let cutoff = 0.75_f64;
    assert_eq!(indices(&probabilities, cutoff), [0, 1, 2]);
    assert_eq!(
        indices(&probabilities, f64::from_bits(cutoff.to_bits() - 1)),
        [0, 1]
    );
    assert_eq!(indices(&[0.5, 0.25, 0.125, 0.125], cutoff), [0, 1]);
    assert_eq!(
        output(concat!(
            "bind p=[0.5,0.24999999999999997,0.12500000000000003,0.125];",
            "print(top_p(p,0.75),top_p_values(p,0.75));"
        )),
        "[integer: 0, 1, 2] [0.5, 0.24999999999999997, 0.12500000000000003]\n"
    );
}

#[test]
fn nucleus_builtins_are_typed_and_composable_with_softmax() {
    assert_eq!(
        output(
            "bind p=[0.5,0.25,0.25]; print(top_p(p,0.75)); print(top_p_values(p,0.75)); print(top_p(p,1.0));"
        ),
        "[integer: 0, 1]\n[0.5, 0.25]\n[integer: 0, 1, 2]\n"
    );
    assert_eq!(
        output(
            "pure funcra choose(probs: vector, mass: float) -> integers { return top_p(probs,mass); } print(choose([0.5,0.25,0.25],0.5));"
        ),
        "[integer: 0]\n"
    );
    assert_eq!(
        output("bind scores=[1.0,4.0,4.0,2.0]; print(top_p(softmax_temp(scores,0.5),0.9));"),
        "[integer: 1, 2]\n"
    );
    assert_eq!(output("bind top_p=7; print(top_p);"), "7\n");
}

#[test]
fn nucleus_is_stable_on_ties_and_preserves_signed_zero_payloads() {
    assert_eq!(indices(&[0.25, 0.25, 0.25, 0.25], 0.5), vec![0, 1]);
    assert_eq!(indices(&[1.0, 0.0, -0.0], 1.0), vec![0, 1, 2]);
    assert_eq!(indices(&[0.0, 1.0, 0.0], 0.999), vec![1]);
    assert_eq!(indices(&[0.0, 1.0, 0.0], 1.0), vec![1, 0, 2]);

    let result =
        numeric::evaluate(Builtin::TopPValues, &inputs(&[1.0, -0.0, 0.0], 1.0), 100).unwrap();
    let bits: Vec<u64> = result
        .as_vector()
        .unwrap()
        .as_slice()
        .iter()
        .map(|value| value.get().to_bits())
        .collect();
    assert_eq!(
        bits,
        vec![1.0_f64.to_bits(), (-0.0_f64).to_bits(), 0.0_f64.to_bits()]
    );
}

#[test]
fn nucleus_visible_windows_use_local_indices_and_keep_sources_immutable() {
    assert_eq!(
        output(
            "bind source=[7.0,0.5,0.25,0.25,9.0]; bind visible=window(source,1,3); print(top_p(visible,0.75)); print(top_p_values(visible,0.75)); print(source);"
        ),
        "[integer: 0, 1]\n[0.5, 0.25]\n[7.0, 0.5, 0.25, 0.25, 9.0]\n"
    );
}

#[test]
fn nucleus_rejects_invalid_probability_vectors_and_thresholds_atomically() {
    for name in ["top_p", "top_p_values"] {
        for bad in ["0.0", "-0.0", "-0.5", "1.5"] {
            let source = format!("print(\"earlier\"); print({name}([0.5,0.5],{bad}));");
            let error = fails_atomically(&source, Kind::NumericDomain);
            assert_eq!(&source[error.span.start..error.span.end], bad);
        }
        for bad in ["[]", "[0.5,0.25]", "[-0.1,0.6,0.5]", "[0.0,0.0]"] {
            let source = format!("print(\"earlier\"); print({name}({bad},0.5));");
            let error = fails_atomically(&source, Kind::NumericDomain);
            assert!(source[error.span.start..error.span.end].contains(bad));
        }
        fails_atomically(&format!("print({name}([1],0.5));"), Kind::TypeMismatch);
        fails_atomically(&format!("print({name}([1.0],1));"), Kind::TypeMismatch);
        fails_atomically(&format!("print({name}([1.0]));"), Kind::CallArguments);
        fails_atomically(
            &format!("print({name}([1.0],1.0,1.0));"),
            Kind::CallArguments,
        );
    }
}

#[test]
fn nucleus_has_exact_deterministic_work_and_payload_charges() {
    let args = inputs(&[0.5, 0.25, 0.25], 0.75);
    // n=3, bit-length(n)=2: (2+4)*3 = 18 charged work.
    assert_eq!(
        numeric::evaluate_with_vector_limit(Builtin::TopP, &args, 18, 24)
            .unwrap()
            .as_integers()
            .unwrap()
            .as_slice(),
        &[0, 1]
    );
    assert_eq!(
        numeric::evaluate_with_vector_limit(Builtin::TopP, &args, 17, 24)
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        numeric::evaluate_with_vector_limit(Builtin::TopP, &args, 18, 23)
            .unwrap_err()
            .kind,
        Kind::VectorBudget
    );
    let values = numeric::evaluate_with_vector_limit(Builtin::TopPValues, &args, 18, 40).unwrap();
    let selected: Vec<f64> = values
        .as_vector()
        .unwrap()
        .as_slice()
        .iter()
        .map(|value| value.get())
        .collect();
    assert_eq!(selected, vec![0.5, 0.25]);
    assert_eq!(
        numeric::evaluate_with_vector_limit(Builtin::TopPValues, &args, 18, 39)
            .unwrap_err()
            .kind,
        Kind::VectorBudget
    );
}

#[test]
fn nucleus_matches_integer_mass_oracle_for_seeded_tie_heavy_inputs() {
    let mut seed = 0x533d_5aa5_u64;
    // All integer weights are <=4 and total <=256. Each threshold's
    // numerator is coprime to 1000, so no prefix can land on an exactly
    // representable rational threshold boundary for this sample size.
    let thresholds = [(173u64, 0.173), (313, 0.313), (613, 0.613), (833, 0.833)];
    for len in [1usize, 2, 3, 7, 16, 64] {
        for _ in 0..32 {
            let weights: Vec<u64> = (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (seed >> 32) % 5
                })
                .collect();
            let sum: u64 = weights.iter().sum();
            if sum == 0 {
                continue;
            }
            let probabilities: Vec<f64> = weights.iter().map(|&w| w as f64 / sum as f64).collect();
            let mut ranked: Vec<i64> = (0..len as i64).collect();
            ranked.sort_unstable_by(|&left, &right| {
                weights[right as usize]
                    .cmp(&weights[left as usize])
                    .then_with(|| left.cmp(&right))
            });
            for &(numerator, threshold) in &thresholds {
                let mut total = 0u64;
                let mut oracle = Vec::new();
                for &index in &ranked {
                    total += weights[index as usize];
                    oracle.push(index);
                    if total * 1000 >= numerator * sum {
                        break;
                    }
                }
                assert_eq!(
                    indices(&probabilities, threshold),
                    oracle,
                    "weights={weights:?}, cutoff={threshold}"
                );
            }
            assert_eq!(indices(&probabilities, 1.0), ranked);
        }
    }
}

#[test]
fn nucleus_handles_extreme_probabilities_and_very_small_thresholds() {
    for invalid in [
        &[f64::MAX, 0.0][..],
        &[0.5, 1.0][..],
        &[0.0, 1.000_000_000_001][..],
        &[-f64::MIN_POSITIVE, 1.0][..],
    ] {
        let failure = numeric::evaluate(Builtin::TopP, &inputs(invalid, 0.5), 1000).unwrap_err();
        assert_eq!(failure.kind, Kind::NumericDomain, "{invalid:?}");
    }

    let smallest_mass = f64::from_bits(1);
    assert_eq!(indices(&[0.0, 1.0, 0.0], smallest_mass), vec![1]);
    assert_eq!(indices(&[1.0, 0.0, 0.0], 1.0), vec![0, 1, 2]);
}

#[test]
fn nucleus_preserves_mass_threshold_and_extra_allocation_boundaries() {
    let args = inputs(&[0.9, 0.1, 0.0], 0.5);
    assert_eq!(indices(&[0.9, 0.1, 0.0], 0.5), vec![0]);
    // N=3 -> 24 rank bytes; one selected output = 8 more bytes.
    assert_eq!(
        numeric::evaluate_with_vector_limit(Builtin::TopPValues, &args, 18, 31)
            .unwrap_err()
            .kind,
        Kind::VectorBudget
    );
    assert_eq!(
        numeric::evaluate_with_vector_limit(Builtin::TopPValues, &args, 18, 32)
            .unwrap()
            .as_vector()
            .unwrap()
            .as_slice()[0]
            .get(),
        0.9
    );
}

#[test]
fn singleton_selects_the_global_maximum_and_first_visible_tie() {
    assert_eq!(
        output(
            "bind p=window([9.0,0.125,0.375,0.375,0.125,9.0],1,4); print(top_p(p,0.125)); print(top_p_values(p,0.375)); print(top_p(p,0.37500000000000006));"
        ),
        "[integer: 1]\n[0.375]\n[integer: 1, 2]\n"
    );
    assert_eq!(indices(&[0.25, 0.625, 0.125], 0.125), vec![1]);
    assert_eq!(indices(&[0.125, 0.25, 0.625], 0.625), vec![2]);
    for rank in 0..4 {
        let mut p = [0.125; 4];
        p[rank] = 0.625;
        let args = inputs(&p, 0.625);
        assert_eq!(
            numeric::evaluate_with_vector_limit(Builtin::TopP, &args, 28, 32)
                .unwrap()
                .as_integers()
                .unwrap()
                .as_slice(),
            &[rank as i64]
        );
        let values =
            numeric::evaluate_with_vector_limit(Builtin::TopPValues, &args, 28, 40).unwrap();
        assert_eq!(
            values.as_vector().unwrap().as_slice()[0].get().to_bits(),
            0.625_f64.to_bits()
        );
        for (function, byte_limit) in [(Builtin::TopP, 32), (Builtin::TopPValues, 40)] {
            assert_eq!(
                numeric::evaluate_with_vector_limit(function, &args, 28, byte_limit - 1)
                    .unwrap_err()
                    .kind,
                Kind::VectorBudget
            );
            assert_eq!(
                numeric::evaluate_with_vector_limit(function, &args, 27, byte_limit)
                    .unwrap_err()
                    .kind,
                Kind::ExecutionLimit
            );
        }
    }
}

#[test]
fn singleton_path_never_skips_remaining_validation() {
    for name in ["top_p", "top_p_values"] {
        for entries in ["0.75,0.25,-0.125,0.125", "0.75,0.125,0.0625"] {
            let source = format!("print(\"staged\"); print({name}([{entries}],0.5));");
            let error = fails_atomically(&source, Kind::NumericDomain);
            assert_eq!(
                &source[error.span.start..error.span.end],
                format!("[{entries}]")
            );
        }
    }
}

#[test]
fn dyadic_distributions_cover_the_singleton_to_prefix_boundary() {
    // With eighths, the compensated running sum is exact. Enumerate every
    // four-slot distribution and every nonzero mass up to and including one.
    for a in 0..=8 {
        for b in 0..=8 - a {
            for c in 0..=8 - a - b {
                let weights = [a, b, c, 8 - a - b - c];
                let probabilities = weights.map(|weight| f64::from(weight) / 8.0);
                let mut order = [0, 1, 2, 3];
                order.sort_by_key(|&i| (std::cmp::Reverse(weights[i]), i));
                for threshold in 1..=8 {
                    let mut mass = 0;
                    let mut expected = Vec::new();
                    for &i in &order {
                        mass += weights[i];
                        expected.push(i);
                        if threshold < 8 && mass >= threshold {
                            break;
                        }
                    }
                    let cutoff = f64::from(threshold) / 8.0;
                    let args = inputs(&probabilities, cutoff);
                    let chosen = indices(&probabilities, cutoff);
                    assert!(chosen
                        .iter()
                        .copied()
                        .eq(expected.iter().map(|&i| i as i64)));
                    let values = numeric::evaluate(Builtin::TopPValues, &args, 28).unwrap();
                    assert!(values
                        .as_vector()
                        .unwrap()
                        .as_slice()
                        .iter()
                        .map(|value| value.get().to_bits())
                        .eq(expected.iter().map(|&i| probabilities[i].to_bits())));
                }
            }
        }
    }
}

#[test]
fn maximum_vector_remains_bounded_and_deterministic() {
    let mut probabilities = vec![0.0; MAX_VECTOR_LENGTH];
    probabilities[0] = 1.0;
    assert_eq!(indices(&probabilities, 0.99), vec![0]);
    let result = numeric::evaluate(Builtin::TopP, &inputs(&probabilities, 1.0), 2_000_000).unwrap();
    let full = result.as_integers().unwrap().as_slice();
    assert_eq!(full.len(), MAX_VECTOR_LENGTH);
    assert_eq!(full[0], 0);
    assert_eq!(full[MAX_VECTOR_LENGTH - 1], MAX_VECTOR_LENGTH as i64 - 1);
}
