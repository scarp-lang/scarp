use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::{self, Builtin},
    value::{FiniteFloat, NumericVector, Value},
    ExecutionOptions, RunError,
};

fn values(scores: &[f64], temperature: f64) -> Vec<Value> {
    vec![
        Value::Vector(NumericVector::new(scores).unwrap()),
        Value::Float(FiniteFloat::new(temperature).unwrap()),
    ]
}

fn numbers(function: Builtin, scores: &[f64], temperature: f64) -> Vec<f64> {
    numeric::evaluate(function, &values(scores, temperature), 1_000_000)
        .unwrap()
        .as_vector()
        .unwrap()
        .as_slice()
        .iter()
        .map(|v| v.get())
        .collect()
}

fn output(source: &str) -> String {
    scarp::check(source).unwrap();
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    String::from_utf8(out).unwrap()
}

fn failure(source: &str, expected: Kind) -> scarp::diagnostics::Diagnostic {
    let options = ExecutionOptions::default();
    let checked = scarp::check_with_options(source, options).unwrap_err();
    assert_eq!(checked.kind, expected);
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    let RunError::Diagnostic(actual) =
        scarp::run_with_io_and_options(source, &mut stdout, &mut stderr, options).unwrap_err()
    else {
        panic!("expected diagnostic");
    };
    assert_eq!(checked, actual);
    assert!(stdout.is_empty() && stderr.is_empty());
    checked
}

#[test]
fn typed_temperatures_compose_with_inference_and_user_functions() {
    assert_eq!(
        output("print(softmax_temp([2.0,2.0],0.5)); print(logsoftmax_temp([5.0],2.0));"),
        "[0.5, 0.5]\n[0.0]\n"
    );
    assert_eq!(
        output("pure funcra probs(scores: vector, temp: float) -> vector { return softmax_temp(scores,temp); } print(probs([2.0,2.0],1.0));"),
        "[0.5, 0.5]\n"
    );
    assert_eq!(
        output("print(topk(softmax_temp([1.0,4.0,4.0,2.0],0.5),3));"),
        "[integer: 1, 2, 3]\n"
    );
}

#[test]
fn temperature_one_matches_existing_softmax_and_logsoftmax() {
    let data = [1000.0, 999.0, -1000.0, 1000.0];
    for (old, new) in [
        (Builtin::Softmax, Builtin::SoftmaxTemp),
        (Builtin::LogSoftmax, Builtin::LogSoftmaxTemp),
    ] {
        let old = numeric::evaluate(
            old,
            &[Value::Vector(NumericVector::new(&data).unwrap())],
            1_000,
        )
        .unwrap();
        let selected = numbers(new, &data, 1.0);
        for (actual, expected) in selected.iter().zip(old.as_vector().unwrap().as_slice()) {
            assert!(
                (actual - expected.get()).abs() <= 1.0e-12,
                "{actual} != {}",
                expected.get()
            );
        }
    }
}

#[test]
fn temperature_controls_concentration_and_log_probabilities() {
    let logits = [0.0, 3.0, 2.0, 3.0];
    let cold = numbers(Builtin::SoftmaxTemp, &logits, 0.25);
    let hot = numbers(Builtin::SoftmaxTemp, &logits, 10.0);
    assert!(cold[1] > hot[1] && cold[0] < hot[0]);
    assert_eq!(cold[1], cold[3]);
    assert_eq!(hot[1], hot[3]);
    for temperature in [0.1, 0.25, 1.0, 10.0, 1000.0] {
        let probs = numbers(Builtin::SoftmaxTemp, &logits, temperature);
        let logs = numbers(Builtin::LogSoftmaxTemp, &logits, temperature);
        let sum: f64 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1.0e-12);
        for (probability, log_probability) in probs.iter().zip(logs) {
            assert!((log_probability.exp() - probability).abs() < 1.0e-12);
        }
    }
}

#[test]
fn overflowed_score_subtraction_is_recovered_after_temperature_scaling() {
    let large = f64::MAX;
    let probabilities = numbers(Builtin::SoftmaxTemp, &[-large, large], large);
    // (-MAX - MAX) overflows, but (-MAX / MAX) - (MAX / MAX)
    // is -2 and must not incorrectly collapse the first class to zero.
    assert!(probabilities[0] > 0.1 && probabilities[0] < 0.2);
    assert!(probabilities[1] > 0.8 && probabilities[1] < 0.9);
    let logs = numbers(Builtin::LogSoftmaxTemp, &[-large, large], large);
    assert!((logs[0] - logs[1] + 2.0).abs() < 1.0e-12);
}

#[test]
fn overflowed_difference_uses_the_exact_scaled_overflow_boundary() {
    // Both ordinary subtraction and rescaling with rounded intermediates
    // overflow here, but the exact quotient rounds to the largest finite float.
    let finite_scores = [-7.815_355_201_255_694e307, 1.664_558_149_044_929_3e308];
    let finite_temperature = 1.360_684_769_682_81;
    assert_eq!(
        numbers(Builtin::LogSoftmaxTemp, &finite_scores, finite_temperature),
        vec![-f64::MAX, 0.0]
    );

    // Separately dividing the inputs used to round this true overflow to MAX.
    let overflow_scores = [-7.278_312_580_476_55e307, 1.701_432_818_016_613e308];
    let overflow_temperature = 1.351_322_997_765_313_2;
    let args = values(&overflow_scores, overflow_temperature);
    assert_eq!(
        numeric::evaluate(Builtin::LogSoftmaxTemp, &args, 8)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber
    );
    assert_eq!(
        numbers(Builtin::SoftmaxTemp, &overflow_scores, overflow_temperature),
        vec![0.0, 1.0]
    );
}

#[test]
fn overflowed_difference_keeps_the_smallest_possible_secondary_magnitude() {
    let midpoint_gap = f64::from_bits((1023 + 970) << 52);
    let just_above_one = f64::from_bits(1.0_f64.to_bits() + 1);
    let scores = [-f64::MAX, midpoint_gap];
    let args = values(&scores, 1.0);
    assert_eq!(
        numeric::evaluate(Builtin::LogSoftmaxTemp, &args, 8)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber
    );
    assert!(numbers(Builtin::LogSoftmaxTemp, &scores, just_above_one)[0].is_finite());
}

#[test]
fn tiny_temperatures_allow_softmax_underflow_but_reject_nonfinite_log_output() {
    let tiny = f64::from_bits(1);
    let args = values(&[0.0, 1.0], tiny);
    let probabilities = numeric::evaluate(Builtin::SoftmaxTemp, &args, 8).unwrap();
    let values = probabilities.as_vector().unwrap().as_slice();
    assert_eq!((values[0].get(), values[1].get()), (0.0, 1.0));
    assert_eq!(
        numeric::evaluate(Builtin::LogSoftmaxTemp, &args, 8)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber
    );
}

#[test]
fn empty_input_invalid_temperature_type_and_arity_are_atomic() {
    for name in ["softmax_temp", "logsoftmax_temp"] {
        for value in ["0.0", "-0.0", "-1.0"] {
            let source = format!("print(\"before\"); print({name}([1.0],{value}));");
            let error = failure(&source, Kind::NumericDomain);
            assert_eq!(&source[error.span.start..error.span.end], value);
        }
        failure(&format!("print({name}([],1.0));"), Kind::NumericDomain);
        failure(&format!("print({name}([1.0],1));"), Kind::TypeMismatch);
        failure(&format!("print({name}([1],1.0));"), Kind::TypeMismatch);
        failure(&format!("print({name}([1.0]));"), Kind::CallArguments);
        failure(
            &format!("print({name}([1.0],1.0,1.0));"),
            Kind::CallArguments,
        );
    }
}

#[test]
fn scalar_work_and_result_storage_are_bounded() {
    let args = values(&[1.0, 2.0, 3.0], 2.0);
    for function in [Builtin::SoftmaxTemp, Builtin::LogSoftmaxTemp] {
        numeric::evaluate_with_vector_limit(function, &args, 12, 24).unwrap();
        assert_eq!(
            numeric::evaluate_with_vector_limit(function, &args, 11, 24)
                .unwrap_err()
                .kind,
            Kind::ExecutionLimit
        );
        assert_eq!(
            numeric::evaluate_with_vector_limit(function, &args, 12, 23)
                .unwrap_err()
                .kind,
            Kind::VectorBudget
        );
    }
}

#[test]
fn windows_and_equal_scores_keep_independent_immutable_inputs() {
    assert_eq!(
        output("bind source=[20.0,1.0,1.0,5.0]; bind visible=window(source,1,2); print(softmax_temp(visible,2.0)); print(source);"),
        "[0.5, 0.5]\n[20.0, 1.0, 1.0, 5.0]\n"
    );
}

#[test]
fn tempered_logs_keep_tiny_tail_at_non_initial_maximum() {
    let scores = [-92.0, 0.0, -90.0, -2000.0];
    let logs = numbers(Builtin::LogSoftmaxTemp, &scores, 2.0);
    let tail = (-45.0_f64).exp() + (-46.0_f64).exp();
    assert_eq!(logs[1], -tail.ln_1p());
    assert_eq!(logs[3], -1000.0);
    let ties = numbers(Builtin::LogSoftmaxTemp, &[0.0, -90.0, -0.0], 2.0);
    assert_eq!(ties[0], -2.0_f64.ln());
    assert_eq!(ties[2], ties[0]);
}
