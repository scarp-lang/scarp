use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::autodiff::{Graph, GraphLimits, Unary},
};

const LIMITS: GraphLimits = GraphLimits {
    max_steps: 1024,
    max_vector_bytes: 1024,
};

fn distance(left: f64, right: f64) -> u64 {
    assert_eq!(left.is_sign_negative(), right.is_sign_negative());
    left.to_bits().abs_diff(right.to_bits())
}

#[test]
fn scalar_exp_keeps_weighted_gradients_without_changing_forward_exp() {
    let mut graph = Graph::new(2).unwrap();
    let x = graph.input().unwrap();
    let y = graph.unary(Unary::Exp, &x).unwrap();
    for (input, expected) in [
        (-708.5, 2.006_132_305_331_305_8e-8),
        (-750.0, 1.901_684_963_475_006_4e-26),
        (-1_000.0, 5.075_958_897_549_457e-135),
        (-1_024.0, 1.916_242_777_947_98e-145),
        (-1_024.25, 1.492_371_376_020_811e-145),
        (-1_300.0, 2.613_205_272_531_835_3e-265),
    ] {
        for sign in [1.0, -1.0] {
            let tape = graph.evaluate(&y, &[input], sign * 1e300, LIMITS).unwrap();
            assert_eq!(tape.output().to_bits(), input.exp().to_bits());
            assert!(distance(tape.gradient(&x).unwrap(), sign * expected) <= 4);
        }
    }
}

#[test]
fn four_factor_path_preserves_minimum_subnormals_and_true_zero() {
    let mut graph = Graph::new(2).unwrap();
    let x = graph.input().unwrap();
    let y = graph.unary(Unary::Exp, &x).unwrap();
    for (input, seed, output) in [
        (-1454.0, f64::MAX, 1),
        (-1454.0, -f64::MAX, (1 << 63) | 1),
        (-1455.0, f64::MAX, 0),
        (-1501.0, -f64::MAX, 0),
        (-f64::MAX, f64::MAX, 0),
        (-750.0, 0.0, 0),
        (-750.0, f64::from_bits(1), 0),
    ] {
        let tape = graph.evaluate(&y, &[input], seed, LIMITS).unwrap();
        assert_eq!(tape.gradient(&x).unwrap().to_bits(), output);
    }
}

#[test]
fn ordinary_bytes_and_forward_diagnostics_are_unchanged() {
    let mut graph = Graph::new(2).unwrap();
    let x = graph.input().unwrap();
    let y = graph.unary(Unary::Exp, &x).unwrap();
    for input in [-708.0, -321.0, -5.0, -0.0, 0.0, 1.0, 43.0, 700.0] {
        for seed in [-0.5, -0.125, 0.125, 0.5] {
            let tape = graph.evaluate(&y, &[input], seed, LIMITS).unwrap();
            assert_eq!(tape.output().to_bits(), input.exp().to_bits());
            assert_eq!(
                tape.gradient(&x).unwrap().to_bits(),
                (seed * input.exp()).to_bits()
            );
        }
    }
    assert_eq!(
        graph
            .evaluate(&y, &[1_000.0], 0.0, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber
    );
}

#[test]
fn only_nonzero_tail_cotangents_pay_for_fallback_work() {
    let mut graph = Graph::new(2).unwrap();
    let x = graph.input().unwrap();
    let y = graph.unary(Unary::Exp, &x).unwrap();
    let at = |input, seed, max_steps| {
        graph.evaluate(
            &y,
            &[input],
            seed,
            GraphLimits {
                max_steps,
                ..LIMITS
            },
        )
    };
    assert!(at(1.0, 1.0, 33).is_ok());
    assert!(at(-750.0, 0.0, 33).is_ok());
    assert!(at(-750.0, 1e300, 40).is_ok());
    assert_eq!(
        at(-750.0, 1e300, 39).unwrap_err().kind,
        Kind::ExecutionLimit
    );
}

#[test]
fn source_graph_keeps_a_nonzero_gradient_for_a_rounded_zero_primal() {
    let input = "bind x = -750.0; print(value_grad(x, scalar_exp(x) * 1e300));";
    let mut bytes = Vec::new();
    scarp::run(input, &mut bytes).unwrap();
    let rendered = String::from_utf8(bytes).unwrap();
    let (primal, gradient) = rendered
        .trim()
        .trim_start_matches('(')
        .trim_end_matches(')')
        .split_once(", ")
        .unwrap();
    assert_eq!(primal, "0.0");
    assert!(distance(gradient.parse().unwrap(), 1.901_684_963_475_006_4e-26) <= 4);
}

#[test]
fn exact_enclosure_corrects_both_sides_of_the_underflow_cutoff() {
    let mut graph = Graph::new(2).unwrap();
    let x = graph.input().unwrap();
    let y = graph.unary(Unary::Exp, &x).unwrap();
    // The unfenced staged products round these both ways incorrectly.
    // Independent rational exponential intervals establish these bits.
    for (input, weight, expected) in [
        (0xc093b4279a123159, 0x6e739ead648027cd, 1),
        (0xc08d7bdcc3c06482, 0x51d1d9e8d0a07d4c, 1),
        (0xc0950176a441b623, 0x75f6c8c03ce1d58c, 0),
        (0xc08c593826106800, 0x4e8acd6ca9241663, 0),
    ] {
        let tape = graph
            .evaluate(&y, &[f64::from_bits(input)], f64::from_bits(weight), LIMITS)
            .unwrap();
        assert_eq!(tape.gradient(&x).unwrap().to_bits(), expected);
    }
}
