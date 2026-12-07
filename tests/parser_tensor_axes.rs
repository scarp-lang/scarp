use scarp::{
    ast::{ExpressionKind, Statement},
    diagnostics::DiagnosticKind,
    parser::MAX_EXPRESSION_DEPTH,
    value::MAX_TENSOR_RANK,
};

#[test]
fn rank_eight_axes_flatten_in_source_order_with_exact_cell_spans() {
    let source = "bind x = [tensor: <float,2,1,1,1,1,1,1,2> [[[[[[[[1.0,2.0,]]]]]]],[[[[[[[3.0,4.0]]]]]]]]];";
    let tree = scarp::parse(source).unwrap();
    let Statement::Declaration { initializer, .. } = &tree.statements[0] else {
        panic!("expected binding");
    };
    let ExpressionKind::Tensor { kind, elements } = &initializer.nodes()[initializer.root()].kind
    else {
        panic!("expected tensor");
    };
    assert_eq!(
        kind.as_tensor().unwrap().dimensions(),
        &[2, 1, 1, 1, 1, 1, 1, 2]
    );
    let spells: Vec<_> = elements
        .iter()
        .map(|&index| {
            let cell = &initializer.nodes()[index];
            &source[cell.span.start..cell.span.end]
        })
        .collect();
    assert_eq!(spells, ["1.0", "2.0", "3.0", "4.0"]);

    let mut output = Vec::new();
    scarp::run(&format!("{source}\nprint(x);"), &mut output).unwrap();
    assert_eq!(
        output,
        b"tensor<float, 2, 1, 1, 1, 1, 1, 1, 2> [1.0, 2.0, 3.0, 4.0]\n"
    );
}

#[test]
fn dimensions_retire_before_an_adjacent_tensor_expression() {
    let source = "print(tensor_sum([tensor: <float,2,2> [[1.0,2.0],[3.0,4.0],]]), tensor_item([tensor: <float> 5.0]), tensor_sum([tensor: <float,2,0,5> []]));";
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    assert_eq!(output, b"10.0 5.0 0.0\n");
}

#[test]
fn tensor_axis_errors_keep_the_inner_or_excess_token_span() {
    for (payload, spelling, message) in [
        (
            "[[1.0,2.0],[3.0]]",
            "[",
            "tensor axis requires 2 entries, found 1",
        ),
        (
            "[[1.0,2.0],[3.0,4.0,5.0]]",
            "5.0",
            "tensor axis requires exactly 2 entries",
        ),
        (
            "[[1.0,2.0]]",
            "[",
            "tensor axis requires 2 entries, found 1",
        ),
    ] {
        let source = format!("// हिंदी\nbind x = [tensor: <float,2,2> {payload}];");
        let error = scarp::parse(&source).unwrap_err();
        assert_eq!(error.kind, DiagnosticKind::TensorShape);
        assert_eq!(error.message, message);
        assert_eq!(&source[error.span.start..error.span.end], spelling);
        let payload_start = source.find(payload).unwrap();
        let expected_start = if spelling == "5.0" {
            source.find("5.0").unwrap()
        } else if payload.contains("3.0") {
            source.find("[3.0]").unwrap()
        } else {
            payload_start
        };
        assert_eq!(error.span.start, expected_start);
    }
}

#[test]
fn all_axes_count_in_the_surrounding_expression_depth_limit() {
    let dimensions = ",1".repeat(MAX_TENSOR_RANK);
    let left = "[".repeat(MAX_TENSOR_RANK);
    let right = "]".repeat(MAX_TENSOR_RANK);
    let bare = format!("[tensor: <float{dimensions}> {left}1.0{right}]");
    let groups = MAX_EXPRESSION_DEPTH - MAX_TENSOR_RANK - 1;
    let make = |n| format!("bind x = {}{bare}{};", "(".repeat(n), ")".repeat(n));
    assert!(scarp::parse(&make(groups)).is_ok());
    let source = make(groups + 1);
    let error = scarp::parse(&source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::ExpressionNesting);
    assert_eq!(
        error.span.start,
        source.find(&left).unwrap() + MAX_TENSOR_RANK - 1
    );
    assert_eq!(&source[error.span.start..error.span.end], "[");
}

#[test]
fn an_inner_rank_eight_scalar_expression_does_not_contaminate_outer_axes() {
    let wrap = |expression: &str| {
        format!(
            "[tensor: <float{}> {}{expression}{}]",
            ",1".repeat(MAX_TENSOR_RANK),
            "[".repeat(MAX_TENSOR_RANK),
            "]".repeat(MAX_TENSOR_RANK),
        )
    };
    let inner = wrap("2.0");
    let outer = wrap(&format!("tensor_sum({inner}) + 3.0"));
    let source = format!("print(tensor_sum({outer}));");
    let mut output = Vec::new();
    scarp::run(&source, &mut output).unwrap();
    assert_eq!(output, b"5.0\n");
}
