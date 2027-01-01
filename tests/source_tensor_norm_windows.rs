use scarp::{diagnostics::DiagnosticKind as Kind, RunError};

fn numbers(source: &str) -> Vec<f64> {
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    String::from_utf8(output)
        .unwrap()
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect()
}

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{a} != {b}");
    }
}

fn reject(source: &str, kind: Kind) {
    let diagnostic = scarp::check(source).unwrap_err();
    assert_eq!(diagnostic.kind, kind, "{source}: {diagnostic:?}");
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let RunError::Diagnostic(actual) =
        scarp::run_with_io(source, &mut stdout, &mut stderr).unwrap_err()
    else {
        panic!("expected a diagnostic");
    };
    assert_eq!(actual, diagnostic);
    assert!(stdout.is_empty());
    assert!(stderr.is_empty());
}

#[test]
fn source_extrema_reduction_has_inferred_shape() {
    let values = numbers(
        r#"
        bind x: tensor<float, 2, 3> = [[1.0,5.0,-2.0],[4.0,2.0,8.0]];
        bind max: tensor<float, 3> = tensor_max_axis(x,0);
        bind min: tensor<float, 2> = tensor_min_axis(x,1);
        print(max[0],max[1],max[2],min[0],min[1]);
    "#,
    );
    assert_eq!(values, [4.0, 5.0, 8.0, -2.0, 2.0]);
}

#[test]
fn source_axis_norms_and_rank_zero_item() {
    let values = numbers(
        r#"
        bind x: tensor<float, 2> = [-3.0,4.0];
        print(tensor_item(tensor_l1_norm_axis(x,0)), tensor_item(tensor_l2_norm_axis(x,0)));
    "#,
    );
    assert_eq!(values, [7.0, 5.0]);
}

#[test]
fn source_axis_extrema_backwards_keep_first_tie() {
    let values = numbers(
        r#"
        bind x: tensor<float,2,2> = [[3.0,3.0],[-1.0,-1.0]];
        bind upstream: tensor<float,2> = [5.0,-2.0];
        bind a = tensor_max_axis_backward(x,1,upstream);
        bind b = tensor_min_axis_backward(x,1,upstream);
        print(a[0][0],a[0][1],a[1][0],a[1][1],b[0][0],b[0][1],b[1][0],b[1][1]);
    "#,
    );
    assert_eq!(values, [5.0, 0.0, -2.0, 0.0, 5.0, 0.0, -2.0, 0.0]);
}

#[test]
fn source_axis_norm_backwards_include_zero_subgradient() {
    let actual = numbers(
        r#"
        bind x: tensor<float,2,2> = [[-3.0,4.0],[0.0,0.0]];
        bind upstream: tensor<float,2> = [2.0,3.0];
        bind a = tensor_l1_norm_axis_backward(x,1,upstream);
        bind b = tensor_l2_norm_axis_backward(x,1,upstream);
        print(a[0][0],a[0][1],a[1][0],a[1][1],b[0][0],b[0][1],b[1][0],b[1][1]);
    "#,
    );
    close(&actual, &[-2.0, 2.0, 0.0, 0.0, -1.2, 1.6, 0.0, 0.0]);
}

#[test]
fn source_global_norm_returns_float() {
    let values = numbers(
        r#"
        bind x: tensor<float,2,2> = [[3.0,-4.0],[0.0,12.0]];
        bind a: float = tensor_l1_norm(x);
        bind b: float = tensor_l2_norm(x);
        bind c: float = tensor_inf_norm(x);
        print(a,b,c);
    "#,
    );
    close(&values, &[19.0, 13.0, 12.0]);
}

#[test]
fn source_global_clip_supports_all_norms() {
    let values = numbers(
        r#"
        bind x: tensor<float,2> = [3.0,-4.0];
        bind a = tensor_clip_l1_norm(x,3.5);
        bind b = tensor_clip_l2_norm(x,2.5);
        bind c = tensor_clip_inf_norm(x,2.0);
        print(a[0],a[1],b[0],b[1],c[0],c[1],x[0],x[1]);
    "#,
    );
    close(&values, &[1.5, -2.0, 1.5, -2.0, 1.5, -2.0, 3.0, -4.0]);
}

#[test]
fn source_clip_axis_supports_strided_columns() {
    let values = numbers(
        r#"
        bind x: tensor<float,2,2> = [[3.0,1.0],[4.0,-2.0]];
        bind y: tensor<float,2,2> = tensor_clip_l1_norm_axis(x,0,3.0);
        print(y[0][0],y[0][1],y[1][0],y[1][1]);
    "#,
    );
    close(&values, &[9.0 / 7.0, 1.0, 12.0 / 7.0, -2.0]);
}

#[test]
fn source_clip_axis_preserves_unclipped_slices() {
    let values = numbers(
        r#"
        bind x: tensor<float,2,2> = [[3.0,4.0],[0.6,-0.8]];
        bind y = tensor_clip_l2_norm_axis(x,1,2.5);
        bind z = tensor_clip_inf_norm_axis(x,1,2.0);
        print(y[0][0],y[0][1],y[1][0],y[1][1],z[0][0],z[0][1],z[1][0],z[1][1]);
    "#,
    );
    close(&values, &[1.5, 2.0, 0.6, -0.8, 1.5, 2.0, 0.6, -0.8]);
}

#[test]
fn source_clip_accepts_runtime_finite_float_parameter() {
    let values = numbers(
        r#"
        pure funcra clipped(x: tensor<float,2>, limit: float) -> tensor<float,2> {
            return tensor_clip_l2_norm(x,limit);
        }
        bind x: tensor<float,2> = [3.0,4.0];
        bind y = clipped(x,2.5);
        print(y[0],y[1]);
    "#,
    );
    close(&values, &[1.5, 2.0]);
}

#[test]
fn source_norm_clip_rejects_wrong_limit_type() {
    reject(
        "bind x: tensor<float,2> = [3.0,4.0]; print(tensor_clip_l2_norm(x, true));",
        Kind::TypeMismatch,
    );
}

#[test]
fn source_axis_norm_rejects_wrong_axis() {
    reject(
        "bind x: tensor<float,2> = [3.0,4.0]; print(tensor_max_axis(x,2));",
        Kind::TensorShape,
    );
}

#[test]
fn source_axis_norm_backward_requires_exact_upstream_shape() {
    reject("bind x: tensor<float,2,2> = [[3.0,4.0],[1.0,1.0]]; bind g: tensor<float,1,2> = [[1.0,2.0]]; print(tensor_l2_norm_axis_backward(x,1,g));", Kind::TensorShape);
}

#[test]
fn source_clipping_reports_negative_bound_at_runtime() {
    let source = "bind x: tensor<float,2> = [3.0,4.0]; print(tensor_clip_l2_norm(x,-1.0));";
    assert!(scarp::check(source).is_err());
    let mut output = Vec::new();
    assert!(scarp::run(source, &mut output).is_err());
    assert!(output.is_empty());
}

#[test]
fn source_first_difference_forward_and_backward() {
    let values = numbers(
        r#"
        bind x: tensor<float,3> = [1.0,4.0,8.0];
        bind y: tensor<float,2> = tensor_diff_axis(x,0);
        bind g: tensor<float,2> = [2.0,3.0];
        bind z: tensor<float,3> = tensor_diff_axis_backward(x,0,g);
        print(y[0],y[1],z[0],z[1],z[2]);
    "#,
    );
    assert_eq!(values, [3.0, 4.0, -2.0, -1.0, 3.0]);
}

#[test]
fn source_moving_mean_infers_shape_and_vjp() {
    let values = numbers(
        r#"
        bind x: tensor<float,2,3> = [[2.0,4.0,6.0],[8.0,10.0,12.0]];
        bind y: tensor<float,2,2> = tensor_moving_mean_axis(x,1,2);
        bind g: tensor<float,2,2> = [[1.0,2.0],[3.0,4.0]];
        bind z: tensor<float,2,3> = tensor_moving_mean_axis_backward(x,1,2,g);
        print(y[0][0],y[0][1],y[1][0],y[1][1],z[0][0],z[0][1],z[0][2],z[1][0],z[1][1],z[1][2]);
    "#,
    );
    close(
        &values,
        &[3.0, 5.0, 9.0, 11.0, 0.5, 1.5, 1.0, 1.5, 3.5, 2.0],
    );
}

#[test]
fn source_moving_mean_rejects_zero_window() {
    reject(
        "bind x: tensor<float,2> = [1.0,2.0]; print(tensor_moving_mean_axis(x,0,0));",
        Kind::TensorShape,
    );
}

#[test]
fn source_moving_mean_rejects_wrong_upstream_dimensions() {
    reject("bind x: tensor<float,3> = [1.0,2.0,3.0]; bind g: tensor<float,3> = [1.0,2.0,3.0]; print(tensor_moving_mean_axis_backward(x,0,2,g));", Kind::TensorShape);
}

#[test]
fn source_first_difference_rejects_wrong_argument_count() {
    reject(
        "bind x: tensor<float,2> = [1.0,2.0]; print(tensor_diff_axis(x));",
        Kind::CallArguments,
    );
}

#[test]
fn source_take_axis_accepts_repeated_and_reordered_indices() {
    let values = numbers(
        r#"
        bind x: tensor<float, 2, 3> = [[1.0,2.0,3.0],[4.0,5.0,6.0]];
        bind z: tensor<float, 2, 3> = tensor_take_axis(x,1,2,0,2);
        print(z[0][0],z[0][1],z[0][2],z[1][0],z[1][1],z[1][2]);
    "#,
    );
    assert_eq!(values, [3.0, 1.0, 3.0, 6.0, 4.0, 6.0]);
}

#[test]
fn source_take_axis_backwards_accumulates_duplicate_indices() {
    let values = numbers(
        r#"
        bind x: tensor<float, 3, 2> = [[1.0,2.0],[3.0,4.0],[5.0,6.0]];
        bind g: tensor<float, 2, 2> = [[10.0,20.0],[30.0,40.0]];
        bind z: tensor<float, 3, 2> = tensor_take_axis_backward(x,0,2,2,g);
        print(z[0][0],z[0][1],z[1][0],z[1][1],z[2][0],z[2][1]);
    "#,
    );
    assert_eq!(values, [0.0, 0.0, 0.0, 0.0, 40.0, 60.0]);
}

#[test]
fn source_take_axis_validates_index_before_execution() {
    reject(
        "bind x: tensor<float,2> = [1.0,2.0]; print(tensor_take_axis(x,0,2));",
        Kind::VectorIndex,
    );
}

#[test]
fn source_take_axis_backward_requires_exact_shape() {
    reject("bind x: tensor<float,2,2> = [[1.0,2.0],[3.0,4.0]]; bind g: tensor<float,2> = [1.0,2.0]; print(tensor_take_axis_backward(x,1,0,g));", Kind::TensorShape);
}

#[test]
fn source_diagonal_for_positive_and_negative_offsets() {
    let values = numbers(
        r#"
        bind x: tensor<float, 2, 3> = [[1.0,2.0,3.0],[4.0,5.0,6.0]];
        bind a: tensor<float,2> = tensor_diagonal(x,1);
        bind b: tensor<float,1> = tensor_diagonal(x,-1);
        print(a[0],a[1],b[0]);
    "#,
    );
    assert_eq!(values, [2.0, 6.0, 4.0]);
}

#[test]
fn source_trace_and_diagonal_keep_batch_dimensions() {
    let values = numbers(
        r#"
        bind x: tensor<float,2,2,2> = [[[1.0,2.0],[3.0,4.0]],[[5.0,6.0],[7.0,8.0]]];
        bind a: tensor<float,2,2> = tensor_diagonal(x,0);
        bind b: tensor<float,2> = tensor_trace(x,0);
        print(a[0][0],a[0][1],a[1][0],a[1][1],b[0],b[1]);
    "#,
    );
    assert_eq!(values, [1.0, 4.0, 5.0, 8.0, 5.0, 13.0]);
}

#[test]
fn source_trace_out_of_range_offset_is_zero() {
    let values = numbers(
        r#"
        bind x: tensor<float,2,2> = [[1.0,2.0],[3.0,4.0]];
        print(tensor_item(tensor_trace(x,3)),tensor_item(tensor_trace(x,-3)));
    "#,
    );
    assert_eq!(values, [0.0, 0.0]);
}

#[test]
fn source_diagonal_backward_scatter() {
    let values = numbers(
        r#"
        bind x: tensor<float,2,3> = [[1.0,2.0,3.0],[4.0,5.0,6.0]];
        bind g: tensor<float,2> = [2.0,3.0];
        bind z: tensor<float,2,3> = tensor_diagonal_backward(x,1,g);
        print(z[0][0],z[0][1],z[0][2],z[1][0],z[1][1],z[1][2]);
    "#,
    );
    assert_eq!(values, [0.0, 2.0, 0.0, 0.0, 0.0, 3.0]);
}

#[test]
fn source_trace_backward_distributes_batch_gradient() {
    let values = numbers(
        r#"
        bind x: tensor<float,2,2,2> = [[[1.0,2.0],[3.0,4.0]],[[5.0,6.0],[7.0,8.0]]];
        bind g: tensor<float,2> = [2.0,3.0];
        bind z: tensor<float,2,2,2> = tensor_trace_backward(x,0,g);
        print(z[0][0][0],z[0][0][1],z[0][1][0],z[0][1][1],z[1][0][0],z[1][0][1],z[1][1][0],z[1][1][1]);
    "#,
    );
    assert_eq!(values, [2.0, 0.0, 0.0, 2.0, 3.0, 0.0, 0.0, 3.0]);
}

#[test]
fn source_diagonal_requires_matrix_rank() {
    reject(
        "bind x: tensor<float,2> = [1.0,2.0]; print(tensor_diagonal(x,0));",
        Kind::TensorShape,
    );
}

#[test]
fn source_trace_backward_requires_exact_batch_shape() {
    reject("bind x: tensor<float,2,2> = [[1.0,2.0],[3.0,4.0]]; bind g: tensor<float,1> = [1.0]; print(tensor_trace_backward(x,0,g));", Kind::TensorShape);
}

#[test]
fn automatic_graph_supports_new_axis_reductions() {
    let values = numbers(
        r#"
        bind x: tensor<float,2,2> = [[3.0,4.0],[-3.0,-4.0]];
        bind result = tensor_value_grad(x,tensor_sum(tensor_l2_norm_axis(x,1)));
        print(result[0],result[1][0][0],result[1][0][1],result[1][1][0],result[1][1][1]);
    "#,
    );
    close(&values, &[10.0, 0.6, 0.8, -0.6, -0.8]);
}

#[test]
fn automatic_graph_extrema_tie_matches_explicit_vjp() {
    let values = numbers(
        r#"
        bind x: tensor<float,3> = [3.0,3.0,1.0];
        bind result = tensor_value_grad(x,tensor_sum(tensor_max_axis(x,0)));
        print(result[0],result[1][0],result[1][1],result[1][2]);
    "#,
    );
    assert_eq!(values, [3.0, 1.0, 0.0, 0.0]);
}

#[test]
fn automatic_graph_difference_and_mean_chain() {
    let values = numbers(
        r#"
        bind x: tensor<float,4> = [1.0,4.0,9.0,16.0];
        bind result = tensor_value_grad(x,tensor_sum(tensor_moving_mean_axis(tensor_diff_axis(x,0),0,2)));
        print(result[0],result[1][0],result[1][1],result[1][2],result[1][3]);
    "#,
    );
    close(&values, &[10.0, -0.5, -0.5, 0.5, 0.5]);
}

#[test]
fn automatic_graph_static_gather_duplicate_scatter() {
    let values = numbers(
        r#"
        bind x: tensor<float,3> = [3.0,4.0,1.0];
        bind result = tensor_value_grad(x,tensor_sum(tensor_take_axis(x,0,2,0,2)));
        print(result[0],result[1][0],result[1][1],result[1][2]);
    "#,
    );
    assert_eq!(values, [5.0, 1.0, 0.0, 2.0]);
}

#[test]
fn automatic_graph_multiple_gather_lists_remain_distinct() {
    let values = numbers(
        r#"
        bind x: tensor<float,3> = [3.0,4.0,1.0];
        bind result = tensor_value_grad(x,tensor_sum(tensor_take_axis(x,0,0,1)+tensor_take_axis(x,0,1,2)));
        print(result[0],result[1][0],result[1][1],result[1][2]);
    "#,
    );
    assert_eq!(values, [12.0, 1.0, 2.0, 1.0]);
}

#[test]
fn automatic_graph_trace_and_diagonal_accumulate_shared_input() {
    let values = numbers(
        r#"
        bind x: tensor<float,2,2> = [[3.0,4.0],[1.0,2.0]];
        bind result = tensor_value_grad(x,tensor_sum(tensor_reshape(tensor_trace(x,0),1)+tensor_diagonal(x,1)));
        print(result[0],result[1][0][0],result[1][0][1],result[1][1][0],result[1][1][1]);
    "#,
    );
    assert_eq!(values, [9.0, 1.0, 1.0, 0.0, 1.0]);
}
