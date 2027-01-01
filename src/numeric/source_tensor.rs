//! Shape checking and dispatch for source tensor calls.

use super::{
    tensor::{self, TensorBinary, TensorLoss, TensorMathUnary, TensorUnary},
    tensor::{norm_clip::ClipNorm, reduction_ext::TensorReduction},
    Builtin,
};
use crate::{
    ast::{BinaryOperator, CallArgument, Expression, ExpressionKind},
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    types::SourceType,
    value::{NumericTensor, TensorValue, Value, ValueType, MAX_TENSOR_RANK},
};

#[derive(Debug, Clone, Copy)]
pub(crate) enum TensorCall {
    Binary(TensorBinary),
    BinaryBackward(TensorBinary),
    Matmul,
    MatmulBackward,
    Unary(TensorUnary),
    UnaryBackward(TensorUnary),
    MathUnary(TensorMathUnary),
    MathUnaryBackward(TensorMathUnary),
    Loss(TensorLoss),
    LossBackward(TensorLoss),
    Reshape,
    Broadcast,
    Transpose,
    Concatenate,
    ConcatenateBackward,
    Sum,
    SumAxis,
    SumAxisBackward,
    Reduction(TensorReduction),
    ReductionBackward(TensorReduction),
    Norm(ClipNorm),
    Clip(ClipNorm),
    ClipAxis(ClipNorm),
    TakeAxis,
    TakeAxisBackward,
    Diagonal,
    DiagonalBackward,
    Trace,
    TraceBackward,
    DifferenceAxis,
    DifferenceAxisBackward,
    MovingMeanAxis,
    MovingMeanAxisBackward,
    MeanAxis,
    MeanAxisBackward,
    VarianceAxis,
    VarianceAxisBackward,
    RmsAxis,
    RmsAxisBackward,
    LogSumExpAxis,
    LogSumExpAxisBackward,
    SoftmaxAxis,
    SoftmaxAxisBackward,
    LogSoftmaxAxis,
    LogSoftmaxAxisBackward,
    NormalizeAxis,
    NormalizeAxisBackward,
    ReverseAxis,
    ReverseAxisBackward,
    SliceAxis,
    SliceAxisBackward,
    PermuteAxes,
    PermuteAxesBackward,
    CumulativeSumAxis,
    CumulativeSumAxisBackward,
    PadAxis,
    PadAxisBackward,
    RepeatAxis,
    RepeatAxisBackward,
    RollAxis,
    RollAxisBackward,
    Conv1d,
    Conv1dBackward,
    ConvTranspose1d,
    Conv2d,
    Conv2dBackward,
    AveragePool1d,
    AveragePool1dBackward,
    MaxPool1d,
    MaxPool1dBackward,
    AveragePool2d,
    AveragePool2dBackward,
    MaxPool2d,
    MaxPool2dBackward,
    Item,
}

impl TensorCall {
    pub(crate) fn named(name: &str) -> Option<Self> {
        let (operation, backward) = name
            .strip_suffix("_backward")
            .map_or((name, false), |name| (name, true));
        let unary = match operation {
            "tensor_neg" => Some(TensorUnary::Negate),
            "tensor_square" => Some(TensorUnary::Square),
            "tensor_exp" => Some(TensorUnary::Exp),
            "tensor_log" => Some(TensorUnary::Log),
            "tensor_relu" => Some(TensorUnary::Relu),
            "tensor_sigmoid" => Some(TensorUnary::Sigmoid),
            "tensor_tanh" => Some(TensorUnary::Tanh),
            "tensor_softplus" => Some(TensorUnary::Softplus),
            _ => None,
        };
        if let Some(operation) = unary {
            return Some(if backward {
                Self::UnaryBackward(operation)
            } else {
                Self::Unary(operation)
            });
        }
        if let Some(operation) = TensorMathUnary::named(operation) {
            return Some(if backward {
                Self::MathUnaryBackward(operation)
            } else {
                Self::MathUnary(operation)
            });
        }
        if let Some(operation) = TensorLoss::named(operation) {
            return Some(if backward {
                Self::LossBackward(operation)
            } else {
                Self::Loss(operation)
            });
        }
        let reduction = match operation {
            "tensor_max_axis" => Some(TensorReduction::Maximum),
            "tensor_min_axis" => Some(TensorReduction::Minimum),
            "tensor_l1_norm_axis" => Some(TensorReduction::L1Norm),
            "tensor_l2_norm_axis" => Some(TensorReduction::L2Norm),
            _ => None,
        };
        if let Some(reduction) = reduction {
            return Some(if backward {
                Self::ReductionBackward(reduction)
            } else {
                Self::Reduction(reduction)
            });
        }
        Some(match (operation, backward) {
            ("tensor_l1_norm", false) => Self::Norm(ClipNorm::L1),
            ("tensor_l2_norm", false) => Self::Norm(ClipNorm::L2),
            ("tensor_inf_norm", false) => Self::Norm(ClipNorm::Infinity),
            ("tensor_clip_l1_norm", false) => Self::Clip(ClipNorm::L1),
            ("tensor_clip_l2_norm", false) => Self::Clip(ClipNorm::L2),
            ("tensor_clip_inf_norm", false) => Self::Clip(ClipNorm::Infinity),
            ("tensor_clip_l1_norm_axis", false) => Self::ClipAxis(ClipNorm::L1),
            ("tensor_clip_l2_norm_axis", false) => Self::ClipAxis(ClipNorm::L2),
            ("tensor_clip_inf_norm_axis", false) => Self::ClipAxis(ClipNorm::Infinity),
            ("tensor_take_axis", false) => Self::TakeAxis,
            ("tensor_take_axis", true) => Self::TakeAxisBackward,
            ("tensor_diagonal", false) => Self::Diagonal,
            ("tensor_diagonal", true) => Self::DiagonalBackward,
            ("tensor_trace", false) => Self::Trace,
            ("tensor_trace", true) => Self::TraceBackward,
            ("tensor_diff_axis", false) => Self::DifferenceAxis,
            ("tensor_diff_axis", true) => Self::DifferenceAxisBackward,
            ("tensor_moving_mean_axis", false) => Self::MovingMeanAxis,
            ("tensor_moving_mean_axis", true) => Self::MovingMeanAxisBackward,
            ("tensor_add", true) => Self::BinaryBackward(TensorBinary::Add),
            ("tensor_sub", true) => Self::BinaryBackward(TensorBinary::Subtract),
            ("tensor_mul", true) => Self::BinaryBackward(TensorBinary::Multiply),
            ("tensor_div", true) => Self::BinaryBackward(TensorBinary::Divide),
            ("tensor_matmul", true) => Self::MatmulBackward,
            ("tensor_sum_axis", true) => Self::SumAxisBackward,
            ("tensor_mean_axis", true) => Self::MeanAxisBackward,
            ("tensor_variance_axis", true) => Self::VarianceAxisBackward,
            ("tensor_rms_axis", true) => Self::RmsAxisBackward,
            ("tensor_logsumexp_axis", true) => Self::LogSumExpAxisBackward,
            ("tensor_softmax_axis", true) => Self::SoftmaxAxisBackward,
            ("tensor_logsoftmax_axis", true) => Self::LogSoftmaxAxisBackward,
            ("tensor_normalize_axis", true) => Self::NormalizeAxisBackward,
            ("tensor_reverse_axis", true) => Self::ReverseAxisBackward,
            ("tensor_slice_axis", true) => Self::SliceAxisBackward,
            ("tensor_permute", true) => Self::PermuteAxesBackward,
            ("tensor_cumsum_axis", true) => Self::CumulativeSumAxisBackward,
            ("tensor_pad_axis", true) => Self::PadAxisBackward,
            ("tensor_repeat_axis", true) => Self::RepeatAxisBackward,
            ("tensor_roll_axis", true) => Self::RollAxisBackward,
            ("tensor_conv1d", true) => Self::Conv1dBackward,
            ("tensor_conv2d", true) => Self::Conv2dBackward,
            ("tensor_avg_pool1d", true) => Self::AveragePool1dBackward,
            ("tensor_max_pool1d", true) => Self::MaxPool1dBackward,
            ("tensor_avg_pool2d", true) => Self::AveragePool2dBackward,
            ("tensor_max_pool2d", true) => Self::MaxPool2dBackward,
            ("tensor_concat", true) => Self::ConcatenateBackward,
            ("tensor_reshape", false) => Self::Reshape,
            ("tensor_broadcast", false) => Self::Broadcast,
            ("tensor_transpose", false) => Self::Transpose,
            ("tensor_concat", false) => Self::Concatenate,
            ("tensor_sum", false) => Self::Sum,
            ("tensor_sum_axis", false) => Self::SumAxis,
            ("tensor_mean_axis", false) => Self::MeanAxis,
            ("tensor_variance_axis", false) => Self::VarianceAxis,
            ("tensor_rms_axis", false) => Self::RmsAxis,
            ("tensor_logsumexp_axis", false) => Self::LogSumExpAxis,
            ("tensor_softmax_axis", false) => Self::SoftmaxAxis,
            ("tensor_logsoftmax_axis", false) => Self::LogSoftmaxAxis,
            ("tensor_normalize_axis", false) => Self::NormalizeAxis,
            ("tensor_reverse_axis", false) => Self::ReverseAxis,
            ("tensor_slice_axis", false) => Self::SliceAxis,
            ("tensor_permute", false) => Self::PermuteAxes,
            ("tensor_cumsum_axis", false) => Self::CumulativeSumAxis,
            ("tensor_pad_axis", false) => Self::PadAxis,
            ("tensor_repeat_axis", false) => Self::RepeatAxis,
            ("tensor_roll_axis", false) => Self::RollAxis,
            ("tensor_conv1d", false) => Self::Conv1d,
            ("tensor_conv_transpose1d", false) => Self::ConvTranspose1d,
            ("tensor_conv2d", false) => Self::Conv2d,
            ("tensor_avg_pool1d", false) => Self::AveragePool1d,
            ("tensor_max_pool1d", false) => Self::MaxPool1d,
            ("tensor_avg_pool2d", false) => Self::AveragePool2d,
            ("tensor_max_pool2d", false) => Self::MaxPool2d,
            ("tensor_item", false) => Self::Item,
            _ => return None,
        })
    }

    pub(crate) fn overloaded(builtin: Builtin) -> Option<Self> {
        match builtin {
            Builtin::MatMul => Some(Self::Matmul),
            _ => None,
        }
    }

    pub(crate) fn operator(operator: BinaryOperator) -> Option<Self> {
        match operator {
            BinaryOperator::Add => Some(Self::Binary(TensorBinary::Add)),
            BinaryOperator::Subtract => Some(Self::Binary(TensorBinary::Subtract)),
            BinaryOperator::Multiply => Some(Self::Binary(TensorBinary::Multiply)),
            BinaryOperator::Divide => Some(Self::Binary(TensorBinary::Divide)),
            _ => None,
        }
    }

    pub(crate) fn infer(
        self,
        syntax: &Expression,
        arguments: &[CallArgument],
        types: &[SourceType],
        span: Span,
    ) -> Result<SourceType, Diagnostic> {
        let exact = match self {
            Self::TakeAxis => 2..=2 + crate::value::MAX_VECTOR_LENGTH,
            Self::TakeAxisBackward => 3..=3 + crate::value::MAX_VECTOR_LENGTH,
            Self::Diagonal | Self::Trace => 2..=2,
            Self::DiagonalBackward | Self::TraceBackward => 3..=3,
            Self::Norm(_) => 1..=1,
            Self::Clip(_) | Self::Reduction(_) | Self::DifferenceAxis => 2..=2,
            Self::ClipAxis(_)
            | Self::ReductionBackward(_)
            | Self::DifferenceAxisBackward
            | Self::MovingMeanAxis => 3..=3,
            Self::MovingMeanAxisBackward => 4..=4,
            Self::PadAxis | Self::PadAxisBackward => 5..=5,
            Self::RepeatAxis | Self::RollAxis => 3..=3,
            Self::RepeatAxisBackward | Self::RollAxisBackward => 4..=4,
            Self::Loss(_) => 2..=2,
            Self::LossBackward(_) => 3..=3,
            Self::Conv1d => 6..=6,
            Self::Conv1dBackward | Self::ConvTranspose1d => 7..=7,
            Self::Conv2d => 10..=10,
            Self::Conv2dBackward => 11..=11,
            Self::AveragePool1d => 5..=5,
            Self::AveragePool1dBackward => 6..=6,
            Self::MaxPool1d => 3..=3,
            Self::MaxPool1dBackward => 4..=4,
            Self::AveragePool2d => 9..=9,
            Self::AveragePool2dBackward => 10..=10,
            Self::MaxPool2d => 5..=5,
            Self::MaxPool2dBackward => 6..=6,
            Self::Reshape | Self::Broadcast => 1..=1 + MAX_TENSOR_RANK,
            Self::PermuteAxes => 2..=1 + MAX_TENSOR_RANK,
            Self::PermuteAxesBackward => 3..=2 + MAX_TENSOR_RANK,
            Self::Unary(_) | Self::MathUnary(_) | Self::Transpose | Self::Sum | Self::Item => 1..=1,
            Self::Binary(_)
            | Self::Matmul
            | Self::UnaryBackward(_)
            | Self::MathUnaryBackward(_)
            | Self::SumAxis
            | Self::MeanAxis
            | Self::VarianceAxis
            | Self::RmsAxis
            | Self::LogSumExpAxis
            | Self::SoftmaxAxis
            | Self::LogSoftmaxAxis
            | Self::NormalizeAxis
            | Self::ReverseAxis
            | Self::CumulativeSumAxis => 2..=2,
            Self::BinaryBackward(_)
            | Self::MatmulBackward
            | Self::SumAxisBackward
            | Self::MeanAxisBackward
            | Self::VarianceAxisBackward
            | Self::RmsAxisBackward
            | Self::LogSumExpAxisBackward
            | Self::SoftmaxAxisBackward
            | Self::LogSoftmaxAxisBackward
            | Self::NormalizeAxisBackward
            | Self::ReverseAxisBackward
            | Self::CumulativeSumAxisBackward
            | Self::Concatenate => 3..=3,
            Self::ConcatenateBackward | Self::SliceAxis => 4..=4,
            Self::SliceAxisBackward => 5..=5,
        };
        if !exact.contains(&arguments.len()) || arguments.iter().any(|arg| arg.label.is_some()) {
            let min = exact.start();
            let max = exact.end();
            let count = if min == max {
                min.to_string()
            } else {
                format!("{min} through {max}")
            };
            return Err(Diagnostic::new(
                DiagnosticKind::CallArguments,
                span,
                format!("tensor operation requires {count} positional arguments"),
            ));
        }
        let operand = |i: usize| {
            let node = arguments[i].expression;
            tensor_shape(&types[node], syntax.nodes()[node].span)
        };
        let shape = operand(0)?;
        match self {
            Self::Binary(_) | Self::Matmul => self.infer_binary(shape, operand(1)?, span),
            Self::Loss(_) | Self::LossBackward(_) => {
                let other = operand(1)?;
                let result = Self::Binary(TensorBinary::Add).infer_binary(shape, other, span)?;
                if matches!(self, Self::LossBackward(_)) {
                    same_shape(result.as_tensor().unwrap().dimensions(), operand(2)?, span)?;
                    Ok(SourceType::tuple(vec![
                        types[arguments[0].expression].clone(),
                        types[arguments[1].expression].clone(),
                    ])
                    .expect("two loss gradients fit source tuple limits"))
                } else {
                    Ok(result)
                }
            }
            Self::BinaryBackward(_) | Self::MatmulBackward => {
                let other = operand(1)?;
                let forward = if matches!(self, Self::MatmulBackward) {
                    Self::Matmul
                } else {
                    Self::Binary(TensorBinary::Add)
                };
                let result = forward.infer_binary(shape, other, span)?;
                same_shape(result.as_tensor().unwrap().dimensions(), operand(2)?, span)?;
                Ok(SourceType::tuple(vec![
                    types[arguments[0].expression].clone(),
                    types[arguments[1].expression].clone(),
                ])
                .expect("two tensor types fit the source tuple limits"))
            }
            Self::Unary(_) | Self::MathUnary(_) => Ok(types[arguments[0].expression].clone()),
            Self::UnaryBackward(_) | Self::MathUnaryBackward(_) => {
                same_shape(shape, operand(1)?, span)?;
                Ok(types[arguments[0].expression].clone())
            }
            Self::Sum | Self::Norm(_) => Ok(ValueType::Float.into()),
            Self::Clip(_) | Self::ClipAxis(_) => {
                let maximum = if matches!(self, Self::ClipAxis(_)) {
                    let axis = static_axis(syntax, arguments[1].expression)?;
                    if axis >= shape.len() {
                        return Err(shape_error(
                            span,
                            "tensor norm clipping axis is outside the input rank",
                        ));
                    }
                    2
                } else {
                    1
                };
                crate::resolver::require_type(
                    &types[arguments[maximum].expression],
                    ValueType::Float,
                    syntax.nodes()[arguments[maximum].expression].span,
                )?;
                Ok(types[arguments[0].expression].clone())
            }
            Self::TakeAxis | Self::TakeAxisBackward => {
                let axis = static_axis(syntax, arguments[1].expression)?;
                if axis >= shape.len() {
                    return Err(shape_error(
                        span,
                        "tensor take axis is outside the input rank",
                    ));
                }
                let backwards = matches!(self, Self::TakeAxisBackward);
                let end = arguments.len() - usize::from(backwards);
                for arg in &arguments[2..end] {
                    let index = static_axis(syntax, arg.expression)?;
                    if index >= shape[axis] {
                        return Err(Diagnostic::new(
                            DiagnosticKind::VectorIndex,
                            syntax.nodes()[arg.expression].span,
                            format!(
                                "tensor take index {index} is outside axis length {}",
                                shape[axis]
                            ),
                        ));
                    }
                }
                let mut target = [0; MAX_TENSOR_RANK];
                target[..shape.len()].copy_from_slice(shape);
                target[axis] = end - 2;
                let target = &target[..shape.len()];
                let result = source_shape(target, span)?;
                if backwards {
                    same_shape(target, operand(end)?, span)?;
                    Ok(types[arguments[0].expression].clone())
                } else {
                    Ok(result)
                }
            }
            Self::Diagonal | Self::DiagonalBackward | Self::Trace | Self::TraceBackward => {
                let offset = static_integer(syntax, arguments[1].expression)?;
                let (_, _, length) = tensor::layout::diagonal_geometry(shape, offset)
                    .map_err(|error| shape_error(span, error.message))?;
                let mut target = [0; MAX_TENSOR_RANK];
                let batch_rank = shape.len() - 2;
                target[..batch_rank].copy_from_slice(&shape[..batch_rank]);
                let rank = if matches!(self, Self::Diagonal | Self::DiagonalBackward) {
                    target[batch_rank] = length;
                    batch_rank + 1
                } else {
                    batch_rank
                };
                let target = &target[..rank];
                let result = source_shape(target, span)?;
                if matches!(self, Self::DiagonalBackward | Self::TraceBackward) {
                    same_shape(target, operand(2)?, span)?;
                    Ok(types[arguments[0].expression].clone())
                } else {
                    Ok(result)
                }
            }
            Self::Reduction(_) | Self::ReductionBackward(_) => {
                let axis = static_axis(syntax, arguments[1].expression)?;
                let target = reduced_shape(shape, axis, span)?;
                let target = &target[..shape.len() - 1];
                if shape[axis] == 0 && !target.contains(&0) {
                    return Err(shape_error(
                        span,
                        "tensor reduction requires a nonempty axis",
                    ));
                }
                let result = source_shape(target, span)?;
                if matches!(self, Self::ReductionBackward(_)) {
                    same_shape(target, operand(2)?, span)?;
                    Ok(types[arguments[0].expression].clone())
                } else {
                    Ok(result)
                }
            }
            Self::DifferenceAxis
            | Self::DifferenceAxisBackward
            | Self::MovingMeanAxis
            | Self::MovingMeanAxisBackward => {
                let axis = static_axis(syntax, arguments[1].expression)?;
                let mut target = [0; MAX_TENSOR_RANK];
                let (rank, upstream_index) = match self {
                    Self::DifferenceAxis | Self::DifferenceAxisBackward => (
                        tensor::differences::difference_shape(shape, axis, &mut target)
                            .map_err(|error| shape_error(span, error.message))?,
                        2,
                    ),
                    _ => {
                        let window = static_axis(syntax, arguments[2].expression)?;
                        (
                            tensor::differences::moving_mean_shape(
                                shape,
                                axis,
                                window,
                                &mut target,
                            )
                            .map_err(|error| shape_error(span, error.message))?,
                            3,
                        )
                    }
                };
                let target = &target[..rank];
                let result = source_shape(target, span)?;
                if matches!(
                    self,
                    Self::DifferenceAxisBackward | Self::MovingMeanAxisBackward
                ) {
                    same_shape(target, operand(upstream_index)?, span)?;
                    Ok(types[arguments[0].expression].clone())
                } else {
                    Ok(result)
                }
            }
            Self::Item if shape.is_empty() => Ok(ValueType::Float.into()),
            Self::Item => Err(shape_error(span, "tensor_item requires a rank-zero tensor")),
            Self::Transpose => {
                let axes = transpose_axes(shape.len(), span)?;
                let mut target = [0; MAX_TENSOR_RANK];
                for (axis, &from) in axes[..shape.len()].iter().enumerate() {
                    target[axis] = shape[from];
                }
                source_shape(&target[..shape.len()], span)
            }
            Self::Concatenate | Self::ConcatenateBackward => {
                let other = operand(1)?;
                let axis = static_axis(syntax, arguments[2].expression)?;
                let mut target = [0; MAX_TENSOR_RANK];
                tensor::concatenate_shape(shape, other, axis, &mut target)
                    .map_err(|error| shape_error(span, error.message))?;
                let target = &target[..shape.len()];
                if matches!(self, Self::ConcatenateBackward) {
                    same_shape(target, operand(3)?, span)?;
                    Ok(SourceType::tuple(vec![
                        types[arguments[0].expression].clone(),
                        types[arguments[1].expression].clone(),
                    ])
                    .expect("two tensor types fit the source tuple limits"))
                } else {
                    source_shape(target, span)
                }
            }
            Self::Reshape | Self::Broadcast => {
                let mut target = [0; MAX_TENSOR_RANK];
                for (axis, arg) in arguments[1..].iter().enumerate() {
                    target[axis] = static_axis(syntax, arg.expression)?;
                }
                let target = &target[..arguments.len() - 1];
                let result = source_shape(target, span)?;
                if matches!(self, Self::Reshape) {
                    if crate::value::tensor_element_count(shape)
                        != crate::value::tensor_element_count(target)
                    {
                        return Err(shape_error(
                            span,
                            "tensor reshape requires the same cell count",
                        ));
                    }
                } else {
                    let computed =
                        Self::Binary(TensorBinary::Add).infer_binary(shape, target, span)?;
                    same_shape(target, computed.as_tensor().unwrap().dimensions(), span)?;
                }
                Ok(result)
            }
            Self::SumAxis
            | Self::SumAxisBackward
            | Self::MeanAxis
            | Self::MeanAxisBackward
            | Self::VarianceAxis
            | Self::VarianceAxisBackward
            | Self::RmsAxis
            | Self::RmsAxisBackward
            | Self::LogSumExpAxis
            | Self::LogSumExpAxisBackward => {
                let axis = static_axis(syntax, arguments[1].expression)?;
                let target = reduced_shape(shape, axis, span)?;
                if matches!(
                    self,
                    Self::MeanAxis
                        | Self::MeanAxisBackward
                        | Self::VarianceAxis
                        | Self::VarianceAxisBackward
                        | Self::RmsAxis
                        | Self::RmsAxisBackward
                        | Self::LogSumExpAxis
                        | Self::LogSumExpAxisBackward
                ) && shape[axis] == 0
                {
                    return Err(shape_error(
                        span,
                        "tensor reduction requires a nonempty axis",
                    ));
                }
                let result = source_shape(&target[..shape.len() - 1], span)?;
                if matches!(
                    self,
                    Self::SumAxisBackward
                        | Self::MeanAxisBackward
                        | Self::VarianceAxisBackward
                        | Self::RmsAxisBackward
                        | Self::LogSumExpAxisBackward
                ) {
                    same_shape(result.as_tensor().unwrap().dimensions(), operand(2)?, span)?;
                    Ok(types[arguments[0].expression].clone())
                } else {
                    Ok(result)
                }
            }
            Self::SoftmaxAxis
            | Self::SoftmaxAxisBackward
            | Self::LogSoftmaxAxis
            | Self::LogSoftmaxAxisBackward
            | Self::NormalizeAxis
            | Self::NormalizeAxisBackward
            | Self::ReverseAxis
            | Self::ReverseAxisBackward
            | Self::CumulativeSumAxis
            | Self::CumulativeSumAxisBackward => {
                let axis = static_axis(syntax, arguments[1].expression)?;
                if axis >= shape.len() {
                    return Err(shape_error(span, "tensor axis is outside the input rank"));
                }
                if matches!(
                    self,
                    Self::SoftmaxAxis
                        | Self::SoftmaxAxisBackward
                        | Self::LogSoftmaxAxis
                        | Self::LogSoftmaxAxisBackward
                        | Self::NormalizeAxis
                        | Self::NormalizeAxisBackward
                ) && shape[axis] == 0
                {
                    return Err(shape_error(
                        span,
                        "tensor axis operation requires a nonempty axis",
                    ));
                }
                if matches!(
                    self,
                    Self::SoftmaxAxisBackward
                        | Self::LogSoftmaxAxisBackward
                        | Self::NormalizeAxisBackward
                        | Self::ReverseAxisBackward
                        | Self::CumulativeSumAxisBackward
                ) {
                    same_shape(shape, operand(2)?, span)?;
                }
                Ok(types[arguments[0].expression].clone())
            }
            Self::SliceAxis | Self::SliceAxisBackward => {
                let axis = static_axis(syntax, arguments[1].expression)?;
                let start = static_axis(syntax, arguments[2].expression)?;
                let end = static_axis(syntax, arguments[3].expression)?;
                let mut target = [0; MAX_TENSOR_RANK];
                let rank = tensor::slice_shape(shape, axis, start, end, &mut target)
                    .map_err(|error| shape_error(span, error.message))?;
                let result = source_shape(&target[..rank], span)?;
                if matches!(self, Self::SliceAxisBackward) {
                    same_shape(result.as_tensor().unwrap().dimensions(), operand(4)?, span)?;
                    Ok(types[arguments[0].expression].clone())
                } else {
                    Ok(result)
                }
            }
            Self::PermuteAxes | Self::PermuteAxesBackward => {
                let backward = matches!(self, Self::PermuteAxesBackward);
                let axis_end = arguments.len() - usize::from(backward);
                if axis_end != shape.len() + 1 {
                    return Err(Diagnostic::new(
                        DiagnosticKind::CallArguments,
                        span,
                        format!(
                            "tensor permutation for rank {} requires {} axis arguments",
                            shape.len(),
                            shape.len()
                        ),
                    ));
                }
                let mut axes = [0; MAX_TENSOR_RANK];
                for (slot, argument) in arguments[1..axis_end].iter().enumerate() {
                    axes[slot] = static_axis(syntax, argument.expression)?;
                }
                let mut target = [0; MAX_TENSOR_RANK];
                let rank = tensor::permute_shape(shape, &axes[..shape.len()], &mut target)
                    .map_err(|error| shape_error(span, error.message))?;
                let result = source_shape(&target[..rank], span)?;
                if backward {
                    same_shape(
                        result.as_tensor().unwrap().dimensions(),
                        operand(arguments.len() - 1)?,
                        span,
                    )?;
                    Ok(types[arguments[0].expression].clone())
                } else {
                    Ok(result)
                }
            }
            Self::PadAxis | Self::PadAxisBackward => {
                let axis = static_axis(syntax, arguments[1].expression)?;
                let before = static_axis(syntax, arguments[2].expression)?;
                let after = static_axis(syntax, arguments[3].expression)?;
                let mut target = [0; MAX_TENSOR_RANK];
                let rank = tensor::pad_axis_shape(shape, axis, before, after, &mut target)
                    .map_err(|error| shape_error(span, error.message))?;
                let result = source_shape(&target[..rank], span)?;
                if matches!(self, Self::PadAxisBackward) {
                    same_shape(result.as_tensor().unwrap().dimensions(), operand(4)?, span)?;
                    Ok(types[arguments[0].expression].clone())
                } else {
                    crate::resolver::require_type(
                        &types[arguments[4].expression],
                        ValueType::Float,
                        syntax.nodes()[arguments[4].expression].span,
                    )?;
                    Ok(result)
                }
            }
            Self::RepeatAxis | Self::RepeatAxisBackward => {
                let axis = static_axis(syntax, arguments[1].expression)?;
                let repeats = static_axis(syntax, arguments[2].expression)?;
                let mut target = [0; MAX_TENSOR_RANK];
                let rank = tensor::repeat_axis_shape(shape, axis, repeats, &mut target)
                    .map_err(|error| shape_error(span, error.message))?;
                let result = source_shape(&target[..rank], span)?;
                if matches!(self, Self::RepeatAxisBackward) {
                    same_shape(result.as_tensor().unwrap().dimensions(), operand(3)?, span)?;
                    Ok(types[arguments[0].expression].clone())
                } else {
                    Ok(result)
                }
            }
            Self::RollAxis | Self::RollAxisBackward => {
                let axis = static_axis(syntax, arguments[1].expression)?;
                if axis >= shape.len() {
                    return Err(shape_error(
                        span,
                        "tensor roll axis is outside the input rank",
                    ));
                }
                static_integer(syntax, arguments[2].expression)?;
                if matches!(self, Self::RollAxisBackward) {
                    same_shape(shape, operand(3)?, span)?;
                }
                Ok(types[arguments[0].expression].clone())
            }
            Self::Conv1d | Self::Conv1dBackward => {
                let kernel = operand(1)?;
                let stride = static_axis(syntax, arguments[2].expression)?;
                let dilation = static_axis(syntax, arguments[3].expression)?;
                let pad_left = static_axis(syntax, arguments[4].expression)?;
                let pad_right = static_axis(syntax, arguments[5].expression)?;
                let mut target = [0; MAX_TENSOR_RANK];
                let rank = tensor::conv1d_shape(
                    shape,
                    kernel,
                    stride,
                    dilation,
                    pad_left,
                    pad_right,
                    &mut target,
                )
                .map_err(|error| shape_error(span, error.message))?;
                let result = source_shape(&target[..rank], span)?;
                if matches!(self, Self::Conv1dBackward) {
                    same_shape(result.as_tensor().unwrap().dimensions(), operand(6)?, span)?;
                    Ok(SourceType::tuple(vec![
                        types[arguments[0].expression].clone(),
                        types[arguments[1].expression].clone(),
                    ])
                    .expect("two convolution gradients fit source tuple limits"))
                } else {
                    Ok(result)
                }
            }
            Self::ConvTranspose1d => {
                let kernel = operand(1)?;
                if shape.is_empty() {
                    return Err(shape_error(
                        span,
                        "tensor transposed conv1d requires rank at least one",
                    ));
                }
                let output_len = static_axis(syntax, arguments[2].expression)?;
                let stride = static_axis(syntax, arguments[3].expression)?;
                let dilation = static_axis(syntax, arguments[4].expression)?;
                let pad_left = static_axis(syntax, arguments[5].expression)?;
                let pad_right = static_axis(syntax, arguments[6].expression)?;
                let mut original = [0; MAX_TENSOR_RANK];
                original[..shape.len()].copy_from_slice(shape);
                original[shape.len() - 1] = output_len;
                let original_type = source_shape(&original[..shape.len()], span)?;
                let mut forward = [0; MAX_TENSOR_RANK];
                let rank = tensor::conv1d_shape(
                    &original[..shape.len()],
                    kernel,
                    stride,
                    dilation,
                    pad_left,
                    pad_right,
                    &mut forward,
                )
                .map_err(|error| shape_error(span, error.message))?;
                same_shape(&forward[..rank], shape, span)?;
                Ok(original_type)
            }
            Self::Conv2d | Self::Conv2dBackward => {
                let kernel = operand(1)?;
                let stride_y = static_axis(syntax, arguments[2].expression)?;
                let stride_x = static_axis(syntax, arguments[3].expression)?;
                let dilation_y = static_axis(syntax, arguments[4].expression)?;
                let dilation_x = static_axis(syntax, arguments[5].expression)?;
                let pad_top = static_axis(syntax, arguments[6].expression)?;
                let pad_bottom = static_axis(syntax, arguments[7].expression)?;
                let pad_left = static_axis(syntax, arguments[8].expression)?;
                let pad_right = static_axis(syntax, arguments[9].expression)?;
                let mut target = [0; MAX_TENSOR_RANK];
                let rank = tensor::conv2d_shape(
                    shape,
                    kernel,
                    stride_y,
                    stride_x,
                    dilation_y,
                    dilation_x,
                    pad_top,
                    pad_bottom,
                    pad_left,
                    pad_right,
                    &mut target,
                )
                .map_err(|error| shape_error(span, error.message))?;
                let result = source_shape(&target[..rank], span)?;
                if matches!(self, Self::Conv2dBackward) {
                    same_shape(result.as_tensor().unwrap().dimensions(), operand(10)?, span)?;
                    Ok(SourceType::tuple(vec![
                        types[arguments[0].expression].clone(),
                        types[arguments[1].expression].clone(),
                    ])
                    .expect("two convolution gradients fit source tuple limits"))
                } else {
                    Ok(result)
                }
            }
            Self::AveragePool1d | Self::AveragePool1dBackward => {
                let window = static_axis(syntax, arguments[1].expression)?;
                let stride = static_axis(syntax, arguments[2].expression)?;
                let pad_left = static_axis(syntax, arguments[3].expression)?;
                let pad_right = static_axis(syntax, arguments[4].expression)?;
                let mut target = [0; MAX_TENSOR_RANK];
                let rank = tensor::conv1d_shape(
                    shape,
                    &[window],
                    stride,
                    1,
                    pad_left,
                    pad_right,
                    &mut target,
                )
                .map_err(|error| shape_error(span, error.message))?;
                let result = source_shape(&target[..rank], span)?;
                if matches!(self, Self::AveragePool1dBackward) {
                    same_shape(result.as_tensor().unwrap().dimensions(), operand(5)?, span)?;
                    Ok(types[arguments[0].expression].clone())
                } else {
                    Ok(result)
                }
            }
            Self::MaxPool1d | Self::MaxPool1dBackward => {
                let window = static_axis(syntax, arguments[1].expression)?;
                let stride = static_axis(syntax, arguments[2].expression)?;
                let mut target = [0; MAX_TENSOR_RANK];
                let rank = tensor::conv1d_shape(shape, &[window], stride, 1, 0, 0, &mut target)
                    .map_err(|error| shape_error(span, error.message))?;
                let result = source_shape(&target[..rank], span)?;
                if matches!(self, Self::MaxPool1dBackward) {
                    same_shape(result.as_tensor().unwrap().dimensions(), operand(3)?, span)?;
                    Ok(types[arguments[0].expression].clone())
                } else {
                    Ok(result)
                }
            }
            Self::AveragePool2d | Self::AveragePool2dBackward => {
                let window_y = static_axis(syntax, arguments[1].expression)?;
                let window_x = static_axis(syntax, arguments[2].expression)?;
                let stride_y = static_axis(syntax, arguments[3].expression)?;
                let stride_x = static_axis(syntax, arguments[4].expression)?;
                let pad_top = static_axis(syntax, arguments[5].expression)?;
                let pad_bottom = static_axis(syntax, arguments[6].expression)?;
                let pad_left = static_axis(syntax, arguments[7].expression)?;
                let pad_right = static_axis(syntax, arguments[8].expression)?;
                let mut target = [0; MAX_TENSOR_RANK];
                let rank = tensor::conv2d_shape(
                    shape,
                    &[window_y, window_x],
                    stride_y,
                    stride_x,
                    1,
                    1,
                    pad_top,
                    pad_bottom,
                    pad_left,
                    pad_right,
                    &mut target,
                )
                .map_err(|error| shape_error(span, error.message))?;
                let result = source_shape(&target[..rank], span)?;
                if matches!(self, Self::AveragePool2dBackward) {
                    same_shape(result.as_tensor().unwrap().dimensions(), operand(9)?, span)?;
                    Ok(types[arguments[0].expression].clone())
                } else {
                    Ok(result)
                }
            }
            Self::MaxPool2d | Self::MaxPool2dBackward => {
                let window_y = static_axis(syntax, arguments[1].expression)?;
                let window_x = static_axis(syntax, arguments[2].expression)?;
                let stride_y = static_axis(syntax, arguments[3].expression)?;
                let stride_x = static_axis(syntax, arguments[4].expression)?;
                let mut target = [0; MAX_TENSOR_RANK];
                let rank = tensor::conv2d_shape(
                    shape,
                    &[window_y, window_x],
                    stride_y,
                    stride_x,
                    1,
                    1,
                    0,
                    0,
                    0,
                    0,
                    &mut target,
                )
                .map_err(|error| shape_error(span, error.message))?;
                let result = source_shape(&target[..rank], span)?;
                if matches!(self, Self::MaxPool2dBackward) {
                    same_shape(result.as_tensor().unwrap().dimensions(), operand(5)?, span)?;
                    Ok(types[arguments[0].expression].clone())
                } else {
                    Ok(result)
                }
            }
        }
    }

    pub(crate) fn infer_binary(
        self,
        left: &[usize],
        right: &[usize],
        span: Span,
    ) -> Result<SourceType, Diagnostic> {
        let mut shape = [0; MAX_TENSOR_RANK];
        let rank = if matches!(self, Self::Matmul) {
            tensor::matmul_shape(left, right, &mut shape)
        } else {
            tensor::broadcast_shape(left, right, &mut shape)
        }
        .map_err(|error| shape_error(span, error.message))?;
        source_shape(&shape[..rank], span)
    }

    fn run(self, args: &[Value], budget: &mut Budget, span: Span) -> Result<Value, Diagnostic> {
        let input = args[0].as_tensor().expect("typed tensor argument");
        let tensor_arg = |index: usize| args[index].as_tensor().expect("typed tensor argument");
        let axis_arg = |index: usize| {
            usize::try_from(args[index].as_integer().expect("typed axis")).expect("checked axis")
        };
        let float_arg = |index: usize| match &args[index] {
            Value::Float(value) => value.get(),
            _ => unreachable!("typed float argument"),
        };
        let result = match self {
            Self::TakeAxis | Self::TakeAxisBackward => {
                let backwards = matches!(self, Self::TakeAxisBackward);
                let end = args.len() - usize::from(backwards);
                let length = end - 2;
                budget.charge(length as u64, span)?;
                budget.charge_vector_allocation(length * std::mem::size_of::<usize>(), span)?;
                let mut indices = Vec::new();
                indices.try_reserve_exact(length).map_err(|_| {
                    Diagnostic::new(
                        DiagnosticKind::ExecutionLimit,
                        span,
                        "tensor take index allocation failed",
                    )
                })?;
                indices.extend((2..end).map(axis_arg));
                if backwards {
                    tensor::layout::take_axis_backward_with_budget(
                        input.shape(),
                        axis_arg(1),
                        &indices,
                        tensor_arg(end),
                        budget,
                    )?
                } else {
                    tensor::layout::take_axis_with_budget(input, axis_arg(1), &indices, budget)?
                }
            }
            Self::Diagonal => tensor::layout::diagonal_with_budget(
                input,
                args[1].as_integer().expect("typed offset"),
                budget,
            )?,
            Self::DiagonalBackward => tensor::layout::diagonal_backward_with_budget(
                input.shape(),
                args[1].as_integer().expect("typed offset"),
                tensor_arg(2),
                budget,
            )?,
            Self::Trace => tensor::layout::trace_with_budget(
                input,
                args[1].as_integer().expect("typed offset"),
                budget,
            )?,
            Self::TraceBackward => tensor::layout::trace_backward_with_budget(
                input.shape(),
                args[1].as_integer().expect("typed offset"),
                tensor_arg(2),
                budget,
            )?,
            Self::Norm(kind) => {
                return Ok(Value::Float(crate::value::finite_number(
                    tensor::norm_clip::norm_with_budget(input, kind, budget)?,
                    span,
                )?))
            }
            Self::Clip(kind) => {
                tensor::norm_clip::clip_norm_with_budget(input, kind, float_arg(1), budget)?
            }
            Self::ClipAxis(kind) => tensor::norm_clip::clip_norm_axis_with_budget(
                input,
                axis_arg(1),
                kind,
                float_arg(2),
                budget,
            )?,
            Self::Reduction(op) => tensor::reduction_ext::reduce_axis_with_budget(
                op,
                input,
                axis_arg(1),
                false,
                budget,
            )?,
            Self::ReductionBackward(op) => tensor::reduction_ext::reduce_axis_backward_with_budget(
                op,
                input,
                axis_arg(1),
                false,
                tensor_arg(2),
                budget,
            )?,
            Self::DifferenceAxis => {
                tensor::differences::difference_axis_with_budget(input, axis_arg(1), budget)?
            }
            Self::DifferenceAxisBackward => {
                tensor::differences::difference_axis_backward_with_budget(
                    input,
                    axis_arg(1),
                    tensor_arg(2),
                    budget,
                )?
            }
            Self::MovingMeanAxis => tensor::differences::moving_mean_axis_with_budget(
                input,
                axis_arg(1),
                axis_arg(2),
                budget,
            )?,
            Self::MovingMeanAxisBackward => {
                tensor::differences::moving_mean_axis_backward_with_budget(
                    input,
                    axis_arg(1),
                    axis_arg(2),
                    tensor_arg(3),
                    budget,
                )?
            }
            Self::Binary(op) => tensor::binary_with_budget(op, input, tensor_arg(1), budget)?,
            Self::Matmul => tensor::matmul_with_budget(input, tensor_arg(1), budget)?,
            Self::Unary(op) => tensor::unary_with_budget(op, input, budget)?,
            Self::UnaryBackward(op) => {
                tensor::unary_backward_with_budget(op, input, tensor_arg(1), budget)?
            }
            Self::MathUnary(op) => tensor::math_unary_with_budget(op, input, budget)?,
            Self::MathUnaryBackward(op) => {
                tensor::math_unary_backward_with_budget(op, input, tensor_arg(1), budget)?
            }
            Self::Loss(op) => tensor::loss_binary_with_budget(op, input, tensor_arg(1), budget)?,
            Self::LossBackward(op) => {
                let (left, right) = tensor::loss_binary_backward_with_budget(
                    op,
                    input,
                    tensor_arg(1),
                    tensor_arg(2),
                    budget,
                )?;
                return crate::evaluator::make_tuple([wrap(left), wrap(right)], budget, span);
            }
            Self::Reshape | Self::Broadcast => {
                let mut shape = [0; MAX_TENSOR_RANK];
                for (axis, extent) in shape[..args.len() - 1].iter_mut().enumerate() {
                    *extent = axis_arg(axis + 1);
                }
                let shape = &shape[..args.len() - 1];
                if matches!(self, Self::Reshape) {
                    input.reshape(shape).expect("statically verified reshape")
                } else {
                    tensor::broadcast_to_with_budget(input, shape, budget)?
                }
            }
            Self::Transpose => tensor::transpose_with_budget(input, budget, span)?,
            Self::Concatenate => {
                tensor::concatenate_with_budget(input, tensor_arg(1), axis_arg(2), budget)?
            }
            Self::Sum => {
                let scalar = tensor::sum_to_shape_with_budget(input, &[], budget)?;
                return Ok(Value::Float(scalar.cells()[0]));
            }
            Self::Item => return Ok(Value::Float(input.cells()[0])),
            Self::SumAxis => tensor::sum_axis_with_budget(input, axis_arg(1), false, budget)?,
            Self::MeanAxis => tensor::mean_axis_with_budget(input, axis_arg(1), false, budget)?,
            Self::VarianceAxis => {
                tensor::variance_axis_with_budget(input, axis_arg(1), false, budget)?
            }
            Self::RmsAxis => tensor::rms_axis_with_budget(input, axis_arg(1), false, budget)?,
            Self::LogSumExpAxis => {
                tensor::logsumexp_axis_with_budget(input, axis_arg(1), false, budget)?
            }
            Self::SoftmaxAxis => tensor::softmax_axis_with_budget(input, axis_arg(1), budget)?,
            Self::LogSoftmaxAxis => {
                tensor::log_softmax_axis_with_budget(input, axis_arg(1), budget)?
            }
            Self::NormalizeAxis => tensor::normalize_axis_with_budget(input, axis_arg(1), budget)?,
            Self::ReverseAxis => tensor::reverse_axis_with_budget(input, axis_arg(1), budget)?,
            Self::CumulativeSumAxis => {
                tensor::cumulative_sum_axis_with_budget(input, axis_arg(1), budget)?
            }
            Self::SliceAxis => tensor::slice_axis_with_budget(
                input,
                axis_arg(1),
                axis_arg(2),
                axis_arg(3),
                budget,
            )?,
            Self::PermuteAxes => {
                let mut axes = [0; MAX_TENSOR_RANK];
                for (slot, axis) in axes[..args.len() - 1].iter_mut().enumerate() {
                    *axis = axis_arg(slot + 1);
                }
                tensor::permute_axes_with_budget(input, &axes[..args.len() - 1], budget)?
            }
            Self::SumAxisBackward => tensor::sum_axis_backward_with_budget(
                input.shape(),
                axis_arg(1),
                false,
                tensor_arg(2),
                budget,
            )?,
            Self::MeanAxisBackward => tensor::mean_axis_backward_with_budget(
                input.shape(),
                axis_arg(1),
                false,
                tensor_arg(2),
                budget,
            )?,
            Self::VarianceAxisBackward => tensor::variance_axis_backward_with_budget(
                input,
                axis_arg(1),
                false,
                tensor_arg(2),
                budget,
            )?,
            Self::RmsAxisBackward => tensor::rms_axis_backward_with_budget(
                input,
                axis_arg(1),
                false,
                tensor_arg(2),
                budget,
            )?,
            Self::LogSumExpAxisBackward => tensor::logsumexp_axis_backward_with_budget(
                input,
                axis_arg(1),
                false,
                tensor_arg(2),
                budget,
            )?,
            Self::SoftmaxAxisBackward => tensor::softmax_axis_backward_with_budget(
                input,
                axis_arg(1),
                tensor_arg(2),
                budget,
            )?,
            Self::LogSoftmaxAxisBackward => tensor::log_softmax_axis_backward_with_budget(
                input,
                axis_arg(1),
                tensor_arg(2),
                budget,
            )?,
            Self::NormalizeAxisBackward => tensor::normalize_axis_backward_with_budget(
                input,
                axis_arg(1),
                tensor_arg(2),
                budget,
            )?,
            Self::ReverseAxisBackward => tensor::reverse_axis_backward_with_budget(
                input.shape(),
                axis_arg(1),
                tensor_arg(2),
                budget,
            )?,
            Self::CumulativeSumAxisBackward => tensor::cumulative_sum_axis_backward_with_budget(
                input.shape(),
                axis_arg(1),
                tensor_arg(2),
                budget,
            )?,
            Self::SliceAxisBackward => tensor::slice_axis_backward_with_budget(
                input.shape(),
                axis_arg(1),
                axis_arg(2),
                axis_arg(3),
                tensor_arg(4),
                budget,
            )?,
            Self::PermuteAxesBackward => {
                let count = args.len() - 2;
                let mut axes = [0; MAX_TENSOR_RANK];
                for (slot, axis) in axes[..count].iter_mut().enumerate() {
                    *axis = axis_arg(slot + 1);
                }
                tensor::permute_axes_backward_with_budget(
                    input.shape(),
                    &axes[..count],
                    tensor_arg(args.len() - 1),
                    budget,
                )?
            }
            Self::PadAxis => tensor::pad_axis_with_budget(
                input,
                axis_arg(1),
                axis_arg(2),
                axis_arg(3),
                args[4].require_float(span)?,
                budget,
            )?,
            Self::PadAxisBackward => tensor::pad_axis_backward_with_budget(
                input.shape(),
                axis_arg(1),
                axis_arg(2),
                axis_arg(3),
                tensor_arg(4),
                budget,
            )?,
            Self::RepeatAxis => {
                tensor::repeat_axis_with_budget(input, axis_arg(1), axis_arg(2), budget)?
            }
            Self::RepeatAxisBackward => tensor::repeat_axis_backward_with_budget(
                input.shape(),
                axis_arg(1),
                axis_arg(2),
                tensor_arg(3),
                budget,
            )?,
            Self::RollAxis => tensor::roll_axis_with_budget(
                input,
                axis_arg(1),
                args[2].require_integer(span)?,
                budget,
            )?,
            Self::RollAxisBackward => tensor::roll_axis_backward_with_budget(
                input.shape(),
                axis_arg(1),
                args[2].require_integer(span)?,
                tensor_arg(3),
                budget,
            )?,
            Self::Conv1d => tensor::conv1d_with_budget(
                input,
                tensor_arg(1),
                axis_arg(2),
                axis_arg(3),
                axis_arg(4),
                axis_arg(5),
                budget,
            )?,
            Self::ConvTranspose1d => tensor::conv_transpose1d_with_budget(
                input,
                tensor_arg(1),
                axis_arg(2),
                axis_arg(3),
                axis_arg(4),
                axis_arg(5),
                axis_arg(6),
                budget,
            )?,
            Self::Conv2d => tensor::conv2d_with_budget(
                input,
                tensor_arg(1),
                axis_arg(2),
                axis_arg(3),
                axis_arg(4),
                axis_arg(5),
                axis_arg(6),
                axis_arg(7),
                axis_arg(8),
                axis_arg(9),
                budget,
            )?,
            Self::AveragePool1d => tensor::avg_pool1d_with_budget(
                input,
                axis_arg(1),
                axis_arg(2),
                axis_arg(3),
                axis_arg(4),
                budget,
            )?,
            Self::AveragePool1dBackward => tensor::avg_pool1d_backward_with_budget(
                input.shape(),
                axis_arg(1),
                axis_arg(2),
                axis_arg(3),
                axis_arg(4),
                tensor_arg(5),
                budget,
            )?,
            Self::MaxPool1d => {
                tensor::max_pool1d_with_budget(input, axis_arg(1), axis_arg(2), budget)?
            }
            Self::MaxPool1dBackward => tensor::max_pool1d_backward_with_budget(
                input,
                axis_arg(1),
                axis_arg(2),
                tensor_arg(3),
                budget,
            )?,
            Self::AveragePool2d => tensor::avg_pool2d_with_budget(
                input,
                axis_arg(1),
                axis_arg(2),
                axis_arg(3),
                axis_arg(4),
                axis_arg(5),
                axis_arg(6),
                axis_arg(7),
                axis_arg(8),
                budget,
            )?,
            Self::AveragePool2dBackward => tensor::avg_pool2d_backward_with_budget(
                input.shape(),
                axis_arg(1),
                axis_arg(2),
                axis_arg(3),
                axis_arg(4),
                axis_arg(5),
                axis_arg(6),
                axis_arg(7),
                axis_arg(8),
                tensor_arg(9),
                budget,
            )?,
            Self::MaxPool2d => tensor::max_pool2d_with_budget(
                input,
                axis_arg(1),
                axis_arg(2),
                axis_arg(3),
                axis_arg(4),
                budget,
            )?,
            Self::MaxPool2dBackward => tensor::max_pool2d_backward_with_budget(
                input,
                axis_arg(1),
                axis_arg(2),
                axis_arg(3),
                axis_arg(4),
                tensor_arg(5),
                budget,
            )?,
            Self::BinaryBackward(_)
            | Self::MatmulBackward
            | Self::ConcatenateBackward
            | Self::Conv1dBackward
            | Self::Conv2dBackward => {
                let (left, right) = match self {
                    Self::BinaryBackward(op) => tensor::binary_backward_with_budget(
                        op,
                        input,
                        tensor_arg(1),
                        tensor_arg(2),
                        budget,
                    )?,
                    Self::MatmulBackward => tensor::matmul_backward_with_budget(
                        input,
                        tensor_arg(1),
                        tensor_arg(2),
                        budget,
                    )?,
                    Self::ConcatenateBackward => tensor::concatenate_backward_with_budget(
                        input.shape(),
                        tensor_arg(1).shape(),
                        axis_arg(2),
                        tensor_arg(3),
                        budget,
                    )?,
                    Self::Conv1dBackward => tensor::conv1d_backward_with_budget(
                        input,
                        tensor_arg(1),
                        axis_arg(2),
                        axis_arg(3),
                        axis_arg(4),
                        axis_arg(5),
                        tensor_arg(6),
                        budget,
                    )?,
                    Self::Conv2dBackward => tensor::conv2d_backward_with_budget(
                        input,
                        tensor_arg(1),
                        axis_arg(2),
                        axis_arg(3),
                        axis_arg(4),
                        axis_arg(5),
                        axis_arg(6),
                        axis_arg(7),
                        axis_arg(8),
                        axis_arg(9),
                        tensor_arg(10),
                        budget,
                    )?,
                    _ => unreachable!("checked tensor binary adjoint"),
                };
                return crate::evaluator::make_tuple([wrap(left), wrap(right)], budget, span);
            }
        };
        Ok(wrap(result))
    }

    pub(crate) fn evaluate(
        self,
        args: &[Value],
        budget: &mut Budget,
        span: Span,
    ) -> Result<Value, Diagnostic> {
        self.run(args, budget, span).map_err(|mut error| {
            if error.span == Span::default() {
                error.span = span;
            }
            error
        })
    }
}

pub(crate) fn wrap(tensor: NumericTensor) -> Value {
    Value::Tensor(TensorValue::new(tensor))
}

pub(crate) fn tensor_shape(kind: &SourceType, span: Span) -> Result<&[usize], Diagnostic> {
    kind.as_tensor().map(|t| t.dimensions()).ok_or_else(|| {
        Diagnostic::new(
            DiagnosticKind::TypeMismatch,
            span,
            format!("expected tensor, found {kind}"),
        )
    })
}

pub(crate) fn source_shape(shape: &[usize], span: Span) -> Result<SourceType, Diagnostic> {
    SourceType::tensor(shape)
        .ok_or_else(|| shape_error(span, "tensor shape exceeds rank, axis, or cell limits"))
}

fn shape_error(span: Span, message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::TensorShape, span, message)
}

fn same_shape(expected: &[usize], actual: &[usize], span: Span) -> Result<(), Diagnostic> {
    if expected == actual {
        Ok(())
    } else {
        Err(shape_error(
            span,
            format!("expected tensor shape {expected:?}, found {actual:?}"),
        ))
    }
}

pub(crate) fn static_integer(syntax: &Expression, mut index: usize) -> Result<i64, Diagnostic> {
    let span = syntax.nodes()[index].span;
    let mut negative = false;
    loop {
        match &syntax.nodes()[index].kind {
            ExpressionKind::Group { expression } => index = *expression,
            ExpressionKind::Negate { operand, .. } if !negative => {
                negative = true;
                index = *operand;
            }
            ExpressionKind::Integer(value) => {
                return if negative {
                    value.checked_neg().ok_or_else(|| {
                        shape_error(span, "tensor transform integer literal is out of range")
                    })
                } else {
                    Ok(*value)
                };
            }
            _ => break,
        }
    }
    Err(shape_error(
        span,
        "tensor transform requires an integer literal",
    ))
}

pub(crate) fn static_axis(syntax: &Expression, mut index: usize) -> Result<usize, Diagnostic> {
    let span = syntax.nodes()[index].span;
    loop {
        match &syntax.nodes()[index].kind {
            ExpressionKind::Group { expression } => index = *expression,
            ExpressionKind::Integer(value) => {
                if let Ok(axis) = usize::try_from(*value) {
                    return Ok(axis);
                }
                break;
            }
            _ => break,
        }
    }
    Err(shape_error(
        span,
        "tensor shape or axis requires a nonnegative integer literal",
    ))
}

fn transpose_axes(rank: usize, span: Span) -> Result<[usize; MAX_TENSOR_RANK], Diagnostic> {
    if rank < 2 {
        return Err(shape_error(
            span,
            "tensor transpose requires at least two axes",
        ));
    }
    let mut axes = std::array::from_fn(|i| i);
    axes.swap(rank - 2, rank - 1);
    Ok(axes)
}

fn reduced_shape(
    shape: &[usize],
    axis: usize,
    span: Span,
) -> Result<[usize; MAX_TENSOR_RANK], Diagnostic> {
    if axis >= shape.len() {
        return Err(shape_error(
            span,
            "tensor sum axis is outside the input rank",
        ));
    }
    let mut target = [0; MAX_TENSOR_RANK];
    target[..axis].copy_from_slice(&shape[..axis]);
    target[axis..shape.len() - 1].copy_from_slice(&shape[axis + 1..]);
    Ok(target)
}
