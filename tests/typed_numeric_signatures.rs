use std::{collections::BTreeMap, fs, process::Command};

use scarp::{
    ast::ExpressionKind,
    diagnostics::DiagnosticKind,
    modules::{self, MemorySourceLoader, ModuleLimits},
    resolver::{ExpressionContext, ResolvedProgram},
    types::{FunctionEffect, PrimitiveType, TypeId, TypeKind, TypeLimits},
    ExecutionOptions,
};

#[derive(Debug, Clone, Copy)]
struct ObservedCall {
    signature: Option<TypeId>,
    context: ExpressionContext,
}

fn calls(program: &ResolvedProgram) -> BTreeMap<String, Vec<ObservedCall>> {
    let mut calls = BTreeMap::<String, Vec<ObservedCall>>::new();
    for expression in program.typed_expressions() {
        let nodes: Vec<_> = expression.nodes().collect();
        for node in &nodes {
            let ExpressionKind::UserCall {
                name, arguments, ..
            } = node.syntax
            else {
                if matches!(
                    node.syntax,
                    ExpressionKind::Negate { .. } | ExpressionKind::Binary { .. }
                ) {
                    assert_eq!(node.call_signature, None, "operator is not a named call");
                }
                continue;
            };
            if !(name.starts_with("tensor_") || name.starts_with("scalar_") || name == "value_grad")
            {
                continue;
            }
            if let Some(signature) = node.call_signature {
                let Some(TypeKind::Function {
                    parameters,
                    result,
                    effect,
                }) = program.type_registry().get(signature)
                else {
                    panic!("{name} must have function metadata");
                };
                assert_eq!(parameters.len(), arguments.len(), "{name}");
                assert!(
                    parameters.iter().copied().eq(arguments
                        .iter()
                        .map(|argument| nodes[argument.expression].kind)),
                    "argument order and exact shapes for {name}"
                );
                assert_eq!(*result, node.kind, "{name}");
                assert_eq!(*effect, FunctionEffect::Pure, "{name}");
            }
            calls.entry(name.clone()).or_default().push(ObservedCall {
                signature: node.call_signature,
                context: expression.context(),
            });
        }
    }
    calls
}

#[test]
fn shaped_overloads_dedupe_and_named_operators_stay_distinct_from_syntax() {
    let program = scarp::compile(
        r#"
        bind x: tensor<float, 2> = [1.0, 2.0];
        bind y: tensor<float, 3> = [1.0, 2.0, 3.0];
        bind root = tensor_sqrt(x);
        bind other_root = tensor_sqrt(y);
        bind reciprocal = tensor_reciprocal(x);
        bind negative = -x;
        bind sum = x + negative;
        bind a = scalar_square(2.0);
        bind b = scalar_relu(2.0);
    "#,
    )
    .unwrap();
    let calls = calls(&program);
    let shape2 = calls["tensor_sqrt"][0].signature.unwrap();
    let shape3 = calls["tensor_sqrt"][1].signature.unwrap();
    assert_ne!(shape2, shape3);
    assert_eq!(calls["tensor_reciprocal"][0].signature, Some(shape2));
    assert_eq!(
        calls["scalar_square"][0].signature,
        calls["scalar_relu"][0].signature
    );
    let signature = calls["scalar_square"][0].signature.unwrap();
    assert!(matches!(program.type_registry().get(signature),
        Some(TypeKind::Function { parameters, result, .. })
            if parameters.as_ref() == [PrimitiveType::Float.id()]
                && *result == PrimitiveType::Float.id()));
}

#[test]
fn widest_kernel_and_optimizer_publish_exact_tuple_signatures() {
    let program = scarp::compile(
        r#"
        bind image: tensor<float, 2, 2> = [[1.0, 2.0], [3.0, 4.0]];
        bind kernel: tensor<float, 1, 1> = [[2.0]];
        bind g: tensor<float, 2, 2> = [[1.0, 2.0], [3.0, 4.0]];
        bind grads = tensor_conv2d_backward(image, kernel, 1, 1, 1, 1, 0, 0, 0, 0, g);
        bind state = tensor_adam_init(image, 0.5, 0.75, 0.001);
        bind step = tensor_adamw(image, g, state, 0.05, 0.1);
    "#,
    )
    .unwrap();
    let calls = calls(&program);
    let registry = program.type_registry();
    for (name, arity) in [("tensor_conv2d_backward", 11), ("tensor_adamw", 5)] {
        let id = calls[name][0].signature.unwrap();
        let Some(TypeKind::Function {
            parameters, result, ..
        }) = registry.get(id)
        else {
            panic!("expected function for {name}")
        };
        assert_eq!(parameters.len(), arity);
        assert!(matches!(registry.get(*result), Some(TypeKind::Tuple(_))));
        if arity == 11 {
            assert_eq!(parameters[0], parameters[10]);
            assert_ne!(parameters[0], parameters[1]);
            assert_eq!(parameters[2..10], [PrimitiveType::Integer.id(); 8]);
        } else {
            assert!(matches!(
                registry.get(parameters[2]),
                Some(TypeKind::Tuple(_))
            ));
        }
    }
}

#[test]
fn signatures_share_registry_budget_and_report_at_the_distinct_call() {
    let same = "bind x: tensor<float, 2> = [1.0, 2.0]; print(tensor_sqrt(x),tensor_abs(x));";
    let distinct = "bind x: tensor<float, 2> = [1.0, 2.0]; print(tensor_sqrt(x),tensor_sum(x));";
    let limit = scarp::compile(same).unwrap().type_registry().len();
    let types = TypeLimits {
        max_types: limit,
        ..TypeLimits::default()
    };
    scarp::compile_with_type_limits(same, types).unwrap();
    let error = scarp::compile_with_type_limits(distinct, types).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::TypeComplexity);
    assert_eq!(&distinct[error.span.start..error.span.end], "tensor_sum(x)");

    let source = "bind x: tensor<float, 2> = [1.0, 2.0]; print(tensor_sgd(x,x,0.1));";
    let error = scarp::compile_with_type_limits(
        source,
        TypeLimits {
            max_arity: 2,
            ..TypeLimits::default()
        },
    )
    .unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::TypeComplexity);
    assert_eq!(
        &source[error.span.start..error.span.end],
        "tensor_sgd(x,x,0.1)"
    );
}

#[test]
fn typed_defaults_contracts_and_capture_forms_are_not_conflated() {
    let program = scarp::compile(
        r#"
        pure funcra positive(v: float = scalar_square(2.0)) -> float
            needs scalar_square(v) >= 0.0;
            { return scalar_relu(v); }
        bind t: tensor<float, 1> = [2.0];
        bind p = 2.0;
        bind grad = value_grad(p,scalar_square(p));
        bind tape = tensor_value_grad(t,tensor_sum(t));
        print(positive(),grad[0],tape[0]);
    "#,
    )
    .unwrap();
    let calls = calls(&program);
    let observed = &calls["scalar_square"];
    assert!(observed
        .iter()
        .any(|call| matches!(call.context, ExpressionContext::ParameterDefault { .. })));
    assert!(observed
        .iter()
        .any(|call| matches!(call.context, ExpressionContext::Contract { .. })));
    assert!(observed
        .iter()
        .all(|call| call.signature == observed[0].signature && call.signature.is_some()));
    assert_eq!(calls["value_grad"][0].signature, None);
    assert_eq!(calls["tensor_value_grad"][0].signature, None);
}

#[test]
fn linked_public_host_execution_agrees_with_command_line() {
    let main = r#"import "model.srp" as model;
        bind x: tensor<float, 2> = [4.0, 9.0];
        bind y = model.root(x);
        print(y[0], y[1],tensor_sum(y));
    "#;
    let model = r#"pub pure funcra root(x: tensor<float, 2>) -> tensor<float, 2> {
        return tensor_sqrt(x);
    }"#;
    let mut loader = MemorySourceLoader::new();
    loader.insert("main.srp", main).unwrap();
    loader.insert("model.srp", model).unwrap();
    let linked =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    linked
        .execute(&mut out, &mut err, ExecutionOptions::default())
        .unwrap();
    assert!(err.is_empty());
    assert_eq!(out, b"2.0 3.0 5.0\n");

    let temp =
        std::env::temp_dir().join(format!("scarp-numeric-signatures-{}", std::process::id()));
    fs::create_dir(&temp).unwrap();
    fs::write(temp.join("main.srp"), main).unwrap();
    fs::write(temp.join("model.srp"), model).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_scarp"))
        .arg("exec")
        .arg(temp.join("main.srp"))
        .output();
    fs::remove_dir_all(temp).unwrap();
    let output = output.unwrap();
    assert!(output.status.success(), "{output:?}");
    assert!(output.stderr.is_empty());
    assert_eq!(output.stdout, out);
}
