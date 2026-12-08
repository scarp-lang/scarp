use super::*;

pub(super) fn resolve_function(
    function: FunctionDeclaration,
    signature: &FunctionInfo,
    mut resolver: Resolver<'_>,
) -> Result<ResolvedFunction, Diagnostic> {
    resolver.result = Some((signature.result.clone(), function.name_span));
    resolver.pure = true;
    let mut defaults = Vec::new();
    let mut optional = false;
    for (mut parameter, checked) in function.parameters.into_iter().zip(&signature.parameters) {
        parameter.kind = checked.kind.clone();
        resolver.binding_name(&parameter.name, parameter.span)?;
        if parameter.name == "result" || parameter.kind == ValueType::Unit {
            return Err(Diagnostic::new(
                DiagnosticKind::FunctionDefinition,
                parameter.span,
                "parameters cannot be named result or have type unit",
            ));
        }
        if let Some(previous) = resolver.scopes[0].get(&parameter.name) {
            return Err(Diagnostic::new(
                DiagnosticKind::FunctionDefinition,
                parameter.span,
                format!("duplicate parameter {:?}", parameter.name),
            )
            .with_related(previous.declaration, "first parameter here"));
        }
        let default = if let Some(expression) = parameter.default {
            optional = true;
            let expression =
                resolver.expression_with_expected(expression, Some(&parameter.kind))?;
            let initializer_span = expression.syntax.nodes()[expression.syntax.root()].span;
            require_type(&expression.kind, &parameter.kind, initializer_span).map_err(|error| {
                error.with_related(parameter.span, "the parameter's type is declared here")
            })?;
            Some(expression)
        } else {
            if optional {
                return Err(Diagnostic::new(
                    DiagnosticKind::FunctionDefinition,
                    parameter.span,
                    "required parameters cannot follow a default parameter",
                ));
            }
            None
        };
        let slot = resolver.slot_types.len();
        resolver.slot_types.push(parameter.kind.clone());
        resolver.scopes[0].insert(
            parameter.name,
            Binding {
                slot,
                kind: parameter.kind.clone(),
                declaration: parameter.span,
                mutable: false,
                repeat_index: false,
                parameter: true,
            },
        );
        defaults.push(default);
    }
    let result_slot = (signature.result != ValueType::Unit).then_some(resolver.slot_types.len());
    if result_slot.is_some() {
        resolver.slot_types.push(signature.result.clone());
    }
    let mut contracts = Vec::new();
    for contract in function.contracts {
        if contract.postcondition {
            if let Some(slot) = result_slot {
                resolver.scopes[0].insert(
                    "result".into(),
                    Binding {
                        slot,
                        kind: signature.result.clone(),
                        mutable: false,
                        repeat_index: false,
                        parameter: false,
                        declaration: contract.span,
                    },
                );
            }
        }
        let expression = resolver.condition_expression(contract.expression)?;
        let predicate_span = expression.syntax.nodes()[expression.syntax.root()].span;
        require_type(&expression.kind, ValueType::Boolean, predicate_span)?;
        resolver.scopes[0].remove("result");
        contracts.push(ResolvedContract {
            expression,
            postcondition: contract.postcondition,
            span: contract.span,
        });
    }
    resolver.pure = function.pure;
    resolver.scoped_statements(function.statements, function.span)?;
    if signature.result != ValueType::Unit && can_reach_function_end(&resolver.statements) {
        return Err(Diagnostic::new(
            DiagnosticKind::MissingReturn,
            function.span,
            format!(
                "function {:?} must return {} on every path",
                function.name, signature.result
            ),
        )
        .with_help("provide a return after loops and cover every conditional branch"));
    }
    Ok(ResolvedFunction {
        statements: resolver.statements,
        retirement: None,
        mutual_tail_group: None,
        slots: resolver.slot_types.len(),
        slot_types: resolver
            .slot_types
            .iter()
            .map(|kind| {
                kind.intern(resolver.registry)
                    .map_err(|e| type_info::failure(e, function.span))
            })
            .collect::<Result<Vec<_>, _>>()?,
        defaults,
        contracts,
        result_slot,
    })
}

// The typed plan already proves match exhaustiveness and resolves transfers
// to concrete instruction positions. Inspect the plan instead of guessing
// coverage from source syntax before the branch bodies have been checked.
// Branches deliberately retain both edges even for constant loop/if guards.
fn can_reach_function_end(statements: &[ResolvedOperation]) -> bool {
    let mut pending = vec![0];
    let mut visited = vec![false; statements.len()];
    while let Some(index) = pending.pop() {
        if index == statements.len() {
            return true;
        }
        if std::mem::replace(&mut visited[index], true) {
            continue;
        }
        match &statements[index].kind {
            ResolvedStatement::Return { .. } => {}
            ResolvedStatement::Jump { target } | ResolvedStatement::LoopControl { target, .. } => {
                pending.push(*target);
            }
            ResolvedStatement::JumpIfFalse { target, .. }
            | ResolvedStatement::RepeatGuard { target, .. } => {
                pending.extend([*target, index + 1]);
            }
            ResolvedStatement::Match { dispatch, .. } => {
                pending.extend(dispatch.iter().map(|arm| arm.instruction));
            }
            ResolvedStatement::MatchLiteral {
                cases, otherwise, ..
            } => {
                pending.push(*otherwise);
                pending.extend(cases.iter().map(|(_, target)| *target));
            }
            ResolvedStatement::Assert { .. }
            | ResolvedStatement::Call { .. }
            | ResolvedStatement::RepeatInit { .. }
            | ResolvedStatement::RepeatNext { .. }
            | ResolvedStatement::Retire { .. }
            | ResolvedStatement::Store { .. }
            | ResolvedStatement::Propagate { .. }
            | ResolvedStatement::Destructure { .. }
            | ResolvedStatement::Update { .. }
            | ResolvedStatement::TupleSet { .. }
            | ResolvedStatement::Output { .. } => pending.push(index + 1),
        }
    }
    false
}

pub(super) fn build_call_graph(program: &mut ResolvedProgram, instance_origins: &[usize]) {
    let count = program.source_function_count;
    let mut graph = vec![Vec::new(); count];
    for (id, function) in program.functions[..count].iter().enumerate() {
        let mut expressions = Vec::new();
        expressions.extend(function.defaults.iter().flatten());
        expressions.extend(function.contracts.iter().map(|c| &c.expression));
        for operation in &function.statements {
            match &operation.kind {
                ResolvedStatement::Store { value, .. }
                | ResolvedStatement::Propagate { value, .. }
                | ResolvedStatement::Destructure { value, .. }
                | ResolvedStatement::Match { value, .. }
                | ResolvedStatement::MatchLiteral { value, .. }
                | ResolvedStatement::Update { value, .. }
                | ResolvedStatement::TupleSet { value, .. }
                | ResolvedStatement::Return { value: Some(value) } => expressions.push(value),
                ResolvedStatement::Call { expression } => expressions.push(expression),
                ResolvedStatement::Assert { condition, .. }
                | ResolvedStatement::JumpIfFalse { condition, .. } => expressions.push(condition),
                ResolvedStatement::RepeatInit { count, .. } => expressions.push(count),
                ResolvedStatement::Output { arguments, .. } => {
                    expressions.extend(arguments.iter().filter_map(|a| match a {
                        ResolvedArgument::Expression(e) => Some(e),
                        _ => None,
                    }));
                }
                _ => {}
            }
        }
        let mut callees = Vec::new();
        for expression in expressions {
            for call in expression.calls.iter().flatten() {
                if let super::ResolvedCall::User { function, .. } = call {
                    let declaration = if *function < count {
                        *function
                    } else {
                        instance_origins[*function - count]
                    };
                    graph[id].push(declaration);
                    callees.push(program.metadata[declaration].name.clone());
                }
            }
        }
        graph[id].sort_unstable();
        graph[id].dedup();
        callees.sort();
        callees.dedup();
        program.metadata[id].callees = callees;
    }
    // Iterative strongly-connected components (Kosaraju), O(V + E).
    let mut visited = vec![false; graph.len()];
    let mut order = Vec::new();
    for root in 0..graph.len() {
        let mut stack = vec![(root, false)];
        while let Some((node, exiting)) = stack.pop() {
            if exiting {
                order.push(node);
                continue;
            }
            if visited[node] {
                continue;
            }
            visited[node] = true;
            stack.push((node, true));
            stack.extend(graph[node].iter().rev().map(|&next| (next, false)));
        }
    }
    let mut reverse = vec![Vec::new(); graph.len()];
    for (node, edges) in graph.iter().enumerate() {
        for &edge in edges {
            reverse[edge].push(node);
        }
    }
    visited.fill(false);
    for root in order.into_iter().rev() {
        if visited[root] {
            continue;
        }
        let mut component = Vec::new();
        let mut stack = vec![root];
        while let Some(node) = stack.pop() {
            if visited[node] {
                continue;
            }
            visited[node] = true;
            component.push(node);
            stack.extend(&reverse[node]);
        }
        let mutually_recursive = component.len() > 1;
        let recursive = mutually_recursive || graph[root].contains(&root);
        let tail_group = if mutually_recursive {
            std::num::NonZeroUsize::new(root + 1)
        } else {
            None
        };
        for node in component {
            program.metadata[node].recursive = recursive;
            program.functions[node].mutual_tail_group = tail_group;
        }
    }

    // Keep the declaration's SCC for each concrete generic instance. The
    // runtime still requires an empty forwarding continuation at the actual
    // call site; grouping by declaration cannot erase a non-tail invocation.
    for (instance, &declaration) in instance_origins.iter().enumerate() {
        program.functions[count + instance].mutual_tail_group =
            program.functions[declaration].mutual_tail_group;
    }
}
