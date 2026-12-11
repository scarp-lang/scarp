//! Module-local typed symbols lowered into the existing immutable resolver plan.
use super::*;
use crate::{
    ast::{Expression, ExpressionKind, PrintArgument, Statement},
    types::{NominalKind, SourceType},
    value::{Value, ValueType},
};
use std::collections::HashMap;

struct Symbol {
    info: SymbolInfo,
    definition: Span,
    target: Option<FunctionTarget>,
    constant: Option<Value>,
}
struct FunctionTarget {
    name: String,
    charged_bytes: usize,
}
struct Table {
    symbols: HashMap<String, Symbol>,
    nominal: HashMap<String, NominalSymbol>,
    ordered: Vec<SymbolInfo>,
    aliases: HashMap<String, SourceId>,
    alias_order: Vec<String>,
}
struct NominalSymbol {
    kind: NominalKind,
    public: bool,
    span: Span,
}

impl Table {
    fn lookup_alias(&self, alias: &str, span: Span) -> Result<SourceId, Diagnostic> {
        self.aliases.get(alias).copied().ok_or_else(|| {
            Diagnostic::new(
                Kind::ModuleSymbol,
                span,
                format!("unknown module alias {alias:?}"),
            )
            .with_help(
                match spelling_hint(alias, self.alias_order.iter().map(String::as_str)) {
                    Some(hint) => format!(
                        "did you mean module alias {hint:?}? use an import declared in this file"
                    ),
                    None => {
                        "declare an import with this alias before using qualified members".into()
                    }
                },
            )
        })
    }

    fn missing_nominal(
        &self,
        kind: NominalKind,
        name: &str,
        member: &str,
        alias: Option<&str>,
        span: Span,
        require_public: bool,
    ) -> Diagnostic {
        let error = unknown_nominal(kind, name, span);
        // A known, visible declaration with the wrong nominal kind is more
        // useful than a spelling guess. Do not reveal private foreign items.
        if let Some(other) = self
            .nominal
            .get(member)
            .filter(|other| other.kind != kind && (other.public || !require_public))
        {
            return error
                .with_related(
                    other.span,
                    format!(
                        "this declaration is a {}, not a {}",
                        other.kind.name(),
                        kind.name()
                    ),
                )
                .with_help(
                    "use a declaration of the requested kind, or use the matching type form",
                );
        }

        let candidates = self.ordered.iter().filter(|symbol| {
            (symbol.public || !require_public)
                && matches!(
                    (kind, &symbol.kind),
                    (NominalKind::Record, SymbolKind::Record { .. })
                        | (NominalKind::Variant, SymbolKind::Variant { .. })
                )
                // Built-in wrapper specializations are not user type names.
                && !symbol.name.contains('<')
        });
        let hint = spelling_hint(member, candidates.map(|symbol| symbol.name.as_str()));
        error.with_help(match (hint, alias) {
            (Some(hint), Some(alias)) => format!(
                "did you mean {alias}.{hint}? check the imported module's public {} declarations",
                kind.name()
            ),
            (Some(hint), None) => format!(
                "did you mean {hint}? check this file's {} declarations",
                kind.name()
            ),
            (None, Some(_)) => format!(
                "check the imported module's public {} declarations",
                kind.name()
            ),
            (None, None) if require_public => {
                format!("check this file's public {} declarations", kind.name())
            }
            (None, None) => format!("check this file's {} declarations", kind.name()),
        })
    }

    fn insert_nominal(
        &mut self,
        name: &str,
        kind: NominalKind,
        info: SymbolInfo,
    ) -> Result<(), Diagnostic> {
        crate::resolver::check_name(name, info.span)?;
        let symbol = NominalSymbol {
            kind,
            public: info.public,
            span: info.span,
        };
        if let Some(previous) = self.nominal.insert(name.to_owned(), symbol) {
            return Err(duplicate(name, info.span, previous.span));
        }
        self.ordered.push(info);
        Ok(())
    }
}

fn unknown_nominal(kind: NominalKind, name: &str, span: Span) -> Diagnostic {
    let diagnostic = match kind {
        NominalKind::Record => Kind::RecordDefinition,
        NominalKind::Variant => Kind::VariantDefinition,
    };
    Diagnostic::new(
        diagnostic,
        span,
        format!("unknown {} {name:?}", kind.name()),
    )
}

fn syntax(span: Span, message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(Kind::ModuleSyntax,span,message).with_help("library files contain imports, functions, nominal types and immutable scalar constants; put executable statements in the entry file")
}
fn consume(remaining: &mut usize, count: usize, span: Span) -> Result<(), Diagnostic> {
    if count > *remaining {
        return Err(limit(span, "expanded symbol/string bytes"));
    }
    *remaining -= count;
    Ok(())
}
fn collect(
    graph: &ModuleGraph,
    remaining: &mut usize,
    limits: ConstantLimits,
    mut cache: Option<&mut cache::ConstantCache>,
) -> Result<(Vec<Table>, Vec<ConstantDependency>), Diagnostic> {
    let mut tables: Vec<Option<Table>> = (0..graph.modules.len()).map(|_| None).collect();
    let mut dependencies = vec![Vec::new(); graph.modules.len()];
    let mut work = constants::Work::new(limits);
    for &id in &graph.completion_order {
        let module = &graph.modules[id];
        let mut table = Table {
            symbols: HashMap::new(),
            nominal: HashMap::new(),
            ordered: Vec::new(),
            aliases: HashMap::new(),
            alias_order: Vec::new(),
        };
        for (import, target) in &module.dependencies {
            table.aliases.insert(import.alias.clone(), *target);
            table.alias_order.push(import.alias.clone());
        }
        work.validate(module, id == 0)?;
        for wrapped in &module.program.statements {
            let (statement, public) = match wrapped {
                Statement::Export { declaration, .. } => (declaration.as_ref(), true),
                other => (other, false),
            };
            let symbol = match statement {
                Statement::Import { .. } => continue,
                Statement::Record(record) => {
                    table.insert_nominal(
                        &record.name,
                        NominalKind::Record,
                        SymbolInfo {
                            name: record.name.clone(),
                            public,
                            span: record.name_span,
                            kind: SymbolKind::Record {
                                fields: record
                                    .fields
                                    .iter()
                                    .map(|(name, _, ty)| (name.clone(), ty.kind.clone()))
                                    .collect(),
                            },
                        },
                    )?;
                    continue;
                }
                Statement::Variant(variant) => {
                    table.insert_nominal(
                        &variant.name,
                        NominalKind::Variant,
                        SymbolInfo {
                            name: variant.name.clone(),
                            public,
                            span: variant.name_span,
                            kind: SymbolKind::Variant {
                                cases: variant
                                    .cases
                                    .iter()
                                    .map(|case| {
                                        (
                                            case.name.clone(),
                                            case.payload.as_ref().map(|ty| ty.kind.clone()),
                                        )
                                    })
                                    .collect(),
                            },
                        },
                    )?;
                    continue;
                }
                Statement::Function(function) => {
                    crate::resolver::check_name(&function.name, function.name_span)?;
                    if function.name == "repeat" {
                        return Err(Diagnostic::new(
                            Kind::FunctionDefinition,
                            function.name_span,
                            "repeat cannot name a function because it starts a loop statement",
                        ));
                    }
                    let unqualified = graph.modules.len() == 1;
                    let qualifier = module
                        .diagnostic_qualifier
                        .as_deref()
                        .unwrap_or(&module.identity);
                    let size = if unqualified {
                        function.name.len()
                    } else {
                        module
                            .identity
                            .len()
                            .max(qualifier.len())
                            .checked_add(function.name.len())
                            .and_then(|n| n.checked_add(2))
                            .ok_or_else(|| limit(function.name_span, "symbol identity bytes"))?
                    };
                    consume(remaining, size, function.name_span)?;
                    let target = if unqualified {
                        function.name.clone()
                    } else {
                        format!("{qualifier}::{}", function.name)
                    };
                    Symbol {
                        definition: function.span,
                        info: SymbolInfo {
                            name: function.name.clone(),
                            public,
                            span: function.name_span,
                            kind: SymbolKind::Function {
                                parameters: function
                                    .parameters
                                    .iter()
                                    .map(|p| p.kind.clone())
                                    .collect(),
                                result: function.result.clone(),
                                pure: function.pure,
                            },
                        },
                        target: Some(FunctionTarget {
                            name: target,
                            charged_bytes: size,
                        }),
                        constant: None,
                    }
                }
                Statement::Declaration {
                    name,
                    name_span,
                    mutable,
                    initializer,
                    annotation,
                    span,
                    ..
                } if id != 0 || public => {
                    crate::resolver::check_name(name, *name_span)?;
                    if *mutable {
                        return Err(syntax(*name_span, "library variables cannot be mutable"));
                    }
                    let cached = cache.as_deref_mut().map(|cache| {
                        let declaration = &graph.sources.text[span.start..span.end];
                        (cache, module.identity.as_str(), declaration)
                    });
                    let value = work
                        .evaluate(initializer, annotation.clone(), cached, |name, span| {
                            let imported_table = |target: SourceId| {
                                tables[target].as_ref().expect("completed dependency")
                            };
                            let symbol = lookup_symbol(&table, imported_table, name, span)?
                                .ok_or_else(|| {
                                    crate::resolver::unknown_name(name, span).with_help(
                                        "constant initializers may reference only earlier module constants or imported public constants",
                                    )
                                })?;
                            let value = symbol.constant.as_ref().ok_or_else(|| {
                                Diagnostic::new(
                                    Kind::ModuleSymbol,
                                    span,
                                    format!("{name:?} is a function, not a scalar constant"),
                                )
                                .with_related(symbol.info.span, "function declared here")
                                .with_help("call functions at runtime; use a scalar constant in this initializer")
                            })?;
                            if let Value::String(text) = value {
                                consume(remaining, text.len(), span)?;
                            }
                            let target = name
                                .split_once('.')
                                .map_or(id, |(alias, _)| table.aliases[alias]);
                            dependencies[id].push(ConstantDependency {
                                source: id,
                                declaration: *name_span,
                                target,
                                target_declaration: symbol.info.span,
                                span,
                            });
                            Ok(value.clone())
                        })
                        .map_err(|error| error.with_related(*name_span, "constant initialized here"))?;
                    let kind = value.kind();
                    if let Value::String(text) = &value {
                        // Direct literals are covered by the source budget. All
                        // other string results occupy folded expansion storage.
                        let mut root = &initializer.nodes()[initializer.root()].kind;
                        while let ExpressionKind::Group { expression } = root {
                            root = &initializer.nodes()[*expression].kind;
                        }
                        if !matches!(root, ExpressionKind::String(_)) {
                            consume(remaining, text.len(), *name_span)?;
                        }
                    }
                    Symbol {
                        definition: *name_span,
                        info: SymbolInfo {
                            name: name.clone(),
                            public,
                            span: *name_span,
                            kind: SymbolKind::Constant(kind),
                        },
                        target: None,
                        constant: Some(value),
                    }
                }
                _ if id != 0 => {
                    return Err(syntax(
                        statement.span(),
                        "imported modules cannot execute file-level statements",
                    ))
                }
                _ => continue,
            };
            if let Some(previous) = table.symbols.get(&symbol.info.name) {
                if symbol.target.is_some() && previous.target.is_some() {
                    return Err(Diagnostic::new(
                        Kind::FunctionDefinition,
                        symbol.info.span,
                        format!("function {:?} is already declared", symbol.info.name),
                    )
                    .with_related(previous.definition, "the first definition is here"));
                }
                return Err(duplicate(
                    &symbol.info.name,
                    symbol.info.span,
                    previous.info.span,
                ));
            }
            table.ordered.push(symbol.info.clone());
            table.symbols.insert(symbol.info.name.clone(), symbol);
        }
        // A root script binding cannot silently replace a public constant.
        if id == 0 {
            for statement in &module.program.statements {
                if let Statement::Declaration {
                    name, name_span, ..
                } = statement
                {
                    if let Some(symbol) = table.symbols.get(name).filter(|s| s.constant.is_some()) {
                        return Err(duplicate(name, *name_span, symbol.info.span));
                    }
                }
                if let Statement::Destructure { pattern, .. } = statement {
                    for (name, name_span) in pattern.bindings() {
                        if let Some(symbol) =
                            table.symbols.get(name).filter(|s| s.constant.is_some())
                        {
                            return Err(duplicate(name, name_span, symbol.info.span));
                        }
                    }
                }
            }
        }
        tables[id] = Some(table);
    }
    Ok((
        tables
            .into_iter()
            .map(|table| table.expect("completed source graph"))
            .collect(),
        dependencies.into_iter().flatten().collect(),
    ))
}

/// One visibility/spelling policy for constant compilation and runtime lowering.
fn lookup_symbol<'a>(
    local: &'a Table,
    table: impl Fn(SourceId) -> &'a Table,
    name: &str,
    span: Span,
) -> Result<Option<&'a Symbol>, Diagnostic> {
    if let Some((alias, member)) = name.split_once('.') {
        let target = table(local.lookup_alias(alias, span)?);
        let symbol = target.symbols.get(member).ok_or_else(|| {
            Diagnostic::new(Kind::ModuleSymbol, span, format!("module {alias:?} has no symbol {member:?}"))
                .with_help(match spelling_hint(member, target.ordered.iter().filter(|s| s.public).map(|s| s.name.as_str())) {
                    Some(hint) => format!("did you mean {alias}.{hint}? check the imported module's public declarations"),
                    None => "check the imported module's public declarations".into(),
                })
        })?;
        if !symbol.info.public {
            return Err(Diagnostic::new(
                Kind::ModuleVisibility,
                span,
                format!("{name} is private"),
            )
            .with_related(symbol.info.span, "the private declaration is here")
            .with_help("mark the declaration pub in its defining module"));
        }
        Ok(Some(symbol))
    } else {
        Ok(local.symbols.get(name))
    }
}

struct Rewriter<'a> {
    id: usize,
    tables: &'a [Table],
    remaining: &'a mut usize,
    scopes: Vec<HashMap<String, Span>>,
    navigation: Option<&'a mut Result<symbols::Builder, Diagnostic>>,
    function: Option<Span>,
}
impl Rewriter<'_> {
    fn navigation(&mut self, action: impl FnOnce(&mut symbols::Builder) -> Result<(), Diagnostic>) {
        if let Some(state) = self.navigation.as_deref_mut() {
            if let Ok(builder) = state {
                if let Err(error) = action(builder) {
                    *state = Err(error);
                }
            }
        }
    }
    fn index_node(&mut self, node: &crate::ast::ExpressionNode) -> Result<(), Diagnostic> {
        if !matches!(self.navigation.as_deref(), Some(Ok(_))) {
            return Ok(());
        }
        let source = self.id;
        match &node.kind {
            ExpressionKind::Name(name) => {
                let declaration = if !name.contains('.') {
                    self.scopes
                        .iter()
                        .rev()
                        .find_map(|scope| scope.get(name))
                        .copied()
                } else {
                    None
                };
                let declaration = match declaration {
                    Some(span) => Some(span),
                    None => self.symbol(name, node.span)?.map(|s| s.info.span),
                };
                self.navigation(|b| {
                    b.step(node.span)?;
                    if let Some(declaration) = declaration {
                        b.use_symbol(
                            source,
                            name,
                            node.span,
                            declaration,
                            symbols::ReferenceKind::Read,
                        )?;
                    }
                    Ok(())
                });
            }
            ExpressionKind::UserCall {
                name,
                arguments,
                function_span,
                ..
            } => {
                let declaration = self
                    .symbol(name, *function_span)?
                    .filter(|s| s.target.is_some())
                    .map(|s| s.info.span);
                let builtin = declaration.is_none()
                    && !name.contains('.')
                    && crate::resolver::is_builtin_name(name);
                self.navigation(|b| {
                    b.step(node.span)?;
                    if let Some(declaration) = declaration {
                        b.use_symbol(
                            source,
                            name,
                            *function_span,
                            declaration,
                            symbols::ReferenceKind::Call,
                        )?;
                        for argument in arguments {
                            if let Some((label, span)) = &argument.label {
                                b.label(source, declaration, label, *span)?;
                            }
                        }
                    } else if builtin {
                        b.builtin(source, name, *function_span)?;
                    }
                    Ok(())
                });
            }
            _ => self.navigation(|b| b.step(node.span)),
        }
        Ok(())
    }

    fn binding_name(&self, name: &str, span: Span) -> Result<(), Diagnostic> {
        if let Some(symbol) = self.tables[self.id]
            .symbols
            .get(name)
            .filter(|symbol| symbol.target.is_some())
        {
            return Err(Diagnostic::new(
                Kind::FunctionDefinition,
                span,
                format!("binding {name:?} collides with a function"),
            )
            .with_related(symbol.definition, "function declared here"));
        }
        Ok(())
    }
    fn symbol(&self, name: &str, span: Span) -> Result<Option<&Symbol>, Diagnostic> {
        lookup_symbol(
            &self.tables[self.id],
            |target| &self.tables[target],
            name,
            span,
        )
    }
    fn nominal_target(
        &self,
        kind: NominalKind,
        name: &str,
        span: Span,
        public: bool,
    ) -> Result<(SourceId, &str, Span), Diagnostic> {
        self.nominal_target_at(kind, name, span, public, 0)
    }

    // Builtin wrappers are transparent to module visibility: a public
    // result<record Public, E> is legal, but result<record Private, E> is
    // not. Walk every concrete argument with a bounded checked type visitor,
    // including nested wrappers, rather than accidentally exporting private
    // underlying source types.
    fn nominal_target_at(
        &self,
        kind: NominalKind,
        name: &str,
        span: Span,
        public: bool,
        depth: usize,
    ) -> Result<(SourceId, &str, Span), Diagnostic> {
        if depth >= crate::types::MAX_COMPOSITE_DEPTH {
            return Err(limit(span, "nominal visibility nesting"));
        }
        // Parameterized builtin names may contain dotted imported type
        // arguments (option<record lib.Item>). Their dots are *inside* the
        // specialization, not an alias qualifier for the wrapper itself.
        let generated = kind == NominalKind::Variant
            && (name.starts_with("option<") || name.starts_with("result<"));
        let (module, unqualified, require_public, alias) = if generated {
            (self.id, name, public, None)
        } else if let Some((alias, item)) = name.split_once('.') {
            let module = self.tables[self.id].lookup_alias(alias, span)?;
            (module, item, true, Some(alias))
        } else {
            (self.id, name, public, None)
        };
        let table = &self.tables[module];
        let (unqualified, target) = table
            .nominal
            .get_key_value(unqualified)
            .filter(|(_, symbol)| symbol.kind == kind)
            .ok_or_else(|| {
                if generated {
                    unknown_nominal(kind, name, span)
                } else {
                    table.missing_nominal(kind, name, unqualified, alias, span, require_public)
                }
            })?;
        let declaration = target.span;
        if require_public && !target.public {
            if generated {
                let info = self.tables[module]
                    .ordered
                    .iter()
                    .find(|symbol| symbol.name == unqualified.as_str())
                    .expect("generated variant appears in the module table");
                let SymbolKind::Variant { cases } = &info.kind else {
                    unreachable!("generated wrapper was registered as a variant");
                };
                for (_, payload) in cases {
                    if let Some(payload) = payload {
                        payload.map_nominal_refs(
                            &mut |inner_kind, inner_name, within| {
                                self.nominal_target_at(
                                    inner_kind,
                                    inner_name,
                                    span,
                                    true,
                                    depth.saturating_add(within).saturating_add(1),
                                )?;
                                Ok(inner_kind.reference(inner_name.into()))
                            },
                            &|| limit(span, "nominal visibility shape"),
                        )?;
                    }
                }
            } else {
                return Err(Diagnostic::new(
                    Kind::ModuleVisibility,
                    span,
                    format!("{} {name:?} is private", kind.name()),
                )
                .with_related(declaration, "the private type is declared here"));
            }
        }
        Ok((module, unqualified, declaration))
    }

    fn nominal_reference(
        &mut self,
        kind: NominalKind,
        name: &str,
        span: Span,
    ) -> Result<String, Diagnostic> {
        let (module, item, declaration) = self.nominal_target(kind, name, span, false)?;
        let expanded = format!("$nominal:{module}:{item}");
        consume(self.remaining, expanded.len(), span)?;
        let source = self.id;
        self.navigation(|b| {
            b.use_symbol(
                source,
                name,
                span,
                declaration,
                symbols::ReferenceKind::Read,
            )
        });
        Ok(expanded)
    }

    fn nominal_type(
        &mut self,
        kind: &SourceType,
        span: Span,
        public: bool,
    ) -> Result<SourceType, Diagnostic> {
        kind.map_nominal_refs(
            &mut |kind, name, _| {
                let (module, item, _) = self.nominal_target(kind, name, span, public)?;
                let expanded = format!("$nominal:{module}:{item}");
                consume(self.remaining, expanded.len(), span)?;
                Ok(kind.reference(expanded.into()))
            },
            &|| limit(span, "nominal type shape"),
        )
    }

    fn expression(&mut self, expression: &mut Expression) -> Result<(), Diagnostic> {
        for node in &mut expression.nodes {
            self.index_node(node)?;
            match &mut node.kind {
                ExpressionKind::Record {
                    name, name_span, ..
                } => {
                    *name = self.nominal_reference(NominalKind::Record, name, *name_span)?;
                }
                ExpressionKind::Variant(constructor) => {
                    if let Some(application) = &mut constructor.application {
                        *application =
                            self.nominal_type(application, constructor.name_span, false)?;
                    } else {
                        constructor.name = self.nominal_reference(
                            NominalKind::Variant,
                            &constructor.name,
                            constructor.name_span,
                        )?;
                    }
                }
                ExpressionKind::Array {
                    empty_element_type: Some(kind),
                    ..
                }
                | ExpressionKind::List {
                    empty_element_type: Some(kind),
                    ..
                } => {
                    *kind = self.nominal_type(kind, node.span, false)?;
                }
                ExpressionKind::Map {
                    empty_types: Some((key, value)),
                    ..
                } => {
                    *key = self.nominal_type(key, node.span, false)?;
                    *value = self.nominal_type(value, node.span, false)?;
                }
                ExpressionKind::UserCall {
                    name,
                    function_span,
                    type_arguments,
                    ..
                } => {
                    if let Some(type_arguments) = type_arguments {
                        for annotation in std::sync::Arc::make_mut(type_arguments) {
                            annotation.kind =
                                self.nominal_type(&annotation.kind, annotation.span, false)?;
                        }
                    }
                    if let Some(symbol) = self.symbol(name, *function_span)? {
                        if let Some(target) = &symbol.target {
                            let size = target.charged_bytes;
                            consume(self.remaining, size, *function_span)?;
                            // Reborrow after charging so no symbol data is cloned
                            // before its bounded expansion allowance is checked.
                            *name = self
                                .symbol(name, *function_span)?
                                .unwrap()
                                .target
                                .as_ref()
                                .unwrap()
                                .name
                                .clone();
                        } else if name.contains('.') || !crate::resolver::is_builtin_name(name) {
                            return Err(Diagnostic::new(
                                Kind::ModuleSymbol,
                                *function_span,
                                format!("constant {name:?} is not callable"),
                            )
                            .with_help("read the constant without parentheses"));
                        }
                    }
                }
                ExpressionKind::Name(name) => {
                    if !name.contains('.')
                        && self
                            .scopes
                            .iter()
                            .rev()
                            .any(|scope| scope.contains_key(name))
                    {
                        continue;
                    }
                    if let Some(symbol) = self.symbol(name, node.span)? {
                        let size = match &symbol.constant {
                            Some(Value::String(text)) => text.len(),
                            _ => symbol
                                .target
                                .as_ref()
                                .map_or(0, |target| target.charged_bytes),
                        };
                        consume(self.remaining, size, node.span)?;
                        let symbol = self.symbol(name, node.span)?.unwrap();
                        node.kind = if let Some(value) = &symbol.constant {
                            constants::literal(value)
                        } else {
                            ExpressionKind::Name(symbol.target.as_ref().unwrap().name.clone())
                        };
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
    // Keep the recursive traversal frame separate from its leaf work so deep
    // scopes fit the same stack bounds as parsing and semantic resolution.
    #[inline(never)]
    fn list(&mut self, statements: &mut [Statement], nested: bool) -> Result<(), Diagnostic> {
        if nested {
            self.scopes.push(HashMap::new());
        }
        for statement in statements {
            self.navigation(|b| b.step(statement.span()));
            match statement {
                Statement::Match(statement) => self.match_statement(statement),
                Statement::Function(function) => self.function_body(function),
                Statement::Repeat {
                    count,
                    index,
                    index_span,
                    statements,
                    ..
                } => self.repeat_body(count, index, *index_span, statements),
                Statement::While {
                    condition,
                    statements,
                    ..
                } => self.while_body(condition, statements),
                Statement::If {
                    branches,
                    otherwise,
                    ..
                } => self.if_body(branches, otherwise),
                Statement::Block { statements, .. } => self.list(statements, true),
                statement => self.leaf(statement),
            }?;
        }
        if nested {
            self.scopes.pop();
        }
        Ok(())
    }

    #[inline(never)]
    fn leaf(&mut self, statement: &mut Statement) -> Result<(), Diagnostic> {
        match statement {
            Statement::Record(record) => {
                let public = self.tables[self.id].nominal[&record.name].public;
                for (_, _, field) in &mut record.fields {
                    field.kind = self.nominal_type(&field.kind, field.span, public)?;
                }
                let expanded = format!("$nominal:{}:{}", self.id, record.name);
                consume(self.remaining, expanded.len(), record.name_span)?;
                record.name = expanded;
            }
            Statement::Variant(variant) => {
                let public = self.tables[self.id].nominal[&variant.name].public;
                for case in &mut variant.cases {
                    if let Some(ty) = &mut case.payload {
                        ty.kind = self.nominal_type(&ty.kind, ty.span, public)?;
                    }
                }
                let expanded = format!("$nominal:{}:{}", self.id, variant.name);
                consume(self.remaining, expanded.len(), variant.name_span)?;
                variant.name = expanded;
            }
            Statement::Declaration {
                name,
                name_span,
                initializer,
                mutable,
                annotation,
                ..
            } => {
                if let Some(annotation) = annotation {
                    annotation.kind =
                        self.nominal_type(&annotation.kind, annotation.span, false)?;
                }
                self.binding_name(name, *name_span)?;
                self.expression(initializer)?;
                let (source, owner) = (self.id, self.function);
                self.navigation(|b| {
                    b.binding(
                        source,
                        owner,
                        name,
                        *name_span,
                        symbols::SymbolKind::Binding,
                        *mutable,
                    )
                });
                self.scopes
                    .last_mut()
                    .unwrap()
                    .insert(name.clone(), *name_span);
            }
            Statement::Destructure {
                pattern,
                mutable,
                initializer,
                ..
            } => {
                // Resolve source references before publishing destructured
                // bindings. Match the compiler's one-time initializer order.
                self.expression(initializer)?;
                self.pattern_bindings(pattern, *mutable)?;
            }
            Statement::Assign {
                name,
                name_span,
                index,
                value,
                operator,
                ..
            } => {
                if !self.scopes.iter().any(|scope| scope.contains_key(name))
                    && self.tables[self.id]
                        .symbols
                        .get(name)
                        .is_some_and(|s| s.constant.is_some())
                {
                    return Err(Diagnostic::new(
                        Kind::ImmutableAssignment,
                        *name_span,
                        format!("module constant {name:?} cannot be assigned"),
                    ));
                }
                let source = self.id;
                let declaration = self
                    .scopes
                    .iter()
                    .rev()
                    .find_map(|scope| scope.get(name))
                    .copied();
                let kind = if index.is_none() && *operator == crate::ast::AssignmentOperator::Set {
                    symbols::ReferenceKind::Write
                } else {
                    symbols::ReferenceKind::ReadWrite
                };
                self.navigation(|b| {
                    if let Some(declaration) = declaration {
                        b.use_symbol(source, name, *name_span, declaration, kind)?;
                    }
                    Ok(())
                });
                if let Some(index) = index {
                    self.expression(index)?;
                }
                self.expression(value)?;
            }
            Statement::Call { expression, .. }
            | Statement::Assert {
                condition: expression,
                ..
            } => self.expression(expression)?,
            Statement::Return { value, .. } => {
                if let Some(value) = value {
                    self.expression(value)?;
                }
            }
            Statement::Println { argument, .. } => {
                if let PrintArgument::Expression(e) = argument {
                    self.expression(e)?;
                }
            }
            Statement::Output { arguments, .. } => {
                for argument in arguments {
                    if let PrintArgument::Expression(e) = argument {
                        self.expression(e)?;
                    }
                }
            }
            Statement::Break { .. } | Statement::Continue { .. } => {}
            Statement::Import { span, .. } | Statement::Export { span, .. } => {
                return Err(syntax(*span, "module declarations cannot be nested"))
            }
            Statement::Match(_)
            | Statement::Function(_)
            | Statement::Repeat { .. }
            | Statement::While { .. }
            | Statement::If { .. }
            | Statement::Block { .. } => unreachable!("container statement"),
        }
        Ok(())
    }

    #[inline(never)]
    fn match_statement(
        &mut self,
        statement: &mut crate::ast::MatchStatement,
    ) -> Result<(), Diagnostic> {
        self.expression(&mut statement.subject)?;
        for arm in &mut statement.arms {
            self.begin_match_arm(arm)?;
            self.list(&mut arm.statements, false)?;
            self.scopes.pop();
        }
        Ok(())
    }

    #[inline(never)]
    fn begin_match_arm(&mut self, arm: &crate::ast::MatchArm) -> Result<(), Diagnostic> {
        self.navigation(|b| b.step(arm.tag_span));
        self.scopes.push(HashMap::new());
        if let Some(pattern) = &arm.payload {
            self.pattern_bindings(pattern, false)?;
        }
        Ok(())
    }

    #[inline(never)]
    fn pattern_bindings(
        &mut self,
        pattern: &crate::ast::BindingPattern,
        mutable: bool,
    ) -> Result<(), Diagnostic> {
        use crate::ast::PatternKind;
        let (source, owner) = (self.id, self.function);
        for node in pattern.nodes() {
            self.navigation(|builder| {
                builder.step(node.span)?;
                if let PatternKind::Record(fields) = &node.kind {
                    for field in fields {
                        builder.step(field.span)?;
                    }
                }
                Ok(())
            });
            if let PatternKind::Name(name) = &node.kind {
                self.binding_name(name, node.span)?;
                self.navigation(|builder| {
                    builder.binding(
                        source,
                        owner,
                        name,
                        node.span,
                        symbols::SymbolKind::Binding,
                        mutable,
                    )
                });
                self.scopes
                    .last_mut()
                    .unwrap()
                    .insert(name.clone(), node.span);
            }
        }
        Ok(())
    }

    #[inline(never)]
    fn while_body(
        &mut self,
        condition: &mut Expression,
        statements: &mut [Statement],
    ) -> Result<(), Diagnostic> {
        self.expression(condition)?;
        self.list(statements, true)
    }

    #[inline(never)]
    fn if_body(
        &mut self,
        branches: &mut [crate::ast::ConditionalBranch],
        otherwise: &mut [Statement],
    ) -> Result<(), Diagnostic> {
        for branch in branches {
            self.expression(&mut branch.condition)?;
            self.list(&mut branch.statements, true)?;
        }
        self.list(otherwise, true)
    }

    #[inline(never)]
    fn function_body(
        &mut self,
        function: &mut crate::ast::FunctionDeclaration,
    ) -> Result<(), Diagnostic> {
        let public = self.tables[self.id].symbols[&function.name].info.public;
        function.result = self.nominal_type(&function.result, function.name_span, public)?;
        let old = std::mem::take(&mut self.scopes);
        let old_function = self.function.replace(function.name_span);
        self.scopes.push(HashMap::new());
        for parameter in &mut function.parameters {
            parameter.kind = self.nominal_type(&parameter.kind, parameter.span, public)?;
            self.binding_name(&parameter.name, parameter.span)?;
            if let Some(default) = &mut parameter.default {
                self.expression(default)?;
            }
            self.scopes[0].insert(parameter.name.clone(), parameter.span);
        }
        for contract in &mut function.contracts {
            if contract.postcondition && function.result != ValueType::Unit {
                self.scopes[0].insert("result".into(), contract.span);
            }
            self.expression(&mut contract.expression)?;
            self.scopes[0].remove("result");
        }
        self.list(&mut function.statements, true)?;
        self.scopes = old;
        self.function = old_function;
        function.name = self.tables[self.id].symbols[&function.name]
            .target
            .as_ref()
            .unwrap()
            .name
            .clone();
        Ok(())
    }

    #[inline(never)]
    fn repeat_body(
        &mut self,
        count: &mut Expression,
        index: &str,
        index_span: Span,
        statements: &mut [Statement],
    ) -> Result<(), Diagnostic> {
        self.expression(count)?;
        self.binding_name(index, index_span)?;
        let (source, owner) = (self.id, self.function);
        self.navigation(|b| {
            b.binding(
                source,
                owner,
                index,
                index_span,
                symbols::SymbolKind::RepeatIndex,
                false,
            )
        });
        self.scopes
            .push(HashMap::from([(index.to_owned(), index_span)]));
        self.list(statements, false)?;
        self.scopes.pop();
        Ok(())
    }
}

pub(super) fn resolve(
    graph: ModuleGraph,
    constants: ConstantLimits,
    types: crate::types::TypeLimits,
    constant_cache: Option<&mut cache::ConstantCache>,
) -> Result<ModuleProgram, ModuleDiagnostic> {
    resolve_impl(graph, constants, types, None, constant_cache).map(|(program, _)| program)
}
pub(super) fn resolve_indexed(
    graph: ModuleGraph,
    constants: ConstantLimits,
    types: crate::types::TypeLimits,
    limits: symbols::IndexLimits,
    constant_cache: Option<&mut cache::ConstantCache>,
) -> Result<symbols::IndexedProgram, ModuleDiagnostic> {
    resolve_impl(graph, constants, types, Some(limits), constant_cache).map(|(program, index)| {
        symbols::IndexedProgram::new(program, index.expect("requested symbol index"))
    })
}
fn resolve_impl(
    mut graph: ModuleGraph,
    constants: ConstantLimits,
    types: crate::types::TypeLimits,
    index_limits: Option<symbols::IndexLimits>,
    constant_cache: Option<&mut cache::ConstantCache>,
) -> Result<(ModuleProgram, Option<symbols::SymbolIndex>), ModuleDiagnostic> {
    let result = (|| -> Result<_, Diagnostic> {
        let mut remaining = graph.limits.max_expansion_bytes;
        let (tables, dependencies) = collect(&graph, &mut remaining, constants, constant_cache)?;
        let mut navigation = index_limits.map(|limits| symbols::Builder::new(&graph, limits));
        let mut statements = Vec::new();
        let mut info = Vec::new();
        for (id, module) in graph.modules.iter_mut().enumerate() {
            let mut body = Vec::new();
            let mut rewriter = Rewriter {
                id,
                tables: &tables,
                remaining: &mut remaining,
                scopes: vec![HashMap::new()],
                navigation: navigation.as_mut(),
                function: None,
            };
            for wrapped in std::mem::take(&mut module.program.statements) {
                let (statement, public) = match wrapped {
                    Statement::Export { declaration, .. } => (*declaration, true),
                    other => (other, false),
                };
                match &statement {
                    Statement::Import { .. } => {}
                    Statement::Declaration { initializer, .. } if id != 0 || public => {
                        for node in initializer.nodes() {
                            rewriter.index_node(node)?;
                        }
                    }
                    _ => body.push(statement),
                }
            }
            rewriter.list(&mut body, false)?;
            statements.extend(body);
            info.push(ModuleInfo {
                source: id,
                identity: module.identity.clone(),
                imports: module
                    .dependencies
                    .iter()
                    .map(|(i, t)| (i.alias.clone(), *t))
                    .collect(),
                symbols: tables[id].ordered.clone(),
            });
        }
        Ok((
            crate::resolver::resolve_with_type_limits(Program { statements }, types)?,
            info,
            dependencies,
            navigation.transpose()?,
        ))
    })();
    let sources = Arc::new(graph.sources);
    match result {
        Ok((program, modules, constant_dependencies, navigation)) => {
            let inspection = inspection::Inspection::new(&graph.modules, &modules);
            let diagnostic_qualifiers = graph
                .modules
                .into_iter()
                .map(|module| module.diagnostic_qualifier)
                .collect();
            debug_assert_eq!(inspection.function_count(), program.functions().len());
            let index = navigation.map(|b| b.finish(sources.clone()));
            Ok((
                ModuleProgram {
                    program,
                    sources,
                    modules,
                    diagnostic_qualifiers,
                    inspection,
                    constant_dependencies,
                },
                index,
            ))
        }
        Err(diagnostic) => Err(ModuleDiagnostic {
            diagnostic,
            sources,
        }),
    }
}
