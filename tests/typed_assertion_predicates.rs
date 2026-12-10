//! Assertion conditions are ordinary resolved expressions and must participate
//! in both typed inspection and generic expansion accounting.

use scarp::{
    ast::ExpressionKind,
    diagnostics::DiagnosticKind,
    numeric::Builtin,
    resolver::{ExpressionContext, ResolvedProgram},
    types::{FunctionEffect, PrimitiveType, TypeKind, TypeLimits},
};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

const ENTRY_ASSERTION: &str = "text_len(\"नमस्ते\") == 6";
const FUNCTION_ASSERTION: &str = "integer_gcd(value, 6, 3) > 0";

const ASSERTIONS: &str = r#"
// Multibyte text must not change the expression's byte span.
assert(text_len("नमस्ते") == 6, "entry predicate");
pure funcra checked(value: integer) -> integer {
    assert(integer_gcd(value, 6, 3) > 0);
    return value;
}
print(checked(9));
"#;

fn assert_signature(
    program: &ResolvedProgram,
    spelling: &str,
    context: ExpressionContext,
    builtin: Builtin,
    parameters: &[PrimitiveType],
) {
    let predicates: Vec<_> = program
        .typed_expressions()
        .filter(|expr| {
            let span = expr.span();
            &ASSERTIONS[span.start..span.end] == spelling
        })
        .collect();
    assert_eq!(predicates.len(), 1, "{spelling}");
    let predicate = predicates[0];
    assert_eq!(predicate.context(), context);
    assert_eq!(predicate.root_type(), PrimitiveType::Boolean.id());
    let (signature, call_result) = predicate
        .nodes()
        .find_map(|node| {
            matches!(node.syntax, ExpressionKind::UserCall { .. })
                .then(|| (node.call_signature.unwrap(), node.kind))
        })
        .unwrap();
    assert_eq!(
        Some(signature),
        program.builtin_type_id_for_arity(builtin, parameters.len())
    );
    let expected: Vec<_> = parameters.iter().map(|parameter| parameter.id()).collect();
    let TypeKind::Function {
        parameters,
        result,
        effect,
    } = program.type_registry().get(signature).unwrap()
    else {
        panic!("assertion call signature is not a function");
    };
    assert_eq!(parameters.as_ref(), expected);
    assert_eq!(*effect, FunctionEffect::Pure);
    assert_eq!(*result, call_result);
    assert_eq!(call_result, PrimitiveType::Integer.id());
}

#[test]
fn typed_entry_and_function_predicates_include_checked_builtin_signatures() {
    let program = scarp::compile(ASSERTIONS).unwrap();
    assert_signature(
        &program,
        ENTRY_ASSERTION,
        ExpressionContext::Entry,
        Builtin::TextLength,
        &[PrimitiveType::String],
    );
    assert_signature(
        &program,
        FUNCTION_ASSERTION,
        ExpressionContext::FunctionBody { function: 0 },
        Builtin::IntegerGcd,
        &[PrimitiveType::Integer; 3],
    );
    assert_eq!(
        program.builtin_type_id_for_arity(Builtin::IntegerGcd, 2),
        None
    );
    let mut output = Vec::new();
    scarp::interpreter::execute(&program, &mut output).unwrap();
    assert_eq!(output, b"9\n");
}

#[test]
fn assertion_calls_preserve_the_recursive_call_graph() {
    let program = scarp::compile(
        r#"
        pure funcra even(n: integer) -> boolean {
            if n == 0 { return true; }
            assert(odd(n - 1));
            return true;
        }
        pure funcra odd(n: integer) -> boolean {
            if n == 1 { return true; }
            assert(even(n - 1));
            return true;
        }
        print(even(8), odd(9));
        "#,
    )
    .unwrap();
    for (function, callee) in program.functions().iter().zip(["odd", "even"]) {
        assert_eq!(function.callees, [callee]);
        assert!(function.recursive);
    }
    let mut output = Vec::new();
    scarp::interpreter::execute(&program, &mut output).unwrap();
    assert_eq!(output, b"true true\n");
}

#[test]
fn imported_predicate_signatures_keep_the_assertion_owning_source() {
    use scarp::modules::{self, ConstantLimits, MemorySourceLoader, ModuleLimits};

    let mut loader = MemorySourceLoader::new();
    loader
        .insert(
            "main.srp",
            r#"import "rules.srp" as rules; print(rules.check());"#,
        )
        .unwrap();
    loader
        .insert(
            "rules.srp",
            r#"// रूल्स — café 🌍
            pub pure funcra check() -> integer {
                assert(text_len("abc") == 3);
                return 1;
            }"#,
        )
        .unwrap();
    let loaded =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let signature = loaded
        .program()
        .builtin_type_id(Builtin::TextLength)
        .unwrap();
    let mut locations = Vec::new();
    for expression in loaded.program().typed_expressions() {
        for node in expression.nodes() {
            if node.call_signature == Some(signature) {
                let location = loaded.sources().locate_span(node.span).unwrap();
                locations.push(loaded.sources().files()[location.source].name.as_str());
            }
        }
    }
    assert_eq!(locations, ["rules.srp"]);

    let graph = modules::load("main.srp", &loader, ModuleLimits::default()).unwrap();
    let error = modules::resolve_with_compiler_limits(
        graph,
        ConstantLimits::default(),
        TypeLimits {
            // One signature for check() itself and no signature for text_len.
            max_types: PrimitiveType::ALL.len() + 1,
            ..TypeLimits::default()
        },
    )
    .unwrap_err();
    assert_eq!(error.diagnostic.kind, DiagnosticKind::TypeComplexity);
    let location = error.sources.locate_span(error.diagnostic.span).unwrap();
    assert_eq!(error.sources.files()[location.source].name, "rules.srp");
}

#[test]
fn assertion_only_calls_obey_the_type_registry_limit() {
    let source = "assert(text_len(\"abc\") == 3);";
    let limits = TypeLimits {
        max_types: PrimitiveType::ALL.len(),
        ..TypeLimits::default()
    };
    scarp::compile_with_type_limits("assert(true);", limits).unwrap();
    let failure = scarp::compile_with_type_limits(source, limits).unwrap_err();
    assert_eq!(failure.kind, DiagnosticKind::TypeComplexity);
    assert_eq!(
        &source[failure.span.start..failure.span.end],
        "text_len(\"abc\")"
    );
    let program = scarp::compile_with_type_limits(
        source,
        TypeLimits {
            max_types: limits.max_types + 1,
            ..limits
        },
    )
    .unwrap();
    assert_eq!(program.type_registry().len(), limits.max_types + 1);
}

fn wide_generic_source(instances: usize, assert_in_body: bool) -> String {
    // 1024 boolean leaves, 1023 binary nodes, and 1023 groups. The
    // structural tree has only ten levels of nested operations. Keeping the body small enough in bytes isolates the node
    // budget rather than the separate 4 MiB source-expansion budget.
    let mut expression = String::from("true");
    for _ in 0..10 {
        expression = format!("({expression} and {expression})");
    }
    let mut source = String::from("pure funcra keep<T>(value: T) -> T {\n");
    if assert_in_body {
        for _ in 0..4 {
            source.push_str(&format!("assert({expression});\n"));
        }
    } else {
        for i in 0..4 {
            source.push_str(&format!("bind witness_{i} = {expression};\n"));
        }
    }
    source.push_str("return value;\n}\n");
    for i in 0..instances {
        // Distinct lengths choose distinct type specializations.
        source.push_str(&format!("keep(array_fill(0, {i}));\n"));
    }
    source
}

#[test]
fn predicate_nodes_are_charged_at_the_generic_specialization_boundary() {
    for assert_in_body in [false, true] {
        let accepted = wide_generic_source(20, assert_in_body);
        let program = scarp::compile(&accepted).unwrap();
        assert_eq!(program.generic_specialization_count(), 20);

        let rejected = wide_generic_source(21, assert_in_body);
        let failure = match scarp::compile(&rejected) {
            Ok(_) => panic!("the additional specialization should exceed the node budget"),
            Err(failure) => failure,
        };
        assert_eq!(failure.kind, DiagnosticKind::GenericLimit);
        assert!(
            failure.message.contains("250000 expanded plan nodes"),
            "{failure:?}"
        );
        assert_eq!(&rejected[failure.span.start..failure.span.end], "keep");
    }
}

struct CliSource(PathBuf);

impl CliSource {
    fn new(source: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let serial = NEXT.fetch_add(1, Ordering::Relaxed);
        let base = std::env::temp_dir().join(format!(
            "scarp-typed-assertions-{}-{serial}",
            std::process::id()
        ));
        fs::create_dir(&base).unwrap();
        fs::write(base.join("main.srp"), source).unwrap();
        Self(base)
    }

    fn run(&self, command: &str) -> Output {
        Command::new(env!("CARGO_BIN_EXE_scarp"))
            .arg(command)
            .arg(self.0.join("main.srp"))
            .output()
            .unwrap()
    }
}

impl Drop for CliSource {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn normal_cli_executes_typed_assertions_and_rejects_oversized_specializations() {
    let source = CliSource::new(ASSERTIONS);
    let exec = source.run("exec");
    assert!(exec.status.success(), "{exec:?}");
    assert_eq!(exec.stdout, b"9\n");
    assert!(exec.stderr.is_empty());

    let oversized = CliSource::new(&wide_generic_source(21, true));
    let verify = oversized.run("verify");
    assert!(!verify.status.success(), "{verify:?}");
    assert!(verify.stdout.is_empty());
    let diagnostic = String::from_utf8(verify.stderr).unwrap();
    assert!(
        diagnostic.contains("250000 expanded plan nodes"),
        "{diagnostic}"
    );
    assert!(diagnostic.contains("main.srp"), "{diagnostic}");
}
