use scarp::diagnostics::{Diagnostic, DiagnosticKind, Span};
use scarp::native_object::{emit_elf64_checked_integer_kernel, emit_elf64_integer_kernel};

type Emitter = fn(&str) -> Result<(), Diagnostic>;

const EMITTERS: [(&str, Emitter); 3] = [
    ("C11", |source| scarp::c_backend::emit_c(source).map(drop)),
    ("ELF", |source| emit_elf64_integer_kernel(source).map(drop)),
    ("checked ELF", |source| {
        emit_elf64_checked_integer_kernel(source).map(drop)
    }),
];

#[test]
fn scalar_expression_limit_points_to_the_rejected_expression_in_each_backend() {
    let terms = " ^ 1".repeat(511);
    let accepted = format!("bind value = (0{terms});");
    let rejected_expression = format!("((0{terms}))");
    let for_each_source = [
        format!("bind value = {rejected_expression};"),
        format!("// café \r\nbind first = 2;\r\nbind value = {rejected_expression};\r\n"),
    ];
    for (name, emit) in EMITTERS {
        assert!(scarp::compile(&accepted).is_ok());
        assert!(
            emit(&accepted).is_ok(),
            "{name} rejected the exact boundary"
        );
        for source in &for_each_source {
            assert!(scarp::compile(source).is_ok(), "{source}");
            let start = source.find(&rejected_expression).unwrap();
            let end = start + rejected_expression.len();
            let error = emit(source).unwrap_err();
            assert_eq!(error.kind, DiagnosticKind::NativeUnsupported, "{name}");
            assert_eq!(error.span, Span { start, end }, "{name}");
            assert_eq!(
                &source[error.span.start..error.span.end],
                rejected_expression,
                "{name}"
            );
            assert!(error.message.contains("1024 nodes"), "{name}: {error:?}");
            assert!(
                error
                    .help
                    .as_deref()
                    .unwrap_or_default()
                    .contains("smaller scalar bindings"),
                "{name}: {error:?}"
            );
        }
    }
}

#[test]
fn splitting_a_large_expression_keeps_the_same_interpreted_result_and_emits() {
    let shorter = " ^ 1".repeat(256);
    let source = format!("bind first = 7{shorter}; bind value = first{shorter};");
    let mut output = Vec::new();
    scarp::run(&format!("{source} print(value);"), &mut output).unwrap();
    assert_eq!(output, b"7\n");
    for (name, emit) in EMITTERS {
        assert!(
            emit(&source).is_ok(),
            "{name} rejected two smaller bindings"
        );
    }
}
