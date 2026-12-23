#![cfg(not(target_family = "wasm"))]

use scarp::{diagnostics::DiagnosticKind, RunError};

fn run(source: &str) -> Result<String, RunError> {
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    scarp::run_local_address_inspection(source, &mut stdout, &mut stderr)?;
    assert!(stderr.is_empty());
    Ok(String::from_utf8(stdout).unwrap())
}

const SOURCE: &str = r#"
    var x = 42;
    bind first = address_of(x);
    x = 99;
    print(first == address_of(x));
    bind y = 99;
    print(first != address_of(y));
    print(first != to_usize(0));
    print(first);
"#;

#[test]
fn observations_use_the_original_integer_payload() {
    let output = run(SOURCE).unwrap();
    let lines: Vec<_> = output.lines().collect();
    assert_eq!(&lines[..3], &["true", "true", "true"]);
    assert!(lines[3].parse::<u64>().unwrap() > 0);
    assert_eq!(lines.len(), 4);
}

#[test]
fn default_execution_and_invalid_operands_are_rejected() {
    assert_eq!(
        scarp::compile(SOURCE).unwrap_err().kind,
        DiagnosticKind::NativeUnsupported
    );
    for (source, kind) in [
        ("print(address_of(42));", DiagnosticKind::CallArguments),
        (
            "bind x = 1; print(address_of(x + 1));",
            DiagnosticKind::CallArguments,
        ),
        (
            "bind x = true; print(address_of(x));",
            DiagnosticKind::TypeMismatch,
        ),
        ("print(address_of());", DiagnosticKind::CallArguments),
        (
            "pure funcra f(x: integer) -> usize { return address_of(x); }",
            DiagnosticKind::ImpureFunction,
        ),
        (
            "print(kernel_load64(0));",
            DiagnosticKind::NativeUnsupported,
        ),
    ] {
        assert!(
            matches!(run(source), Err(RunError::Diagnostic(error)) if error.kind == kind),
            "{source}"
        );
    }
}

#[test]
fn explicit_cli_mode_prints_an_address_but_default_execution_does_not() {
    let directory = std::env::temp_dir().join(format!(
        "scarp-local-address-inspection-{}",
        std::process::id()
    ));
    std::fs::create_dir(&directory).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(directory.clone());
    let path = directory.join("main.srp");
    std::fs::write(&path, "bind x = 100; print(address_of(x));").unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_scarp"))
        .args(["exec", "--inspect-addresses"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(output.status.success(), "{:?}", output.stderr);
    assert!(
        String::from_utf8(output.stdout)
            .unwrap()
            .trim()
            .parse::<u64>()
            .unwrap()
            > 0
    );
    let default = std::process::Command::new(env!("CARGO_BIN_EXE_scarp"))
        .arg("exec")
        .arg(&path)
        .output()
        .unwrap();
    assert!(!default.status.success());
    assert!(default.stdout.is_empty());
}

#[test]
fn parameters_and_shadowed_bindings_keep_separate_live_addresses() {
    let output = run(r#"
        funcra inspect(value: integer) -> boolean {
            bind parameter_address = address_of(value);
            bind copy = value;
            return parameter_address != address_of(copy);
        }
        var x = 17;
        bind outer = address_of(x);
        if true {
            bind x = 17;
            print(outer != address_of(x));
        }
        print(outer == address_of(x));
        print(inspect(x));
        "#)
    .unwrap();
    assert_eq!(output, "true\ntrue\ntrue\n");
}
