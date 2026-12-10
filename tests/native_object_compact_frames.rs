use scarp::native_object::{
    emit_elf64_bounded_integer_function, emit_elf64_checked_integer_function,
};

fn text(object: &[u8]) -> &[u8] {
    let read = |offset| {
        usize::try_from(u64::from_le_bytes(
            object[offset..offset + 8].try_into().unwrap(),
        ))
        .unwrap()
    };
    let header = read(40) + 64;
    let start = read(header + 24);
    &object[start..start + read(header + 32)]
}

#[test]
fn hosted_final_return_shares_fallthrough_but_early_return_still_jumps() {
    let source = "pure funcra f(x:integer)->integer {
        if x == 0 { return 7; }
        var y = x;
        y += 1;
        return y;
    }";
    let bounded = emit_elf64_bounded_integer_function(source, 100).unwrap();
    let legacy = emit_elf64_checked_integer_function(source).unwrap();
    let compact = text(&bounded.object);
    let old = text(&legacy.object);
    let jump_to_success = [0xe9, 0, 0, 0, 0, 0x31, 0xd2];
    assert!(old
        .windows(jump_to_success.len())
        .any(|w| w == jump_to_success));
    assert!(!compact
        .windows(jump_to_success.len())
        .any(|w| w == jump_to_success));
    assert_eq!(&compact[..3], &[0x48, 0x83, 0xec]);
    let frame = compact[3];
    assert!((1..=127).contains(&frame));
    assert_eq!(
        &compact[compact.len() - 5..],
        &[0x48, 0x83, 0xc4, frame, 0xc3]
    );
    assert_eq!(&old[..3], &[0x48, 0x81, 0xec]);
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn nested_returns_with_register_and_stack_arguments_match_interpreter() {
    use std::{fs, path::PathBuf, process::Command};

    use scarp::{
        diagnostics::DiagnosticKind,
        native_object::{
            emit_elf64_bounded_integer_entry_with_layout, CHECKED_KERNEL_DIVISION_BY_ZERO,
            CHECKED_KERNEL_INTEGER_OVERFLOW,
        },
        RunError,
    };

    let cc = std::env::var_os("SCARP_CC").unwrap_or_else(|| "cc".into());
    if Command::new(&cc).arg("--version").output().is_err() {
        assert!(std::env::var_os("SCARP_REQUIRE_C").is_none());
        return;
    }
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let dir = Cleanup(std::env::temp_dir().join(format!(
        "scarp-native-compact-frames-{}",
        std::process::id()
    )));
    fs::create_dir(&dir.0).unwrap();
    let harness = dir.0.join("main.c");
    let object = dir.0.join("kernel.o");
    let output = dir.0.join("main");
    fs::write(
        &harness,
        r#"#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
struct result {int64_t value; uint32_t status, span;};
extern struct result scarp_bounded_integer_entry(
    int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t);
int main(int argc,char **argv) {
    alarm(5);
    for (int i=1;i+1<argc;i+=2) {
        struct result r=scarp_bounded_integer_entry(1,2,3,4,5,6,
            strtoll(argv[i],NULL,10),strtoll(argv[i+1],NULL,10));
        printf("%" PRId64 " %" PRIu32 " %" PRIu32 "\n",r.value,r.status,r.span);
    }
    return 0;
}
"#,
    )
    .unwrap();

    let source = "// फ्रेम\r\npure funcra main(a:integer,b:integer,c:integer,d:integer,e:integer,f:integer,x:integer,mode:integer)->integer {
        if mode == 0 { return x; }
        if mode == 1 { return middle(b,c,d,e,f,a,x,mode); }
        var n=x;
        n += 1;
        return n;
    }
    pure funcra middle(a:integer,b:integer,c:integer,d:integer,e:integer,f:integer,x:integer,q:integer)->integer {
        if x == 0 { return leaf(x); }
        return a+b+c+d+e+f+leaf(x)+q;
    }
    pure funcra leaf(x:integer)->integer {
        if x < 0 { return 7; }
        return 12/x;
    }";
    let artifact =
        emit_elf64_bounded_integer_entry_with_layout(source, "main", 1000, 65536).unwrap();
    assert_eq!(artifact.entry_layout.stack_argument_bytes(), 16);
    assert!(u64::from(artifact.peak_stack_bytes) > artifact.entry_layout.callee_stack_bytes());
    let object_image = &artifact.kernel;
    fs::write(&object, &object_image.object).unwrap();
    let link = Command::new(&cc)
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror"])
        .arg(&harness)
        .arg(&object)
        .arg("-o")
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        link.status.success(),
        "{}",
        String::from_utf8_lossy(&link.stderr)
    );
    let inputs: Vec<_> = [0, 1, 2]
        .into_iter()
        .flat_map(|mode| [i64::MIN, -5, -1, 0, 1, 2, 3, 7, 19, i64::MAX].map(move |x| [x, mode]))
        .collect();
    let native = Command::new(&output)
        .args(inputs.iter().flatten().map(i64::to_string))
        .output()
        .unwrap();
    assert!(native.status.success());
    let output = String::from_utf8(native.stdout).unwrap();
    assert_eq!(output.lines().count(), inputs.len());
    for (row, [x, mode]) in output.lines().zip(inputs) {
        let fields: Vec<_> = row.split_whitespace().collect();
        assert_eq!(fields.len(), 3);
        let value = fields[0].parse::<i64>().unwrap();
        let status = fields[1].parse::<u32>().unwrap();
        let id = fields[2].parse::<usize>().unwrap();
        let mut expected = Vec::new();
        match scarp::run(
            &format!("{source} print(main(1,2,3,4,5,6,{x},{mode}));"),
            &mut expected,
        ) {
            Ok(()) => {
                assert_eq!(format!("{value}\n").as_bytes(), expected);
                assert_eq!((status, id), (0, 0));
            }
            Err(RunError::Diagnostic(error)) => {
                let code = match error.kind {
                    DiagnosticKind::DivisionByZero => CHECKED_KERNEL_DIVISION_BY_ZERO,
                    DiagnosticKind::ArithmeticOverflow => CHECKED_KERNEL_INTEGER_OVERFLOW,
                    _ => panic!("{error:?}"),
                };
                assert_eq!(
                    (value, status, object_image.failure_spans[id]),
                    (0, code, error.span)
                );
                assert!(expected.is_empty());
            }
            Err(error) => panic!("{error:?}"),
        }
    }
}
