use scarp::{
    diagnostics::DiagnosticKind,
    native_object::{
        emit_elf64_bounded_integer_entry, emit_elf64_linux_executable,
        emit_pe32plus_uefi_application, emit_pe32plus_windows_executable, emit_x86_64_flat_entry,
        write_elf64_linux_executable_new, write_pe32plus_windows_executable_new, LinuxExecutable,
        WindowsExecutable,
    },
};
use std::{
    fs, io,
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex, MutexGuard,
    },
};

const WORK: u32 = 80_000;
const STACK: u32 = 65_536;
const MAIN: &str = "pure funcra main() -> integer { return 17; }";
const UNUSED_CYCLE: &str = "pure funcra unused() -> integer { return unused(); }";
const UNUSED_STRING: &str = r#"pure funcra unused() -> string { return "valid helper"; }"#;

fn both(source: &str) -> (LinuxExecutable, WindowsExecutable) {
    (
        emit_elf64_linux_executable(source, WORK, STACK).unwrap_or_else(|e| panic!("ELF: {e:?}")),
        emit_pe32plus_windows_executable(source, WORK, STACK)
            .unwrap_or_else(|e| panic!("PE: {e:?}")),
    )
}

fn both_reject(source: &str, kind: DiagnosticKind, message: &str) {
    let elf = emit_elf64_linux_executable(source, WORK, STACK).unwrap_err();
    let pe = emit_pe32plus_windows_executable(source, WORK, STACK).unwrap_err();
    for error in [elf, pe] {
        assert_eq!(error.kind, kind, "{error:?}");
        assert!(error.message.contains(message), "{error:?}");
    }
}

fn identical_to_main(extra: &str, before: bool) {
    let source = if before {
        format!("{extra}\n{MAIN}")
    } else {
        format!("{MAIN}\n{extra}")
    };
    assert_eq!(both(&source), both(MAIN));
}

#[test]
fn unrelated_valid_string_helper_before_main_leaves_exact_images_unchanged() {
    identical_to_main(UNUSED_STRING, true);
}

#[test]
fn unrelated_recursive_helper_after_main_leaves_exact_images_unchanged() {
    identical_to_main(UNUSED_CYCLE, false);
}

#[test]
fn a_disconnected_mutual_cycle_does_not_enter_the_host_graph() {
    identical_to_main(
        "pure funcra idle_a() -> integer { return idle_b(); }
         pure funcra idle_b() -> integer { return idle_a(); }",
        true,
    );
}

#[test]
fn an_unused_wide_signature_does_not_consume_abi_argument_slots() {
    let parameters = (1..=17)
        .map(|id| format!("p{id}: integer"))
        .collect::<Vec<_>>()
        .join(", ");
    identical_to_main(
        &format!("pure funcra too_wide({parameters}) -> integer {{ return p17; }}"),
        true,
    );
}

#[test]
fn a_reachable_unsupported_operation_is_not_skipped() {
    both_reject(
        r#"funcra helper() -> integer { print("requires stdout"); return 1; }
           funcra main() -> integer { return helper(); }"#,
        DiagnosticKind::NativeUnsupported,
        "private scalar IR",
    );
}

#[test]
fn a_reachable_cycle_is_still_rejected() {
    both_reject(
        "pure funcra a() -> integer { return b(); }
         pure funcra b() -> integer { return a(); }
         pure funcra main() -> integer { return a(); }",
        DiagnosticKind::NativeUnsupported,
        "nonrecursive",
    );
}

#[test]
fn unrelated_invalid_source_still_fails_whole_source_typechecking() {
    let source = format!("{MAIN}\npure funcra wrong() -> integer {{ return true; }}");
    let reference = match scarp::compile(&source) {
        Ok(_) => panic!("invalid return type was accepted"),
        Err(error) => error,
    };
    assert_ne!(reference.kind, DiagnosticKind::NativeUnsupported);
    both_reject(&source, reference.kind, "");
}

#[test]
fn unreachable_declarations_do_not_disable_the_input_function_cap() {
    let mut source = MAIN.to_owned();
    for id in 0..32 {
        source.push_str(&format!(
            "\npure funcra unused_{id}() -> integer {{ return 0; }}"
        ));
    }
    both_reject(&source, DiagnosticKind::NativeUnsupported, "32 functions");
}

#[test]
fn only_the_reachable_path_contributes_to_stack_frames_and_depth() {
    let mut source = MAIN.to_owned();
    source.push_str("\npure funcra idle_0() -> integer { return 0; }");
    for id in 1..17 {
        source.push_str(&format!(
            "\npure funcra idle_{id}() -> integer {{ return idle_{}(); }}",
            id - 1
        ));
    }
    assert_eq!(both(&source), both(MAIN));
    let reachable = source.replace("return 17;", "return idle_16();");
    both_reject(&reachable, DiagnosticKind::NativeUnsupported, "16-frame");
}

#[test]
fn native_object_retains_all_body_validation() {
    let source = format!("{MAIN}\n{UNUSED_CYCLE}");
    let error = emit_elf64_bounded_integer_entry(&source, "main", WORK).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::NativeUnsupported);
    assert!(error.message.contains("nonrecursive"));
}

#[test]
fn flat_entry_retains_all_body_validation() {
    let source = format!("{MAIN}\n{UNUSED_STRING}");
    let error = emit_x86_64_flat_entry(&source, "main", WORK, STACK).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::NativeUnsupported);
}

#[test]
fn firmware_retains_all_body_validation() {
    let source = format!("{MAIN}\n{UNUSED_CYCLE}");
    let error = emit_pe32plus_uefi_application(&source, "main", WORK, STACK).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::NativeUnsupported);
    assert!(error.message.contains("nonrecursive"));
}

static NEXT_DIRECTORY: AtomicUsize = AtomicUsize::new(0);
static FILE_PUBLICATION: Mutex<()> = Mutex::new(());

struct Scratch {
    path: PathBuf,
    _guard: MutexGuard<'static, ()>,
}
impl Scratch {
    fn new() -> Self {
        // A concurrent fork on Linux could otherwise inherit a staging
        // writer until exec and transiently make the new executable busy.
        let lock = FILE_PUBLICATION.lock().unwrap_or_else(|p| p.into_inner());
        let path = loop {
            let id = NEXT_DIRECTORY.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("scarp-alpha8-native-{}-{id}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => break path,
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("create native test directory: {e}"),
            }
        };
        Self { path, _guard: lock }
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn executes(source: &str, expected: i32, frames: usize) {
    let (elf, pe) = both(source);
    assert_eq!(elf.max_active_frames, frames);
    assert_eq!(pe.max_active_frames, frames);
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let root = Scratch::new();
        let path = root.path.join("case");
        write_elf64_linux_executable_new(&path, &elf.image).unwrap();
        assert_process(&path, expected);
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        let root = Scratch::new();
        let path = root.path.join("case.exe");
        write_pe32plus_windows_executable_new(&path, &pe.image).unwrap();
        assert_process(&path, expected);
    }
    #[cfg(not(all(
        any(target_os = "linux", target_os = "windows"),
        target_arch = "x86_64"
    )))]
    let _ = expected; // Cross-target emission is still exercised.
}

#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
fn assert_process(path: &std::path::Path, expected: i32) {
    let output = checked_process_output(path);
    assert_eq!(output.status.code(), Some(expected), "{output:?}");
    assert!(
        output.stdout.is_empty() && output.stderr.is_empty(),
        "{output:?}"
    );
}

#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
fn checked_process_output(path: &std::path::Path) -> std::process::Output {
    for delay_ms in [5, 10, 20, 40, 80, 160] {
        match std::process::Command::new(path).output() {
            Ok(output) => return output,
            // Linux ETXTBSY can occur transiently when another test inherits
            // a writable descriptor during fork. Retry only failed launches.
            Err(error) if cfg!(target_os = "linux") && error.raw_os_error() == Some(26) => {
                std::thread::sleep(std::time::Duration::from_millis(delay_ms));
            }
            Err(error) => panic!("launch {}: {error}", path.display()),
        }
    }
    std::process::Command::new(path)
        .output()
        .unwrap_or_else(|error| panic!("launch {} after retries: {error}", path.display()))
}

#[test]
fn short_conditionals_preserve_both_taken_and_fallthrough_values() {
    executes(
        "pure funcra choose(n: integer) -> integer {
        return if n == 0 { 11 } else { 20 };
    } pure funcra main() -> integer { return choose(0) + choose(1); }",
        31,
        2,
    );
}

#[test]
fn backward_loop_edges_preserve_continue_break_and_the_loop_counter() {
    executes(
        "pure funcra count(n: integer) -> integer {
        var total = 0;
        repeat n as i {
            if i == 2 { continue; }
            if i == 5 { break; }
            total += i;
        } return total;
    } pure funcra main() -> integer { return count(9); }",
        8,
        2,
    );
}

#[test]
fn conditional_edge_over_long_body_remains_in_range() {
    let updates = "total += 1;\n".repeat(20);
    executes(
        &format!(
            "pure funcra choose(n: integer) -> integer {{
        var total = 0;
        if n != 0 {{ {updates} }}
        return total;
    }} pure funcra main() -> integer {{ return choose(0) + choose(1); }}"
        ),
        20,
        2,
    );
}

#[test]
fn remapped_forward_and_backward_calls_keep_live_operands() {
    executes(
        "pure funcra back(n: integer) -> integer { return n + 5; }
      pure funcra outer(n: integer) -> integer { return back(n) + next(n); }
      pure funcra unused() -> string { return \"unreachable\"; }
      pure funcra next(n: integer) -> integer { return back(n + 1); }
      pure funcra main() -> integer { return outer(9); }",
        29,
        4,
    );
}

#[test]
fn diamond_graph_keeps_a_single_correct_shared_callee() {
    executes(
        "pure funcra shared(n: integer) -> integer { return n * 2; }
      pure funcra left(n: integer) -> integer { return shared(n + 1); }
      pure funcra dead() -> integer { return dead(); }
      pure funcra right(n: integer) -> integer { return shared(n + 2); }
      pure funcra main() -> integer { return left(8) + right(9); }",
        40,
        3,
    );
}

#[test]
fn specialization_keeps_the_reached_integer_generic_body() {
    executes(
        "pure funcra identity<T>(n: T) -> T { return n; }
      pure funcra idle() -> float { return identity::<float>(2.0); }
      pure funcra main() -> integer { return identity::<integer>(32); }",
        32,
        2,
    );
}

#[test]
fn nested_call_preserves_all_stack_arguments_and_live_arithmetic() {
    let parameters = (1..=16)
        .map(|id| format!("p{id}: integer"))
        .collect::<Vec<_>>()
        .join(", ");
    let arguments = (1..=16)
        .map(|id| id.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    executes(
        &format!(
            "pure funcra wide({parameters}) -> integer {{
         return p1 + p7 + p16;
      }} pure funcra leaf(n: integer) -> integer {{ return n + 1; }}
         pure funcra main() -> integer {{ return wide({arguments}) + leaf(16); }}"
        ),
        41,
        2,
    );
}

#[test]
fn callee_division_failure_survives_checked_branches_and_unwind() {
    executes(
        "pure funcra leaf(n: integer) -> integer { return 12 / n; }
      pure funcra middle(n: integer) -> integer { return leaf(n) + 1; }
      pure funcra main() -> integer { return middle(0); }",
        130,
        3,
    );
}

#[test]
fn short_circuit_skips_a_checked_failure_in_the_unselected_arm() {
    executes(
        "pure funcra div(n: integer) -> integer { return 12 / n; }
      pure funcra choose(n: integer) -> integer {
        if n != 0 and div(n) > 0 { return 9; }
        return 7;
      } pure funcra main() -> integer { return choose(0) + choose(3); }",
        16,
        3,
    );
}

#[test]
fn aggregate_lane_selection_and_embedded_offsets_survive_body_relocation() {
    executes(
        "pure funcra pick(index: integer) -> integer {
        bind lanes = [array: (4, 11), (7, 16), (10, 21), (13, 26), (16, 31)];
        bind pair = lanes[index];
        return pair[0] + pair[1];
      } pure funcra main() -> integer { return pick(1) + pick(3); }",
        62,
        2,
    );
}

#[test]
fn aggregate_bounds_failure_keeps_the_native_status_after_relocation() {
    executes(
        "pure funcra pick(index: integer) -> integer {
        bind lanes = [array: 12, 34, 56];
        return lanes[index];
      } pure funcra main() -> integer { return pick(3); }",
        128 + scarp::native_object::CHECKED_KERNEL_ARRAY_INDEX as i32,
        2,
    );
}

fn put<const N: usize>(bytes: &mut [u8], offset: usize, field: [u8; N]) {
    bytes[offset..offset + N].copy_from_slice(&field);
}
fn r16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap())
}
fn r32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
fn r64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

fn assert_file_rejected(
    image: &[u8],
    write_new: impl FnOnce(&std::path::Path, &[u8]) -> io::Result<()>,
) {
    let root = Scratch::new();
    let path = root.path.join("invalid-image");
    assert_eq!(
        write_new(&path, image).unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );
    assert!(!path.exists());
    assert_eq!(fs::read_dir(&root.path).unwrap().count(), 0);
}

fn bad_elf(mutator: impl FnOnce(&mut Vec<u8>, usize)) {
    let (mut elf, _) = both(MAIN);
    let ph = r64(&elf.image, 32) as usize;
    mutator(&mut elf.image, ph);
    assert_file_rejected(&elf.image, |p, b| write_elf64_linux_executable_new(p, b));
}

fn bad_pe(mutator: impl FnOnce(&mut Vec<u8>, usize, usize, usize)) {
    let (_, mut exe) = both(MAIN);
    let pe = r32(&exe.image, 0x3c) as usize;
    let optional = pe + 24;
    let sections = optional + r16(&exe.image, pe + 20) as usize;
    mutator(&mut exe.image, pe, optional, sections);
    assert_file_rejected(&exe.image, |p, b| {
        write_pe32plus_windows_executable_new(p, b)
    });
}

#[test]
fn valid_elf_publication_preserves_bytes_permissions_and_no_overwrite() {
    let (elf, _) = both(MAIN);
    let scratch = Scratch::new();
    let p = scratch.path.join("linux");
    write_elf64_linux_executable_new(&p, &elf.image).unwrap();
    assert_eq!(fs::read(&p).unwrap(), elf.image);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            fs::metadata(&p).unwrap().permissions().mode() & 0o111,
            0o111
        );
    }
    assert_eq!(
        write_elf64_linux_executable_new(&p, &elf.image)
            .unwrap_err()
            .kind(),
        io::ErrorKind::AlreadyExists
    );
    assert_eq!(fs::read(&p).unwrap(), elf.image);
}

#[test]
fn valid_pe_publication_preserves_bytes_and_no_overwrite() {
    let (_, exe) = both(MAIN);
    let scratch = Scratch::new();
    let p = scratch.path.join("windows.exe");
    write_pe32plus_windows_executable_new(&p, &exe.image).unwrap();
    assert_eq!(fs::read(&p).unwrap(), exe.image);
    assert_eq!(
        write_pe32plus_windows_executable_new(&p, &exe.image)
            .unwrap_err()
            .kind(),
        io::ErrorKind::AlreadyExists
    );
    assert_eq!(fs::read(&p).unwrap(), exe.image);
}

#[test]
fn elf_program_header_truncation_is_rejected_before_staging() {
    bad_elf(|image, ph| image.truncate(ph + 55));
}

#[test]
fn elf_load_segment_cannot_extend_beyond_the_file() {
    bad_elf(|image, _| image.truncate(image.len() - 1));
}

#[test]
fn elf_load_memory_must_cover_its_file_size() {
    bad_elf(|image, ph| {
        let filesz = r64(image, ph + 32);
        put(image, ph + 40, (filesz - 1).to_le_bytes());
    });
}

#[test]
fn elf_entry_must_be_executable() {
    bad_elf(|image, ph| put(image, ph + 4, 4u32.to_le_bytes()));
}

#[test]
fn elf_entry_in_the_zero_filled_tail_is_not_file_backed() {
    bad_elf(|image, ph| {
        let address = r64(image, ph + 16);
        let file_size = r64(image, ph + 32);
        put(image, ph + 40, (file_size + 64).to_le_bytes());
        put(image, 24, (address + file_size).to_le_bytes());
    });
}

#[test]
fn elf_load_alignment_must_be_a_power_of_two() {
    bad_elf(|image, ph| put(image, ph + 48, 3u64.to_le_bytes()));
}

#[test]
fn elf_load_virtual_and_file_alignment_must_agree() {
    bad_elf(|image, ph| {
        let address = r64(image, ph + 16);
        put(image, ph + 16, (address + 1).to_le_bytes());
        let entry = r64(image, 24);
        put(image, 24, (entry + 1).to_le_bytes());
    });
}

#[test]
fn pe_section_table_truncation_is_rejected_before_staging() {
    bad_pe(|image, _, _, sect| image.truncate(sect + 39));
}

#[test]
fn pe_raw_section_cannot_extend_beyond_the_file() {
    bad_pe(|image, _, _, _| image.truncate(image.len() - 1));
}

#[test]
fn pe_optional_header_must_cover_fixed_fields() {
    bad_pe(|image, pe, _, _| put(image, pe + 20, 70u16.to_le_bytes()));
}

#[test]
fn pe_image_size_must_cover_declared_virtual_sections() {
    bad_pe(|image, _, opt, _| {
        let first_section_end = r32(image, opt + 16) + 512;
        put(image, opt + 56, first_section_end.to_le_bytes());
    });
}

#[test]
fn pe_entry_must_be_in_an_executable_section() {
    bad_pe(|image, _, _, sect| put(image, sect + 36, 0x4000_0020u32.to_le_bytes()));
}

#[test]
fn pe_entry_cannot_be_in_raw_unbacked_virtual_tail() {
    bad_pe(|image, _, opt, sect| {
        let address = r32(image, sect + 12);
        let raw_size = r32(image, sect + 16);
        put(image, sect + 8, (raw_size + 16).to_le_bytes());
        put(image, opt + 16, (address + raw_size).to_le_bytes());
    });
}

#[test]
fn pe_console_dll_is_not_a_standalone_application() {
    bad_pe(|image, pe, _, _| {
        let flags = r16(image, pe + 22);
        put(image, pe + 22, (flags | 0x2000).to_le_bytes());
    });
}

// Source must stay valid and under the IR budgets while emitting enough
// guarded updates to exceed the independent machine-code text limit.
fn repeated_updates(count: usize) -> String {
    format!(
        "pure funcra accumulate(n: integer) -> integer {{\n var total = 0;\n{} return total;\n}}
         pure funcra main() -> integer {{ return accumulate(1); }}",
        " total += n;\n".repeat(count)
    )
}

#[test]
fn valid_ir_text_limit_reports_the_responsible_source_on_both_targets() {
    let source = repeated_updates(3500);
    assert!(scarp::compile(&source).is_ok());
    let errors = [
        emit_elf64_linux_executable(&source, WORK, STACK).unwrap_err(),
        emit_pe32plus_windows_executable(&source, WORK, STACK).unwrap_err(),
    ];
    let first_update = source.find("total += n").unwrap();
    let last_update = source.rfind("total += n").unwrap();
    for error in errors {
        assert_eq!(error.kind, DiagnosticKind::NativeUnsupported, "{error:?}");
        assert!(
            error.message.contains("200000-byte text size limit"),
            "{error:?}"
        );
        assert!(
            error.span.start >= first_update && error.span.end <= last_update + 12,
            "{error:?}"
        );
        assert!(error.span.start < error.span.end, "{error:?}");
    }
}

#[test]
fn supported_text_below_the_limit_still_executes() {
    executes(&repeated_updates(40), 40, 2);
}

#[test]
fn native_text_match_runs_as_host_executable() {
    executes(
        r#"pure funcra main() -> integer {
            match on (if true { "a\u{0}\u{e9}" } elif 1 / 0 == 0 { "bad" } else { "" }) {
                case "a" { return 1; }
                case "a\u{0}e\u{301}" { return 2; }
                case "a\u{0}\u{e9}" {
                    match on "" { case "" { return 17; } case _ { return 3; } }
                }
                case _ { return 4; }
            }
        }"#,
        17,
        1,
    );
    executes(
        r#"pure funcra main() -> integer {
            match on "no" { case "yes" { return 1; } case _ { return 23; } }
        }"#,
        23,
        1,
    );
}

#[test]
fn native_text_match_rejects_dynamic_subject() {
    both_reject(
        r#"pure funcra main() -> integer {
            bind subject = "yes";
            match on subject { case "yes" { return 1; } case _ { return 0; } }
        }"#,
        DiagnosticKind::NativeUnsupported,
        "requires string literals",
    );
}

#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[test]
fn native_text_match_host_weighted_immediate_boundary() {
    const WORK_LIMIT_EXIT: i32 = 128 + scarp::native_object::CHECKED_KERNEL_WORK_LIMIT as i32;
    let scratch = Scratch::new();
    let run = |name: &str, source: &str, work: u32| {
        #[cfg(target_os = "linux")]
        let path = {
            let elf = emit_elf64_linux_executable(source, work, STACK).unwrap();
            let path = scratch.path.join(format!("{name}-{work}"));
            write_elf64_linux_executable_new(&path, &elf.image).unwrap();
            path
        };
        #[cfg(target_os = "windows")]
        let path = {
            let pe = emit_pe32plus_windows_executable(source, work, STACK).unwrap();
            let path = scratch.path.join(format!("{name}-{work}.exe"));
            write_pe32plus_windows_executable_new(&path, &pe.image).unwrap();
            path
        };
        let output = checked_process_output(&path);
        assert!(
            output.stdout.is_empty() && output.stderr.is_empty(),
            "{output:?}"
        );
        output.status.code().unwrap()
    };

    // Calibrate common statement/subject/return overhead with an empty
    // attempted case (cost 1); branch bodies are intentionally identical.
    let baseline = r#"pure funcra main() -> integer {
        match on "" { case "" { return 17; } case _ { return 17; } }
    }"#;
    let base = (1..=16)
        .find(|&work| {
            let status = run("base", baseline, work);
            assert!(
                matches!(status, 17 | WORK_LIMIT_EXIT),
                "work={work}, status={status}"
            );
            status == 17
        })
        .expect("small baseline has a working budget");
    assert!(base > 1);

    for (repetitions, cost) in [(4032, 127), (4033, 128)] {
        let text = "\u{e9}".repeat(repetitions);
        assert_eq!(1 + (text.len() as u32).div_ceil(64), cost);
        let miss = format!(
            "pure funcra main() -> integer {{ match on \"\" {{
                case \"{text}\" {{ return 17; }} case _ {{ return 17; }}
            }} }}"
        );
        let threshold = base + cost - 1;
        assert_eq!(
            run(&format!("miss-{cost}"), &miss, threshold - 1),
            WORK_LIMIT_EXIT
        );
        assert_eq!(run(&format!("miss-{cost}"), &miss, threshold), 17);

        let lazy = format!(
            "pure funcra main() -> integer {{ match on \"\" {{
                case \"\" {{ return 17; }} case \"{text}\" {{ return 1 / 0; }}
                case _ {{ return 19; }}
            }} }}"
        );
        assert_eq!(
            run(&format!("lazy-{cost}"), &lazy, base - 1),
            WORK_LIMIT_EXIT
        );
        assert_eq!(run(&format!("lazy-{cost}"), &lazy, base), 17);
    }
}
