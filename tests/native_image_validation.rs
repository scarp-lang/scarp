//! Adversarial, deterministic, cross-target native image validation fixtures.
//! These tests never execute a UEFI or kernel image.

use scarp::native_object::{
    emit_elf64_integer_kernel, emit_elf64_linux_executable, emit_pe32plus_uefi_application,
    emit_pe32plus_windows_executable, validate_native_image, write_elf64_linux_executable_new,
    write_elf64_object_new, write_pe32plus_uefi_application_new,
    write_pe32plus_windows_executable_new, NativeImageKind,
};

fn generated_elf_object() -> Vec<u8> {
    emit_elf64_integer_kernel("bind a=85; bind b=a ^ 170;").unwrap()
}

fn generated_elf_executable() -> Vec<u8> {
    emit_elf64_linux_executable("funcra main() -> integer { return 7; }", 1000, 4096)
        .unwrap()
        .image
}

fn generated_windows() -> Vec<u8> {
    emit_pe32plus_windows_executable("funcra main() -> integer { return 7; }", 1000, 4096)
        .unwrap()
        .image
}

fn generated_uefi() -> Vec<u8> {
    emit_pe32plus_uefi_application("funcra main() -> integer { return 0; }", "main", 1000, 4096)
        .unwrap()
        .image
}

fn le16(bytes: &mut [u8], at: usize, value: u16) {
    bytes[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

fn le32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn le64(bytes: &mut [u8], at: usize, value: u64) {
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn pe_fields(bytes: &[u8]) -> (usize, usize, usize) {
    let pe = u32::from_le_bytes(bytes[0x3c..0x40].try_into().unwrap()) as usize;
    let optional = pe + 24;
    let optional_size = u16::from_le_bytes(bytes[pe + 20..pe + 22].try_into().unwrap()) as usize;
    (pe, optional, optional + optional_size)
}

#[test]
fn four_generated_targets_have_checked_headers_and_backed_code() {
    let targets = [
        (NativeImageKind::ElfRelocatable, generated_elf_object()),
        (NativeImageKind::ElfExecutable, generated_elf_executable()),
        (NativeImageKind::WindowsConsole, generated_windows()),
        (NativeImageKind::UefiApplication, generated_uefi()),
    ];
    for (kind, bytes) in targets {
        let report = validate_native_image(&bytes, kind).unwrap();
        assert!(report.sections_or_segments > 0, "{kind:?}");
        assert!(report.executable_bytes > 0, "{kind:?}");
        assert_eq!(report.kind, kind);
        assert_eq!(
            validate_native_image(&bytes, kind).unwrap(),
            report,
            "repeat validation must be deterministic"
        );
    }
}

#[test]
fn truncated_images_never_validate() {
    for (kind, image) in [
        (NativeImageKind::ElfRelocatable, generated_elf_object()),
        (NativeImageKind::ElfExecutable, generated_elf_executable()),
        (NativeImageKind::WindowsConsole, generated_windows()),
        (NativeImageKind::UefiApplication, generated_uefi()),
    ] {
        for size in 0..64 {
            assert!(
                validate_native_image(&image[..size], kind).is_err(),
                "unexpected acceptance of {kind:?} prefix length {size}"
            );
        }
    }
}

#[test]
fn elf_program_headers_and_entrypoints_reject_corruption() {
    let original = generated_elf_executable();
    for change in 0..8 {
        let mut image = original.clone();
        match change {
            0 => image[4] = 1,                        // ELF32 instead of ELF64
            1 => le16(&mut image, 18, 3),             // wrong architecture
            2 => le16(&mut image, 52, 63),            // malformed ELF64 Ehdr size
            3 => le64(&mut image, 32, u64::MAX),      // e_phoff wrap / OOB
            4 => le16(&mut image, 54, 40),            // nonstandard Phdr size
            5 => le64(&mut image, 24, 0),             // no backed entry
            6 => le64(&mut image, 64 + 32, u64::MAX), // p_filesz
            7 => le32(&mut image, 64 + 4, 4),         // no executable PF_X
            _ => unreachable!(),
        }
        assert!(
            validate_native_image(&image, NativeImageKind::ElfExecutable).is_err(),
            "ELF corruption {change} was accepted"
        );
    }
}

#[test]
fn relocatable_elf_has_checked_section_tables() {
    let original = generated_elf_object();
    let mut no_sections = original.clone();
    le16(&mut no_sections, 60, 0);
    assert!(validate_native_image(&no_sections, NativeImageKind::ElfRelocatable).is_err());

    let mut giant_table = original.clone();
    le64(&mut giant_table, 40, u64::MAX);
    assert!(validate_native_image(&giant_table, NativeImageKind::ElfRelocatable).is_err());

    let mut misaligned = original.clone();
    le16(&mut misaligned, 58, 32);
    assert!(validate_native_image(&misaligned, NativeImageKind::ElfRelocatable).is_err());
}

#[test]
fn pe_header_and_section_corruptions_are_rejected_without_panicking() {
    for (kind, original) in [
        (NativeImageKind::WindowsConsole, generated_windows()),
        (NativeImageKind::UefiApplication, generated_uefi()),
    ] {
        let (pe, optional, section_table) = pe_fields(&original);
        for change in 0..13 {
            let mut image = original.clone();
            match change {
                0 => image[0] = b'N',                                // no MZ
                1 => le32(&mut image, 0x3c, u32::MAX),               // e_lfanew OOB
                2 => image[pe] = b'X',                               // no PE\0\0
                3 => le16(&mut image, pe + 4, 0x14c),                // i386 instead of AMD64
                4 => le16(&mut image, pe + 6, 0),                    // no sections
                5 => le16(&mut image, pe + 20, 8),                   // optional header too small
                6 => le16(&mut image, optional + 68, 2),             // wrong subsystem
                7 => le32(&mut image, optional + 36, 3), // not a power-of-two file alignment
                8 => le32(&mut image, section_table + 20, u32::MAX), // raw section points past file
                9 => le32(&mut image, optional + 16, u32::MAX), // entrypoint outside image
                10 => {
                    // second raw section aliases executable text
                    let first = u32::from_le_bytes(
                        image[section_table + 20..section_table + 24]
                            .try_into()
                            .unwrap(),
                    );
                    le32(&mut image, section_table + 40 + 20, first);
                }
                11 => le32(&mut image, optional + 108, u32::MAX), // bad directory count
                12 => {
                    // relocation directory claims unbacked high RVA
                    le32(&mut image, optional + 152, u32::MAX);
                    le32(&mut image, optional + 156, 12);
                }
                _ => unreachable!(),
            }
            assert!(
                validate_native_image(&image, kind).is_err(),
                "PE corruption {change} was accepted for {kind:?}"
            );
        }
    }
}

#[test]
fn executable_targets_do_not_cross_accept_one_another() {
    assert!(validate_native_image(&generated_windows(), NativeImageKind::UefiApplication).is_err());
    assert!(validate_native_image(&generated_uefi(), NativeImageKind::WindowsConsole).is_err());
    assert!(
        validate_native_image(&generated_elf_object(), NativeImageKind::ElfExecutable).is_err()
    );
    assert!(
        validate_native_image(&generated_elf_executable(), NativeImageKind::ElfRelocatable)
            .is_err()
    );
}

#[test]
fn arbitrary_deterministic_byte_sequences_never_panic() {
    let mut seed = 0x8c48_0d5f_d0a0_c583_u64;
    for case in 0..4096_usize {
        let size = (case * 37) % 1024;
        let mut bytes = vec![0_u8; size];
        for byte in &mut bytes {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *byte = seed as u8;
        }
        for kind in [
            NativeImageKind::ElfRelocatable,
            NativeImageKind::ElfExecutable,
            NativeImageKind::WindowsConsole,
            NativeImageKind::UefiApplication,
        ] {
            let _ = validate_native_image(&bytes, kind);
        }
    }
}

#[test]
fn invalid_images_cannot_create_or_overwrite_artifact_paths() {
    let directory = std::env::temp_dir().join(format!(
        "scarp-image-validation-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&directory).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(directory.clone());

    let image = generated_elf_executable();
    let elf_path = directory.join("linux");
    write_elf64_linux_executable_new(&elf_path, &image).unwrap();
    assert_eq!(std::fs::read(&elf_path).unwrap(), image);
    let mut broken = image.clone();
    le64(&mut broken, 32, u64::MAX);
    assert_eq!(
        write_elf64_linux_executable_new(&elf_path, &broken)
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::InvalidInput
    );
    assert_eq!(std::fs::read(&elf_path).unwrap(), image);

    let object_path = directory.join("broken.o");
    let mut object = generated_elf_object();
    le64(&mut object, 40, u64::MAX);
    assert!(write_elf64_object_new(&object_path, &object).is_err());
    assert!(!object_path.exists());

    let pe_path = directory.join("broken.exe");
    let mut pe = generated_windows();
    let (_, optional, _) = pe_fields(&pe);
    le32(&mut pe, optional + 16, u32::MAX);
    assert!(write_pe32plus_windows_executable_new(&pe_path, &pe).is_err());
    assert!(!pe_path.exists());

    let uefi_path = directory.join("broken.efi");
    let mut uefi = generated_uefi();
    let (_, optional, _) = pe_fields(&uefi);
    le32(&mut uefi, optional + 16, u32::MAX);
    assert!(write_pe32plus_uefi_application_new(&uefi_path, &uefi).is_err());
    assert!(!uefi_path.exists());
    assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 1);
}

#[test]
fn elf_table_headers_and_memory_extents_are_checked_independently() {
    let mut object = generated_elf_object();
    le64(&mut object, 40, 8);
    assert!(validate_native_image(&object, NativeImageKind::ElfRelocatable).is_err());

    let mut executable = generated_elf_executable();
    le16(&mut executable, 56, u16::MAX);
    assert!(validate_native_image(&executable, NativeImageKind::ElfExecutable).is_err());

    let mut executable = generated_elf_executable();
    let program = u64::from_le_bytes(executable[32..40].try_into().unwrap()) as usize;
    le64(&mut executable, program + 40, u64::MAX);
    assert!(validate_native_image(&executable, NativeImageKind::ElfExecutable).is_err());
}

#[test]
fn independently_constructed_format_fixtures_match_target_rules() {
    use NativeImageKind::*;
    let accepted: &[(NativeImageKind, &[u8])] = &[
        (
            ElfRelocatable,
            include_bytes!("fixtures/native_image_validation/elf64_object_valid.bin"),
        ),
        (
            ElfExecutable,
            include_bytes!("fixtures/native_image_validation/elf64_executable_valid.bin"),
        ),
        (
            WindowsConsole,
            include_bytes!("fixtures/native_image_validation/pe32plus_console_valid.bin"),
        ),
        (
            UefiApplication,
            include_bytes!("fixtures/native_image_validation/pe32plus_uefi_valid.bin"),
        ),
        (
            WindowsConsole,
            include_bytes!(
                "fixtures/native_image_validation/pe32plus_console_multisection_valid.bin"
            ),
        ),
        (
            UefiApplication,
            include_bytes!("fixtures/native_image_validation/pe32plus_uefi_bss_valid.bin"),
        ),
    ];
    let rejected: &[(NativeImageKind, &[u8])] = &[
        (
            ElfRelocatable,
            include_bytes!("fixtures/native_image_validation/elf64_object_bad_shoff.bin"),
        ),
        (
            ElfExecutable,
            include_bytes!("fixtures/native_image_validation/elf64_executable_bad_entry.bin"),
        ),
        (
            WindowsConsole,
            include_bytes!("fixtures/native_image_validation/pe32plus_console_bad_raw.bin"),
        ),
        (
            UefiApplication,
            include_bytes!("fixtures/native_image_validation/pe32plus_uefi_bad_subsystem.bin"),
        ),
        (
            WindowsConsole,
            include_bytes!(
                "fixtures/native_image_validation/pe32plus_console_bad_import_directory.bin"
            ),
        ),
        (
            UefiApplication,
            include_bytes!(
                "fixtures/native_image_validation/pe32plus_uefi_bad_relocation_directory.bin"
            ),
        ),
    ];
    for &(kind, fixture) in accepted {
        let image = validate_native_image(fixture, kind).unwrap();
        assert!(image.executable_bytes > 0, "{kind:?}");
    }
    for &(kind, fixture) in rejected {
        assert!(validate_native_image(fixture, kind).is_err(), "{kind:?}");
    }
}
