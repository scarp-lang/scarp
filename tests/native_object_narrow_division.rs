use scarp::native_object::{emit_elf64_bounded_integer_function, CheckedElf64Kernel};

fn text(kernel: &CheckedElf64Kernel) -> &[u8] {
    let object = &kernel.object;
    let word =
        |at| usize::try_from(u64::from_le_bytes(object[at..at + 8].try_into().unwrap())).unwrap();
    let section = word(40) + 64;
    let start = word(section + 24);
    &object[start..start + word(section + 32)]
}

fn emit(kind: &str, op: char) -> CheckedElf64Kernel {
    emit_elf64_bounded_integer_function(
        &format!(
            "pure funcra f(x:integer,y:integer)->integer{{return to_integer(to_{kind}(x) {op} to_{kind}(y));}}"
        ),
        100,
    )
    .unwrap()
}

fn contains(kernel: &CheckedElf64Kernel, instruction: &[u8]) -> bool {
    text(kernel)
        .windows(instruction.len())
        .any(|w| w == instruction)
}

#[test]
fn canonical_unsigned_subword_dividends_use_native_word_division() {
    for kind in ["u8", "u16", "u32"] {
        for op in ['/', '%'] {
            let kernel = emit(kind, op);
            assert!(contains(&kernel, &[0x31, 0xd2, 0xf7, 0xf1]), "{kind} {op}");
            assert!(!contains(&kernel, &[0x48, 0xf7, 0xf1]), "{kind} {op}");
        }
    }
    for op in ['/', '%'] {
        assert!(contains(&emit("u64", op), &[0x48, 0xf7, 0xf1]));
    }
}

#[test]
fn narrow_signed_remainder_sign_extends_the_word_result_but_keeps_minimum_guard() {
    for kind in ["i8", "i16", "i32"] {
        let kernel = emit(kind, '%');
        assert!(
            contains(&kernel, &[0x99, 0xf7, 0xf9, 0x48, 0x63, 0xc2]),
            "{kind}"
        );
        assert!(!contains(&kernel, &[0x48, 0x99, 0x48, 0xf7, 0xf9]));
        assert!(contains(&kernel, &[0x48, 0x83, 0xf9, 0xff]));
        assert!(contains(&emit(kind, '/'), &[0x48, 0x99, 0x48, 0xf7, 0xf9]));
    }
    assert!(contains(&emit("i64", '%'), &[0x48, 0x99, 0x48, 0xf7, 0xf9]));
}
