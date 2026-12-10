use scarp::native_object::{emit_elf64_bounded_integer_function, CheckedElf64Kernel};

fn text(kernel: &CheckedElf64Kernel) -> &[u8] {
    let object = &kernel.object;
    let word =
        |at| usize::try_from(u64::from_le_bytes(object[at..at + 8].try_into().unwrap())).unwrap();
    let section = word(40) + 64;
    let start = word(section + 24);
    &object[start..start + word(section + 32)]
}

fn emit(body: &str) -> CheckedElf64Kernel {
    emit_elf64_bounded_integer_function(
        &format!("pure funcra f(x:integer)->integer{{ return {body}; }}"),
        100,
    )
    .unwrap()
}

fn has(machine: &[u8], bytes: &[u8]) -> bool {
    machine.windows(bytes.len()).any(|window| window == bytes)
}

#[test]
fn narrow_arithmetic_retains_width_failure_but_not_impossible_word_overflow() {
    use scarp::native_object::emit_elf64_bounded_integer_function;
    let emit_arithmetic = |kind, expression| {
        let source = format!(
            "pure funcra f(x:integer,y:integer)->integer{{bind a=to_{kind}(x); bind b=to_{kind}(y); return to_integer({expression});}}"
        );
        emit_elf64_bounded_integer_function(&source, 100).unwrap()
    };
    // The near overflow condition starts with 0f 80. Conversion checks
    // use signed and not-equal conditions instead.
    for narrow in ["i8", "i16", "i32"] {
        for expression in ["a + b", "a - b", "a * b", "-a"] {
            let kernel = emit_arithmetic(narrow, expression);
            assert!(!has(text(&kernel), &[0x0f, 0x80]));
            let width_check = [0x48, 0x39, 0xc8];
            assert!(has(text(&kernel), &width_check));
        }
    }
    for expression in ["a + b", "a - b", "a * b", "-a"] {
        let kernel = emit_arithmetic("i64", expression);
        assert!(has(text(&kernel), &[0x0f, 0x80]));
    }
    let narrow = emit_arithmetic("u32", "a * b");
    assert!(!has(text(&narrow), &[0x48, 0xf7, 0xe1]));
    assert!(has(text(&narrow), &[0x48, 0x0f, 0xaf, 0xc1]));
    let wide = emit_arithmetic("u64", "a * b");
    assert!(has(text(&wide), &[0x48, 0xf7, 0xe1]));
    let unsigned_subtraction = emit_arithmetic("u32", "a - b");
    assert!(has(text(&unsigned_subtraction), &[0x48, 0x29, 0xc8, 0xba]));
}

#[test]
fn fixed_rotation_selects_an_immediate_only_for_a_proven_valid_count() {
    for (kind, width, left, right) in [
        ("i8", 8, &[0xc0, 0xc0, 1][..], &[0xc0, 0xc8, 1][..]),
        (
            "u16",
            16,
            &[0x66, 0xc1, 0xc0, 1][..],
            &[0x66, 0xc1, 0xc8, 1][..],
        ),
        ("u32", 32, &[0xc1, 0xc0, 1][..], &[0xc1, 0xc8, 1][..]),
        (
            "i64",
            64,
            &[0x48, 0xc1, 0xc0, 1][..],
            &[0x48, 0xc1, 0xc8, 1][..],
        ),
    ] {
        let checked_count = [0x48, 0x83, 0xf9, width - 1];
        for (direction, opcode) in [("left", left), ("right", right)] {
            let good = emit(&format!(
                "to_integer(bits_rotate_{direction}(to_{kind}(x),1))"
            ));
            assert!(has(text(&good), opcode), "{kind} {direction}");
            assert!(!has(text(&good), &checked_count), "{kind} {direction}");
            for forbidden in [i32::from(width), -1, 256] {
                let invalid = emit(&format!(
                    "to_integer(bits_rotate_{direction}(to_{kind}(x),{forbidden}))"
                ));
                assert!(has(text(&invalid), &checked_count), "{kind} {direction}");
            }
        }
        let zero = emit(&format!("to_integer(bits_rotate_left(to_{kind}(x),0))"));
        assert!(!has(text(&zero), &checked_count));
    }
}

#[test]
fn complement_keeps_canonical_extension_in_the_operation_itself() {
    for (kind, complement, source_normalization) in [
        ("i8", &[0x48, 0xf7, 0xd0][..], &[0x48, 0x0f, 0xbe, 0xc0][..]),
        ("u8", &[0xf6, 0xd0][..], &[0x0f, 0xb6, 0xc0][..]),
        (
            "i16",
            &[0x48, 0xf7, 0xd0][..],
            &[0x48, 0x0f, 0xbf, 0xc0][..],
        ),
        ("u16", &[0x66, 0xf7, 0xd0][..], &[0x0f, 0xb7, 0xc0][..]),
        ("i32", &[0x48, 0xf7, 0xd0][..], &[0x48, 0x63, 0xc0][..]),
        ("u32", &[0xf7, 0xd0][..], &[0x89, 0xc0][..]),
    ] {
        let kernel = emit(&format!("to_integer(~to_{kind}(x))"));
        let machine = text(&kernel);
        assert!(has(machine, complement), "{kind}");
        assert_eq!(
            machine
                .windows(source_normalization.len())
                .filter(|bytes| *bytes == source_normalization)
                .count(),
            1,
            "only the initial source cast should normalize {kind}"
        );
    }
}
