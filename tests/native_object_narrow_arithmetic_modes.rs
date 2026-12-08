use scarp::native_object::emit_elf64_bounded_integer_function;

fn machine(kind: &str, operation: &str) -> Vec<u8> {
    let result = if operation.starts_with("overflowing") {
        "bind r=selected; return to_integer(r[0])*2+(if r[1]{1}else{0});"
    } else {
        "return to_integer(selected);"
    };
    let source = format!(
        "pure funcra f(x:integer,y:integer)->integer{{bind selected={operation}(to_{kind}(x),to_{kind}(y));{result}}}"
    );
    let kernel = emit_elf64_bounded_integer_function(&source, 100).unwrap();
    let object = &kernel.object;
    let word =
        |at| usize::try_from(u64::from_le_bytes(object[at..at + 8].try_into().unwrap())).unwrap();
    let section = word(40) + 64;
    let start = word(section + 24);
    object[start..start + word(section + 32)].to_vec()
}

fn contains(machine: &[u8], sequence: &[u8]) -> bool {
    machine.windows(sequence.len()).any(|w| w == sequence)
}

#[test]
fn subword_add_sub_produce_flags_at_the_source_width() {
    for (kind, add, sub, condition, mov) in [
        ("i8", &[0x00, 0xc8][..], &[0x28, 0xc8][..], 0x90, 0x40),
        ("u8", &[0x00, 0xc8][..], &[0x28, 0xc8][..], 0x92, 0x42),
        (
            "i16",
            &[0x66, 0x01, 0xc8][..],
            &[0x66, 0x29, 0xc8][..],
            0x90,
            0x40,
        ),
        (
            "u16",
            &[0x66, 0x01, 0xc8][..],
            &[0x66, 0x29, 0xc8][..],
            0x92,
            0x42,
        ),
        ("i32", &[0x01, 0xc8][..], &[0x29, 0xc8][..], 0x90, 0x40),
        ("u32", &[0x01, 0xc8][..], &[0x29, 0xc8][..], 0x92, 0x42),
    ] {
        for (operation, instruction) in [("add", add), ("sub", sub)] {
            let overflowing = machine(kind, &format!("overflowing_{operation}"));
            assert!(contains(&overflowing, instruction), "{kind} {operation}");
            assert!(contains(&overflowing, &[0x0f, condition, 0xc2]));
            assert!(!contains(&overflowing, &[0x48, 0x39, 0xd0]));
            let saturating = machine(kind, &format!("saturating_{operation}"));
            assert!(contains(&saturating, instruction));
            assert!(contains(&saturating, &[0x49, 0x0f, mov, 0xc0]));
            assert!(!contains(
                &saturating,
                &[0x85, 0xd2, 0x49, 0x0f, 0x45, 0xc0]
            ));
        }
    }
}

#[test]
fn exact_width_operations_leave_unoptimized_controls_in_place() {
    assert!(contains(
        &machine("i16", "wrapping_add"),
        &[0x48, 0x01, 0xc8]
    ));
    assert!(contains(
        &machine("i64", "saturating_add"),
        &[0x85, 0xd2, 0x49, 0x0f, 0x45, 0xc0]
    ));
    assert!(contains(
        &machine("u16", "overflowing_mul"),
        &[0x48, 0x39, 0xd0]
    ));
}
