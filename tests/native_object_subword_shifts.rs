use scarp::native_object::emit_elf64_bounded_integer_function;

fn machine(kind: &str, op: &str) -> Vec<u8> {
    let source = format!(
        "pure funcra f(x:integer,n:integer)->integer{{return to_integer(to_{kind}(x) {op} n);}}"
    );
    let kernel = emit_elf64_bounded_integer_function(&source, 100).unwrap();
    let object = &kernel.object;
    let word =
        |at| usize::try_from(u64::from_le_bytes(object[at..at + 8].try_into().unwrap())).unwrap();
    let section = word(40) + 64;
    let start = word(section + 24);
    object[start..start + word(section + 32)].to_vec()
}

fn contains(machine: &[u8], instruction: &[u8]) -> bool {
    machine.windows(instruction.len()).any(|w| w == instruction)
}

#[test]
fn unsigned_dynamic_shifts_use_the_exact_lane_after_the_source_count_guard() {
    for (kind, max, encoding) in [
        ("u8", 7, &[0xd2][..]),
        ("u16", 15, &[0x66, 0xd3][..]),
        ("u32", 31, &[0xd3][..]),
        ("u64", 63, &[0x48, 0xd3][..]),
    ] {
        for (op, subopcode) in [("<<", 0xe0), (">>", 0xe8), (">>>", 0xe8)] {
            let machine = machine(kind, op);
            assert!(contains(&machine, &[0x48, 0x83, 0xf9, max]));
            assert!(contains(&machine, &[encoding, &[subopcode]].concat()));
            if kind != "u64" {
                assert!(!contains(&machine, &[0x48, 0xd3, subopcode]));
            }
        }
    }
}

#[test]
fn signed_right_modes_use_the_appropriate_sign_representation() {
    for (kind, max, logical) in [
        ("i8", 7, &[0xd2, 0xe8, 0x48, 0x0f, 0xbe, 0xc0][..]),
        ("i16", 15, &[0x66, 0xd3, 0xe8, 0x48, 0x0f, 0xbf, 0xc0][..]),
        ("i32", 31, &[0xd3, 0xe8, 0x48, 0x63, 0xc0][..]),
    ] {
        let signed = machine(kind, ">>");
        let unsigned = machine(kind, ">>>");
        assert!(contains(&signed, &[0x48, 0x83, 0xf9, max]));
        assert!(contains(&unsigned, &[0x48, 0x83, 0xf9, max]));
        assert!(contains(&signed, &[0x48, 0xd3, 0xf8]));
        assert!(contains(&unsigned, logical));
    }
}
