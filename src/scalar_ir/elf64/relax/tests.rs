//! Exact displacement boundaries are private to the x86-64 byte emitter.

use super::{compact, Kind, Site};

fn emit(bytes: &mut Vec<u8>, sites: &mut Vec<Site>, kind: Kind) -> usize {
    sites.push(Site {
        start: bytes.len(),
        kind,
    });
    match kind {
        Kind::Call => bytes.push(0xe8),
        Kind::Jump => bytes.push(0xe9),
        Kind::Conditional(opcode) => bytes.extend([0x0f, opcode]),
    }
    bytes.extend([0; 4]);
    bytes.len()
}

fn patch(bytes: &mut [u8], end: usize, target: usize) {
    let displacement = (target as i32 - end as i32).to_le_bytes();
    bytes[end - 4..end].copy_from_slice(&displacement);
}

#[test]
fn forward_conditional_short_boundary_uses_signed_eight_bits() {
    let mut bytes = vec![];
    let mut sites = vec![];
    let end = emit(&mut bytes, &mut sites, Kind::Conditional(0x84));
    bytes.resize(end + 127, 0x90);
    let mut marker = bytes.len();
    patch(&mut bytes, end, marker);
    compact(&mut bytes, &sites, &mut marker).unwrap();
    assert_eq!(&bytes[..2], &[0x74, 127]);
    assert_eq!(marker, 129);
}

#[test]
fn forward_unconditional_branch_at_128_remains_near() {
    let mut bytes = vec![];
    let mut sites = vec![];
    let end = emit(&mut bytes, &mut sites, Kind::Jump);
    bytes.resize(end + 128, 0x90);
    let mut marker = bytes.len();
    patch(&mut bytes, end, marker);
    let original = bytes.clone();
    compact(&mut bytes, &sites, &mut marker).unwrap();
    assert_eq!(bytes, original);
    assert_eq!(marker, 133);
}

#[test]
fn backward_branches_use_the_shortened_instruction_end() {
    for (start, expected) in [
        (126, vec![0xeb, 0x80]),
        (127, vec![0xe9, 124, 255, 255, 255]),
    ] {
        let mut bytes = vec![0x90; start];
        let mut sites = vec![];
        let end = emit(&mut bytes, &mut sites, Kind::Jump);
        let mut marker = 0;
        patch(&mut bytes, end, 0);
        compact(&mut bytes, &sites, &mut marker).unwrap();
        assert_eq!(&bytes[start..], expected);
        assert_eq!(marker, 0);
    }
}

#[test]
fn conditional_self_target_survives_its_own_shrink() {
    let mut bytes = vec![0x90; 7];
    let mut sites = vec![];
    let end = emit(&mut bytes, &mut sites, Kind::Conditional(0x85));
    let mut marker = end;
    patch(&mut bytes, end, 7);
    compact(&mut bytes, &sites, &mut marker).unwrap();
    assert_eq!(&bytes[7..], &[0x75, 0xfe]);
    assert_eq!(marker, 9);
}

#[test]
fn forward_call_is_retained_and_remapped_across_a_shortened_jump() {
    let mut bytes = vec![];
    let mut sites = vec![];
    let call = emit(&mut bytes, &mut sites, Kind::Call);
    let jump = emit(&mut bytes, &mut sites, Kind::Jump);
    bytes.extend([0x90; 3]);
    let mut marker = bytes.len();
    patch(&mut bytes, call, marker);
    patch(&mut bytes, jump, marker);
    compact(&mut bytes, &sites, &mut marker).unwrap();
    assert_eq!(&bytes[..7], &[0xe8, 5, 0, 0, 0, 0xeb, 3]);
    assert_eq!(marker, 10);
}

#[test]
fn second_sweep_reaches_a_forward_edge_crossing_a_new_short_branch() {
    let mut bytes = vec![];
    let mut sites = vec![];
    let outer = emit(&mut bytes, &mut sites, Kind::Jump);
    let inner = emit(&mut bytes, &mut sites, Kind::Conditional(0x84));
    bytes.extend([0x90; 124]);
    let mut marker = bytes.len();
    patch(&mut bytes, outer, marker);
    patch(&mut bytes, inner, marker);
    compact(&mut bytes, &sites, &mut marker).unwrap();
    assert_eq!(&bytes[..4], &[0xeb, 126, 0x74, 124]);
    assert_eq!(marker, 128);
}

#[test]
fn an_interior_target_does_not_get_translated_into_an_opcode_or_displacement() {
    let mut bytes = vec![];
    let mut sites = vec![];
    let end = emit(&mut bytes, &mut sites, Kind::Jump);
    let mut marker = end;
    patch(&mut bytes, end, 2);
    assert!(compact(&mut bytes, &sites, &mut marker).is_err());
}
