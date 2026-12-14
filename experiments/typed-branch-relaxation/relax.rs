//! Opt-in Linux x86-64 rel32 -> rel8 relaxation of typed emission fixups.
//!
//! No instruction discovery, operand guessing, arbitrary byte scanning, or
//! ELF rewriting. Producers register the location and semantic target of each
//! relative control transfer while emitting it. All relative transfers in the
//! eligible native function-body path must be registered.
//!
//! Monotonic greatest-feasible-set proof:
//! Start with *every* jmp/jcc short. A branch's rel8 displacement in this
//! hypothetical layout has the smallest absolute magnitude possible while
//! that branch itself stays short: expanding any OTHER control transfer in
//! its source/target interval only increases its distance. Thus if it is out
//! of range now, it is out of range in every feasible subset of the remaining
//! short candidates. Expanding all invalid candidates and repeating removes
//! only impossible choices. Termination takes at most N+1 rounds because a
//! candidate only changes from short to near, never the reverse. At the fixed
//! point, every surviving short edge fits, and the rejected edges cannot
//! belong to another feasible short set. The resulting set is greatest, not
//! just inclusion-maximal. The proof assumes fixed-size non-branch bytes,
//! stable instruction order, no alignment and no unregistered PC-relative
//! references; the caller enforces those constraints at the selected path.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Jump,
    Conditional(u8), // full near opcode byte: 0x80..=0x8f
    Call,
}

impl Kind {
    fn original_len(self) -> usize {
        match self { Self::Conditional(_) => 6, Self::Jump | Self::Call => 5 }
    }
    fn short_len(self) -> usize { 2 }
    fn can_shorten(self) -> bool { self != Self::Call }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Error {
    InvalidFixup,
    Unresolved,
    Overflow,
    Allocation,
}

type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, Copy)]
struct Fixup {
    at: usize, // first byte of original rel32 displacement
    kind: Kind,
    target: Option<usize>, // old-coordinate logical instruction boundary
}

impl Fixup {
    fn start(self) -> Result<usize> {
        self.at.checked_sub(self.kind.original_len() - 4).ok_or(Error::InvalidFixup)
    }
    fn end(self) -> Result<usize> { self.at.checked_add(4).ok_or(Error::Overflow) }
}

/// Recorded in emission order; positions remain old coordinates until finalization.
#[derive(Debug, Default)]
pub(super) struct Fixups { entries: Vec<Fixup> }

/// Emitted body and relocation map for old instruction boundaries.
#[derive(Debug)]
pub(super) struct Relaxed {
    pub(super) bytes: Vec<u8>,
    pub(super) shortened: usize,
    pub(super) iterations: usize,
    removed_after_old_end: Vec<(usize, usize)>,
}

impl Relaxed {
    pub(super) fn translate(&self, old: usize) -> Result<usize> {
        translate(&self.removed_after_old_end, old)
    }
}

impl Fixups {
    pub(super) fn register(&mut self, at: usize, kind: Kind) -> Result<()> {
        if matches!(kind, Kind::Conditional(op) if !(0x80..=0x8f).contains(&op)) {
            return Err(Error::InvalidFixup);
        }
        if self.entries.last().map_or(false, |prior| prior.at >= at) {
            return Err(Error::InvalidFixup);
        }
        let _ = at.checked_sub(kind.original_len() - 4).ok_or(Error::InvalidFixup)?;
        self.entries.try_reserve(1).map_err(|_| Error::Allocation)?;
        self.entries.push(Fixup { at, kind, target: None });
        Ok(())
    }

    pub(super) fn resolve(&mut self, at: usize, target: usize) -> Result<()> {
        let index = self.entries.binary_search_by_key(&at, |entry| entry.at)
            .map_err(|_| Error::InvalidFixup)?;
        let entry = &mut self.entries[index];
        if entry.target.is_some() { return Err(Error::InvalidFixup); }
        entry.target = Some(target);
        Ok(())
    }

    fn validate(&self, bytes: &[u8]) -> Result<()> {
        let mut previous_end = 0;
        for (i, entry) in self.entries.iter().enumerate() {
            let start = entry.start()?;
            let end = entry.end()?;
            let target = entry.target.ok_or(Error::Unresolved)?;
            if end > bytes.len() || target > bytes.len() || (i > 0 && start < previous_end) {
                return Err(Error::InvalidFixup);
            }
            let prefix = match entry.kind {
                Kind::Jump => &[0xe9][..],
                Kind::Conditional(op) => {
                    if !(0x80..=0x8f).contains(&op) { return Err(Error::InvalidFixup); }
                    if bytes.get(start..start + 2) != Some(&[0x0f, op][..]) {
                        return Err(Error::InvalidFixup);
                    }
                    &[0x0f][..] // already validated both bytes
                }
                Kind::Call => &[0xe8][..],
            };
            if !matches!(entry.kind, Kind::Conditional(_))
                && bytes.get(start..start + prefix.len()) != Some(prefix) {
                return Err(Error::InvalidFixup);
            }
            // An old rel32 operand must already point to the logical target.
            let displacement = bytes.get(entry.at..end).ok_or(Error::InvalidFixup)?;
            let original = i32::from_le_bytes(displacement.try_into().map_err(|_| Error::InvalidFixup)?);
            let expected = signed_delta(target, end)?;
            if i64::from(original) != expected { return Err(Error::InvalidFixup); }
            previous_end = end;
        }
        // Every target must be an instruction boundary, not a byte inside a
        // variable-width transfer. This also catches corrupt metadata.
        for entry in &self.entries {
            let target = entry.target.ok_or(Error::Unresolved)?;
            let i = self.entries.partition_point(|other| other.start().unwrap_or(usize::MAX) <= target);
            if i > 0 {
                let previous = self.entries[i - 1];
                if target > previous.start()? && target < previous.end()? {
                    return Err(Error::InvalidFixup);
                }
            }
        }
        Ok(())
    }

    /// Builds a full new stream; the input is never mutated. Calls stay rel32.
    pub(super) fn relax(&self, bytes: &[u8]) -> Result<Relaxed> {
        self.validate(bytes)?;
        let mut short = Vec::new();
        short.try_reserve_exact(self.entries.len()).map_err(|_| Error::Allocation)?;
        short.extend(self.entries.iter().map(|entry| entry.kind.can_shorten()));
        let mut iterations = 0;
        let ends = loop {
            iterations += 1;
            let ends = shortened_ends(&self.entries, &short)?;
            let mut changed = false;
            for (i, entry) in self.entries.iter().enumerate() {
                if !short[i] { continue; }
                let end = translate(&ends, entry.end()?)?;
                let target = translate(&ends, entry.target.ok_or(Error::Unresolved)?)?;
                let disp = signed_delta(target, end)?;
                if !(-128..=127).contains(&disp) {
                    short[i] = false;
                    changed = true;
                }
            }
            if !changed { break ends; }
        };
        let removed = ends.last().map_or(0, |item| item.1);
        let new_len = bytes.len().checked_sub(removed).ok_or(Error::Overflow)?;
        let mut output = Vec::new();
        output.try_reserve_exact(new_len).map_err(|_| Error::Allocation)?;
        let mut cursor = 0;
        for (i, entry) in self.entries.iter().enumerate() {
            let start = entry.start()?;
            let end = entry.end()?;
            output.extend_from_slice(bytes.get(cursor..start).ok_or(Error::InvalidFixup)?);
            let new_target = translate(&ends, entry.target.ok_or(Error::Unresolved)?)?;
            let new_end = translate(&ends, end)?;
            let displacement = signed_delta(new_target, new_end)?;
            if short[i] {
                let short_value = i8::try_from(displacement).map_err(|_| Error::Overflow)?;
                match entry.kind {
                    Kind::Jump => output.extend_from_slice(&[0xeb, short_value as u8]),
                    Kind::Conditional(op) => output.extend_from_slice(&[0x70 | (op & 15), short_value as u8]),
                    Kind::Call => return Err(Error::InvalidFixup),
                }
            } else {
                match entry.kind {
                    Kind::Jump => output.push(0xe9),
                    Kind::Conditional(op) => output.extend_from_slice(&[0x0f, op]),
                    Kind::Call => output.push(0xe8),
                }
                let rel32 = i32::try_from(displacement).map_err(|_| Error::Overflow)?;
                output.extend_from_slice(&rel32.to_le_bytes());
            }
            cursor = end;
        }
        output.extend_from_slice(bytes.get(cursor..).ok_or(Error::InvalidFixup)?);
        if output.len() != new_len { return Err(Error::InvalidFixup); }
        Ok(Relaxed {
            bytes: output,
            shortened: short.iter().filter(|&&s| s).count(),
            iterations,
            removed_after_old_end: ends,
        })
    }
}

fn shortened_ends(entries: &[Fixup], short: &[bool]) -> Result<Vec<(usize, usize)>> {
    let mut result = Vec::new();
    result.try_reserve(entries.len()).map_err(|_| Error::Allocation)?;
    let mut removed = 0usize;
    for (entry, &enabled) in entries.iter().zip(short) {
        if enabled {
            removed = removed.checked_add(entry.kind.original_len() - entry.kind.short_len())
                .ok_or(Error::Overflow)?;
            result.push((entry.end()?, removed));
        }
    }
    Ok(result)
}

fn translate(ends: &[(usize, usize)], old: usize) -> Result<usize> {
    let count = ends.partition_point(|(end, _)| *end <= old);
    let removed = if count == 0 { 0 } else { ends[count - 1].1 };
    old.checked_sub(removed).ok_or(Error::Overflow)
}

fn signed_delta(target: usize, end: usize) -> Result<i64> {
    let target = i64::try_from(target).map_err(|_| Error::Overflow)?;
    let end = i64::try_from(end).map_err(|_| Error::Overflow)?;
    target.checked_sub(end).ok_or(Error::Overflow)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn emit(kind: Kind, forward: bool, displacement: i64) -> (Vec<u8>, Fixups, usize) {
        // NOPs are fixed-size single-byte filler. The near encoding is patched
        // to its actual old-coordinate target before the optimization runs.
        let n = if forward { displacement as usize } else { (-displacement - 2) as usize };
        let mut bytes = Vec::new();
        if !forward { bytes.resize(n, 0x90); }
        let start = bytes.len();
        let op: &[u8] = match kind {
            Kind::Jump => &[0xe9],
            Kind::Conditional(_) => &[0x0f, 0x84],
            Kind::Call => &[0xe8],
        };
        bytes.extend_from_slice(op);
        let at = bytes.len();
        bytes.extend_from_slice(&[0; 4]);
        if forward { bytes.resize(bytes.len() + n, 0x90); }
        let target = if forward { bytes.len() } else { 0 };
        let old_delta = signed_delta(target, at + 4).unwrap() as i32;
        bytes[at..at + 4].copy_from_slice(&old_delta.to_le_bytes());
        let mut f = Fixups::default();
        f.register(at, kind).unwrap();
        f.resolve(at, target).unwrap();
        (bytes, f, start)
    }

    #[test]
    fn exact_rel8_edges_both_directions_both_jump_kinds() {
        for &kind in &[Kind::Jump, Kind::Conditional(0x84)] {
            for &disp in &[-129, -128, -127, 126, 127, 128] {
                let forward = disp > 0;
                let (bytes, fixups, start) = emit(kind, forward, disp);
                let relaxed = fixups.relax(&bytes).unwrap();
                let short = (-128..=127).contains(&disp);
                assert_eq!(relaxed.shortened, usize::from(short), "{kind:?} {disp}");
                let mapped_start = relaxed.translate(start).unwrap();
                if short {
                    assert_eq!(relaxed.bytes[mapped_start + 1], (disp as i8) as u8);
                    assert_eq!(relaxed.bytes[mapped_start], match kind {
                        Kind::Jump => 0xeb, _ => 0x74,
                    });
                } else {
                    assert_eq!(&relaxed.bytes[mapped_start..mapped_start + kind.original_len()],
                        &bytes[start..start + kind.original_len()]);
                }
            }
        }
    }

    #[test]
    fn call_target_is_updated_after_earlier_jump_shrinks() {
        // jmp over a short block, then call backward across the compacted jmp.
        let mut bytes = vec![0xe9, 0, 0, 0, 0, 0x90, 0x90, 0xe8, 0, 0, 0, 0, 0xc3];
        bytes[1..5].copy_from_slice(&(2i32).to_le_bytes()); // target 7
        bytes[8..12].copy_from_slice(&(-12i32).to_le_bytes()); // target 0
        let mut f = Fixups::default();
        f.register(1, Kind::Jump).unwrap(); f.resolve(1, 7).unwrap();
        f.register(8, Kind::Call).unwrap(); f.resolve(8, 0).unwrap();
        let r = f.relax(&bytes).unwrap();
        assert_eq!(r.shortened, 1);
        assert_eq!(&r.bytes[..4], &[0xeb, 2, 0x90, 0x90]);
        assert_eq!(r.bytes[4], 0xe8);
        assert_eq!(i32::from_le_bytes(r.bytes[5..9].try_into().unwrap()), -9);
    }

    #[test]
    fn rejects_unresolved_and_into_instruction_middle() {
        let (bytes, mut f, _) = emit(Kind::Jump, true, 3);
        assert!(f.resolve(1, 3).is_err()); // one target only
        assert!(f.relax(&bytes).is_ok());
        let mut bad = Fixups::default();
        bad.register(1, Kind::Jump).unwrap();
        bad.resolve(1, 2).unwrap();
        assert_eq!(bad.relax(&bytes).unwrap_err(), Error::InvalidFixup);
        let mut missing = Fixups::default();
        missing.register(1, Kind::Jump).unwrap();
        assert_eq!(missing.relax(&bytes).unwrap_err(), Error::Unresolved);
    }

    #[test]
    fn mutual_enabling_two_forward_jumps() {
        // First forward branch spans the second; both fit only if both shrink.
        // 5-byte near-1 / 5-byte near-2 -> first short span 127, but keeping
        // second near would make it 130 and reject it in a near-first scan.
        let mut bytes = vec![0xe9, 0, 0, 0, 0];
        bytes.extend_from_slice(&[0x90; 20]);
        let j2 = bytes.len();
        bytes.extend_from_slice(&[0xe9, 0, 0, 0, 0]);
        bytes.extend_from_slice(&[0x90; 105]);
        let end = bytes.len();
        let d1 = (end - 5) as i32;
        bytes[1..5].copy_from_slice(&d1.to_le_bytes());
        let d2 = (end - j2 - 5) as i32;
        bytes[j2 + 1..j2 + 5].copy_from_slice(&d2.to_le_bytes());
        let mut f = Fixups::default();
        f.register(1, Kind::Jump).unwrap(); f.resolve(1, end).unwrap();
        f.register(j2 + 1, Kind::Jump).unwrap(); f.resolve(j2 + 1, end).unwrap();
        let r = f.relax(&bytes).unwrap();
        assert_eq!(r.shortened, 2);
        assert_eq!(r.bytes.len(), end - 6);
        assert_eq!(r.bytes[1], 127); // j2 shrink saved 3 bytes
    }

    #[test]
    fn exhaustive_small_feasible_subsets_match_greatest_set() {
        // Deterministic 96 x seven-jump cases. Feasibility is enumerated
        // independently from the fixed-point search (128 subsets per case).
        let mut seed = 0x734b_1295_5ca1_d079u64;
        fn next(seed: &mut u64) -> u64 {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            *seed
        }
        for case in 0..96 {
            let mut bytes = Vec::new();
            let mut at = Vec::new();
            let mut starts = vec![0usize];
            let mut kinds = Vec::new();
            for _ in 0..7 {
                bytes.resize(bytes.len() + (next(&mut seed) % 37) as usize, 0x90);
                let start = bytes.len();
                let kind = if next(&mut seed) & 1 == 0 {
                    Kind::Jump
                } else { Kind::Conditional(0x84) };
                match kind {
                    Kind::Jump => bytes.push(0xe9),
                    Kind::Conditional(_) => bytes.extend_from_slice(&[0x0f, 0x84]),
                    Kind::Call => unreachable!(),
                }
                let displacement_at = bytes.len();
                bytes.extend_from_slice(&[0; 4]);
                starts.push(start);
                at.push(displacement_at);
                kinds.push(kind);
            }
            bytes.resize(bytes.len() + 13, 0x90);
            starts.push(bytes.len());
            let mut f = Fixups::default();
            for i in 0..7 {
                let target = starts[(next(&mut seed) as usize) % starts.len()];
                let d = signed_delta(target, at[i] + 4).unwrap() as i32;
                bytes[at[i]..at[i] + 4].copy_from_slice(&d.to_le_bytes());
                f.register(at[i], kinds[i]).unwrap();
                f.resolve(at[i], target).unwrap();
            }
            let result = f.relax(&bytes).unwrap();
            let mut optimum_union = 0u32;
            for mask in 0..(1u32 << 7) {
                let selected = (0..7).map(|i| mask & (1 << i) != 0).collect::<Vec<_>>();
                let ends = shortened_ends(&f.entries, &selected).unwrap();
                let feasible = f.entries.iter().enumerate().all(|(i, entry)| {
                    if !selected[i] { return true; }
                    let end = translate(&ends, entry.end().unwrap()).unwrap();
                    let target = translate(&ends, entry.target.unwrap()).unwrap();
                    (-128..=127).contains(&signed_delta(target, end).unwrap())
                });
                if feasible { optimum_union |= mask; }
            }
            let mut actual = 0u32;
            for (i, entry) in f.entries.iter().enumerate() {
                let new_start = result.translate(entry.start().unwrap()).unwrap();
                let short_opcode = match entry.kind {
                    Kind::Jump => 0xeb,
                    Kind::Conditional(_) => 0x74,
                    Kind::Call => unreachable!(),
                };
                if result.bytes[new_start] == short_opcode { actual |= 1 << i; }
            }
            assert_eq!(actual, optimum_union, "exhaustive case {case}");
        }
    }

    #[test]
    fn expanding_an_invalid_branch_triggers_a_real_second_round_cascade() {
        let mut bytes = vec![0xe9, 0, 0, 0, 0];
        bytes.extend_from_slice(&[0x90; 20]);
        let j2 = bytes.len();
        bytes.extend_from_slice(&[0xe9, 0, 0, 0, 0]);
        bytes.extend_from_slice(&[0x90; 105]);
        let j1_target = bytes.len();
        bytes.extend_from_slice(&[0x90; 200]);
        let j2_target = bytes.len();
        let d1 = (j1_target - 5) as i32;
        bytes[1..5].copy_from_slice(&d1.to_le_bytes());
        let d2 = (j2_target - j2 - 5) as i32;
        bytes[j2 + 1..j2 + 5].copy_from_slice(&d2.to_le_bytes());
        let mut f = Fixups::default();
        f.register(1, Kind::Jump).unwrap(); f.resolve(1, j1_target).unwrap();
        f.register(j2 + 1, Kind::Jump).unwrap(); f.resolve(j2 + 1, j2_target).unwrap();
        let result = f.relax(&bytes).unwrap();
        assert_eq!(result.shortened, 0);
        assert!(result.iterations >= 3);
        assert_eq!(result.bytes, bytes);
    }

    #[test]
    fn all_sixteen_near_conditional_opcode_values_map_to_rel8() {
        for near_opcode in 0x80..=0x8f {
            let mut bytes = vec![0x0f, near_opcode, 0, 0, 0, 0, 0xc3];
            // The six-byte near jcc originally targets the RET at old 6.
            let mut fixups = Fixups::default();
            fixups.register(2, Kind::Conditional(near_opcode)).unwrap();
            fixups.resolve(2, 6).unwrap();
            let compact = fixups.relax(&bytes).unwrap();
            assert_eq!(&compact.bytes[..3], &[0x70 | (near_opcode & 0x0f), 0, 0xc3]);
            assert_eq!(compact.shortened, 1);
            // Verify the original operand is actually unchanged by `relax`.
            assert_eq!(&bytes[2..6], &[0, 0, 0, 0]);
            bytes[2] = 1;
            assert_eq!(fixups.relax(&bytes).unwrap_err(), Error::InvalidFixup);
        }
    }

    #[test]
    fn fixed_short_branch_and_empty_input_are_byte_identical() {
        let existing_short = [0xeb, 0x02, 0x90, 0x90, 0xc3];
        let empty = Fixups::default().relax(&existing_short).unwrap();
        assert_eq!(empty.bytes, existing_short);
        assert_eq!(empty.shortened, 0);

        // The first `eb 02` remains fixed and lands at the beginning of the
        // recorded branch after the latter changes from near to short.
        let mut bytes = vec![0xeb, 0x02, 0x90, 0x90, 0xe9, 0, 0, 0, 0, 0xc3];
        let target = 9usize;
        bytes[5..9].copy_from_slice(&(0i32).to_le_bytes());
        let mut f = Fixups::default();
        f.register(5, Kind::Jump).unwrap();
        f.resolve(5, target).unwrap();
        let shortened = f.relax(&bytes).unwrap();
        assert_eq!(&shortened.bytes[..4], &[0xeb, 0x02, 0x90, 0x90]);
        assert_eq!(&shortened.bytes[4..7], &[0xeb, 0x00, 0xc3]);
        assert_eq!(shortened.translate(target).unwrap(), 6);
    }

    #[test]
    fn target_middle_and_duplicate_fixup_are_rejected() {
        let bytes = vec![0xe9, 0, 0, 0, 0, 0xc3];
        let mut f = Fixups::default();
        f.register(1, Kind::Jump).unwrap();
        assert_eq!(f.register(1, Kind::Jump), Err(Error::InvalidFixup));
        f.resolve(1, 5).unwrap();
        let ok = f.relax(&bytes).unwrap();
        assert_eq!(ok.bytes, vec![0xeb, 0, 0xc3]);
        let mut bad = Fixups::default();
        bad.register(1, Kind::Jump).unwrap();
        bad.resolve(1, 3).unwrap();
        // Neither an instruction boundary nor the old encoded target.
        assert_eq!(bad.relax(&bytes).unwrap_err(), Error::InvalidFixup);
    }

    #[test]
    fn rejection_of_broken_operand_and_non_cc_condition() {
        let (mut bytes, f, _) = emit(Kind::Jump, true, 9);
        bytes[1] ^= 0x01;
        assert_eq!(f.relax(&bytes).unwrap_err(), Error::InvalidFixup);
        let mut f = Fixups::default();
        assert_eq!(f.register(2, Kind::Conditional(0xe8)), Err(Error::InvalidFixup));
    }

}
