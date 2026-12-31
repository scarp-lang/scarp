//! Select a verified aggregate lane without a data-dependent branch chain.
use super::{failure, slot_offset, Code, Diagnostic, TemporaryHome};

const SLOT_BYTES: i32 = 8;
const MAX_LANES: usize = super::super::aggregates::MAX_AGGREGATE_LANES;

#[derive(Debug, PartialEq, Eq)]
enum Dispatch {
    Linear,
    Affine { base: i32, stride: i32 },
    Table,
}

fn stack_offset(home: TemporaryHome) -> Result<i32, Diagnostic> {
    Ok(i32::from_le_bytes(slot_offset(home.stack_slot()?)?))
}

fn plan(homes: &[TemporaryHome]) -> Result<Dispatch, Diagnostic> {
    let (first, tail) = homes.split_first().ok_or_else(failure)?;
    // Indexed stack loads are valid only for all-stack homes. Any allocator
    // promotion (including R8 or R9) must use register-aware lane selection.
    if tail.is_empty()
        || homes
            .iter()
            .any(|home| !matches!(home, TemporaryHome::Stack(_)))
    {
        return Ok(Dispatch::Linear);
    }
    let base = stack_offset(*first)?;
    // Stack offsets are nonnegative i32 multiples of a slot, so their
    // difference fits i32. Verify the progression without overflow.
    let stride_bytes = stack_offset(tail[0])? - base;
    let stride = stride_bytes / SLOT_BYTES;
    let mut affine = true;
    let mut table = true;
    let mut linear_bytes = 0;
    for (lane, &home) in homes.iter().enumerate() {
        let offset = stack_offset(home)?;
        affine &= stride_bytes
            .checked_mul(lane as i32)
            .and_then(|delta| base.checked_add(delta))
            == Some(offset);
        table &= u16::try_from(offset).is_ok();
        // Compact RSP MOV for lane zero; later lanes use CMP followed by
        // CMOVE directly from the stack (one extra opcode byte).
        linear_bytes += match offset {
            0 => 4,
            1..=127 => 5,
            _ => 8,
        } + if lane == 0 { 0 } else { 5 };
    }
    if affine {
        Ok(Dispatch::Affine { base, stride })
    } else if table && 17 + 2 * homes.len() < linear_bytes {
        Ok(Dispatch::Table)
    } else {
        Ok(Dispatch::Linear)
    }
}

impl Code {
    /// RCX holds the already bounds-checked index. RAX receives the lane;
    /// the table form uses volatile RDX and never modifies RSP or the meter.
    pub(super) fn load_indexed_lane(&mut self, homes: &[TemporaryHome]) -> Result<(), Diagnostic> {
        if homes.len() > MAX_LANES {
            return Err(failure());
        }
        match plan(homes)? {
            Dispatch::Affine { stride: 0, .. } => self.load_temporary(homes[0], 0),
            Dispatch::Affine { base, stride: 1 } => self.indexed_stack_load(base, 1),
            Dispatch::Affine { base, stride } => {
                // rdx = rcx * stride (in slots). Use signed 64-bit IMUL
                // so reversed layouts address slots before the first lane.
                if let Ok(short) = i8::try_from(stride) {
                    self.push(&[0x48, 0x6b, 0xd1, short as u8])?;
                } else {
                    self.push(&[0x48, 0x69, 0xd1])?;
                    self.push(&stride.to_le_bytes())?;
                }
                self.indexed_stack_load(base, 2)
            }
            Dispatch::Table => {
                let mut offsets = [0; MAX_LANES * 2];
                for (pair, &home) in offsets.chunks_exact_mut(2).zip(homes) {
                    let offset = u16::try_from(stack_offset(home)?).map_err(|_| failure())?;
                    pair.copy_from_slice(&offset.to_le_bytes());
                }
                let bytes = homes.len() * 2;
                // lea rdx, [rip + 10]; movzx edx, word [rdx + rcx*2];
                // mov rax, [rsp + rdx]; jmp past the inline offset table.
                // RIP-relative addressing keeps this valid in ELF and PE images.
                self.push(&[
                    0x48,
                    0x8d,
                    0x15,
                    10,
                    0,
                    0,
                    0,
                    0x0f,
                    0xb7,
                    0x14,
                    0x4a,
                    0x48,
                    0x8b,
                    0x04,
                    0x14,
                    0xeb,
                    i8::try_from(bytes).map_err(|_| failure())? as u8,
                ])?;
                self.push(&offsets[..bytes])
            }
            Dispatch::Linear => {
                self.load_temporary(homes[0], 0)?;
                for (position, &home) in homes.iter().enumerate().skip(1) {
                    if self.compact_function {
                        self.push(&[0x48, 0x83, 0xf9, position as u8])?; // cmp rcx, position
                        self.cmove_lane(home)?;
                    } else {
                        self.load_temporary(home, 2)?;
                        self.push(&[0x48, 0x83, 0xf9, position as u8])?;
                        self.push(&[0x48, 0x0f, 0x44, 0xc2])?;
                    }
                }
                Ok(())
            }
        }
    }
    /// CMOVE from a verified lane's home. x86-64 reads a memory operand
    /// regardless of the condition: this is safe because all aggregate
    /// lanes are initialized stack homes and the bounds check precedes
    /// selection. The instruction preserves both RCX and comparison flags.
    fn cmove_lane(&mut self, home: TemporaryHome) -> Result<(), Diagnostic> {
        let register = match home {
            TemporaryHome::Stack(slot) => {
                let offset = i32::from_le_bytes(slot_offset(slot)?);
                if offset == 0 {
                    return self.push(&[0x48, 0x0f, 0x44, 0x04, 0x24]);
                }
                if let Ok(short) = i8::try_from(offset) {
                    return self.push(&[0x48, 0x0f, 0x44, 0x44, 0x24, short as u8]);
                }
                self.push(&[0x48, 0x0f, 0x44, 0x84, 0x24])?;
                return self.push(&offset.to_le_bytes());
            }
            TemporaryHome::R8 => 8,
            TemporaryHome::R9 => 9,
            TemporaryHome::R11 => 11,
        };
        self.push(&[0x49, 0x0f, 0x44, 0xc0 | (register & 7)])
    }

    // MOV RAX, [RSP + index*8 + signed displacement] with a mandatory SIB
    // byte. The only callers supply RCX or RDX (never the no-index code).
    fn indexed_stack_load(&mut self, base: i32, index: u8) -> Result<(), Diagnostic> {
        let sib = 0xc4 | (index << 3);
        if base == 0 {
            return self.push(&[0x48, 0x8b, 0x04, sib]);
        }
        if let Ok(short) = i8::try_from(base) {
            return self.push(&[0x48, 0x8b, 0x44, sib, short as u8]);
        }
        self.push(&[0x48, 0x8b, 0x84, sib])?;
        self.push(&base.to_le_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use TemporaryHome::{Stack, R11, R8, R9};

    #[test]
    fn selects_dense_scattered_and_unsupported_homes() {
        assert_eq!(plan(&[Stack(0)]).unwrap(), Dispatch::Linear);
        assert_eq!(
            plan(&[Stack(1), Stack(0)]).unwrap(),
            Dispatch::Affine {
                base: 8,
                stride: -1
            }
        );
        assert_eq!(
            plan(&[Stack(12), Stack(13), Stack(14)]).unwrap(),
            Dispatch::Affine {
                base: 96,
                stride: 1
            }
        );
        assert_eq!(
            plan(&[Stack(12), Stack(14), Stack(13)]).unwrap(),
            Dispatch::Table
        );
        assert_eq!(
            plan(&[Stack(12), R11, Stack(13)]).unwrap(),
            Dispatch::Linear
        );
        assert_eq!(
            plan(&[Stack(0), Stack(8192), Stack(2)]).unwrap(),
            Dispatch::Linear
        );
        assert!(plan(&[]).is_err());
    }

    #[test]
    fn promoted_lanes_use_register_loads_instead_of_stack_offsets() {
        for register in [R8, R9, R11] {
            assert_eq!(
                plan(&[Stack(12), register, Stack(13)]).unwrap(),
                Dispatch::Linear
            );
        }
        let mut code = Code::new(1, true).unwrap();
        code.load_indexed_lane(&[R9, Stack(0), R8]).unwrap();
        assert!(code.data.starts_with(&[0x4c, 0x89, 0xc8])); // mov rax, r9
        assert!(code
            .data
            .windows(4)
            .any(|bytes| bytes == [0x49, 0x0f, 0x44, 0xc0])); // cmove rax, r8
    }

    #[test]
    fn compact_conditional_loads_encode_full_width_and_all_displacements() {
        for (home, expected) in [
            (R8, &[0x49, 0x0f, 0x44, 0xc0][..]),
            (R9, &[0x49, 0x0f, 0x44, 0xc1][..]),
            (R11, &[0x49, 0x0f, 0x44, 0xc3][..]),
            (Stack(0), &[0x48, 0x0f, 0x44, 0x04, 0x24][..]),
            (Stack(15), &[0x48, 0x0f, 0x44, 0x44, 0x24, 120][..]),
            (Stack(16), &[0x48, 0x0f, 0x44, 0x84, 0x24, 128, 0, 0, 0][..]),
        ] {
            let mut code = Code::new(1, true).unwrap();
            code.cmove_lane(home).unwrap();
            assert_eq!(code.data, expected, "{home:?}");
        }
    }

    #[test]
    fn mixed_register_fallback_is_shorter_and_keeps_rcx_unchanged() {
        let homes = [Stack(0), R11, R8, Stack(16), R9];
        let mut compact = Code::new(1, true).unwrap();
        let mut legacy = Code::new(1, false).unwrap();
        compact.load_indexed_lane(&homes).unwrap();
        legacy.load_indexed_lane(&homes).unwrap();
        assert_eq!(compact.data.len(), 4 + 4 * 4 + 3 * 4 + 9);
        assert!(compact.data.len() < legacy.data.len());

        // Every compare names RCX; conditional moves name RAX as their
        // destination and retain RCX for the following lane.
        let expected = [1, 2, 3, 4];
        let comparisons: Vec<u8> = compact
            .data
            .windows(4)
            .filter(|bytes| bytes[..3] == [0x48, 0x83, 0xf9])
            .map(|bytes| bytes[3])
            .collect();
        assert_eq!(comparisons, expected);
    }

    #[test]
    fn affine_operands_cover_short_large_and_negative_displacements() {
        for (homes, expected) in [
            ([Stack(0), Stack(1)], &[0x48, 0x8b, 0x04, 0xcc][..]),
            ([Stack(15), Stack(16)], &[0x48, 0x8b, 0x44, 0xcc, 120][..]),
            (
                [Stack(16), Stack(17)],
                &[0x48, 0x8b, 0x84, 0xcc, 128, 0, 0, 0][..],
            ),
            (
                [Stack(2), Stack(0)],
                &[0x48, 0x6b, 0xd1, 0xfe, 0x48, 0x8b, 0x44, 0xd4, 16][..],
            ),
            (
                [Stack(0), Stack(128)],
                &[0x48, 0x69, 0xd1, 128, 0, 0, 0, 0x48, 0x8b, 0x04, 0xd4][..],
            ),
        ] {
            let mut code = Code::new(1, true).unwrap();
            code.load_indexed_lane(&homes).unwrap();
            assert_eq!(code.data, expected);
        }
    }

    #[test]
    fn table_address_and_branch_skip_are_exact_at_maximum_width() {
        let homes: Vec<_> = (0..MAX_LANES)
            .map(|i| Stack(511 + (i * 13) % MAX_LANES))
            .collect();
        let mut code = Code::new(1, true).unwrap();
        code.push(&[0x90]).unwrap(); // ensure addressing doesn't assume origin zero
        code.load_indexed_lane(&homes).unwrap();
        assert_eq!(&code.data[1..8], &[0x48, 0x8d, 0x15, 10, 0, 0, 0]);
        let table = 8 + i32::from_le_bytes(code.data[4..8].try_into().unwrap()) as usize;
        assert_eq!(table + usize::from(code.data[table - 1]), code.data.len());
        for (offset, &home) in code.data[table..].chunks_exact(2).zip(&homes) {
            assert_eq!(
                i32::from(u16::from_le_bytes(offset.try_into().unwrap())),
                stack_offset(home).unwrap()
            );
        }
    }
}
