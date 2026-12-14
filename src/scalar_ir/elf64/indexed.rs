//! Select a verified aggregate lane without a data-dependent branch chain.
use super::{failure, slot_offset, Code, Diagnostic, TemporaryHome};

const SLOT_BYTES: i32 = 8;
const MAX_LANES: usize = super::super::aggregates::MAX_AGGREGATE_LANES;

#[derive(Debug, PartialEq, Eq)]
enum Dispatch {
    Linear,
    Contiguous([u8; 4]),
    Table,
}

fn stack_offset(home: TemporaryHome) -> Result<i32, Diagnostic> {
    Ok(i32::from_le_bytes(slot_offset(home.stack_slot()?)?))
}

fn plan(homes: &[TemporaryHome]) -> Result<Dispatch, Diagnostic> {
    let (first, tail) = homes.split_first().ok_or_else(failure)?;
    if tail.is_empty() || homes.contains(&TemporaryHome::R11) {
        return Ok(Dispatch::Linear);
    }
    let base = stack_offset(*first)?;
    let mut contiguous = true;
    let mut table = true;
    let mut linear_bytes = 0;
    for (lane, &home) in homes.iter().enumerate() {
        let offset = stack_offset(home)?;
        contiguous &= base.checked_add(lane as i32 * SLOT_BYTES) == Some(offset);
        table &= u16::try_from(offset).is_ok();
        // Compact RSP MOV plus CMP/CMOVE for every lane except the first.
        linear_bytes += match offset {
            0 => 4,
            1..=127 => 5,
            _ => 8,
        } + if lane == 0 { 0 } else { 8 };
    }
    if contiguous {
        Ok(Dispatch::Contiguous(base.to_le_bytes()))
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
            Dispatch::Contiguous(base) => {
                // mov rax, [rsp + rcx*8 + disp32]
                self.push(&[0x48, 0x8b, 0x84, 0xcc])?;
                self.push(&base)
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
                    u8::try_from(bytes).map_err(|_| failure())?,
                ])?;
                self.push(&offsets[..bytes])
            }
            Dispatch::Linear => {
                self.load_temporary(homes[0], 0)?;
                for (position, &home) in homes.iter().enumerate().skip(1) {
                    self.load_temporary(home, 2)?;
                    self.push(&[0x48, 0x83, 0xf9, position as u8])?;
                    self.push(&[0x48, 0x0f, 0x44, 0xc2])?;
                }
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use TemporaryHome::{Stack, R11};

    #[test]
    fn selects_dense_scattered_and_unsupported_homes() {
        assert_eq!(plan(&[Stack(0)]).unwrap(), Dispatch::Linear);
        assert_eq!(plan(&[Stack(1), Stack(0)]).unwrap(), Dispatch::Linear);
        assert_eq!(
            plan(&[Stack(12), Stack(13), Stack(14)]).unwrap(),
            Dispatch::Contiguous(96i32.to_le_bytes())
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
    fn table_address_and_branch_skip_are_exact_at_maximum_width() {
        let homes: Vec<_> = (0..MAX_LANES).rev().map(|i| Stack(511 + i)).collect();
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
