//! Windows PE32+ process envelope for verified position-independent text.
//! The only import is ExitProcess. No linker, CRT or general FFI is needed.

use super::{failure, layout::align_up, put, u16at, u32at, u64at, Diagnostic, MAX_TEXT_BYTES};

const FILE_ALIGNMENT: usize = 512;
const SECTION_ALIGNMENT: usize = 4096;
const PE_OFFSET: usize = 0x80;
const OPTIONAL_HEADER: usize = PE_OFFSET + 24;
const OPTIONAL_SIZE: usize = 240;
const SECTION_TABLE: usize = OPTIONAL_HEADER + OPTIONAL_SIZE;
const SECTION_HEADER_BYTES: usize = 40;
const SECTION_COUNT: usize = 3;
const HEADERS: usize = FILE_ALIGNMENT;
const _: () = assert!(SECTION_TABLE + SECTION_COUNT * SECTION_HEADER_BYTES <= HEADERS);
const TEXT_RVA: usize = SECTION_ALIGNMENT;
const IMAGE_BASE: u64 = 0x0000_0001_4000_0000;

// Precommit enough stack to cover every verified Scarp frame chain (64 KiB)
// without crossing a Windows guard page during a large frame allocation.
// Reserve additional space for the loader and ExitProcess itself.
const STACK_RESERVE: u64 = 1024 * 1024;
const STACK_COMMIT: u64 = 128 * 1024;

// Conservative bound for alignment, the 32-byte Microsoft x64 home area
// and the return address of ExitProcess. The internal CALL is separately
// included by the native graph verifier.
pub(super) const ENTRY_FRAME_BYTES: u32 = 56;

const IMPORT_BYTES: usize = 100;
const LOOKUP: usize = 40;
const IAT: usize = 56;
const HINT_NAME: usize = 72;
const DLL_NAME: usize = 86;
const RELOC_BYTES: usize = 12;

// Entry never returns to its Windows caller. Internally the private Scarp
// scalar ABI receives a 16-byte-aligned caller stack. The external call
// receives its first argument in ECX with 32 bytes of home space.
const START: [u8; 46] = [
    0x48, 0x83, 0xe4, 0xf0, // and rsp, -16
    0xe8, 37, 0, 0, 0, // call entry (immediately after bridge)
    0x85, 0xd2, // test edx, edx
    0x75, 0x0f, // jne checked failure
    0xb9, 126, 0, 0, 0, // mov ecx, 126
    0x48, 0x83, 0xf8, 125, // cmp rax, 125
    0x77, 0x0a, // ja exit
    0x89, 0xc1, // mov ecx, eax
    0xeb, 0x06, // jmp exit
    0x8d, 0x8a, 128, 0, 0, 0, // failure: lea ecx, [rdx+128]
    0x48, 0x83, 0xec, 0x20, // exit: sub rsp, 32
    0xff, 0x15, 0, 0, 0, 0, // call qword ptr [rip+ExitProcess IAT]
    0x0f, 0x0b, // ud2 if ExitProcess unexpectedly returns
];
const IAT_DISPLACEMENT: usize = 40;

struct Section {
    name: &'static [u8],
    rva: usize,
    offset: usize,
    size: usize,
    raw_size: usize,
    flags: u32,
}

impl Section {
    fn new(
        name: &'static [u8],
        rva: usize,
        offset: usize,
        size: usize,
        flags: u32,
    ) -> Result<Self, Diagnostic> {
        Ok(Self {
            name,
            rva,
            offset,
            size,
            raw_size: align_up(size, FILE_ALIGNMENT)?,
            flags,
        })
    }

    fn next_rva(&self) -> Result<usize, Diagnostic> {
        align_up(self.rva + self.size, SECTION_ALIGNMENT)
    }

    fn next_offset(&self) -> usize {
        self.offset + self.raw_size
    }

    fn write(&self, image: &mut [u8], index: usize, bytes: &[u8]) -> Result<(), Diagnostic> {
        let header = SECTION_TABLE + index * SECTION_HEADER_BYTES;
        put(image, header, self.name)?;
        u32at(image, header + 8, self.size as u32)?;
        u32at(image, header + 12, self.rva as u32)?;
        u32at(image, header + 16, self.raw_size as u32)?;
        u32at(image, header + 20, self.offset as u32)?;
        u32at(image, header + 36, self.flags)?;
        put(image, self.offset, bytes)
    }
}

pub(super) fn image(machine: &[u8]) -> Result<Vec<u8>, Diagnostic> {
    if !(1..=MAX_TEXT_BYTES).contains(&machine.len()) {
        return Err(failure());
    }
    let text = Section::new(
        b".text",
        TEXT_RVA,
        HEADERS,
        START.len() + machine.len(),
        0x6000_0020,
    )?;
    let imports = Section::new(
        b".idata",
        text.next_rva()?,
        text.next_offset(),
        IMPORT_BYTES,
        0xc000_0040,
    )?;
    let relocation = Section::new(
        b".reloc",
        imports.next_rva()?,
        imports.next_offset(),
        RELOC_BYTES,
        0x4200_0040,
    )?;

    let mut result = Vec::new();
    let size = relocation.next_offset();
    result.try_reserve_exact(size).map_err(|_| failure())?;
    result.resize(size, 0);

    put(&mut result, 0, b"MZ")?;
    u32at(&mut result, 0x3c, PE_OFFSET as u32)?;
    put(&mut result, PE_OFFSET, b"PE\0\0")?;
    u16at(&mut result, PE_OFFSET + 4, 0x8664)?; // AMD64
    u16at(&mut result, PE_OFFSET + 6, SECTION_COUNT as u16)?;
    u16at(&mut result, PE_OFFSET + 20, OPTIONAL_SIZE as u16)?;
    u16at(&mut result, PE_OFFSET + 22, 0x0022)?; // executable, large address aware

    let optional = &mut result[OPTIONAL_HEADER..SECTION_TABLE];
    u16at(optional, 0, 0x20b)?;
    u32at(optional, 4, text.raw_size as u32)?;
    u32at(optional, 8, (imports.raw_size + relocation.raw_size) as u32)?;
    u32at(optional, 16, TEXT_RVA as u32)?;
    u32at(optional, 20, TEXT_RVA as u32)?;
    u64at(optional, 24, IMAGE_BASE)?;
    u32at(optional, 32, SECTION_ALIGNMENT as u32)?;
    u32at(optional, 36, FILE_ALIGNMENT as u32)?;
    u16at(optional, 40, 6)?; // minimum OS version
    u16at(optional, 48, 6)?; // subsystem version
    u32at(optional, 56, relocation.next_rva()? as u32)?;
    u32at(optional, 60, HEADERS as u32)?;
    u16at(optional, 68, 3)?; // Windows console subsystem
    u16at(optional, 70, 0x0160)?; // high-entropy ASLR, dynamic base, NX compatible
    u64at(optional, 72, STACK_RESERVE)?;
    u64at(optional, 80, STACK_COMMIT)?;
    u64at(optional, 88, 1024 * 1024)?;
    u64at(optional, 96, 4096)?;
    u32at(optional, 108, 16)?;
    u32at(optional, 120, imports.rva as u32)?; // import directory
    u32at(optional, 124, 40)?; // descriptor plus null descriptor
    u32at(optional, 152, relocation.rva as u32)?;
    u32at(optional, 156, RELOC_BYTES as u32)?;
    u32at(optional, 208, (imports.rva + IAT) as u32)?;
    u32at(optional, 212, 16)?;

    let mut import_data = [0; IMPORT_BYTES];
    u32at(&mut import_data, 0, (imports.rva + LOOKUP) as u32)?;
    u32at(&mut import_data, 12, (imports.rva + DLL_NAME) as u32)?;
    u32at(&mut import_data, 16, (imports.rva + IAT) as u32)?;
    u64at(&mut import_data, LOOKUP, (imports.rva + HINT_NAME) as u64)?;
    u64at(&mut import_data, IAT, (imports.rva + HINT_NAME) as u64)?;
    put(&mut import_data, HINT_NAME + 2, b"ExitProcess\0")?;
    put(&mut import_data, DLL_NAME, b"KERNEL32.dll\0")?;

    // No absolute addresses occur in generated text or static data. An
    // ABSOLUTE-only relocation block permits rebasing without text changes.
    let mut reloc = [0; RELOC_BYTES];
    u32at(&mut reloc, 0, TEXT_RVA as u32)?;
    u32at(&mut reloc, 4, RELOC_BYTES as u32)?;

    let mut start = START;
    let next_ip = TEXT_RVA + IAT_DISPLACEMENT + 4;
    let delta =
        i32::try_from((imports.rva + IAT) as i64 - next_ip as i64).map_err(|_| failure())?;
    put(&mut start, IAT_DISPLACEMENT, &delta.to_le_bytes())?;
    text.write(&mut result, 0, &start)?;
    put(&mut result, text.offset + start.len(), machine)?;
    imports.write(&mut result, 1, &import_data)?;
    relocation.write(&mut result, 2, &reloc)?;
    Ok(result)
}
