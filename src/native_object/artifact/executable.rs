//! Structural checks for standalone images before the writer publishes them.
//!
//! These checks recognize file-backed executable entry points, not decoded
//! instructions or every loader policy. No external tools or libraries are
//! required, and the checks do not allocate based on image contents.

fn region(bytes: &[u8], offset: usize, count: usize) -> Option<&[u8]> {
    bytes.get(offset..offset.checked_add(count)?)
}

fn field<const N: usize>(bytes: &[u8], offset: usize) -> Option<[u8; N]> {
    region(bytes, offset, N)?.try_into().ok()
}

fn u16_at(bytes: &[u8], offset: usize) -> Option<u16> {
    Some(u16::from_le_bytes(field(bytes, offset)?))
}

fn u32_at(bytes: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(field(bytes, offset)?))
}

fn u64_at(bytes: &[u8], offset: usize) -> Option<u64> {
    Some(u64::from_le_bytes(field(bytes, offset)?))
}

pub(super) fn linux_elf64(bytes: &[u8]) -> Option<()> {
    const ELF_HEADER_BYTES: usize = 64;
    const PROGRAM_HEADER_BYTES: usize = 56;
    const PT_LOAD: u32 = 1;
    const PF_X: u32 = 1;

    let header = bytes.get(..ELF_HEADER_BYTES)?;
    if !header.starts_with(b"\x7fELF\x02\x01\x01")
        || header[16..20] != [2, 0, 62, 0] // ET_EXEC, EM_X86_64
        || u32_at(header, 20)? != 1
        || usize::from(u16_at(header, 52)?) != ELF_HEADER_BYTES
        || usize::from(u16_at(header, 54)?) != PROGRAM_HEADER_BYTES
    {
        return None;
    }
    let entry = u64_at(header, 24)?;
    let offset = usize::try_from(u64_at(header, 32)?).ok()?;
    let count = usize::from(u16_at(header, 56)?);
    if offset < ELF_HEADER_BYTES || count == 0 {
        return None;
    }
    let headers = region(bytes, offset, count.checked_mul(PROGRAM_HEADER_BYTES)?)?;
    let mut executable_entry = false;
    for segment in headers.chunks_exact(PROGRAM_HEADER_BYTES) {
        if u32_at(segment, 0)? != PT_LOAD {
            continue;
        }
        let offset = u64_at(segment, 8)?;
        let address = u64_at(segment, 16)?;
        let file_bytes = u64_at(segment, 32)?;
        let memory_bytes = u64_at(segment, 40)?;
        let alignment = u64_at(segment, 48)?;
        if file_bytes > memory_bytes
            || address.checked_add(memory_bytes).is_none()
            || (file_bytes != 0 && offset.checked_add(file_bytes)? > bytes.len() as u64)
            || (alignment > 1
                && (!alignment.is_power_of_two() || offset % alignment != address % alignment))
        {
            return None;
        }
        executable_entry |= u32_at(segment, 4)? & PF_X != 0
            && entry
                .checked_sub(address)
                .is_some_and(|position| position < file_bytes);
    }
    executable_entry.then_some(())
}

pub(super) fn windows_pe32plus(bytes: &[u8]) -> Option<()> {
    const FILE_HEADER_BYTES: usize = 24; // signature plus COFF header
    const PE32_PLUS_FIXED_BYTES: usize = 112;
    const SECTION_BYTES: usize = 40;
    const EXECUTABLE_IMAGE: u16 = 0x0002;
    const DLL: u16 = 0x2000;
    const MEM_EXECUTE: u32 = 0x2000_0000;

    if !bytes.starts_with(b"MZ") {
        return None;
    }
    let offset = usize::try_from(u32_at(bytes, 0x3c)?).ok()?;
    if offset < 0x40 {
        return None;
    }
    let pe = bytes.get(offset..)?;
    let header = pe.get(..FILE_HEADER_BYTES)?;
    let flags = u16_at(header, 22)?;
    if !header.starts_with(b"PE\0\0\x64\x86") || flags & EXECUTABLE_IMAGE == 0 || flags & DLL != 0 {
        return None;
    }
    let optional_size = usize::from(u16_at(header, 20)?);
    let optional = region(pe, FILE_HEADER_BYTES, optional_size)?;
    if optional_size < PE32_PLUS_FIXED_BYTES
        || u16_at(optional, 0)? != 0x20b
        || u16_at(optional, 68)? != 3
    // console subsystem
    {
        return None;
    }
    let entry = u32_at(optional, 16)?;
    let memory_size = u32_at(optional, 56)?;
    let headers_size = usize::try_from(u32_at(optional, 60)?).ok()?;
    let sections = usize::from(u16_at(header, 6)?);
    let table_offset = FILE_HEADER_BYTES.checked_add(optional_size)?;
    let table_size = sections.checked_mul(SECTION_BYTES)?;
    let table_end = offset.checked_add(table_offset)?.checked_add(table_size)?;
    if sections == 0
        || table_end > headers_size
        || headers_size > bytes.len()
        || entry >= memory_size
    {
        return None;
    }

    let table = region(pe, table_offset, table_size)?;
    let mut executable_entry = false;
    for section in table.chunks_exact(SECTION_BYTES) {
        let virtual_size = u32_at(section, 8)?;
        let address = u32_at(section, 12)?;
        let raw_size = u32_at(section, 16)?;
        let raw_offset = u32_at(section, 20)?;
        if address.checked_add(virtual_size.max(raw_size))? > memory_size {
            return None;
        }
        if raw_size == 0 {
            continue;
        }
        let raw_offset = usize::try_from(raw_offset).ok()?;
        if raw_offset < headers_size
            || region(bytes, raw_offset, usize::try_from(raw_size).ok()?).is_none()
        {
            return None;
        }
        executable_entry |= u32_at(section, 36)? & MEM_EXECUTE != 0
            && entry
                .checked_sub(address)
                .is_some_and(|position| position < raw_size);
    }
    executable_entry.then_some(())
}
