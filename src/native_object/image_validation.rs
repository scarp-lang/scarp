//! Bounded, allocation-free structural checks for Scarp's x86-64 native images.
//!
//! This module validates file-envelope offsets, target identity, entrypoints,
//! and backed sections before publication. It does not disassemble machine
//! code, prove semantics, or make untrusted native code safe to execute.

use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeImageKind {
    ElfRelocatable,
    ElfExecutable,
    WindowsConsole,
    UefiApplication,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeImageInfo {
    pub kind: NativeImageKind,
    /// ELF virtual address or PE relative virtual address. Zero for ET_REL.
    pub entry: u64,
    /// Number of ELF sections (relocatable), loadable ELF segments, or PE sections.
    pub sections_or_segments: usize,
    /// Backed executable bytes (includes any file padding in PE).
    pub executable_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeImageError(pub &'static str);

impl fmt::Display for NativeImageError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(self.0)
    }
}

impl std::error::Error for NativeImageError {}

fn malformed(reason: &'static str) -> NativeImageError {
    NativeImageError(reason)
}

fn field(bytes: &[u8], at: usize, count: usize) -> Result<&[u8], NativeImageError> {
    let end = at
        .checked_add(count)
        .ok_or_else(|| malformed("image offset overflow"))?;
    bytes
        .get(at..end)
        .ok_or_else(|| malformed("image field extends beyond file"))
}

fn u16le(bytes: &[u8], at: usize) -> Result<u16, NativeImageError> {
    let slice: [u8; 2] = field(bytes, at, 2)?.try_into().unwrap();
    Ok(u16::from_le_bytes(slice))
}

fn u32le(bytes: &[u8], at: usize) -> Result<u32, NativeImageError> {
    let slice: [u8; 4] = field(bytes, at, 4)?.try_into().unwrap();
    Ok(u32::from_le_bytes(slice))
}

fn u64le(bytes: &[u8], at: usize) -> Result<u64, NativeImageError> {
    let slice: [u8; 8] = field(bytes, at, 8)?.try_into().unwrap();
    Ok(u64::from_le_bytes(slice))
}

fn checked_usize(number: u64) -> Result<usize, NativeImageError> {
    usize::try_from(number).map_err(|_| malformed("image offset is too large for this host"))
}

fn checked_table(
    image: &[u8],
    offset: u64,
    count: usize,
    stride: usize,
) -> Result<usize, NativeImageError> {
    let start = checked_usize(offset)?;
    let size = count
        .checked_mul(stride)
        .ok_or_else(|| malformed("image table size overflow"))?;
    field(image, start, size)?;
    Ok(start)
}

/// Validate a generated x86-64 container before publishing it.
///
/// This deliberately rejects extended ELF section numbering, unknown target
/// formats and PE section counts above the standard loader limit of 96.
/// All offsets are checked before reads. Runtime protection is unaffected.
/// Success is an envelope-level qualification, **not** a security certificate.
///
/// The implementation is allocation-free and does not follow imports,
/// relocations or symbolic references.
pub fn validate_native_image(
    image: &[u8],
    kind: NativeImageKind,
) -> Result<NativeImageInfo, NativeImageError> {
    match kind {
        NativeImageKind::ElfRelocatable | NativeImageKind::ElfExecutable => {
            validate_elf(image, kind)
        }
        NativeImageKind::WindowsConsole | NativeImageKind::UefiApplication => {
            validate_pe(image, kind)
        }
    }
}

fn validate_elf(image: &[u8], kind: NativeImageKind) -> Result<NativeImageInfo, NativeImageError> {
    if image.len() < 64 || image.get(..7) != Some(&b"\x7fELF\x02\x01\x01"[..]) {
        return Err(malformed("expected little-endian ELF64"));
    }
    let expected_type = if kind == NativeImageKind::ElfRelocatable {
        1
    } else {
        2
    };
    if u16le(image, 16)? != expected_type || u16le(image, 18)? != 62 || u32le(image, 20)? != 1 {
        return Err(malformed(
            "ELF type, machine or version differs from target",
        ));
    }
    if u16le(image, 52)? != 64 {
        return Err(malformed("invalid ELF64 header size"));
    }
    let entry = u64le(image, 24)?;
    let program_offset = u64le(image, 32)?;
    let section_offset = u64le(image, 40)?;
    let program_stride = u16le(image, 54)? as usize;
    let program_count = u16le(image, 56)? as usize;
    let section_stride = u16le(image, 58)? as usize;
    let section_count = u16le(image, 60)? as usize;
    let section_names = u16le(image, 62)? as usize;

    if program_count == 0xffff
        || section_names == 0xffff
        || (section_count == 0 && section_offset != 0)
    {
        return Err(malformed("extended ELF table numbering is unsupported"));
    }
    if (program_count != 0 && program_offset < 64) || (section_count != 0 && section_offset < 64) {
        return Err(malformed("ELF table overlaps the file header"));
    }

    if program_count != 0 && program_stride != 56 {
        return Err(malformed("invalid ELF64 program header size"));
    }
    if section_count != 0 && section_stride != 64 {
        return Err(malformed("invalid ELF64 section header size"));
    }
    if section_count != 0 && section_names != 0 && section_names >= section_count {
        return Err(malformed("ELF section-name index is out of range"));
    }
    if kind == NativeImageKind::ElfRelocatable && section_count == 0 {
        return Err(malformed("relocatable ELF has no section table"));
    }
    if kind == NativeImageKind::ElfExecutable && program_count == 0 {
        return Err(malformed("executable ELF has no program headers"));
    }

    let ph = checked_table(image, program_offset, program_count, program_stride)?;
    let sh = checked_table(image, section_offset, section_count, section_stride)?;
    let mut executable_bytes = 0_u64;
    let mut loadable = 0_usize;
    let mut entry_backed = false;

    for i in 0..program_count {
        let at = ph + i * program_stride;
        if u32le(image, at)? != 1 {
            continue;
        } // PT_LOAD
        loadable += 1;
        let flags = u32le(image, at + 4)?;
        let file_offset = u64le(image, at + 8)?;
        let vaddr = u64le(image, at + 16)?;
        let filesz = u64le(image, at + 32)?;
        let memsz = u64le(image, at + 40)?;
        let align = u64le(image, at + 48)?;
        if filesz > memsz {
            return Err(malformed("ELF load segment has filesz greater than memsz"));
        }
        if align > 1 && (!align.is_power_of_two() || vaddr % align != file_offset % align) {
            return Err(malformed("ELF load segment alignment is invalid"));
        }
        field(image, checked_usize(file_offset)?, checked_usize(filesz)?)?;
        vaddr
            .checked_add(memsz)
            .ok_or_else(|| malformed("ELF segment virtual address overflow"))?;
        let virtual_end = vaddr + filesz;
        if flags & 1 != 0 {
            // PF_X
            executable_bytes = executable_bytes
                .checked_add(filesz)
                .ok_or_else(|| malformed("ELF executable size overflow"))?;
            if entry >= vaddr && entry < virtual_end {
                entry_backed = true;
            }
        }
    }

    for i in 0..section_count {
        let at = sh + i * section_stride;
        let section_type = u32le(image, at + 4)?;
        let section_flags = u64le(image, at + 8)?;
        let offset = u64le(image, at + 24)?;
        let size = u64le(image, at + 32)?;
        let alignment = u64le(image, at + 48)?;
        if alignment > 1 && !alignment.is_power_of_two() {
            return Err(malformed("ELF section alignment is not a power of two"));
        }
        if section_type != 8 {
            // SHT_NOBITS has no file payload
            field(image, checked_usize(offset)?, checked_usize(size)?)?;
        }
        if kind == NativeImageKind::ElfRelocatable && section_type != 8 && section_flags & 4 != 0 {
            executable_bytes = executable_bytes
                .checked_add(size)
                .ok_or_else(|| malformed("ELF code size overflow"))?;
        }
    }

    if kind == NativeImageKind::ElfExecutable && (!entry_backed || loadable == 0) {
        return Err(malformed(
            "ELF entrypoint is not backed by an executable load segment",
        ));
    }
    if kind == NativeImageKind::ElfRelocatable && entry != 0 {
        return Err(malformed(
            "relocatable ELF unexpectedly declares an entrypoint",
        ));
    }
    Ok(NativeImageInfo {
        kind,
        entry,
        sections_or_segments: if kind == NativeImageKind::ElfRelocatable {
            section_count
        } else {
            loadable
        },
        executable_bytes,
    })
}

fn validate_pe(image: &[u8], kind: NativeImageKind) -> Result<NativeImageInfo, NativeImageError> {
    if image.get(..2) != Some(&b"MZ"[..]) {
        return Err(malformed("expected DOS MZ header"));
    }
    let pe_at = checked_usize(u32le(image, 0x3c)? as u64)?;
    if field(image, pe_at, 4)? != &b"PE\0\0"[..] {
        return Err(malformed("expected PE signature"));
    }
    let coff = pe_at
        .checked_add(4)
        .ok_or_else(|| malformed("PE header offset overflow"))?;
    field(image, coff, 20)?;
    if u16le(image, coff)? != 0x8664 {
        return Err(malformed("expected AMD64 COFF machine"));
    }
    if u16le(image, coff + 18)? & 0x0002 == 0 {
        return Err(malformed("PE is not marked as executable"));
    }
    let section_count = u16le(image, coff + 2)? as usize;
    if !(1..=96).contains(&section_count) {
        return Err(malformed("invalid PE section count"));
    }
    let optional_size = u16le(image, coff + 16)? as usize;
    if optional_size < 112 {
        return Err(malformed("PE32+ optional header too short"));
    }
    let optional = coff
        .checked_add(20)
        .ok_or_else(|| malformed("PE optional header overflow"))?;
    field(image, optional, optional_size)?;
    if u16le(image, optional)? != 0x20b {
        return Err(malformed("expected PE32+ optional header"));
    }
    let expected_subsystem = if kind == NativeImageKind::WindowsConsole {
        3
    } else {
        10
    };
    if u16le(image, optional + 68)? != expected_subsystem {
        return Err(malformed("PE subsystem differs from requested target"));
    }
    let entry = u32le(image, optional + 16)? as u64;
    let section_alignment = u32le(image, optional + 32)? as u64;
    let file_alignment = u32le(image, optional + 36)? as u64;
    let image_size = u32le(image, optional + 56)? as u64;
    let headers_size = u32le(image, optional + 60)? as usize;
    let directory_count = u32le(image, optional + 108)? as usize;
    if directory_count > 16 || optional_size < 112 + directory_count * 8 {
        return Err(malformed("unsupported or truncated PE data directories"));
    }
    if section_alignment == 0
        || file_alignment == 0
        || !section_alignment.is_power_of_two()
        || !file_alignment.is_power_of_two()
        || file_alignment > section_alignment
    {
        return Err(malformed("invalid PE file or section alignment"));
    }
    if headers_size == 0 || headers_size > image.len() {
        return Err(malformed("PE headers exceed image"));
    }
    let section_table = optional
        .checked_add(optional_size)
        .ok_or_else(|| malformed("PE section-table offset overflow"))?;
    let _ = checked_table(image, section_table as u64, section_count, 40)?;
    let section_table_end = section_table
        .checked_add(section_count * 40)
        .ok_or_else(|| malformed("PE section table size overflow"))?;
    if section_table_end > headers_size {
        return Err(malformed("PE section table exceeds declared headers"));
    }
    if entry >= image_size {
        return Err(malformed("PE entrypoint exceeds image size"));
    }

    let mut entry_backed = false;
    let mut executable_bytes = 0_u64;
    for i in 0..section_count {
        let at = section_table + i * 40;
        let virtual_size = u32le(image, at + 8)? as u64;
        let virtual_address = u32le(image, at + 12)? as u64;
        let raw_size = u32le(image, at + 16)? as u64;
        let raw_offset = u32le(image, at + 20)? as u64;
        let flags = u32le(image, at + 36)?;
        if virtual_address % section_alignment != 0 || raw_size % file_alignment != 0 {
            return Err(malformed("PE section address or size is not aligned"));
        }
        if raw_size > 0 {
            if raw_offset % file_alignment != 0 || raw_offset < headers_size as u64 {
                return Err(malformed(
                    "PE section raw data overlaps headers or is unaligned",
                ));
            }
            field(image, checked_usize(raw_offset)?, checked_usize(raw_size)?)?;
            let raw_end = raw_offset
                .checked_add(raw_size)
                .ok_or_else(|| malformed("PE section raw offset overflow"))?;
            // A file-backed section may not alias a prior section's raw bytes.
            // This is deliberately an O(n^2), allocation-free check: n <= 96.
            for previous in 0..i {
                let earlier = section_table + previous * 40;
                let prior_size = u32le(image, earlier + 16)? as u64;
                if prior_size == 0 {
                    continue;
                }
                let prior_start = u32le(image, earlier + 20)? as u64;
                let prior_end = prior_start
                    .checked_add(prior_size)
                    .ok_or_else(|| malformed("PE prior section raw offset overflow"))?;
                if raw_offset < prior_end && prior_start < raw_end {
                    return Err(malformed("overlapping PE file-backed sections"));
                }
            }
        }
        let mapped_end = virtual_address
            .checked_add(virtual_size.max(raw_size))
            .ok_or_else(|| malformed("PE section virtual address overflow"))?;
        if mapped_end > image_size {
            return Err(malformed("PE section exceeds declared virtual image size"));
        }
        if flags & 0x2000_0000 != 0 {
            // IMAGE_SCN_MEM_EXECUTE
            executable_bytes = executable_bytes
                .checked_add(raw_size)
                .ok_or_else(|| malformed("PE executable bytes overflow"))?;
            // Entry must reside in bytes actually present in the file.
            if entry >= virtual_address && entry - virtual_address < virtual_size.min(raw_size) {
                entry_backed = true;
            }
        }
    }
    if !entry_backed {
        return Err(malformed("PE entrypoint is not backed by executable code"));
    }
    // Every declared directory must be covered by backed section data.
    // Security certificates use a file offset, not an RVA; Scarp does not
    // generate signed images, so do not silently accept that special case.
    for index in 0..directory_count {
        let at = optional + 112 + index * 8;
        let rva = u32le(image, at)? as u64;
        let size = u32le(image, at + 4)? as u64;
        if rva == 0 && size == 0 {
            continue;
        }
        if rva == 0 || size == 0 || index == 4 {
            return Err(malformed("unsupported PE data directory"));
        }
        let end = rva
            .checked_add(size)
            .ok_or_else(|| malformed("PE data directory address overflow"))?;
        if end > image_size {
            return Err(malformed("PE data directory exceeds image size"));
        }
        let mut backed = false;
        for section in 0..section_count {
            let at = section_table + section * 40;
            let start = u32le(image, at + 12)? as u64;
            let raw_size = u32le(image, at + 16)? as u64;
            if rva >= start && rva - start <= raw_size && size <= raw_size - (rva - start) {
                backed = true;
                break;
            }
        }
        if !backed {
            return Err(malformed("PE data directory has no file-backed section"));
        }
    }
    Ok(NativeImageInfo {
        kind,
        entry,
        sections_or_segments: section_count,
        executable_bytes,
    })
}
