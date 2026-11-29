//! Convert a signed decimal file and its portable BigInt encoding in blocks.

use super::{
    check_output_sizes, checkpoint, ensure_absent, io_error, parse_limb, require, reserve_buffer,
    write_limb, DecimalInput, FileError, FileLimits, FilePhase, FileProgress, FileResource,
    FileUsage, OutputStage,
};
use crate::bigint::encoding::{
    self, limbs_from_bytes, Decoder, Encoder, Header, DECIMAL_LIMB_DIGITS, ENCODED_LIMB_BYTES,
    HEADER_BYTES,
};
use std::{
    fs::{self, File},
    io::Write,
    ops::ControlFlow,
    path::Path,
    time::{Duration, Instant},
};

const DIGITS: usize = DECIMAL_LIMB_DIGITS as usize;
const BYTES_PER_LIMB: usize = DIGITS + ENCODED_LIMB_BYTES;
const MAX_BLOCK_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileConversion {
    Encode,
    Decode,
}

/// Convert one regular file into a new path. The input must remain stable
/// during the operation. Decimal input accepts a sign and leading zeroes.
/// Encoded input must contain exactly one normalized, checksummed frame.
///
/// All output is produced in a private stage beside the destination. A
/// corrupt frame, quota denial or existing destination preserves any prior
/// file. The binary format has no in-memory interpreter digit limit.
pub fn convert(
    operation: FileConversion,
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    limits: FileLimits,
) -> Result<FileUsage, FileError> {
    convert_with_progress(operation, input, output, limits, |_| {
        ControlFlow::Continue(())
    })
}

/// Convert with cancellation during input scanning, between limb blocks,
/// and before publication. Arithmetic progress counts limb visits.
pub fn convert_with_progress(
    operation: FileConversion,
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    limits: FileLimits,
    mut progress: impl FnMut(FileProgress) -> ControlFlow<()>,
) -> Result<FileUsage, FileError> {
    let start = Instant::now();
    let input = input.as_ref();
    let output = output.as_ref();
    ensure_absent(output)?;
    match operation {
        FileConversion::Encode => encode(input, output, limits, &mut progress, start),
        FileConversion::Decode => decode(input, output, limits, &mut progress, start),
    }
}

struct Buffers {
    decimal: Vec<u8>,
    binary: Vec<u8>,
}

impl Buffers {
    fn new(budget: usize, useful: u64) -> Result<Self, FileError> {
        require(
            FileResource::BufferBytes,
            BYTES_PER_LIMB as u64,
            budget as u64,
        )?;
        let capacity = budget.min(MAX_BLOCK_BYTES) / BYTES_PER_LIMB;
        let limbs = useful.max(1).min(capacity as u64) as usize;
        Ok(Self {
            decimal: reserve_buffer(limbs * DIGITS)?,
            binary: reserve_buffer(limbs * ENCODED_LIMB_BYTES)?,
        })
    }

    fn payload_bytes(&self) -> usize {
        self.decimal.len() + self.binary.len()
    }
}

fn encode(
    input: &Path,
    output: &Path,
    limits: FileLimits,
    progress: &mut impl FnMut(FileProgress) -> ControlFlow<()>,
    start: Instant,
) -> Result<FileUsage, FileError> {
    let mut source = DecimalInput::open(input, "decimal source")?;
    let input_bytes = source.len;
    require(
        FileResource::InputBytes,
        input_bytes,
        limits.max_input_bytes,
    )?;
    let mut buffers = Buffers::new(limits.max_buffer_bytes, input_bytes.div_ceil(DIGITS as u64))?;
    source.scan(&mut buffers.decimal, 0, input_bytes, progress)?;
    let header = Header {
        digits: source.digits,
        negative: source.negative,
    };
    let output_bytes = header.encoded_size()?;
    check_output_sizes(output_bytes, 0, limits)?;
    let input_time = start.elapsed();
    let started = Instant::now();
    let stage =
        OutputStage::create(output, "bigint").map_err(io_error("create staging directory"))?;
    let mut staged = stage
        .open_output()
        .map_err(io_error("create staged encoding"))?;
    let mut encoder = Encoder::new(&mut staged, header)?;
    let total = header.limb_count();
    checkpoint(progress, FilePhase::Arithmetic, 0, total)?;

    let mut read_digits = 0;
    let mut limbs = 0;
    while limbs < total {
        let count = (total - limbs).min((buffers.decimal.len() / DIGITS) as u64) as usize;
        let head = if limbs == 0 {
            header.head_digits()
        } else {
            DIGITS
        };
        let decimal = &mut buffers.decimal[..head + (count - 1) * DIGITS];
        source.read_magnitude(read_digits, decimal)?;
        if limbs == 0 && decimal[0] == b'0' {
            return Err(source.changed());
        }
        let binary = &mut buffers.binary[..count * ENCODED_LIMB_BYTES];
        let ranges = std::iter::once(&decimal[..head]).chain(decimal[head..].chunks_exact(DIGITS));
        for (digits, output) in ranges.zip(binary.chunks_exact_mut(ENCODED_LIMB_BYTES)) {
            output.copy_from_slice(&parse_limb(digits).to_le_bytes());
        }
        encoder.write_block(binary)?;
        read_digits += decimal.len() as u64;
        limbs += count as u64;
        checkpoint(progress, FilePhase::Arithmetic, limbs, total)?;
    }
    encoder.finish()?;
    let arithmetic_time = started.elapsed();
    let output_time = publish(&stage, staged, progress, || source.check_unchanged())?;
    Ok(FileUsage {
        input_bytes,
        result_digits: header.result_digits(),
        output_bytes,
        scratch_bytes: 0,
        peak_temp_bytes: output_bytes,
        buffer_bytes: buffers.payload_bytes(),
        input_time,
        arithmetic_time,
        output_time,
    })
}

fn decode(
    input: &Path,
    output: &Path,
    limits: FileLimits,
    progress: &mut impl FnMut(FileProgress) -> ControlFlow<()>,
    start: Instant,
) -> Result<FileUsage, FileError> {
    let context = io_error("encoded source");
    // Inspect both the path and the opened handle, as for decimal input.
    if !fs::metadata(input).map_err(context)?.is_file() {
        return Err(FileError::NotRegularFile {
            operand: "encoded source",
        });
    }
    let mut source = File::open(input).map_err(context)?;
    let metadata = source.metadata().map_err(context)?;
    if !metadata.is_file() {
        return Err(FileError::NotRegularFile {
            operand: "encoded source",
        });
    }
    let input_bytes = metadata.len();
    let modified = metadata.modified().ok();
    require(
        FileResource::InputBytes,
        input_bytes,
        limits.max_input_bytes,
    )?;
    let header_bytes = input_bytes.min(HEADER_BYTES as u64);
    checkpoint(progress, FilePhase::ReadInputs, 0, header_bytes)?;
    let mut decoder = Decoder::new(&mut source)?;
    let header = decoder.header();
    checkpoint(progress, FilePhase::ReadInputs, header_bytes, header_bytes)?;
    let encoded_size = header.encoded_size()?;
    if encoded_size != input_bytes {
        let problem = if encoded_size > input_bytes {
            "truncated encoding"
        } else {
            "trailing bytes"
        };
        return Err(encoding::invalid(encoded_size.min(input_bytes), problem).into());
    }
    let output_bytes = header.decimal_size()?;
    check_output_sizes(output_bytes, 0, limits)?;
    let total = header.limb_count();
    let mut buffers = Buffers::new(limits.max_buffer_bytes, total)?;
    let input_time = start.elapsed();

    let started = Instant::now();
    let stage =
        OutputStage::create(output, "bigint").map_err(io_error("create staging directory"))?;
    let mut staged = stage
        .open_output()
        .map_err(io_error("create staged decimal output"))?;
    let output_context = io_error("write staged decimal output");
    if header.negative {
        staged.write_all(b"-").map_err(output_context)?;
    }
    if total == 0 {
        staged.write_all(b"0").map_err(output_context)?;
    }
    let mut limbs = 0;
    checkpoint(progress, FilePhase::Arithmetic, 0, total)?;
    while decoder.has_limbs() {
        let mut end = 0;
        for limb in limbs_from_bytes(decoder.read_block(&mut buffers.binary)?) {
            let width = if limbs == 0 {
                header.head_digits()
            } else {
                DIGITS
            };
            write_limb(limb, &mut buffers.decimal[end..end + width]);
            end += width;
            limbs += 1;
        }
        staged
            .write_all(&buffers.decimal[..end])
            .map_err(output_context)?;
        checkpoint(progress, FilePhase::Arithmetic, limbs, total)?;
    }
    decoder.finish()?;
    let arithmetic_time = started.elapsed();

    let output_time = publish(&stage, staged, progress, || {
        let after = source.metadata().map_err(context)?;
        if after.len() == input_bytes && after.modified().ok() == modified {
            Ok(())
        } else {
            Err(FileError::InputChanged {
                operand: "encoded source",
            })
        }
    })?;
    Ok(FileUsage {
        input_bytes,
        result_digits: header.result_digits(),
        output_bytes,
        scratch_bytes: 0,
        peak_temp_bytes: output_bytes,
        buffer_bytes: buffers.payload_bytes(),
        input_time,
        arithmetic_time,
        output_time,
    })
}

fn publish(
    stage: &OutputStage,
    staged: File,
    progress: &mut impl FnMut(FileProgress) -> ControlFlow<()>,
    unchanged: impl FnOnce() -> Result<(), FileError>,
) -> Result<Duration, FileError> {
    let start = Instant::now();
    staged
        .sync_all()
        .map_err(io_error("sync staged BigInt conversion"))?;
    drop(staged);
    checkpoint(progress, FilePhase::Publish, 0, 1)?;
    unchanged()?;
    stage
        .publish()
        .map_err(io_error("publish BigInt conversion"))?;
    Ok(start.elapsed())
}
