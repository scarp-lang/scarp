//! Versioned, streaming binary representation of a decimal-limb integer.
//!
//! V1 uses a 24-byte header, the most significant limb first, and an
//! eight-byte checksum. Multibyte fields are little-endian. A zero has no
//! limbs or sign. File conversion uses this representation without an
//! in-memory BigInt and can exceed the in-memory value limit.

use super::{BigInt, BASE, DEFAULT_BIGINT_BYTES, DEFAULT_BIGINT_DIGITS, MAX_BIGINT_DIGITS};
use std::{
    error::Error,
    fmt,
    io::{self, Read, Write},
    sync::Arc,
};

const MAGIC: &[u8; 8] = b"SCBIGV01";
pub(super) const HEADER_BYTES: usize = 24;
pub(super) const TRAILER_BYTES: usize = 8;
pub(super) const ENCODED_LIMB_BYTES: usize = 4;
pub(super) const DECIMAL_LIMB_DIGITS: u64 = 9;
const BLOCK_LIMBS: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeLimits {
    /// Maximum canonical decimal digits. Zero uses one digit.
    pub max_digits: usize,
    /// Maximum decoded limb bytes, excluding allocation and object overhead.
    pub max_payload_bytes: usize,
}

impl Default for DecodeLimits {
    fn default() -> Self {
        Self {
            max_digits: DEFAULT_BIGINT_DIGITS,
            max_payload_bytes: DEFAULT_BIGINT_BYTES,
        }
    }
}

#[derive(Debug)]
#[non_exhaustive]
pub enum EncodingError {
    Io(io::Error),
    Invalid { offset: u64, problem: &'static str },
    DigitLimit { required: u64, limit: usize },
    PayloadLimit { required: u64, limit: usize },
    SizeOverflow,
    Allocation,
}

impl fmt::Display for EncodingError {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(output, "could not transfer BigInt encoding ({error})"),
            Self::Invalid { offset, problem } => {
                write!(
                    output,
                    "invalid BigInt encoding at byte {offset}: {problem}"
                )
            }
            Self::DigitLimit { required, limit } => {
                write!(
                    output,
                    "encoded integer has {required} digits (limit {limit})"
                )
            }
            Self::PayloadLimit { required, limit } => {
                write!(
                    output,
                    "decoded integer needs {required} limb bytes (limit {limit})"
                )
            }
            Self::SizeOverflow => {
                output.write_str("BigInt encoding exceeds the supported size range")
            }
            Self::Allocation => output.write_str("unable to reserve decoded BigInt limbs"),
        }
    }
}

impl Error for EncodingError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Header {
    pub(super) negative: bool,
    pub(super) digits: u64,
}

impl Header {
    pub(super) fn from_bytes(bytes: &[u8; HEADER_BYTES]) -> Result<Self, EncodingError> {
        if &bytes[..MAGIC.len()] != MAGIC {
            return Err(invalid(0, "unrecognized BigInt encoding version"));
        }
        if bytes[8] > 1 || bytes[9..16] != [0; 7] {
            return Err(invalid(8, "invalid sign or reserved header bytes"));
        }
        let negative = bytes[8] == 1;
        let digits = u64::from_le_bytes(bytes[16..].try_into().expect("eight digit-count bytes"));
        if negative && digits == 0 {
            return Err(invalid(8, "zero cannot have a negative sign"));
        }
        let header = Self { negative, digits };
        header.encoded_size()?;
        Ok(header)
    }

    pub(super) fn to_bytes(self) -> [u8; HEADER_BYTES] {
        let mut bytes = [0; HEADER_BYTES];
        bytes[..MAGIC.len()].copy_from_slice(MAGIC);
        bytes[8] = u8::from(self.negative);
        bytes[16..].copy_from_slice(&self.digits.to_le_bytes());
        bytes
    }

    pub(super) fn limb_count(self) -> u64 {
        self.digits.div_ceil(DECIMAL_LIMB_DIGITS)
    }

    pub(super) fn result_digits(self) -> u64 {
        self.digits.max(1)
    }

    pub(super) fn head_digits(self) -> usize {
        let preceding = self.digits.saturating_sub(1);
        (preceding % DECIMAL_LIMB_DIGITS + 1) as usize
    }

    pub(super) fn decimal_size(self) -> Result<u64, EncodingError> {
        self.result_digits()
            .checked_add(u64::from(self.negative))
            .ok_or(EncodingError::SizeOverflow)
    }

    pub(super) fn encoded_size(self) -> Result<u64, EncodingError> {
        self.limb_count()
            .checked_mul(ENCODED_LIMB_BYTES as u64)
            .and_then(|limbs| limbs.checked_add((HEADER_BYTES + TRAILER_BYTES) as u64))
            .ok_or(EncodingError::SizeOverflow)
    }

    /// Verify normalized magnitude and each limb before passing it to a
    /// destination allocator, file formatter or public integer value.
    pub(super) fn validate_limb(self, offset: u64, limb: u32) -> Result<(), EncodingError> {
        if u64::from(limb) >= BASE {
            return Err(invalid(offset, "limb is outside the base-10^9 range"));
        }
        if offset == HEADER_BYTES as u64
            && (limb == 0 || limb.ilog10() as usize + 1 != self.head_digits())
        {
            return Err(invalid(
                offset,
                "first limb disagrees with the decimal digit count",
            ));
        }
        Ok(())
    }
}

struct Checksum(u64);

impl Checksum {
    fn new(header: &[u8; HEADER_BYTES]) -> Self {
        let mut checksum = Self(0xcbf2_9ce4_8422_2325);
        checksum.update(header);
        checksum
    }

    fn update(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
    }

    fn bytes(&self) -> [u8; TRAILER_BYTES] {
        self.0.to_le_bytes()
    }

    fn verify(self, bytes: &[u8; TRAILER_BYTES], offset: u64) -> Result<(), EncodingError> {
        if &self.bytes() == bytes {
            Ok(())
        } else {
            Err(invalid(offset, "checksum mismatch"))
        }
    }
}

pub(super) fn invalid(offset: u64, problem: &'static str) -> EncodingError {
    EncodingError::Invalid { offset, problem }
}

fn read_exact(input: &mut impl Read, bytes: &mut [u8], offset: u64) -> Result<(), EncodingError> {
    input.read_exact(bytes).map_err(|error| {
        if error.kind() == io::ErrorKind::UnexpectedEof {
            invalid(offset, "truncated encoding")
        } else {
            EncodingError::Io(error)
        }
    })
}

pub(super) struct Decoder<'a, R> {
    input: &'a mut R,
    header: Header,
    checksum: Checksum,
    remaining: u64,
    offset: u64,
}

impl<'a, R: Read> Decoder<'a, R> {
    pub(super) fn new(input: &'a mut R) -> Result<Self, EncodingError> {
        let mut bytes = [0; HEADER_BYTES];
        read_exact(input, &mut bytes, 0)?;
        let header = Header::from_bytes(&bytes)?;
        Ok(Self {
            input,
            header,
            checksum: Checksum::new(&bytes),
            remaining: header.limb_count(),
            offset: HEADER_BYTES as u64,
        })
    }

    pub(super) fn header(&self) -> Header {
        self.header
    }

    pub(super) fn has_limbs(&self) -> bool {
        self.remaining > 0
    }

    pub(super) fn read_block<'b>(
        &mut self,
        buffer: &'b mut [u8],
    ) -> Result<&'b [u8], EncodingError> {
        debug_assert!(buffer.len() >= ENCODED_LIMB_BYTES);
        let count = self
            .remaining
            .min((buffer.len() / ENCODED_LIMB_BYTES) as u64);
        let bytes = &mut buffer[..count as usize * ENCODED_LIMB_BYTES];
        read_exact(self.input, bytes, self.offset)?;
        self.checksum.update(bytes);
        for limb in limbs_from_bytes(bytes) {
            self.header.validate_limb(self.offset, limb)?;
            self.offset += ENCODED_LIMB_BYTES as u64;
        }
        self.remaining -= count;
        Ok(bytes)
    }

    pub(super) fn finish(self) -> Result<(), EncodingError> {
        debug_assert!(self.remaining == 0);
        let mut trailer = [0; TRAILER_BYTES];
        read_exact(self.input, &mut trailer, self.offset)?;
        self.checksum.verify(&trailer, self.offset)
    }
}

pub(super) fn limbs_from_bytes(bytes: &[u8]) -> impl ExactSizeIterator<Item = u32> + '_ {
    bytes
        .chunks_exact(ENCODED_LIMB_BYTES)
        .map(|limb| u32::from_le_bytes(limb.try_into().expect("four limb bytes")))
}

pub(super) struct Encoder<'a, W> {
    output: &'a mut W,
    checksum: Checksum,
}

impl<'a, W: Write> Encoder<'a, W> {
    pub(super) fn new(output: &'a mut W, header: Header) -> Result<Self, EncodingError> {
        let bytes = header.to_bytes();
        output.write_all(&bytes).map_err(EncodingError::Io)?;
        Ok(Self {
            output,
            checksum: Checksum::new(&bytes),
        })
    }

    pub(super) fn write_block(&mut self, bytes: &[u8]) -> Result<(), EncodingError> {
        self.output.write_all(bytes).map_err(EncodingError::Io)?;
        self.checksum.update(bytes);
        Ok(())
    }

    pub(super) fn finish(self) -> Result<(), EncodingError> {
        self.output
            .write_all(&self.checksum.bytes())
            .map_err(EncodingError::Io)
    }
}

impl BigInt {
    /// Read one framed integer. Further bytes belong to the enclosing
    /// stream. The decoder applies both caller limits before allocating.
    pub fn read_encoding(
        input: &mut impl Read,
        limits: DecodeLimits,
    ) -> Result<Self, EncodingError> {
        let mut decoder = Decoder::new(input)?;
        let header = decoder.header();
        let digit_limit = limits.max_digits.min(MAX_BIGINT_DIGITS);
        if header.result_digits() > digit_limit as u64 {
            return Err(EncodingError::DigitLimit {
                required: header.result_digits(),
                limit: digit_limit,
            });
        }
        let payload_bytes = header.limb_count() * ENCODED_LIMB_BYTES as u64;
        if payload_bytes > limits.max_payload_bytes as u64 {
            return Err(EncodingError::PayloadLimit {
                required: payload_bytes,
                limit: limits.max_payload_bytes,
            });
        }
        let count =
            usize::try_from(header.limb_count()).map_err(|_| EncodingError::SizeOverflow)?;
        let mut limbs = Vec::new();
        limbs
            .try_reserve_exact(count)
            .map_err(|_| EncodingError::Allocation)?;
        let mut buffer = [0; BLOCK_LIMBS * ENCODED_LIMB_BYTES];
        while decoder.has_limbs() {
            limbs.extend(limbs_from_bytes(decoder.read_block(&mut buffer)?));
        }
        decoder.finish()?;
        limbs.reverse();
        Ok(Self {
            negative: header.negative,
            limbs: Arc::new(limbs),
        })
    }

    /// Write a complete framed integer using a fixed buffer. The caller owns
    /// the writer and may append frames or flush it after a successful call.
    pub fn write_encoding(&self, output: &mut impl Write) -> Result<(), EncodingError> {
        let header = Header {
            negative: self.is_negative(),
            digits: if self.is_zero() {
                0
            } else {
                self.decimal_digits() as u64
            },
        };
        let mut encoder = Encoder::new(output, header)?;
        let mut buffer = [0; BLOCK_LIMBS * ENCODED_LIMB_BYTES];
        for limbs in self.limbs.rchunks(BLOCK_LIMBS) {
            let bytes = &mut buffer[..limbs.len() * ENCODED_LIMB_BYTES];
            for (&limb, slot) in limbs
                .iter()
                .rev()
                .zip(bytes.chunks_exact_mut(ENCODED_LIMB_BYTES))
            {
                slot.copy_from_slice(&limb.to_le_bytes());
            }
            encoder.write_block(bytes)?;
        }
        encoder.finish()
    }
}
