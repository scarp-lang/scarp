use scarp::bigint::{
    encoding::{DecodeLimits, EncodingError},
    file::{
        convert, convert_with_progress, FileConversion, FileError, FileLimits, FilePhase,
        FileResource,
    },
    BigInt,
};
use std::{
    fs,
    io::{self, BufReader, BufWriter, Cursor, Read, Write},
    ops::ControlFlow,
    path::PathBuf,
    process::Command,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Barrier,
    },
};

static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("scarp-codec-{}-{id}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self, file: &str) -> PathBuf {
        self.0.join(file)
    }

    fn no_stages(&self) {
        assert!(fs::read_dir(&self.0).unwrap().all(|entry| {
            !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".scarp-bigint-")
        }));
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn limit(bytes: usize) -> FileLimits {
    FileLimits {
        max_buffer_bytes: bytes,
        ..FileLimits::default()
    }
}

fn normalize(text: &str) -> String {
    let digits = text.trim_start_matches(['-', '+']).trim_start_matches('0');
    if digits.is_empty() {
        "0".to_owned()
    } else if text.starts_with('-') {
        format!("-{digits}")
    } else {
        digits.to_owned()
    }
}

fn oracle_encoding(text: &str) -> Vec<u8> {
    // Construct the fixture independently from published SCBIGV01 geometry.
    let value = normalize(text);
    let negative = value.starts_with('-');
    let digits = if value == "0" {
        ""
    } else {
        value.trim_start_matches('-')
    };
    let mut encoded = b"SCBIGV01".to_vec();
    encoded.extend([u8::from(negative), 0, 0, 0, 0, 0, 0, 0]);
    encoded.extend((digits.len() as u64).to_le_bytes());
    for group in digits.as_bytes().rchunks(9).rev() {
        let limb = std::str::from_utf8(group).unwrap().parse::<u32>().unwrap();
        encoded.extend(limb.to_le_bytes());
    }
    let hash = encoded.iter().fold(14695981039346656037_u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(1099511628211)
    });
    encoded.extend(hash.to_le_bytes());
    encoded
}

#[test]
fn file_stream_and_host_codec_share_one_canonical_format() {
    let scratch = Scratch::new();
    let input = scratch.path("निवेश.txt");
    let wire = scratch.path("मान.scbi");
    let output = scratch.path("परिणाम.txt");
    let large = format!("-0001{}012345678", "384601272".repeat(301));
    for value in [
        "0",
        "+0",
        "-0000",
        "-000009",
        "999999999",
        "+0001000000000",
        "7000000000000000000001",
        &large,
    ] {
        fs::write(&input, value).unwrap();
        let expected = oracle_encoding(value);
        for buffer in [13, 26, 131, 64 * 1024] {
            let encoded = convert(FileConversion::Encode, &input, &wire, limit(buffer)).unwrap();
            assert_eq!(fs::read(&wire).unwrap(), expected);
            let decoded = convert(FileConversion::Decode, &wire, &output, limit(buffer)).unwrap();
            assert_eq!(fs::read_to_string(&output).unwrap(), normalize(value));
            assert_eq!(encoded.output_bytes, expected.len() as u64);
            assert_eq!(decoded.result_digits, encoded.result_digits);
            assert!(encoded.buffer_bytes <= buffer && decoded.buffer_bytes <= buffer);
            assert_eq!(encoded.peak_temp_bytes, encoded.output_bytes);
            assert_eq!(decoded.peak_temp_bytes, decoded.output_bytes);
            fs::remove_file(&wire).unwrap();
            fs::remove_file(&output).unwrap();
        }
        let decoded =
            BigInt::read_encoding(&mut expected.as_slice(), DecodeLimits::default()).unwrap();
        assert_eq!(decoded.to_string(), normalize(value));
        let mut serialized = Vec::new();
        decoded.write_encoding(&mut serialized).unwrap();
        assert_eq!(serialized, expected);
    }
    scratch.no_stages();
}

#[test]
#[ignore = "opt-in ten-million-digit file conversion stress test"]
fn dense_ten_million_digit_round_trip_uses_fixed_buffer() {
    const DIGITS: u64 = 10_000_001;
    const GROUP: &[u8] = b"847209631";
    const GROUPS: usize = 1_111_111;
    const BUFFER: usize = 4095;

    let scratch = Scratch::new();
    let input = scratch.path("dense.txt");
    let wire = scratch.path("dense.scbi");
    let output = scratch.path("round-trip.txt");
    let block = GROUP.repeat(511);
    let each = block.len() / GROUP.len();
    let tail = &block[..GROUPS % each * GROUP.len()];
    let mut source = BufWriter::new(fs::File::create(&input).unwrap());
    source.write_all(b"-35").unwrap();
    for _ in 0..GROUPS / each {
        source.write_all(&block).unwrap();
    }
    source.write_all(tail).unwrap();
    source.into_inner().unwrap().sync_all().unwrap();

    let encoded = convert(FileConversion::Encode, &input, &wire, limit(BUFFER)).unwrap();
    let decoded = convert(FileConversion::Decode, &wire, &output, limit(BUFFER)).unwrap();
    assert_eq!(encoded.output_bytes, 32 + 4 * (GROUPS as u64 + 1));
    assert_eq!(decoded.input_bytes, encoded.output_bytes);
    assert_eq!(decoded.output_bytes, DIGITS + 1);
    for usage in [encoded, decoded] {
        assert_eq!(usage.result_digits, DIGITS);
        assert_eq!(usage.scratch_bytes, 0);
        assert_eq!(usage.peak_temp_bytes, usage.output_bytes);
        assert_eq!(usage.buffer_bytes, BUFFER);
    }

    let mut result = BufReader::new(fs::File::open(output).unwrap());
    let mut prefix = [0; 3];
    result.read_exact(&mut prefix).unwrap();
    assert_eq!(&prefix, b"-35");
    let mut buffer = vec![0; block.len()];
    for _ in 0..GROUPS / each {
        result.read_exact(&mut buffer).unwrap();
        assert_eq!(buffer, block);
    }
    result.read_exact(&mut buffer[..tail.len()]).unwrap();
    assert_eq!(&buffer[..tail.len()], tail);
    assert_eq!(result.read(&mut buffer).unwrap(), 0);
    scratch.no_stages();
}

struct SmallReads<'a> {
    cursor: &'a mut Cursor<Vec<u8>>,
    calls: usize,
}

impl Read for SmallReads<'_> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        self.calls += 1;
        if self.calls % 5 == 2 {
            return Err(io::ErrorKind::Interrupted.into());
        }
        let cap = bytes.len().min(3);
        self.cursor.read(&mut bytes[..cap])
    }
}

struct SmallWrites {
    bytes: Vec<u8>,
    calls: usize,
}

impl Write for SmallWrites {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.calls += 1;
        if self.calls % 5 == 3 {
            return Err(io::ErrorKind::Interrupted.into());
        }
        let length = bytes.len().min(2);
        self.bytes.extend_from_slice(&bytes[..length]);
        Ok(length)
    }

    fn flush(&mut self) -> io::Result<()> {
        panic!("the caller owns writer flushing");
    }
}

#[test]
fn framed_host_api_handles_short_transfers_and_keeps_the_stream_position() {
    let first = oracle_encoding("-276402713899775301000000000");
    let second = oracle_encoding("18446744073709551615");
    let mut input = Cursor::new([first.as_slice(), second.as_slice(), b"next"].concat());
    let a = BigInt::read_encoding(
        &mut SmallReads {
            cursor: &mut input,
            calls: 0,
        },
        DecodeLimits::default(),
    )
    .unwrap();
    let b = BigInt::read_encoding(
        &mut SmallReads {
            cursor: &mut input,
            calls: 0,
        },
        DecodeLimits::default(),
    )
    .unwrap();
    assert_eq!(input.position(), (first.len() + second.len()) as u64);
    let mut tail = Vec::new();
    input.read_to_end(&mut tail).unwrap();
    assert_eq!(tail, b"next");
    assert_eq!(a.to_string(), "-276402713899775301000000000");
    assert_eq!(b.to_string(), "18446744073709551615");

    let mut output = SmallWrites {
        bytes: Vec::new(),
        calls: 0,
    };
    a.write_encoding(&mut output).unwrap();
    b.write_encoding(&mut output).unwrap();
    assert_eq!(output.bytes, [first.as_slice(), second.as_slice()].concat());
}

#[test]
fn codec_rejects_bad_header_limbs_sign_trailer_and_length_without_a_file() {
    let scratch = Scratch::new();
    let wire = scratch.path("value.scbi");
    let output = scratch.path("out.txt");
    let canonical = oracle_encoding("900000000000000000000");
    let mut mutations = Vec::new();
    for (index, bad) in [
        (0, b'x'),
        (7, b'2'),
        (8, 2),
        (12, 1),
        (16, 19),
        (24, 0),
        (28, 22),
    ] {
        let mut changed = canonical.clone();
        changed[index] = bad;
        mutations.push(changed);
    }
    let mut bad_limb = canonical.clone();
    bad_limb[28..32].copy_from_slice(&1_000_000_000_u32.to_le_bytes());
    mutations.push(bad_limb);
    let mut negative_zero = oracle_encoding("0");
    negative_zero[8] = 1;
    mutations.push(negative_zero);
    for length in 0..canonical.len() {
        mutations.push(canonical[..length].to_vec());
    }
    for bytes in mutations {
        let error =
            BigInt::read_encoding(&mut bytes.as_slice(), DecodeLimits::default()).unwrap_err();
        assert!(matches!(error, EncodingError::Invalid { .. }), "{error}");
        fs::write(&wire, bytes).unwrap();
        let error = convert(FileConversion::Decode, &wire, &output, limit(13)).unwrap_err();
        assert!(
            matches!(error, FileError::Encoding(EncodingError::Invalid { .. })),
            "{error}"
        );
        assert!(!output.exists());
        scratch.no_stages();
    }
    fs::write(&wire, [canonical.as_slice(), b"tail"].concat()).unwrap();
    let error = convert(FileConversion::Decode, &wire, &output, limit(26)).unwrap_err();
    assert!(matches!(
        error,
        FileError::Encoding(EncodingError::Invalid {
            problem: "trailing bytes",
            ..
        })
    ));
    assert!(!output.exists());
}

#[test]
fn host_read_preflights_limits_before_touching_limbs() {
    let bytes = oracle_encoding("1234567890000000005");
    for (limits, expected) in [
        (
            DecodeLimits {
                max_digits: 18,
                max_payload_bytes: 12,
            },
            "digit",
        ),
        (
            DecodeLimits {
                max_digits: 19,
                max_payload_bytes: 11,
            },
            "bytes",
        ),
    ] {
        let mut input = Cursor::new(&bytes);
        let error = BigInt::read_encoding(&mut input, limits).unwrap_err();
        match expected {
            "digit" => assert!(matches!(
                error,
                EncodingError::DigitLimit {
                    required: 19,
                    limit: 18
                }
            )),
            _ => assert!(matches!(
                error,
                EncodingError::PayloadLimit {
                    required: 12,
                    limit: 11
                }
            )),
        }
        assert_eq!(input.position(), 24);
    }
    let value = BigInt::read_encoding(
        &mut bytes.as_slice(),
        DecodeLimits {
            max_digits: 19,
            max_payload_bytes: 12,
        },
    )
    .unwrap();
    assert_eq!(value.payload_bytes(), 12);

    let mut zero = oracle_encoding("0");
    zero[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
    let err = BigInt::read_encoding(&mut zero.as_slice(), DecodeLimits::default()).unwrap_err();
    assert!(matches!(
        err,
        EncodingError::DigitLimit {
            required: u64::MAX,
            ..
        }
    ));
}

#[test]
fn file_conversion_enforces_exact_input_output_temp_and_buffer_limits() {
    let scratch = Scratch::new();
    let decimal = scratch.path("decimal");
    let wire = scratch.path("wire");
    let result = scratch.path("result");
    let text = "-000003000000000005";
    let encoded = oracle_encoding(text);
    fs::write(&decimal, text).unwrap();
    fs::write(&wire, &encoded).unwrap();
    for (operation, source, input, output) in [
        (FileConversion::Encode, &decimal, text.len(), encoded.len()),
        (
            FileConversion::Decode,
            &wire,
            encoded.len(),
            normalize(text).len(),
        ),
    ] {
        let exact = FileLimits {
            max_input_bytes: input as u64,
            max_output_bytes: output as u64,
            max_temp_bytes: output as u64,
            max_buffer_bytes: 13,
        };
        convert(operation, source, &result, exact).unwrap();
        fs::remove_file(&result).unwrap();
        for (short, resource) in [
            (
                FileLimits {
                    max_input_bytes: exact.max_input_bytes - 1,
                    ..exact
                },
                FileResource::InputBytes,
            ),
            (
                FileLimits {
                    max_output_bytes: exact.max_output_bytes - 1,
                    ..exact
                },
                FileResource::OutputBytes,
            ),
            (
                FileLimits {
                    max_temp_bytes: exact.max_temp_bytes - 1,
                    ..exact
                },
                FileResource::TemporaryBytes,
            ),
            (
                FileLimits {
                    max_buffer_bytes: 12,
                    ..exact
                },
                FileResource::BufferBytes,
            ),
        ] {
            let error = convert(operation, source, &result, short).unwrap_err();
            assert!(
                matches!(error, FileError::Limit { resource: actual, .. } if actual == resource)
            );
            assert!(!result.exists());
            scratch.no_stages();
        }
    }
}

#[test]
fn cancellation_and_input_change_preserve_the_destination() {
    let scratch = Scratch::new();
    let decimal = scratch.path("decimal");
    let wire = scratch.path("wire");
    let result = scratch.path("result");
    let text = "-309094854012325080101239584298589";
    fs::write(&decimal, text).unwrap();
    fs::write(&wire, oracle_encoding(text)).unwrap();
    for (operation, source) in [
        (FileConversion::Encode, &decimal),
        (FileConversion::Decode, &wire),
    ] {
        for phase in [
            FilePhase::ReadInputs,
            FilePhase::Arithmetic,
            FilePhase::Publish,
        ] {
            let error = convert_with_progress(operation, source, &result, limit(13), |progress| {
                if progress.phase == phase
                    && (phase != FilePhase::Arithmetic || progress.completed > 0)
                {
                    return ControlFlow::Break(());
                }
                ControlFlow::Continue(())
            })
            .unwrap_err();
            assert!(matches!(error, FileError::Cancelled));
            assert!(!result.exists());
            scratch.no_stages();
        }
        let original = fs::read(source).unwrap();
        let error = convert_with_progress(operation, source, &result, limit(13), |progress| {
            if progress.phase == FilePhase::Publish {
                fs::OpenOptions::new()
                    .append(true)
                    .open(source)
                    .unwrap()
                    .write_all(b"0")
                    .unwrap();
            }
            ControlFlow::Continue(())
        })
        .unwrap_err();
        assert!(matches!(error, FileError::InputChanged { .. }));
        assert!(!result.exists());
        scratch.no_stages();
        fs::write(source, original).unwrap();
    }
}

#[test]
fn concurrent_conversion_preserves_exactly_one_complete_file() {
    let scratch = Scratch::new();
    let a = scratch.path("a.txt");
    let b = scratch.path("b.txt");
    let wire = scratch.path("result");
    fs::write(&a, "333444555666777888999").unwrap();
    fs::write(&b, "-99988877766655544433322").unwrap();
    let barrier = Barrier::new(2);
    let (a_won, b_won) = std::thread::scope(|scope| {
        let first = scope.spawn(|| {
            convert_with_progress(FileConversion::Encode, &a, &wire, limit(13), |p| {
                if p.phase == FilePhase::Publish {
                    barrier.wait();
                }
                ControlFlow::Continue(())
            })
        });
        let second = convert_with_progress(FileConversion::Encode, &b, &wire, limit(13), |p| {
            if p.phase == FilePhase::Publish {
                barrier.wait();
            }
            ControlFlow::Continue(())
        });
        (first.join().unwrap(), second)
    });
    assert_ne!(a_won.is_ok(), b_won.is_ok());
    let expected = if a_won.is_ok() {
        "333444555666777888999"
    } else {
        "-99988877766655544433322"
    };
    assert_eq!(fs::read(&wire).unwrap(), oracle_encoding(expected));
    assert!(
        matches!(a_won.err().or(b_won.err()).unwrap(), FileError::Io { source, .. }
        if source.kind() == io::ErrorKind::AlreadyExists)
    );
    scratch.no_stages();
}

#[test]
fn cli_conversion_reports_stats_and_rejects_an_invalid_decimal_atomically() {
    let scratch = Scratch::new();
    fs::write(scratch.path("-decimal.txt"), "-00100000000001").unwrap();
    let cli = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_scarp"))
            .current_dir(&scratch.0)
            .args(args)
            .output()
            .unwrap()
    };
    let encoded = cli(&[
        "bigint",
        "encode",
        "--stats",
        "--max-buffer-bytes",
        "13",
        "--",
        "-decimal.txt",
        "number.scbi",
    ]);
    assert!(encoded.status.success(), "{:?}", encoded.stderr);
    assert!(String::from_utf8(encoded.stdout)
        .unwrap()
        .contains("\"buffer_bytes\":13"));
    let decoded = cli(&["bigint", "decode", "number.scbi", "result.txt"]);
    assert!(decoded.status.success(), "{:?}", decoded.stderr);
    assert!(decoded.stdout.is_empty());
    assert_eq!(
        fs::read_to_string(scratch.path("result.txt")).unwrap(),
        "-100000000001"
    );
    let exists = cli(&["bigint", "decode", "number.scbi", "result.txt"]);
    assert_eq!(exists.status.code(), Some(1));
    let wrong = cli(&[
        "bigint",
        "encode",
        "--max-limb-steps",
        "5",
        "-decimal.txt",
        "other",
    ]);
    assert_eq!(wrong.status.code(), Some(2));
    fs::write(scratch.path("bad.txt"), "345\n").unwrap();
    let bad = cli(&["bigint", "encode", "bad.txt", "other"]);
    assert_eq!(bad.status.code(), Some(1));
    assert!(!scratch.path("other").exists());
    scratch.no_stages();
}
