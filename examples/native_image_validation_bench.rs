//! Allocation-free native-image envelope inspection microbenchmark.
//! Run: cargo run --release --example native_image_validation_bench -- 20000
//! Does NOT execute any generated native images.

use scarp::native_object::{
    emit_elf64_integer_kernel, emit_elf64_linux_executable, emit_pe32plus_uefi_application,
    emit_pe32plus_windows_executable, validate_native_image, NativeImageKind,
};
use std::{hint::black_box, time::Instant};

fn main() {
    let iterations: usize = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "20000".to_owned())
        .parse()
        .expect("iterations must be a positive integer");
    assert!(
        (1..=1_000_000).contains(&iterations),
        "iterations outside 1..=1,000,000"
    );

    let images = [
        (
            NativeImageKind::ElfRelocatable,
            emit_elf64_integer_kernel("bind a=12; bind b=a^7;").unwrap(),
        ),
        (
            NativeImageKind::ElfExecutable,
            emit_elf64_linux_executable("funcra main() -> integer { return 7; }", 1000, 4096)
                .unwrap()
                .image,
        ),
        (
            NativeImageKind::WindowsConsole,
            emit_pe32plus_windows_executable("funcra main() -> integer { return 7; }", 1000, 4096)
                .unwrap()
                .image,
        ),
        (
            NativeImageKind::UefiApplication,
            emit_pe32plus_uefi_application(
                "funcra main() -> integer { return 0; }",
                "main",
                1000,
                4096,
            )
            .unwrap()
            .image,
        ),
    ];
    println!("target,bytes,iterations,total_ns,ns_per_validation,estimated_mib_per_second");
    for (kind, image) in images {
        let info = validate_native_image(&image, kind).expect("generated image was rejected");
        assert!(info.executable_bytes > 0);
        let start = Instant::now();
        for _ in 0..iterations {
            black_box(validate_native_image(black_box(&image), black_box(kind)).unwrap());
        }
        let elapsed = start.elapsed();
        let nanos = elapsed.as_nanos();
        let seconds = elapsed.as_secs_f64();
        let mib_s = if seconds == 0.0 {
            0.0
        } else {
            (image.len() as f64 * iterations as f64) / (1024.0 * 1024.0 * seconds)
        };
        println!(
            "{kind:?},{},{iterations},{nanos},{:.2},{mib_s:.2}",
            image.len(),
            nanos as f64 / iterations as f64
        );
    }
}
