//! Atomic, no-overwrite output for already compiled native images and objects.

use std::{
    fs::File,
    io::{self, Write},
    path::Path,
};

use super::{validate_native_image, NativeImageKind};
use crate::output_stage::OutputStage;

/// Write an emitted Linux x86-64 ELF64 relocatable object at a new path.
///
/// After checking the native envelope, the writer stages the complete object in the
/// output directory and publishes it with an atomic no-overwrite hard link.
/// An existing file, directory or symlink at the output path is preserved.
/// A filesystem that does not support hard links returns an I/O error.
/// Envelope checks cover container structure, not instruction semantics.
pub fn write_elf64_object_new(destination: impl AsRef<Path>, object: &[u8]) -> io::Result<()> {
    validate_native_image(object, NativeImageKind::ElfRelocatable)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
    publish_object(destination.as_ref(), |file| file.write_all(object))
}

/// Atomically publish raw native code at a new path.
pub fn write_flat_entry_new(destination: impl AsRef<Path>, bytes: &[u8]) -> io::Result<()> {
    if bytes.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "flat code is empty",
        ));
    }
    publish_object(destination.as_ref(), |file| file.write_all(bytes))
}

/// Publish a Linux executable image at a new path. On Unix the staged file
/// receives execute permission before it becomes visible at the destination.
pub fn write_elf64_linux_executable_new(
    destination: impl AsRef<Path>,
    image: &[u8],
) -> io::Result<()> {
    validate_native_image(image, NativeImageKind::ElfExecutable)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
    publish_object(destination.as_ref(), |file| {
        file.write_all(image)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(std::fs::Permissions::from_mode(0o755))?;
        }
        Ok(())
    })
}

/// Atomically publish a Windows x86-64 PE32+ console executable.
pub fn write_pe32plus_windows_executable_new(
    destination: impl AsRef<Path>,
    image: &[u8],
) -> io::Result<()> {
    validate_native_image(image, NativeImageKind::WindowsConsole)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
    publish_object(destination.as_ref(), |file| file.write_all(image))
}

/// Publish an emitted x86-64 PE32+ UEFI application at a new path.
/// The envelope check does not validate firmware behavior or permit execution.
pub fn write_pe32plus_uefi_application_new(
    destination: impl AsRef<Path>,
    image: &[u8],
) -> io::Result<()> {
    validate_native_image(image, NativeImageKind::UefiApplication)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
    publish_object(destination.as_ref(), |file| file.write_all(image))
}

fn publish_object(
    destination: &Path,
    write_object: impl FnOnce(&mut File) -> io::Result<()>,
) -> io::Result<()> {
    let stage = OutputStage::create(destination, "object")?;
    {
        let mut file = stage.open_output()?;
        write_object(&mut file)?;
        file.sync_all()?;
    }
    // hard_link has an atomic create-if-absent contract. A rename fallback
    // would overwrite existing output on some hosts.
    stage.publish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, path::PathBuf};

    #[test]
    fn failed_write_does_not_expose_partial_bytes_or_leave_staging() {
        let sandbox =
            std::env::temp_dir().join(format!("scarp-object-write-failure-{}", std::process::id()));
        fs::create_dir(&sandbox).unwrap();
        struct Remove(PathBuf);
        impl Drop for Remove {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Remove(sandbox.clone());
        let output = sandbox.join("destination.o");
        let result = publish_object(&output, |file| {
            file.write_all(b"staged prefix")?;
            assert!(matches!(
                fs::symlink_metadata(&output).unwrap_err().kind(),
                io::ErrorKind::NotFound
            ));
            Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "injected write error",
            ))
        });
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::WriteZero);
        assert_eq!(fs::read_dir(&sandbox).unwrap().count(), 0);
    }
}
