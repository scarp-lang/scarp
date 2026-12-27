//! Same-filesystem staging for atomic create-if-absent output.

use std::{
    fs::{self, DirBuilder, File, OpenOptions},
    io,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT_STAGE: AtomicUsize = AtomicUsize::new(0);
const STAGE_ATTEMPTS: usize = 64;
const OUTPUT: &str = "result";
const SCRATCH: &str = "scratch";

pub(crate) struct OutputStage {
    directory: PathBuf,
    destination: PathBuf,
}

impl OutputStage {
    pub(crate) fn create(destination: &Path, label: &str) -> io::Result<Self> {
        let destination_name = destination.file_name().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "expected an output filename")
        })?;
        let parent = destination
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let mut builder = DirBuilder::new();
        builder.recursive(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        for _ in 0..STAGE_ATTEMPTS {
            let nonce = NEXT_STAGE.fetch_add(1, Ordering::Relaxed);
            let name = format!(".scarp-{label}-{}-{nonce}.tmp", std::process::id());
            // Account for ordinary case-insensitive and trailing-dot aliases.
            if destination_name
                .to_string_lossy()
                .trim_end_matches(['.', ' '])
                .eq_ignore_ascii_case(&name)
            {
                continue;
            }
            let directory = parent.join(name);
            match builder.create(&directory) {
                Ok(()) => {
                    return Ok(Self {
                        directory,
                        destination: destination.to_path_buf(),
                    });
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "unable to reserve an output staging directory",
        ))
    }

    pub(crate) fn open_output(&self) -> io::Result<File> {
        self.open(OUTPUT, false)
    }

    pub(crate) fn open_scratch(&self) -> io::Result<File> {
        self.open(SCRATCH, true)
    }

    fn open(&self, name: &str, read: bool) -> io::Result<File> {
        OpenOptions::new()
            .read(read)
            .write(true)
            .create_new(true)
            .open(self.directory.join(name))
    }

    /// The caller flushes, syncs and closes the staged file before publishing.
    pub(crate) fn publish(&self) -> io::Result<()> {
        fs::hard_link(self.directory.join(OUTPUT), &self.destination).map_err(publish_error)
    }
}

/// Only annotate unsupported hard links; a collision, a missing path or a
/// failed permission check must retain its original diagnostic and behavior.
fn publish_error(error: io::Error) -> io::Error {
    let unsupported = error.kind() == io::ErrorKind::Unsupported;
    #[cfg(windows)]
    // The Windows filesystem or redirector can report the operation as
    // ERROR_INVALID_FUNCTION (1) or ERROR_NOT_SUPPORTED (50).
    let unsupported = unsupported || matches!(error.raw_os_error(), Some(1 | 50));
    if unsupported {
        io::Error::new(error.kind(), HardLinkUnavailable(error))
    } else {
        error
    }
}

#[derive(Debug)]
struct HardLinkUnavailable(io::Error);

impl std::fmt::Display for HardLinkUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "atomic output publication requires a hard link; use an output directory on a filesystem that supports hard links: {}",
            self.0
        )
    }
}

impl std::error::Error for HardLinkUnavailable {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.0)
    }
}

impl Drop for OutputStage {
    fn drop(&mut self) {
        // Clean up only this call's staging paths. The destination is a distinct link.
        let _ = fs::remove_file(self.directory.join(OUTPUT));
        let _ = fs::remove_file(self.directory.join(SCRATCH));
        let _ = fs::remove_dir(&self.directory);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_publication_retains_error_kind_and_cause() {
        let wrapped = publish_error(io::Error::new(
            io::ErrorKind::Unsupported,
            "injected unsupported action",
        ));
        assert_eq!(wrapped.kind(), io::ErrorKind::Unsupported);
        let message = wrapped.to_string();
        assert!(message.contains("atomic output publication requires a hard link"));
        assert!(message.contains("use an output directory"));
        assert!(message.contains("injected unsupported action"));
        let cause = wrapped
            .get_ref()
            .and_then(|value| value.downcast_ref::<HardLinkUnavailable>())
            .unwrap();
        assert_eq!(cause.0.kind(), io::ErrorKind::Unsupported);
    }

    #[test]
    fn other_publication_errors_are_not_rewritten() {
        for kind in [
            io::ErrorKind::AlreadyExists,
            io::ErrorKind::PermissionDenied,
            io::ErrorKind::NotFound,
        ] {
            let error = publish_error(io::Error::new(kind, "untouched"));
            assert_eq!(error.kind(), kind);
            assert_eq!(error.to_string(), "untouched");
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_unsupported_operation_retains_raw_platform_cause() {
        for code in [1, 50] {
            let original = io::Error::from_raw_os_error(code);
            let original_kind = original.kind();
            let wrapped = publish_error(original);
            assert_eq!(wrapped.kind(), original_kind);
            let cause = wrapped
                .get_ref()
                .and_then(|value| value.downcast_ref::<HardLinkUnavailable>())
                .unwrap();
            assert_eq!(cause.0.raw_os_error(), Some(code));
        }
    }
}
