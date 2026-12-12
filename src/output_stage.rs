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

    pub(crate) fn require_available(&self, bytes: u64) -> io::Result<()> {
        crate::output_space::require_available(&self.directory, bytes)
    }

    /// Fail before a long staged write if this volume cannot create links.
    /// This does not reserve storage or predict destination changes during execution.
    pub(crate) fn probe_publish_support(&self) -> io::Result<()> {
        let probe = self.directory.join("publish-probe");
        fs::hard_link(self.directory.join(OUTPUT), &probe)?;
        fs::remove_file(probe)
    }

    /// The caller flushes, syncs and closes the staged file before publishing.
    pub(crate) fn publish(&self) -> io::Result<()> {
        fs::hard_link(self.directory.join(OUTPUT), &self.destination)
    }
}

impl Drop for OutputStage {
    fn drop(&mut self) {
        // Clean up only this call's staging paths. The destination is a distinct link.
        let _ = fs::remove_file(self.directory.join("publish-probe"));
        let _ = fs::remove_file(self.directory.join(OUTPUT));
        let _ = fs::remove_file(self.directory.join(SCRATCH));
        let _ = fs::remove_dir(&self.directory);
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::{io::Write, os::unix::fs::symlink};

    #[test]
    fn atomic_publish_refuses_late_file_and_dangling_symlink() {
        let root = std::env::current_dir().unwrap();
        let reserve = OutputStage::create(&root.join("test-output-space"), "test").unwrap();
        let dest = reserve.directory.join("final.txt");
        let stage = OutputStage::create(&dest, "output").unwrap();
        let bytes = "one\n世界\nlast".as_bytes();
        let mut file = stage.open_output().unwrap();
        stage.probe_publish_support().unwrap();
        file.write_all(bytes).unwrap();
        file.sync_all().unwrap();
        drop(file);

        fs::write(&dest, b"new owner").unwrap();
        assert_eq!(
            stage.publish().unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        assert_eq!(fs::read(&dest).unwrap(), b"new owner");
        fs::remove_file(&dest).unwrap();

        symlink("missing", &dest).unwrap();
        assert_eq!(
            stage.publish().unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        assert_eq!(fs::read_link(&dest).unwrap(), Path::new("missing"));
        fs::remove_file(&dest).unwrap();

        stage.publish().unwrap();
        drop(stage);
        assert_eq!(fs::read(&dest).unwrap(), bytes);
        fs::remove_file(&dest).unwrap();
    }
}
