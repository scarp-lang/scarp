//! Minimal, offline, explicit Scarp project manifest and scaffolding.
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
};

pub const MANIFEST: &str = "Scarp.project";
pub const MANIFEST_V2: &str = "scarp.project";
const MAX_MANIFEST_BYTES: u64 = 4096;
const STARTER: &[u8] = b"print(\"Hello from Scarp!\");\n";

/// Create a project with the canonical lowercase `scarp.project` v2 manifest.
/// Alias `init` to keep a single secure non-overwriting scaffolding path.
pub fn create(directory: &Path) -> Result<(), String> {
    init(directory)
}

/// Initialize a new project using the declarative `scarp.project` format.
///
/// `create` now uses this same v2 workflow; old uppercase manifests remain readable.
/// Refuse existing directories; clean up only paths created by this call.
pub fn init(directory: &Path) -> Result<(), String> {
    let name = directory
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or("project directory must have a UTF-8 name")?;
    if !crate::project_manifest::valid_name(name) {
        return Err("project name must be 1..96 UTF-8 bytes without separators or controls".into());
    }
    fs::create_dir(directory).map_err(|error| {
        format!(
            "could not create project directory '{}': {error}",
            directory.display()
        )
    })?;
    let mut created_files = Vec::new();
    let mut created_directories = Vec::new();
    let result = (|| -> Result<(), String> {
        for sub in ["src", "tests", "examples"] {
            let path = directory.join(sub);
            fs::create_dir(&path)
                .map_err(|error| format!("could not create '{}': {error}", path.display()))?;
            created_directories.push(path);
        }
        let escaped_name = name.replace('"', "\\\"");
        let manifest = format!(
            "project \"{escaped_name}\" {{\n    version: \"0.1.0\"\n    entry: \"src/main.srp\"\n    type: \"application\"\n    dependencies {{}}\n}}\n"
        );
        let readme = format!(
            "# {name}\n\nA Scarp application.\n\nRun from the project directory:\n\n```sh\nscarp verify .\nscarp run .\n```\n\nThe project is defined by `scarp.project`. No dependencies are installed.\n"
        );
        let files: [(&str, &[u8]); 4] = [
            (MANIFEST_V2, manifest.as_bytes()),
            ("src/main.srp", STARTER),
            ("README.md", readme.as_bytes()),
            (".gitignore", b"/target/\n"),
        ];
        for (name, contents) in files {
            let path = directory.join(name);
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
                .map_err(|error| format!("could not create '{}': {error}", path.display()))?;
            created_files.push(path.clone());
            file.write_all(contents)
                .map_err(|error| format!("could not write '{}': {error}", path.display()))?;
        }
        Ok(())
    })();
    if result.is_err() {
        for file in created_files.iter().rev() {
            let _ = fs::remove_file(file);
        }
        for dir in created_directories.iter().rev() {
            let _ = fs::remove_dir(dir);
        }
        // Nonrecursive: never remove another process's foreign content.
        let _ = fs::remove_dir(directory);
    }
    result
}

/// A validated project snapshot. Relative labels come from a single bounded
/// manifest read; the canonical entrypoint must remain inside the project.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectInfo {
    pub root: PathBuf,
    pub name: String,
    pub version: Option<String>,
    pub entry: String,
    pub kind: String,
    pub format: &'static str,
    pub manifest_filename: &'static str,
    pub entry_path: PathBuf,
}

// Keep manifest validation tied to the opened ordinary file. The identity
// comparison is defense in depth for trusted directories, not atomic isolation.
fn checked_manifest_metadata(
    path: &Path,
    file: &File,
    before: &fs::Metadata,
) -> Result<fs::Metadata, String> {
    let opened = file
        .metadata()
        .map_err(|error| format!("could not stat {MANIFEST}: {error}"))?;
    let current = fs::symlink_metadata(path)
        .map_err(|error| format!("could not stat {MANIFEST}: {error}"))?;
    if !opened.is_file() || !current.file_type().is_file() {
        return Err("project manifest must be an ordinary file, not a symlink".into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if opened.dev() != before.dev()
            || opened.ino() != before.ino()
            || opened.dev() != current.dev()
            || opened.ino() != current.ino()
        {
            return Err("project manifest changed during open".into());
        }
    }
    #[cfg(not(unix))]
    let _ = before;
    Ok(opened)
}

/// An absent manifest permits a CLI fallback; an unreadable one does not.
/// Leave the precise error and ordinary-file checks to the project resolver.
pub fn has_manifest_candidate(root: &Path) -> bool {
    manifest_candidate(|name| fs::symlink_metadata(root.join(name)).map(|_| ()))
}

fn manifest_candidate(probe: impl Fn(&str) -> std::io::Result<()>) -> bool {
    for name in [MANIFEST_V2, MANIFEST] {
        match probe(name) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            _ => return true,
        }
    }
    false
}

// Fall back to the legacy spelling only when the preferred path is absent.
// Carry the successful metadata lookup into the ordinary-file checks.
fn select_manifest(
    root: &Path,
    metadata: impl Fn(&Path) -> std::io::Result<fs::Metadata>,
) -> Result<(PathBuf, fs::Metadata), String> {
    let preferred = root.join(MANIFEST_V2);
    match metadata(&preferred) {
        Ok(found) => Ok((preferred, found)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let legacy = root.join(MANIFEST);
            let found = metadata(&legacy)
                .map_err(|error| format!("could not open {MANIFEST_V2} or {MANIFEST}: {error}"))?;
            Ok((legacy, found))
        }
        Err(error) => Err(format!("could not open {MANIFEST_V2}: {error}")),
    }
}

#[derive(Debug)]
pub enum ProjectError {
    Other(String),
    Syntax {
        error: crate::project_manifest::SyntaxError,
        filename: &'static str,
        bom_bytes: usize,
    },
}

impl From<String> for ProjectError {
    fn from(value: String) -> Self {
        Self::Other(value)
    }
}

impl From<&str> for ProjectError {
    fn from(value: &str) -> Self {
        Self::Other(value.into())
    }
}

impl ProjectError {
    pub fn report(&self, out: &mut impl Write, json: bool) -> u8 {
        use scarp::diagnostics::{self, Location, Span};
        let _ = match self {
            Self::Other(message) if json => diagnostics::write_json_message(message, None, out),
            Self::Other(message) => writeln!(out, "error: {message}"),
            Self::Syntax {
                error,
                filename,
                bom_bytes,
            } if json => {
                // The parser excludes the BOM from its grammar and text
                // message. Transport positions refer to bytes on disk.
                let location = |mut value: Location| {
                    if *bom_bytes != 0 && value.line == 1 {
                        value.column += 1;
                    }
                    value
                };
                diagnostics::write_json_positioned_message(
                    &error.to_string(),
                    filename,
                    Span::new(error.span.start + bom_bytes, error.span.end + bom_bytes),
                    location(error.start),
                    location(error.end),
                    out,
                )
            }
            Self::Syntax { error, .. } => writeln!(out, "error: {error}"),
        };
        1
    }
}

/// Read the same strictly bounded project manifest used by run/verify, with no
/// source execution, imports, network access or dependency installation.
///
/// Returns validated metadata only after checking the canonical entrypoint.
pub fn info(directory: &Path) -> Result<ProjectInfo, ProjectError> {
    let root = fs::canonicalize(directory)
        .map_err(|error| format!("could not open project '{}': {error}", directory.display()))?;
    if !root.is_dir() {
        return Err("project path must be a directory".into());
    }
    // Prefer the new filename; on case-insensitive filesystems a legacy
    // Scarp.project may resolve at both spellings, so the format is selected
    // from the file's actual content instead of filename case alone.
    let (manifest_path, link_meta) = select_manifest(&root, |path| fs::symlink_metadata(path))?;
    if link_meta.file_type().is_symlink() || !link_meta.file_type().is_file() {
        return Err("project manifest must be an ordinary file, not a symlink".into());
    }
    let file = File::open(&manifest_path)
        .map_err(|error| format!("could not read {MANIFEST}: {error}"))?;
    if checked_manifest_metadata(&manifest_path, &file, &link_meta)?.len() > MAX_MANIFEST_BYTES {
        return Err("project manifest exceeds 4096 bytes".into());
    }
    let mut bytes = Vec::new();
    file.take(MAX_MANIFEST_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("could not read {MANIFEST}: {error}"))?;
    if bytes.len() as u64 > MAX_MANIFEST_BYTES {
        return Err("project manifest exceeds 4096 bytes".into());
    }
    let content = std::str::from_utf8(&bytes).map_err(|_| "project manifest must be UTF-8")?;
    // Editors may save UTF-8 manifests with a single leading BOM. Keep it
    // inside the raw byte limit, but out of format detection and grammar.
    let grammar = content.strip_prefix('\u{feff}').unwrap_or(content);
    let bom_bytes = content.len() - grammar.len();
    let content = grammar;
    let syntax_error = |error| ProjectError::Syntax {
        error,
        filename: if manifest_path.file_name() == Some(std::ffi::OsStr::new(MANIFEST)) {
            MANIFEST
        } else {
            MANIFEST_V2
        },
        bom_bytes,
    };
    let (name, version, entry, kind, format, manifest_filename) = if content
        .starts_with("scarp-project:")
    {
        let (name, entry) = crate::project_manifest::parse_legacy(content).map_err(syntax_error)?;
        (
            name.to_owned(),
            None,
            entry.to_owned(),
            "application".to_owned(),
            "legacy-v1",
            MANIFEST,
        )
    } else {
        let manifest = crate::project_manifest::parse(content).map_err(syntax_error)?;
        (
            manifest.name,
            Some(manifest.version),
            manifest.entry,
            manifest.kind,
            "v2",
            MANIFEST_V2,
        )
    };
    let target = fs::canonicalize(root.join(&entry))
        .map_err(|error| format!("could not open project entry '{entry}': {error}"))?;
    if !target.starts_with(&root) {
        return Err("project entry resolves outside the project directory".into());
    }
    if !target.is_file() {
        return Err("project entry must be an existing .srp file".into());
    }
    Ok(ProjectInfo {
        root,
        name,
        version,
        entry,
        kind,
        format,
        manifest_filename,
        entry_path: target,
    })
}

#[cfg(test)]
mod manifest_selection_tests {
    use super::*;
    use std::{cell::RefCell, io::ErrorKind};

    #[test]
    fn discovery_falls_back_only_after_two_absent_manifest_paths() {
        use std::{cell::RefCell, io::ErrorKind};

        for (preferred, legacy, found, probes) in [
            (None, None, true, 1),
            (Some(ErrorKind::PermissionDenied), None, true, 1),
            (Some(ErrorKind::InvalidData), None, true, 1),
            (Some(ErrorKind::NotFound), None, true, 2),
            (
                Some(ErrorKind::NotFound),
                Some(ErrorKind::PermissionDenied),
                true,
                2,
            ),
            (
                Some(ErrorKind::NotFound),
                Some(ErrorKind::NotFound),
                false,
                2,
            ),
        ] {
            let names = RefCell::new(Vec::new());
            let observed = manifest_candidate(|name| {
                let kind = match name {
                    MANIFEST_V2 => preferred,
                    MANIFEST => legacy,
                    _ => panic!("unexpected manifest candidate"),
                };
                names.borrow_mut().push(name.to_owned());
                kind.map_or(Ok(()), |kind| Err(kind.into()))
            });
            assert_eq!(observed, found);
            assert_eq!(*names.borrow(), [MANIFEST_V2, MANIFEST][..probes]);
        }
    }

    #[test]
    fn preferred_manifest_wins_without_a_second_lookup() {
        let root = Path::new("project");
        let (selected, _) = select_manifest(root, |path| {
            assert_eq!(path, root.join(MANIFEST_V2).as_path());
            fs::metadata(".")
        })
        .unwrap();
        assert_eq!(selected, root.join(MANIFEST_V2));
    }

    #[test]
    fn missing_preferred_manifest_uses_legacy() {
        let root = Path::new("project");
        let calls = RefCell::new(Vec::new());
        let (selected, _) = select_manifest(root, |path| {
            calls.borrow_mut().push(path.to_path_buf());
            if path == root.join(MANIFEST_V2).as_path() {
                Err(ErrorKind::NotFound.into())
            } else {
                assert_eq!(path, root.join(MANIFEST).as_path());
                fs::metadata(".")
            }
        })
        .unwrap();
        assert_eq!(selected, root.join(MANIFEST));
        assert_eq!(
            calls.into_inner(),
            vec![root.join(MANIFEST_V2), root.join(MANIFEST)]
        );
    }

    #[test]
    fn preferred_lookup_errors_do_not_trigger_legacy_fallback() {
        let root = Path::new("project");
        for kind in [ErrorKind::PermissionDenied, ErrorKind::Other] {
            let error = select_manifest(root, |path| {
                assert_eq!(path, root.join(MANIFEST_V2).as_path());
                Err(std::io::Error::new(kind, "preferred lookup failed"))
            })
            .unwrap_err();
            assert!(error.contains("could not open scarp.project:"), "{error}");
            assert!(error.contains("preferred lookup failed"), "{error}");
        }
    }

    #[test]
    fn missing_both_manifests_reports_both_spellings() {
        let root = Path::new("project");
        let calls = RefCell::new(Vec::new());
        let error = select_manifest(root, |path| {
            calls.borrow_mut().push(path.to_path_buf());
            Err(ErrorKind::NotFound.into())
        })
        .unwrap_err();
        assert!(error.contains("scarp.project or Scarp.project"), "{error}");
        assert_eq!(
            calls.into_inner(),
            vec![root.join(MANIFEST_V2), root.join(MANIFEST)]
        );
    }
}

#[cfg(all(test, unix))]
mod manifest_identity_tests {
    use super::*;
    use std::os::unix::fs::symlink;

    #[test]
    fn rejects_replaced_manifest_and_symlink_after_open() {
        let directory =
            std::env::temp_dir().join(format!("scarp-manifest-handle-{}", std::process::id()));
        fs::create_dir(&directory).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_file(self.0.join(MANIFEST_V2));
                let _ = fs::remove_file(self.0.join("original"));
                let _ = fs::remove_dir(&self.0);
            }
        }
        let _cleanup = Cleanup(directory.clone());
        let path = directory.join(MANIFEST_V2);
        let moved = directory.join("original");
        fs::write(&path, "original").unwrap();
        let before = fs::symlink_metadata(&path).unwrap();
        let file = File::open(&path).unwrap();
        assert!(checked_manifest_metadata(&path, &file, &before).is_ok());
        fs::rename(&path, &moved).unwrap();
        fs::write(&path, "replacement").unwrap();
        assert!(checked_manifest_metadata(&path, &file, &before).is_err());
        fs::remove_file(&path).unwrap();
        symlink(&moved, &path).unwrap();
        assert!(checked_manifest_metadata(&path, &file, &before).is_err());
    }
}
