//! Read-only output of validated local project metadata.
//!
//! Keep this schema independent of debug output and avoid adding third-party
//! serializers to Scarp's zero-dependency compiler.

use std::io::{self, Write};

use super::project::ProjectInfo;
use crate::json::string;

/// Stable schema 1 for tooling, or a readable summary for interactive use.
/// Output includes only validated manifest fields and contained entry labels,
/// never source code, absolute host paths or an inferred dependency graph.
pub fn write(info: &ProjectInfo, stdout: &mut impl Write, json: bool) -> io::Result<()> {
    if json {
        stdout.write_all(b"{\"schema_version\":1,\"name\":")?;
        string(stdout, &info.name)?;
        stdout.write_all(b",\"version\":")?;
        if let Some(version) = &info.version {
            string(stdout, version)?;
        } else {
            stdout.write_all(b"null")?;
        }
        for (name, value) in [
            ("type", info.kind.as_str()),
            ("entry", info.entry.as_str()),
            ("manifest", info.manifest_filename),
            ("format", info.format),
        ] {
            write!(stdout, ",\"{name}\":")?;
            string(stdout, value)?;
        }
        stdout.write_all(b"}\n")
    } else {
        writeln!(stdout, "Name: {}", info.name)?;
        writeln!(
            stdout,
            "Version: {}",
            info.version.as_deref().unwrap_or("unspecified")
        )?;
        writeln!(stdout, "Type: {}", info.kind)?;
        writeln!(
            stdout,
            "Manifest: {} ({})",
            info.manifest_filename, info.format
        )?;
        writeln!(stdout, "Entry: {}", info.entry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn example() -> ProjectInfo {
        ProjectInfo {
            root: PathBuf::from("ignored"),
            name: "unicode हिंदी \"quoted\"".into(),
            version: Some("1.2.3-beta.1".into()),
            kind: "application".into(),
            entry: "src/main.srp".into(),
            manifest_filename: "scarp.project",
            format: "v2",
            entry_path: PathBuf::from("ignored"),
        }
    }

    #[test]
    fn preserves_unicode_and_escapes_json_special_characters() {
        let info = example();
        let mut output = Vec::new();
        write(&info, &mut output, true).unwrap();
        let text = String::from_utf8(output).unwrap();
        assert!(text.contains("\"name\":\"unicode हिंदी \\\"quoted\\\"\""));
        assert!(text.starts_with("{\"schema_version\":1,"));
        assert!(text.ends_with("}\n"));
    }

    #[test]
    fn legacy_versions_are_null_in_json_and_unspecified_in_text() {
        let mut info = example();
        info.version = None;
        info.format = "legacy-v1";
        info.manifest_filename = "Scarp.project";
        let mut json = Vec::new();
        write(&info, &mut json, true).unwrap();
        assert!(String::from_utf8(json)
            .unwrap()
            .contains("\"version\":null"));
        let mut text = Vec::new();
        write(&info, &mut text, false).unwrap();
        assert!(String::from_utf8(text)
            .unwrap()
            .contains("Version: unspecified\n"));
    }
}
