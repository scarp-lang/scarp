//! Explicit, advisory Linux save-capacity check using the host GNU df utility.

use std::{io, path::Path};

pub(crate) fn require_available(path: &Path, required: u64) -> io::Result<()> {
    let available = available_bytes(path)?;
    if available < required {
        return Err(io::Error::other(
            format!("not enough available output space: {available} bytes observed; {required} bytes required"),
        ));
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn available_bytes(_path: &Path) -> io::Result<u64> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "free-space preflight requires a Linux host with GNU df",
    ))
}

#[cfg(target_os = "linux")]
fn available_bytes(path: &Path) -> io::Result<u64> {
    use std::{
        io::Read,
        process::{Command, Stdio},
    };
    // This is not discovered through PATH and does not invoke a shell. The
    // optional backend trusts the OS installation at this fixed absolute path.
    let mut child = Command::new("/usr/bin/df")
        .args(["--block-size=1", "--output=avail", "--"])
        .arg(path)
        .env_clear()
        .env("LC_ALL", "C")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|err| io::Error::new(err.kind(), format!("cannot start /usr/bin/df: {err}")))?;
    let mut stdout = Vec::new();
    let read = child
        .stdout
        .take()
        .expect("stdout configured as a pipe")
        .take(129)
        .read_to_end(&mut stdout);
    if read.is_err() || stdout.len() > 128 {
        let _ = child.kill();
        let _ = child.wait();
        read?;
        return Err(invalid_response());
    }
    if !child.wait()?.success() {
        return Err(io::Error::other(
            "/usr/bin/df could not query free space on the output filesystem",
        ));
    }
    parse_df(&stdout)
}

#[cfg(target_os = "linux")]
fn invalid_response() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "unexpected GNU df free-space response",
    )
}

#[cfg(target_os = "linux")]
fn parse_df(raw: &[u8]) -> io::Result<u64> {
    let mut lines = std::str::from_utf8(raw)
        .map_err(|_| invalid_response())?
        .lines();
    if lines.next().map(str::trim) != Some("Avail") {
        return Err(invalid_response());
    }
    let bytes = lines.next().ok_or_else(invalid_response)?.trim();
    if bytes.is_empty() || !bytes.bytes().all(|b| b.is_ascii_digit()) || lines.next().is_some() {
        return Err(invalid_response());
    }
    bytes.parse().map_err(|_| invalid_response())
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn exact_numeric_gnu_df_output_only() {
        assert_eq!(
            parse_df(b"       Avail\n  18446744073709551615\n").unwrap(),
            u64::MAX
        );
        for bad in [
            &b"Avail\n"[..],
            b"Inutilise\n1\n",
            b"Avail\n1\n2\n",
            b"Avail\n1,000\n",
            b"Avail\n-1\n",
            b"Avail\n+1\n",
            b"Avail\n18446744073709551616\n",
            b"Avail\n\xff\n",
        ] {
            assert_eq!(
                parse_df(bad).unwrap_err().kind(),
                io::ErrorKind::InvalidData
            );
        }
    }

    #[test]
    #[ignore = "requires an installed GNU /usr/bin/df and writable filesystem with free space"]
    fn query_real_space_and_reject_an_impossible_requirement() {
        let parent = std::env::current_dir().unwrap();
        let available = available_bytes(&parent).unwrap();
        assert!(available > 0);
        assert!(require_available(&parent, 1).is_ok());
        let error = require_available(&parent, u64::MAX).unwrap_err();
        assert!(error
            .to_string()
            .contains("not enough available output space"));
        assert!(available_bytes(&parent.join("ioms-df-missing-9faa7eff")).is_err());
    }
}
