//! Exercise real piped stdin and stdout without relying on a terminal.
use std::{
    fs,
    io::{Read, Write},
    path::PathBuf,
    process::{Child, Command, ExitStatus, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

const TIMEOUT: Duration = Duration::from_secs(10);
static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let directory = std::env::temp_dir().join(format!(
            "scarp-input-limits-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&directory).unwrap();
        Self(directory)
    }

    fn spawn(&self, source: &str) -> Running {
        let file = self.0.join("input.srp");
        fs::write(&file, source).unwrap();
        Running(
            Command::new(env!("CARGO_BIN_EXE_scarp"))
                .arg("exec")
                .arg("--interactive")
                .arg(file)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("start Scarp"),
        )
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Running(Child);

impl Running {
    fn wait_bounded(&mut self) -> ExitStatus {
        let deadline = Instant::now() + TIMEOUT;
        loop {
            if let Some(status) = self.0.try_wait().expect("poll Scarp") {
                return status;
            }
            assert!(Instant::now() < deadline, "Scarp did not exit");
            thread::park_timeout(Duration::from_millis(10));
        }
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn prompted_unterminated_unicode_is_a_line_then_eof_selects_fallback() {
    let fixture = Fixture::new();
    let mut child = fixture.spawn(
        r#"bind name = input("Name:"); bind tail = read_line_or("fallback"); print(name, tail);"#,
    );
    let mut input = child.0.stdin.take().unwrap();
    input.write_all("नमस्ते".as_bytes()).unwrap();
    drop(input);

    assert!(child.wait_bounded().success());
    let mut stdout = Vec::new();
    child
        .0
        .stdout
        .take()
        .unwrap()
        .read_to_end(&mut stdout)
        .unwrap();
    let mut stderr = Vec::new();
    child
        .0
        .stderr
        .take()
        .unwrap()
        .read_to_end(&mut stderr)
        .unwrap();
    assert_eq!(stdout, "Name:नमस्ते fallback\n".as_bytes());
    assert!(stderr.is_empty(), "{stderr:?}");
}

#[test]
fn prompts_are_visible_before_input_and_before_host_cancellation() {
    let fixture = Fixture::new();
    let mut child = fixture.spawn(
        r#"bind first = input("First:"); bind second = input("Second:"); print(first, second);"#,
    );
    let mut input = child.0.stdin.take().unwrap();
    let mut output = child.0.stdout.take().unwrap();
    let (sender, receiver) = mpsc::channel();
    let reader = thread::spawn(move || {
        for expected in [b"First:".as_slice(), b"Second:".as_slice()] {
            let mut bytes = vec![0; expected.len()];
            output.read_exact(&mut bytes)?;
            if sender.send(bytes).is_err() {
                break;
            }
        }
        Ok::<_, std::io::Error>(())
    });

    assert_eq!(
        receiver.recv_timeout(TIMEOUT).expect("first prompt"),
        b"First:"
    );
    input.write_all(b"first line\n").unwrap();
    input.flush().unwrap();
    assert_eq!(
        receiver.recv_timeout(TIMEOUT).expect("second prompt"),
        b"Second:"
    );
    // Keep stdin open: the child must be waiting for the second line, not EOF.
    assert!(child.0.try_wait().unwrap().is_none());
    child.0.kill().expect("cancel the waiting Scarp process");
    assert!(!child.wait_bounded().success());
    drop(input);
    reader.join().unwrap().unwrap();
}
