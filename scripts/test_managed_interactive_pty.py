"""Verify terminal program responses and output choices share one Scarp reader."""
import errno
import os
from pathlib import Path
import pty
import select
import subprocess
import sys
import tempfile
import termios
import time

BINARY = str(Path(sys.argv[1]).resolve())


def terminal_case(source, args, interact, expected_code, expected_out, expected_file=None):
    with tempfile.TemporaryDirectory(prefix="scarp-ioms-interactive-") as scratch:
        path = Path(scratch)
        (path / "main.srp").write_text(source, encoding="utf-8")
        master, slave = pty.openpty()
        attrs = termios.tcgetattr(slave)
        attrs[3] &= ~termios.ECHO
        attrs[1] &= ~termios.OPOST
        termios.tcsetattr(slave, termios.TCSANOW, attrs)
        proc = subprocess.Popen([BINARY, "exec", *args, "main.srp"], cwd=path,
                                stdin=slave, stderr=slave, stdout=subprocess.PIPE)
        os.close(slave)
        terminal = bytearray()
        consumed = bytearray()
        cursor = 0

        def chunk():
            try:
                return os.read(master, 4096)
            except OSError as err:
                if err.errno == errno.EIO:
                    return b""
                raise

        def wait_for(token):
            nonlocal cursor
            deadline = time.monotonic() + 8
            while True:
                index = terminal.find(token, cursor)
                if index >= 0:
                    cursor = index + len(token)
                    return
                left = deadline - time.monotonic()
                assert left > 0 and select.select([master], [], [], left)[0], (token, terminal)
                data = chunk()
                assert data, (token, terminal, proc.poll())
                terminal.extend(data)

        def respond(reply):
            os.write(master, reply)

        def require_stdout_prefix(prefix):
            assert select.select([proc.stdout], [], [], 0)[0], terminal
            actual = os.read(proc.stdout.fileno(), len(prefix))
            assert actual == prefix, actual
            consumed.extend(actual)

        try:
            interact(wait_for, respond, require_stdout_prefix)
            out, _ = proc.communicate(timeout=8)
            while select.select([master], [], [], 0)[0]:
                data = chunk()
                if not data:
                    break
                terminal.extend(data)
            assert proc.returncode == expected_code, (proc.returncode, terminal)
            assert consumed + out == expected_out, (consumed + out, terminal)
            output = path / "out.txt"
            assert (output.read_bytes() if output.exists() else None) == expected_file
            assert sorted(p.name for p in path.iterdir()) == (
                ["main.srp", "out.txt"] if expected_file is not None else ["main.srp"]
            )
            return bytes(terminal)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            os.close(master)


def prefix(wait, reply, stdout):
    wait(b"Prompt without LF>")
    stdout(b"prefix")
    reply(b"response\n")


def interleaved(wait, reply, _):
    wait(b"First?")
    reply(b"alice\n")
    wait(b"4 Cancel")
    reply(b"1\n")
    wait(b"Enter a new TXT file path")
    # File path and first plain program input may already be buffered together.
    reply(b"out.txt\nplain\n")
    wait(b"Second?")
    reply(b"bob\n")


def limited(wait, reply, _):
    wait(b"After limit?")
    reply(b"response\n")


def cancelled(wait, reply, _):
    wait(b"First cancellation prompt?")
    reply(b"causes suppression\n")


def eof(wait, reply, _):
    wait(b"EOF prompt?")
    reply(b"\x04")  # Canonical terminal EOF before the first answer.


def pipes():
    with tempfile.TemporaryDirectory(prefix="scarp-ioms-pipes-") as scratch:
        source = Path(scratch) / "main.srp"
        source.write_text("print(read_line()); eprint(read_line());")
        base = [BINARY, "exec"]
        def run(*flags):
            return subprocess.run([*base, *flags, str(source)], input=b"one\r\ntwo\n",
                                  capture_output=True, timeout=8, check=False)
        old = run()
        managed = run("--output-mode", "full")
        assert (old.returncode, old.stdout, old.stderr) == (0, b"one\n", b"two\n")
        assert (managed.returncode, managed.stdout, managed.stderr) == (0, old.stdout, old.stderr)
        input_file = source.with_name("input.txt")
        input_file.write_bytes(b"file-one\nfile-two\n")
        file_result = run("--output-mode", "full", "--input-file", str(input_file))
        assert (file_result.returncode, file_result.stdout, file_result.stderr) == (0, b"file-one\n", b"file-two\n")
        invalid_file = run("--output-mode", "full", "--interactive", "--input-file", str(input_file))
        assert invalid_file.returncode != 0 and not invalid_file.stdout
        forced = run("--output-mode", "full", "--interactive")
        assert forced.returncode != 0 and not forced.stdout and b"requires stdin and stderr terminals" in forced.stderr
        source.write_text('print(ask("Legacy prompt>"));')
        legacy = run("--interactive")
        assert legacy.returncode == 0 and legacy.stdout == b"Legacy prompt>one\n" and not legacy.stderr


d = terminal_case('write("prefix"); print(ask("Prompt without LF>"));',
                  ["--output-mode", "full", "--interactive"], prefix, 0, b"prefixresponse\n")
assert d == b"Prompt without LF>", d
d = terminal_case('write("before"); print(ask("First?")); ewrite(read_line()); print(ask("Second?"));',
                  ["--output-mode", "ask", "--interactive", "--max-output-bytes", "9"],
                  interleaved, 0, b"", b"beforealice\nplainbob\n")
assert d.count(b"First?") == d.count(b"Second?") == 1, d
assert d.index(b"First?") < d.index(b"4 Cancel") < d.index(b"Second?"), d
d = terminal_case('print("one"); print("two"); print(ask("After limit?"));',
                  ["--output-mode", "limited", "--interactive", "--max-output-lines", "1"],
                  limited, 0, b"one\n")
assert b"displayed 4 of 17 bytes and 1 of 3 lines" in d, d
d = terminal_case('print("one"); print(ask("First cancellation prompt?")); print(ask("Must not prompt?"));',
                  ["--output-mode", "cancel", "--interactive", "--max-output-lines", "1"],
                  cancelled, 130, b"one\n")
assert b"Must not prompt?" not in d and b"incomplete prefix" in d, d
d = terminal_case('print(ask("EOF prompt?"));',
                  ["--output-mode", "save", "--interactive", "--output-file", "out.txt"],
                  eof, 1, b"")
assert b"end of input before a new line" in d, d
d = terminal_case('print(ask("No quota prompt?"));',
                  ["--output-mode", "full", "--interactive", "--max-input-reads", "0"],
                  lambda *_: None, 1, b"")
assert b"input line-read quota exceeded" in d and d.startswith(b"error"), d
pipes()
print("PASS: no-newline prompt flush, output choices plus read_line, save strips prompts, limited, cancellation, immediate EOF, redirected parity and legacy prompt.")
