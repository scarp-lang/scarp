"""Real POSIX terminal choices over a non-interactive captured program stdout."""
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


def exercise(binary, choice, expected_code, expected_out, expected_file):
    with tempfile.TemporaryDirectory(prefix="scarp-managed-pty-") as tmp:
        path = Path(tmp)
        (path / "main.srp").write_text(
            'print("first"); print("second"); print("終");', encoding="utf-8"
        )
        master, slave = pty.openpty()
        settings = termios.tcgetattr(slave)
        settings[3] &= ~termios.ECHO
        settings[1] &= ~termios.OPOST
        termios.tcsetattr(slave, termios.TCSANOW, settings)
        child = subprocess.Popen(
            [binary, "exec", "--output-mode", "ask", "--max-output-lines", "1", "main.srp"],
            cwd=path, stdin=slave, stderr=slave, stdout=subprocess.PIPE,
        )
        os.close(slave)
        diagnostics = bytearray()
        deadline = time.monotonic() + 10
        answered = False
        try:
            while time.monotonic() < deadline:
                if not select.select([master], [], [], 0.1)[0]:
                    continue
                try:
                    chunk = os.read(master, 4096)
                except OSError as error:
                    if error.errno != errno.EIO:
                        raise
                    break
                if not chunk:
                    break
                diagnostics.extend(chunk)
                if not answered and b"4 Cancel" in diagnostics:
                    # Ask must not irreversibly publish the prefix before deciding.
                    assert not select.select([child.stdout], [], [], 0)[0]
                    os.write(master, choice)
                    answered = True
            out, _ = child.communicate(timeout=max(1, deadline - time.monotonic()))
            assert answered, diagnostics
            assert child.returncode == expected_code, (child.returncode, diagnostics)
            assert out == expected_out, (out, diagnostics)
            file = path / "result.txt"
            assert (file.read_bytes() if file.exists() else None) == expected_file
            assert sorted(p.name for p in path.iterdir()) == (
                ["main.srp", "result.txt"] if expected_file is not None else ["main.srp"]
            )
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
            os.close(master)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_managed_output_pty.py SCARP_BINARY")
    binary = str(Path(sys.argv[1]).resolve())
    full = "first\nsecond\n終\n".encode()
    exercise(binary, b"1\nresult.txt\n", 0, b"", full)
    exercise(binary, b"2\n", 0, b"first\n", None)
    exercise(binary, b"3\n", 0, full, None)
    exercise(binary, b"4\n", 130, b"", None)
    print("PASS: four real terminal choices; no output before overflow decision.")
